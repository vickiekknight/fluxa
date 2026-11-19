"""Asset probe: what Isaac Sim does with an asset, saved as asset_spec.json.

The catalogue records what an asset's files say. This drops the asset onto a
ground plane in 16 parallel envs, upright at random yaws, with the collision
shape it would train with, and measures what no file can promise:

  - spawn:     it builds and simulates, with its settings applied
  - settle:    it comes to rest; doesn't fall through, sink, drift or tip
  - mass:      the mass PhysX actually uses, against the catalogue's
  - convexity: mesh volume / convex-hull volume, which picks the collision
               shape when --collision is auto (convexity.py)
  - sim cost:  milliseconds per physics step at this env count

Checks that depend on the task -- gripper fit, whether a decomposition keeps
a handle open -- come later, from the task library's slot requirements.

Run inside the container with the stream paused (pause, never kill):

    docker exec fluxa-isaacsim-container pkill -STOP -f isaacsim.exp.full.streaming.kit
    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/scripts/asset_probe.py dishware_mug_a01 tool_hammer_a03

    ... --from-search results.json    # every pool member of a search_assets.py --json run
    ... --collision sdf               # probe a given shape instead of the convexity pick
    ... --dry-run                     # convexity and plan only; no sim

Each asset runs in its own Isaac Sim process (sim_runner.py). A spec that is
still current -- same package_hash, revision, PROBE_VERSION and collision
shape -- is reused unless --rebuild. Specs: outputs/asset_specs/<asset_id>.json;
Kit logs: outputs/asset_probe_logs/.
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Stdlib only up here: this file is also the worker, and the worker must not
# put usd-core's pxr on sys.path before Kit starts (convexity/usd_facts would).
from asset_spec import (  # noqa: E402
    PROBE_VERSION, SKILL_ROOT, TIP_DEG, assess, is_current, isaac_sim_version, load_spec,
    save_spec, spec_path,
)
from catalog import DEFAULT_CATALOG  # noqa: E402
from search_assets import load_rows  # noqa: E402
from sim_runner import PAUSE_HINT, finish, run_worker, stream_running  # noqa: E402

RESULT_TAG = "ASSET_PROBE_RESULT "
LOG_DIR = SKILL_ROOT / "outputs" / "asset_probe_logs"
COLLISIONS = ("auto", "sdf", "convex_decomposition", "convex_hull")

NUM_ENVS = 16
SECONDS = 3.0
PHYSICS_DT = 0.01            # lift's dt
DROP_HEIGHT_M = 0.02         # above its resting height, like the env builder will
# At rest: within these of its final pose for the last SETTLE_WINDOW_S. Judged
# from pose, not velocity: on 2026-11-16 a 0.10 kg mug and a 0.039 kg can sat
# still (drift < 0.05 mm, tilt <= 0.3 deg) while PhysX kept reporting
# velocities above 5 mm/s or 0.05 rad/s every step -- velocity noise Isaac Lab
# itself warns about (PhysxCfg.enable_external_forces_every_iteration).
REST_POS_M = 0.001
REST_ROT_DEG = 0.5
SETTLE_WINDOW_S = 0.5
FELL_THROUGH_M = -0.05       # root below this height: through the ground
UPRIGHT_DEG = 5.0            # sinking is measured only on envs this close to upright
SEED = 0


# --------------------------------------------------------------------------- worker

def _worker(args):
    from isaaclab.app import AppLauncher
    AppLauncher(headless=True)
    try:
        result = _measure(args)
    except Exception as err:
        traceback.print_exc()
        result = {"status": "error", "error": f"{type(err).__name__}: {err}"}
    finish(RESULT_TAG, result)


def _measure(args):
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass

    import isaac_spawn

    row = next(r for r in load_rows(args.catalog) if r["asset_id"] == args.asset)
    rest_z = -row["bbox_min_m"][2]               # root height when resting on its base
    object_cfg = isaac_spawn.rigid_object_cfg(row, collision=args.collision,
                                              pos=(0.0, 0.0, rest_z + DROP_HEIGHT_M))

    @configclass
    class ProbeSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
        object = object_cfg

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYSICS_DT, device="cuda:0"))
    spacing = max(1.0, 3.0 * max(row["size_m"]))
    scene = InteractiveScene(ProbeSceneCfg(num_envs=args.num_envs, env_spacing=spacing))
    sim.reset()
    obj = scene["object"]
    approximations = isaac_spawn.collider_approximations(sim.stage, "/World/envs/env_0/Object")

    n, device = args.num_envs, obj.device
    generator = torch.Generator().manual_seed(SEED)
    yaw = torch.rand(n, generator=generator).to(device) * 2 * math.pi
    quat = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw),
                        torch.sin(yaw / 2)], dim=-1)
    start = scene.env_origins + torch.tensor([0.0, 0.0, rest_z + DROP_HEIGHT_M], device=device)
    obj.write_root_pose_to_sim(torch.cat([start, quat], dim=-1))
    obj.write_root_velocity_to_sim(torch.zeros(n, 6, device=device))
    obj.reset()

    steps = int(round(args.seconds / PHYSICS_DT))
    window = int(round(SETTLE_WINDOW_S / PHYSICS_DT))
    positions = torch.empty(steps, n, 3, device=device)
    quats = torch.empty(steps, n, 4, device=device)
    lin_speed = torch.empty(steps, n, device=device)
    ang_speed = torch.empty(steps, n, device=device)
    started = time.time()
    for step in range(steps):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(PHYSICS_DT)
        positions[step] = obj.data.root_pos_w - scene.env_origins
        quats[step] = obj.data.root_quat_w
        lin_speed[step] = obj.data.root_lin_vel_w.norm(dim=-1)
        ang_speed[step] = obj.data.root_ang_vel_w.norm(dim=-1)
    torch.cuda.synchronize()
    elapsed = time.time() - started

    # How far each step's pose is from the final one; at rest from the step
    # after the last one that was further than REST_POS_M / REST_ROT_DEG.
    off_pos = (positions - positions[-1]).norm(dim=-1)
    off_rot = torch.rad2deg(2 * torch.acos((quats * quats[-1]).sum(-1).abs().clamp(max=1.0)))
    away = (off_pos > REST_POS_M) | (off_rot > REST_ROT_DEG)
    step_index = torch.arange(steps, device=device).unsqueeze(1).expand(steps, n)
    last_away = torch.where(away, step_index, torch.full_like(step_index, -1)).max(dim=0).values
    lowest_z = positions[:, :, 2].min(dim=0).values

    local = obj.data.root_pos_w - scene.env_origins
    w, x, y, _ = obj.data.root_quat_w.unbind(-1)
    # Angle between the body's up axis and the world's: z of the rotated z axis.
    tilt_deg = torch.rad2deg(torch.acos((1 - 2 * (x * x + y * y)).clamp(-1.0, 1.0)))
    settled = last_away < steps - window
    upright = tilt_deg < UPRIGHT_DEG
    # For an upright object only yaw has changed, so its lowest point is
    # root z + bbox_min z; below 0 means it is inside the ground.
    sink = (-(local[:, 2] - rest_z)).clamp(min=0.0)
    settle_times = (last_away[settled] + 1).float() * PHYSICS_DT

    masses = obj.root_physx_view.get_masses()
    return {
        "status": "ok",
        "asset": args.asset,
        "collision": args.collision,
        "num_envs": n,
        "seconds": args.seconds,
        "collider_approximations": approximations,
        "mass": {"physx_kg": round(float(masses[0].sum()), 6)},
        "settle": {
            "settled_fraction": round(float(settled.float().mean()), 3),
            "time_to_settle_s": round(float(settle_times.max()), 2) if settled.any() else None,
            "fell_through_fraction": round(float((lowest_z < FELL_THROUGH_M).float().mean()), 3),
            "sink_max_m": round(float(sink[upright].max()), 4) if upright.any() else None,
            # Signed: where it rests minus where its visual bottom would touch
            # the ground. Positive means resting high -- its collision shape
            # reaches below its visual mesh. On 2026-11-16 two mugs settled
            # sooner (0.01, 0.05 s) than a 2 cm free fall allows (0.064 s).
            "rest_height_error_m": (round(float((local[:, 2] - rest_z)[upright].median()), 4)
                                    if upright.any() else None),
            "fall_m": round(float((rest_z + DROP_HEIGHT_M - local[:, 2]).median()), 4),
            "drift_max_m": round(float(local[:, :2].norm(dim=-1).max()), 4),
            "tipped_fraction": round(float((tilt_deg > TIP_DEG).float().mean()), 3),
            "tilt_max_deg": round(float(tilt_deg.max()), 1),
            # Diagnostics only: what PhysX reports over the last window. On a
            # light object at rest these can stay well above zero (see REST_POS_M).
            "reported_lin_speed_max_m_s": round(float(lin_speed[-window:].max()), 4),
            "reported_ang_speed_max_rad_s": round(float(ang_speed[-window:].max()), 4),
        },
        "sim": {"ms_per_physics_step": round(1000 * elapsed / steps, 3)},
    }


# --------------------------------------------------------------------- orchestrator

def _assets_from_search(path):
    """Every pool member (train, then holdout) of a search_assets.py --json file."""
    ids = []
    for result in json.loads(Path(path).read_text()):
        for asset_id in result["pool"]["train"] + result["pool"]["holdout"]:
            if asset_id not in ids:
                ids.append(asset_id)
    return ids


def _print_table(specs):
    print(f"\n{'asset':40s} {'shape':21s} {'solid':>5s} {'settled':>7s} {'sink mm':>7s} "
          f"{'drift cm':>8s} {'tipped':>6s} {'PhysX kg':>9s}  usable  problems")
    def fmt(value, scale=1, digits=2, unit=""):
        return f"{value * scale:.{digits}f}{unit}" if value is not None else "-"

    for spec in specs:
        settle = (spec.get("measured") or {}).get("settle") or {}
        solidity = (spec.get("convexity") or {}).get("solidity")
        print(f"{spec['asset_id']:40s} {spec['collision']['shape'] or '-':21s} "
              f"{fmt(solidity):>5s} {fmt(settle.get('settled_fraction'), 100, 0, '%'):>7s} "
              f"{fmt(settle.get('sink_max_m'), 1000, 1):>7s} {fmt(settle.get('drift_max_m'), 100, 1):>8s} "
              f"{fmt(settle.get('tipped_fraction'), 100, 0, '%'):>6s} "
              f"{fmt(spec['mass'].get('physx_kg'), 1, 3):>9s}  {'yes' if spec['usable'] else 'NO':6s}  "
              f"{', '.join(p['code'] for p in spec['problems']) or '-'}")


def probe_assets(rows, asset_ids, *, collision="auto", num_envs=NUM_ENVS, seconds=SECONDS,
                 timeout=600, catalog=DEFAULT_CATALOG, rebuild=False, dry_run=False):
    """Probe each asset (reusing current specs) and return their specs; the
    library entry point, used by the CLI below and by preview_scene.py.
    rows: {asset_id: catalogue row}. Doesn't check the stream; callers do."""
    from convexity import convexity, recommend_collision
    from usd_facts import open_asset
    from sources import REPO_ROOT

    specs = []
    for i, asset_id in enumerate(asset_ids, 1):
        row = rows[asset_id]
        prefix = f"[{i}/{len(asset_ids)}] {asset_id}"
        if row["kind"] != "rigid":
            spec = _spec(row, {"shape": None, "chosen_by": None}, None, None,
                         [{"code": "not_probed", "message": f"kind is {row['kind']}; only rigid for now"}], False)
            print(f"{prefix}: skipped, {row['kind']}")
            specs.append(spec)
            if not dry_run:
                save_spec(spec)
            continue

        stage, _ = open_asset(REPO_ROOT / row["root_usd"])
        convex = convexity(stage)
        if collision == "auto":
            chosen = {"shape": recommend_collision(convex["solidity"]),
                      "chosen_by": f"convexity (solidity {convex['solidity']})"}
        else:
            chosen = {"shape": collision, "chosen_by": "--collision"}

        existing = load_spec(asset_id)
        if not rebuild and is_current(existing, row, chosen["shape"]):
            print(f"{prefix}: current spec reused ({chosen['shape']})")
            specs.append(existing)
            continue
        if dry_run:
            print(f"{prefix}: would probe with {chosen['shape']} ({chosen['chosen_by']})")
            continue

        print(f"{prefix}: probing with {chosen['shape']} ... ", end="", flush=True)
        started = time.time()
        cmd = [sys.executable, __file__, "--worker", asset_id, "--collision", chosen["shape"],
               "--num-envs", str(num_envs), "--seconds", str(seconds), "--catalog", str(catalog)]
        measured, error = run_worker(cmd, LOG_DIR / f"{asset_id}.log", timeout, RESULT_TAG)
        if measured is None:
            measured = {"status": "failed", "error": error}
        problems, usable = assess(measured, row, convex)
        spec = _spec(row, chosen, convex, measured, problems, usable)
        save_spec(spec)
        specs.append(spec)
        print(("usable" if usable else "NOT usable") + f" ({time.time() - started:.0f}s)"
              + (f": {', '.join(p['code'] for p in problems)}" if problems else ""))
    return specs


def _orchestrate(args):
    asset_ids = list(args.assets or [])
    if args.from_search:
        asset_ids += [a for a in _assets_from_search(args.from_search) if a not in asset_ids]
    if not asset_ids:
        raise SystemExit("name assets to probe, or give --from-search")
    rows = {r["asset_id"]: r for r in load_rows(args.catalog)}
    unknown = [a for a in asset_ids if a not in rows]
    if unknown:
        raise SystemExit(f"not in the catalogue: {unknown}")

    if not args.dry_run and stream_running():
        print("STOP: the streaming Isaac Sim is running and would skew the sim-cost numbers. "
              f"Pause it:\n  {PAUSE_HINT}\n(or pass --allow-stream)")
        if not args.allow_stream:
            return 2

    specs = probe_assets(rows, asset_ids, collision=args.collision, num_envs=args.num_envs,
                         seconds=args.seconds, timeout=args.timeout, catalog=args.catalog,
                         rebuild=args.rebuild, dry_run=args.dry_run)
    if specs:
        _print_table(specs)
        if not args.dry_run:
            print(f"\nspecs: {spec_path('<asset_id>').parent}")
    if args.dry_run:
        return 0
    return 0 if all(s["usable"] for s in specs) else 1


def _spec(row, collision, convex, measured, problems, usable):
    ok = bool(measured) and measured.get("status") == "ok"
    return {
        "asset_id": row["asset_id"],
        "source": row["source"],
        "revision": row["revision"],
        "package_hash": row.get("package_hash"),
        "probe_version": PROBE_VERSION,
        "isaac_sim": isaac_sim_version(),
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "usable": usable,
        "problems": problems,
        "collision": {**collision,
                      "applied": measured.get("collider_approximations") if ok else None},
        "convexity": convex,
        # The mass to give the env builder: PhysX's when measured.
        "mass": {"physx_kg": measured["mass"]["physx_kg"] if ok else None,
                 "catalogue_kg": row.get("mass_kg")},
        "rest": {"root_height_m": -row["bbox_min_m"][2]} if row.get("bbox_min_m") else None,
        "measured": measured,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("assets", nargs="*", help="catalogue asset_ids")
    parser.add_argument("--from-search", help="probe every pool member of a search_assets.py --json file")
    parser.add_argument("--collision", choices=COLLISIONS, default="auto")
    parser.add_argument("--num-envs", type=int, default=NUM_ENVS)
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--timeout", type=int, default=600, help="seconds per asset")
    parser.add_argument("--rebuild", action="store_true", help="probe again even if a spec is current")
    parser.add_argument("--dry-run", action="store_true", help="convexity and plan only; no sim")
    parser.add_argument("--allow-stream", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        args.asset = args.assets[0]
        _worker(args)
    return _orchestrate(args)


if __name__ == "__main__":
    sys.exit(main())
