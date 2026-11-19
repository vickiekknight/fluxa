"""SDF speed test: what SimReady's SDF collision costs at training scale.

Every SimReady asset ships with SDF collision: exact concave shapes (a mug's
handle, a bin's opening), but the most expensive approximation PhysX has. This
runs Isaac Lab's Franka lift task (Isaac-Lift-Cube-Franka-v0, whose 4096-env
baseline trained in 531 s) with its cube swapped for a SimReady asset, under
several collision shapes and env counts, and measures what training would feel:
startup time, env steps per second, GPU memory, and whether the object stays on
the table.

Run inside the container with nothing else training and the stream paused
(it uses a third of the GPU; pause it, never kill it -- it is PID 1's child):

    docker exec fluxa-isaacsim-container pkill -STOP -f isaacsim.exp.full.streaming.kit
    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/scripts/sdf_speed_test.py
    docker exec fluxa-isaacsim-container pkill -CONT -f isaacsim.exp.full.streaming.kit

    ... --dry-run                          # check the asset and the plan; no sim
    ... --num-envs 256 1024 --shapes cube sdf
    ... --asset tool_hammer_a03            # any rigid asset in the catalogue

Shapes: `cube` is the unmodified lift task (the baseline); `sdf` is the asset
as shipped; `convex_decomposition` and `convex_hull` override its collision.
Each (shape, num_envs) runs in its own Isaac Sim process, smallest env count
first, so running out of GPU memory at 4096 only costs that run. Results go to
outputs/sdf_speed_test.json, Kit logs to outputs/sdf_speed_test_logs/.

What the numbers do and don't cover:
  - Actions are random, so contacts are mostly object-table and arm-table,
    with the gripper touching the object only now and then. A learned policy
    grasps far more often, so SDF's real cost in training can be higher.
  - No policy network or PPO update runs. Training spends time there too, so a
    whole training run slows down by less than the step-rate ratio.
  - Every asset variant is de-instanced (see _spawn_deinstanced), so all of
    them, like the cube, get lift's rigid-body solver settings and differ only
    in collision shape. The as-shipped instanced form is not measured; USD
    instancing mainly affects load time and memory, not PhysX step cost
    (inferred, not measured).
  - PhysX may cache cooked collision data between runs, so a later run's
    startup can be faster than a first-ever load.
"""
import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import DEFAULT_CATALOG, read_jsonl  # noqa: E402
from sim_runner import PAUSE_HINT, finish, run_worker, stream_running  # noqa: E402
from sources import SKILL_ROOT  # noqa: E402

TASK = "Isaac-Lift-Cube-Franka-v0"
# Concave, with a handle: the kind of shape SDF exists for. 0.10 kg, no warnings.
DEFAULT_ASSET = "dishware_mug_a01"
SHAPES = ("cube", "sdf", "convex_decomposition", "convex_hull")
DEFAULT_NUM_ENVS = (256, 1024, 4096)
OUTPUT = SKILL_ROOT / "outputs" / "sdf_speed_test.json"
LOG_DIR = SKILL_ROOT / "outputs" / "sdf_speed_test_logs"
RESULT_TAG = "SDF_SPEED_RESULT "

# Every asset variant gets lift's cube rigid-body settings
# (isaac_spawn.DEFAULT_RIGID_PROPS), so only the collision shape differs.
# The asset starts this far above the table top (z = 0), resting origin
# corrected by its bbox_min, so it settles at the start like lift's cube does.
DROP_HEIGHT_M = 0.02
WARMUP_STEPS = 50
MEASURE_STEPS = 200


def _gpu_memory_used_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout
        return int(out.split()[0])
    except Exception:
        return None


def _gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None


def _load_asset(catalog, asset_id):
    for row in read_jsonl(catalog):
        if row["asset_id"] == asset_id:
            return row
    raise SystemExit(f"{asset_id} is not in {catalog}; run build_catalog.py, or pick another --asset")


# --------------------------------------------------------------------------- worker

def _worker(args):
    """One (shape, num_envs) measurement in a fresh Isaac Sim process."""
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
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg

    import isaaclab_tasks  # noqa: F401  -- registers the Isaac-* gym ids
    from isaaclab_tasks.utils import parse_env_cfg

    import isaac_spawn

    env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=args.num_envs)
    if args.shape != "cube":
        asset = _load_asset(args.catalog, args.asset)
        env_cfg.scene.object = isaac_spawn.rigid_object_cfg(
            asset, collision=args.shape, pos=(0.5, 0.0, DROP_HEIGHT_M - asset["bbox_min_m"][2]))
        # Lift's reset event names the cube's body ("Object"); a SimReady body
        # is called something else, so let it match the object's one body.
        for term in vars(env_cfg.events).values():
            entity = (getattr(term, "params", None) or {}).get("asset_cfg")
            if isinstance(entity, SceneEntityCfg) and entity.name == "object" and entity.body_names:
                term.params["asset_cfg"] = SceneEntityCfg("object")

    started = time.time()
    env = ManagerBasedRLEnv(cfg=env_cfg)
    startup_s = time.time() - started

    # What the colliders under env_0's object actually use, so a run whose
    # override didn't take is visible instead of silently mislabelled.
    approximations = isaac_spawn.collider_approximations(env.sim.stage, "/World/envs/env_0/Object")

    num_actions = env.action_manager.total_action_dim
    with torch.inference_mode():
        env.reset()
        for _ in range(WARMUP_STEPS):
            env.step(2.0 * torch.rand(env.num_envs, num_actions, device=env.device) - 1.0)
        torch.cuda.synchronize()
        drops = torch.zeros((), device=env.device)
        started = time.time()
        for _ in range(MEASURE_STEPS):
            env.step(2.0 * torch.rand(env.num_envs, num_actions, device=env.device) - 1.0)
            # Summed on the GPU: reading it back every step would add a sync.
            drops += env.termination_manager.get_term("object_dropping").sum()
        torch.cuda.synchronize()
        elapsed = time.time() - started

    env_steps = MEASURE_STEPS * env.num_envs
    return {
        "status": "ok",
        "shape": args.shape,
        "num_envs": env.num_envs,
        "startup_s": round(startup_s, 1),
        "ms_per_step": round(1000 * elapsed / MEASURE_STEPS, 2),
        "env_steps_per_s": round(env_steps / elapsed),
        "drops_per_1k_env_steps": round(1000 * float(drops) / env_steps, 3),
        "gpu_used_mib": _gpu_memory_used_mib(),
        "torch_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "collider_approximations": approximations,
        "physics_steps_per_env_step": env_cfg.decimation,
    }


# --------------------------------------------------------------------- orchestrator

def _print_table(asset_id, runs):
    cube = {r["num_envs"]: r["env_steps_per_s"] for r in runs
            if r.get("status") == "ok" and r["shape"] == "cube"}
    print(f"\n{TASK}, cube vs {asset_id} (higher env-steps/s is faster)")
    print(f"{'shape':22s} {'envs':>5s} {'startup':>8s} {'env-steps/s':>12s} {'vs cube':>8s} "
          f"{'GPU MiB':>8s} {'drops/1k':>9s}  colliders")
    for r in runs:
        if r.get("status") != "ok":
            print(f"{r['shape']:22s} {r['num_envs']:5d}  FAILED: {r.get('error', '')}")
            continue
        base = cube.get(r["num_envs"])
        slower = f"{base / r['env_steps_per_s']:.2f}x" if base else "-"
        gpu = r["gpu_delta_mib"] if r.get("gpu_delta_mib") is not None else "?"
        print(f"{r['shape']:22s} {r['num_envs']:5d} {r['startup_s']:7.1f}s {r['env_steps_per_s']:12,d} "
              f"{slower:>8s} {gpu!s:>8s} {r['drops_per_1k_env_steps']:9.3f}  {r['collider_approximations']}")
    print("'vs cube' is how many times slower than the cube at the same env count; "
          "GPU MiB is memory used above idle, Kit included.")


def _orchestrate(args):
    asset = _load_asset(args.catalog, args.asset)
    if asset["kind"] != "rigid":
        raise SystemExit(f"{args.asset} is {asset['kind']}; lift's object slot takes one rigid body")
    runs_planned = [(shape, n) for n in sorted(args.num_envs) for shape in args.shapes]
    print(f"{args.asset}: {asset['mass_kg']} kg, size {asset['size_m']} m, colliders {asset['colliders']}")
    print(f"{len(runs_planned)} runs: " + ", ".join(f"{s}@{n}" for s, n in runs_planned))
    if asset["warnings"]:
        print(f"note: catalogue warnings for this asset: {asset['warnings']}")
    if stream_running():
        message = f"the streaming Isaac Sim is running and would skew every number. Pause it:\n  {PAUSE_HINT}"
        if not args.allow_stream:
            print("STOP: " + message + "\n(or pass --allow-stream to measure anyway)")
            return 2
        print("warning: " + message)
    if args.dry_run:
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    for i, (shape, num_envs) in enumerate(runs_planned, 1):
        idle = _gpu_memory_used_mib()
        log_path = LOG_DIR / f"{shape}_{num_envs}.log"
        print(f"[{i}/{len(runs_planned)}] {shape} @ {num_envs} envs ... ", end="", flush=True)
        started = time.time()
        cmd = [sys.executable, __file__, "--worker", "--shape", shape, "--num-envs", str(num_envs),
               "--asset", args.asset, "--catalog", str(args.catalog)]
        result, error = run_worker(cmd, log_path, args.timeout, RESULT_TAG)
        if result is None:
            result = {"status": "failed", "shape": shape, "num_envs": num_envs,
                      "error": error, "log": str(log_path)}
            print(f"FAILED ({time.time() - started:.0f}s): {result['error']}")
        else:
            used = result.get("gpu_used_mib")
            result["gpu_delta_mib"] = used - idle if used is not None and idle is not None else None
            print(f"{result['env_steps_per_s']:,} env-steps/s ({time.time() - started:.0f}s)")
        runs.append(result)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "task": TASK, "asset": args.asset, "asset_facts": {k: asset[k] for k in
                                                          ("mass_kg", "size_m", "colliders", "revision")},
        "gpu": _gpu_name(), "date": time.strftime("%Y-%m-%d %H:%M"),
        "warmup_steps": WARMUP_STEPS, "measure_steps": MEASURE_STEPS, "runs": runs,
    }, indent=2))
    _print_table(args.asset, runs)
    print(f"\nwritten: {OUTPUT}")
    return 0 if all(r.get("status") == "ok" for r in runs) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--asset", default=DEFAULT_ASSET, help="catalogue asset_id (must be rigid)")
    parser.add_argument("--shapes", nargs="+", default=list(SHAPES), choices=SHAPES)
    parser.add_argument("--num-envs", nargs="+", type=int, default=list(DEFAULT_NUM_ENVS))
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--timeout", type=int, default=900, help="seconds per run")
    parser.add_argument("--dry-run", action="store_true", help="check the asset and plan; start no sim")
    parser.add_argument("--allow-stream", action="store_true",
                        help="measure even though the streaming Isaac Sim is running")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--shape", choices=SHAPES, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        args.num_envs = args.num_envs[0]
        _worker(args)
    return _orchestrate(args)


if __name__ == "__main__":
    sys.exit(main())
