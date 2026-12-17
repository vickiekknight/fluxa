"""Scene preview: a request in, the scene it would spawn out, as images.

    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/scripts/preview_scene.py \
      "train the franka to lift a coffee mug next to a hammer"

This is the "does this scene look right?" step that comes before training:
the robot the request names and the objects it mentions. The task's own
scene (its table, start regions) comes later from the task library and env
builder, which are meant to render through the same scene_render.py.

  1. parse    common/task_parser.py: Gemini reads the request and lists the
              objects ("coffee mug", "hammer") and the robot
  2. search   search_assets.py per object: Gemini adds other names for it and
              picks from the near-best matches, told which object it is
              choosing for and seeing each one's kind, mass and size. No list
              of allowed objects: anything in the catalogue can come back.
  3. probe    asset_probe.py on the chosen rigid assets (specs are cached), for
              the collision shape they'd train with and a usable verdict
  4. spawn    in a fresh headless Isaac Sim: ground, lights, the robot at the
              origin (its Isaac Lab cfg from ROBOT_REGISTRY) holding its start
              pose, and the objects in a row in front of it, through
              isaac_spawn -- rigid ones simulated and left to settle, others
              placed as static props because their physics isn't checked yet
  5. render   scene_render.py: the whole scene, the objects close up, and from
              above, each framed from the settled scene's actual bounds
  6. report   outputs/previews/<time>-<request>/report.html: the request, what
              was parsed, each object's pick and why, its catalogue thumbnail,
              the probe verdict, its domain-randomization pool, the stills

Nothing trains. Without GEMINI_API_KEY (or with --no-llm) it falls back to
word matching. The stream doesn't need pausing: the probe's sim-cost figures
are approximate while it runs, nothing else is affected.
"""
import argparse
import html
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SCRIPTS.parent.parent))   # .agent/skills, for common/
# Stdlib only up here: this file is also the render worker, and must not put
# usd-core's pxr on sys.path before Kit starts.
from asset_probe import probe_assets  # noqa: E402
from catalog import DEFAULT_CATALOG  # noqa: E402
from search_assets import (  # noqa: E402
    DEFAULT_BLOCKING, DEFAULT_HOLDOUT, Requirements, gemini_expander, gemini_picker,
    load_rows, search,
)
from sim_runner import finish, run_worker  # noqa: E402
from sources import REPO_ROOT, SKILL_ROOT  # noqa: E402

RESULT_TAG = "SCENE_PREVIEW_RESULT "
PREVIEW_DIR = SKILL_ROOT / "outputs" / "previews"
# Each shot: the direction to look from, and what to frame -- everything, or
# the objects alone. The robot stands at the origin facing +x, the objects in
# front of it. "scene" looks over the robot's shoulder from behind it, so the
# robot is never hidden: looking from the objects' side instead (2026-11-18)
# put a 1.8 m shelf between the camera and the Franka. "objects" looks back
# at them from beyond, with the robot behind.
SHOTS = {
    "scene": ((-0.8, -0.9, 0.8), "all"),
    "objects": ((1.0, -0.45, 0.7), "objects"),
    "top": ((0.05, 0.0, 1.0), "all"),
}
VIEW_NAMES = tuple(SHOTS)
PHYSICS_DT = 0.01
SETTLE_S = 1.5
DROP_HEIGHT_M = 0.005        # rigid objects start just above the ground and settle
MIN_GAP_M = 0.05
GAP_FRACTION = 0.25          # gap between objects, as a fraction of their mean width
# Objects' row sits this far in front of the robot: where Isaac Lab's lift
# task puts its object (lift_env_cfg.py). The ground stands in for the table
# top until the task library supplies the task's own scene -- the same frame
# workspace-exploration uses (robot base at z = 0 on the table).
OBJECTS_X = 0.5
# ... but never closer than this to the robot's base, for deep objects.
ROBOT_CLEARANCE_M = 0.25


# ------------------------------------------------------------------ layout (pure)

def layout(rows, drop_flags=None):
    """Root positions placing objects in a row along y in front of the robot,
    each resting on z = 0 with its bounding box centred on its slot -- at
    x = OBJECTS_X, or further out if the object is deep enough to reach
    within ROBOT_CLEARANCE_M of the robot's base."""
    drop_flags = drop_flags or [False] * len(rows)
    widths = [max(r["size_m"][0], r["size_m"][1]) for r in rows]
    gap = max(MIN_GAP_M, GAP_FRACTION * sum(widths) / len(widths))
    total = sum(widths) + gap * (len(widths) - 1)
    y, positions = -total / 2, []
    for row, width, drop in zip(rows, widths, drop_flags):
        lo, hi = row["bbox_min_m"], row["bbox_max_m"]
        x = max(OBJECTS_X, ROBOT_CLEARANCE_M + row["size_m"][0] / 2)
        slot = y + width / 2
        positions.append([round(x - (lo[0] + hi[0]) / 2, 5),
                          round(slot - (lo[1] + hi[1]) / 2, 5),
                          round(-lo[2] + (DROP_HEIGHT_M if drop else 0.0), 5)])
        y += width + gap
    return positions


# -------------------------------------------------------------------- worker

def _worker(args):
    from isaaclab.app import AppLauncher
    AppLauncher(headless=True, enable_cameras=True)
    try:
        result = _render(json.loads(Path(args.plan).read_text()))
    except Exception as err:
        traceback.print_exc()
        result = {"status": "error", "error": f"{type(err).__name__}: {err}"}
    finish(RESULT_TAG, result)


def _render(plan):
    import importlib

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from pxr import Usd, UsdGeom, UsdPhysics

    import isaac_spawn
    import scene_render

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYSICS_DT, device="cuda:0"))
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/ground", ground)
    scene_render.add_lights()
    UsdGeom.Xform.Define(sim.stage, "/World/Objects")
    for i, obj in enumerate(plan["objects"]):
        cfg = isaac_spawn.usd_file_cfg(obj["row"], collision=obj["collision"])
        prim = cfg.func(f"/World/Objects/obj_{i}", cfg, translation=tuple(obj["position"]))
        if obj["hold_still"]:
            # A static prop: bodies and joints off, articulation removed --
            # kinematic would fail on articulation links. Colliders stay, so
            # simulated neighbours still rest against it.
            for p in Usd.PrimRange(prim):
                if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                    p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
                if p.IsA(UsdPhysics.Joint):
                    UsdPhysics.Joint(p).CreateJointEnabledAttr(False)

    robot = None
    if plan.get("robot"):
        rplan = plan["robot"]
        if rplan.get("isaaclab_cfg"):
            module, attribute = rplan["isaaclab_cfg"].split(":")
            robot_cfg = getattr(importlib.import_module(module), attribute).replace(prim_path="/World/Robot")
        else:
            robot_lib = str(Path(__file__).resolve().parents[2] / "robot-library" / "scripts")
            if robot_lib not in sys.path:
                sys.path.insert(0, robot_lib)
            from robot_catalog import make_articulation_cfg
            robot_cfg = make_articulation_cfg(rplan["name"], prim_path="/World/Robot")
        robot = Articulation(robot_cfg)

    camera = scene_render.make_camera(plan["width"], plan["height"])
    sim.reset()
    if robot is not None:
        # Its configured start pose, held by its own actuators while things settle.
        robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
        robot.set_joint_position_target(robot.data.default_joint_pos)
    for _ in range(int(round(SETTLE_S / PHYSICS_DT))):
        if robot is not None:
            robot.write_data_to_sim()
        sim.step(render=False)
        if robot is not None:
            robot.update(PHYSICS_DT)

    # Frame from where things actually ended up, not where they were placed.
    bounds = {"objects": scene_render.world_bounds(sim.stage, ["/World/Objects"]),
              "all": scene_render.world_bounds(sim.stage, ["/World/Objects", "/World/Robot"])}
    shots = {name: scene_render.frame(*bounds[SHOTS[name][1]], SHOTS[name][0], plan["width"], plan["height"])
             for name in plan["views"]}
    images = scene_render.capture(sim, camera, shots, plan["out_dir"])
    return {"status": "ok", "images": images}


# -------------------------------------------------------------------- report (pure)

def _rel(path, out_dir):
    """A path the report can link to, relative to the report's folder -- so
    the page works opened on the host as well as in the container."""
    return os.path.relpath(Path(path), out_dir) if path else None


def build_report(request, task, objects, images, out_dir, error=None, robot=None):
    """Write out_dir/report.html and return its path. objects: the per-object
    dicts main() builds; images: {view: path}; robot: the plan's robot or None."""
    out_dir = Path(out_dir)
    e = html.escape

    def thumb(asset_id, rows_thumbs, title=None):
        src = rows_thumbs.get(asset_id)
        label = e(title or asset_id)
        return (f'<figure class="thumb"><img src="{e(src)}" alt="{label}" loading="lazy">'
                f'<figcaption>{label}</figcaption></figure>' if src else
                f'<figure class="thumb missing"><div>no thumbnail</div><figcaption>{label}</figcaption></figure>')

    cards = []
    for obj in objects:
        result = obj["search"]
        if not obj.get("row"):
            cards.append(f'<section class="card"><h3>{e(obj["query"])}</h3>'
                         f'<p class="bad">No asset matched. Words searched: {e(", ".join(result["words"]))}</p></section>')
            continue
        row, spec = obj["row"], obj.get("spec") or {}
        verdict = ("usable" if spec.get("usable") else "not usable") if spec else "not probed"
        problems = ", ".join(p["code"] for p in spec.get("problems", [])) or "none"
        mass = (spec.get("mass") or {}).get("physx_kg") or row.get("mass_kg")
        mass_text = f"{mass:.3f} kg" if mass else "mass unknown"
        size = " x ".join(f"{s * 100:.1f}" for s in row["size_m"])
        pool = "".join(thumb(a, obj["thumbs"]) for a in result["pool"]["train"])
        holdout = "".join(thumb(a, obj["thumbs"]) for a in result["pool"]["holdout"])
        cards.append(f"""
<section class="card">
  <h3>{e(obj["query"])} &rarr; <code>{e(row["asset_id"])}</code></h3>
  <div class="pick">
    {thumb(row["asset_id"], obj["thumbs"], "catalogue thumbnail")}
    <dl>
      <dt>Picked by</dt><dd>{e(result["picked_by"])}{(" &mdash; " + e(result["pick_reason"])) if result.get("pick_reason") else ""}</dd>
      <dt>Kind</dt><dd>{e(row["kind"])}{" (held still: physics not checked yet)" if obj["hold_still"] else ""}</dd>
      <dt>Mass / size</dt><dd>{mass_text} &middot; {size} cm</dd>
      <dt>Collision</dt><dd>{e(obj["collision"])}</dd>
      <dt>Probe</dt><dd class="{"ok" if spec.get("usable") else "bad"}">{e(verdict)} &middot; problems: {e(problems)}</dd>
      <dt>Words</dt><dd>{e(", ".join(result["words"]))}{(" + " + e(", ".join(result["expanded_words"]))) if result["expanded_words"] else ""}</dd>
    </dl>
  </div>
  <h4>Pool for randomization: {len(result["pool"]["train"])} train, {len(result["pool"]["holdout"])} held out</h4>
  <div class="strip">{pool}</div>
  {f'<div class="strip holdout">{holdout}</div>' if holdout else ""}
</section>""")

    stills = "".join(f'<figure><img src="{e(_rel(path, out_dir))}" alt="{e(view)}"><figcaption>{e(view)}</figcaption></figure>'
                     for view, path in images.items())
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene preview</title>
<style>
:root {{ --bg:#f7f7f5; --fg:#1d1d1b; --muted:#6b6b66; --card:#fff; --line:#e3e2dd; --ok:#2f7d32; --bad:#b3261e; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#161615; --fg:#ecebe7; --muted:#9c9b95; --card:#21211f; --line:#33332f; --ok:#7cc47f; --bad:#f2827a; }} }}
body {{ margin:0; padding:24px 16px 48px; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; }}
main {{ max-width:1100px; margin:0 auto; }}
h1 {{ font-size:22px; margin:0 0 4px; }} h3 {{ margin:0 0 12px; font-size:17px; }} h4 {{ margin:16px 0 8px; font-size:14px; color:var(--muted); font-weight:600; }}
.meta {{ color:var(--muted); margin:0 0 20px; }}
.stills {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:12px; margin-bottom:24px; }}
.stills img {{ width:100%; border-radius:8px; border:1px solid var(--line); display:block; }}
figure {{ margin:0; }} figcaption {{ color:var(--muted); font-size:12px; margin-top:4px; overflow-wrap:anywhere; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin-bottom:16px; }}
.pick {{ display:flex; gap:16px; flex-wrap:wrap; }}
dl {{ margin:0; display:grid; grid-template-columns:max-content 1fr; gap:4px 12px; flex:1; min-width:240px; }}
dt {{ color:var(--muted); }} dd {{ margin:0; }}
.thumb {{ width:128px; }} .thumb img {{ width:128px; height:128px; object-fit:contain; background:var(--bg); border-radius:6px; border:1px solid var(--line); }}
.thumb.missing div {{ width:128px; height:128px; display:grid; place-items:center; color:var(--muted); border:1px dashed var(--line); border-radius:6px; font-size:12px; }}
.strip {{ display:flex; gap:8px; overflow-x:auto; padding-bottom:4px; }} .strip .thumb, .strip .thumb img {{ width:96px; }} .strip .thumb img {{ height:96px; }}
.holdout {{ opacity:.6; }} .ok {{ color:var(--ok); }} .bad {{ color:var(--bad); }}
code {{ font-size:14px; }}
</style></head><body><main>
<h1>{e(request)}</h1>
<p class="meta">task: {e(task.get("task_type", "?"))} &middot; robot: {e(task.get("robot_name", "?"))} &middot;
objects: {e(", ".join(task.get("objects") or []) or "none parsed")} &middot; parsed by {e(task.get("parsed_by", "?"))}
&middot; {time.strftime("%Y-%m-%d %H:%M")}</p>
{f'<p class="bad">Render failed: {e(error)}</p>' if error else ""}
<div class="stills">{stills}</div>
{"".join(cards)}
<p class="meta">{(f"Robot: {e(robot['name'])} ({e(robot['isaaclab_cfg'])}) at the origin, objects about {OBJECTS_X} m in front of it. " if robot else "No robot shown: none with an Isaac Lab cfg was named. ")}No table yet: the ground stands in for the table top until the task library supplies the task's scene. Faded thumbnails are held out of training, for evaluation.</p>
</main></body></html>"""
    path = out_dir / "report.html"
    path.write_text(page)
    return path


# -------------------------------------------------------------------- orchestrator

def _slug(text, limit=48):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit] or "request"


def _thumbs(asset_ids, rows_by_id, out_dir):
    return {a: _rel(REPO_ROOT / rows_by_id[a]["thumbnail"], out_dir)
            for a in asset_ids if a in rows_by_id and rows_by_id[a].get("thumbnail")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("request", nargs="?", help="what to set up, in plain words")
    parser.add_argument("--no-llm", action="store_true", help="word matching only; no Gemini")
    parser.add_argument("--kind", nargs="+", default=[], help="only these kinds, e.g. rigid")
    parser.add_argument("--max-mass", type=float)
    parser.add_argument("--max-side", type=float)
    parser.add_argument("--max-min-side", type=float)
    parser.add_argument("--no-probe", action="store_true", help="skip the probe; collision stays as shipped")
    parser.add_argument("--views", nargs="+", default=list(VIEW_NAMES), choices=VIEW_NAMES)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--timeout", type=int, default=900, help="seconds for the render")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--plan", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        _worker(args)
    if not args.request:
        parser.error("give a request, e.g. \"lift a coffee mug\"")

    from common.env import load_env_file
    from common.task_parser import ROBOT_REGISTRY, parse_task_description
    load_env_file(verbose=False)
    use_llm = not args.no_llm and bool(os.environ.get("GEMINI_API_KEY"))

    out_dir = PREVIEW_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{_slug(args.request)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.catalog)
    rows_by_id = {r["asset_id"]: r for r in rows}

    # 1-2. parse, then search each object the request names.
    task = parse_task_description(args.request, use_llm=use_llm).model_dump()
    queries = task["objects"] or [args.request]
    robot_entry = ROBOT_REGISTRY.get(task["robot_name"], {})
    robot_cfg = robot_entry.get("isaaclab_cfg")
    has_robot = bool(robot_cfg or robot_entry.get("usd_path"))
    robot = {"name": task["robot_name"], "isaaclab_cfg": robot_cfg} if has_robot else None
    print(f"parsed ({task['parsed_by']}): task={task['task_type']} robot={task['robot_name']} "
          f"objects={task['objects']}" + ("" if robot else "  (no Isaac Lab cfg for this robot: not shown)"))
    requirements = Requirements(kinds=tuple(args.kind), max_mass_kg=args.max_mass, max_side_m=args.max_side,
                                max_min_side_m=args.max_min_side, blocking_warnings=DEFAULT_BLOCKING)
    objects = []
    for query in queries:
        result = search(rows, query, requirements, request=args.request,
                        expander=gemini_expander if use_llm else None,
                        picker=gemini_picker if use_llm else None,
                        holdout_fraction=DEFAULT_HOLDOUT).to_dict()
        row = rows_by_id.get(result["chosen"])
        print(f"  {query!r} -> {result['chosen']} (by {result['picked_by']}; pool "
              f"{len(result['pool']['train'])}+{len(result['pool']['holdout'])})")
        pool_ids = result["pool"]["train"] + result["pool"]["holdout"]
        objects.append({"query": query, "search": result, "row": row,
                        "thumbs": _thumbs(pool_ids + ([row["asset_id"]] if row else []), rows_by_id, out_dir)})

    # 3. probe the chosen rigid assets, for their collision shape and verdict.
    chosen = [o for o in objects if o["row"]]
    rigid_ids = list(dict.fromkeys(o["row"]["asset_id"] for o in chosen if o["row"]["kind"] == "rigid"))
    specs = {}
    if rigid_ids and not args.no_probe:
        specs = {s["asset_id"]: s for s in probe_assets(rows_by_id, rigid_ids, catalog=args.catalog)}
    for obj in chosen:
        spec = specs.get(obj["row"]["asset_id"])
        obj["spec"] = spec
        obj["hold_still"] = obj["row"]["kind"] != "rigid"
        obj["collision"] = (spec or {}).get("collision", {}).get("shape") or "sdf"

    # 4-5. spawn and render.
    images, error = {}, None
    if chosen:
        positions = layout([o["row"] for o in chosen], [not o["hold_still"] for o in chosen])
        plan = {"objects": [{"row": o["row"], "collision": o["collision"], "hold_still": o["hold_still"],
                             "position": p} for o, p in zip(chosen, positions)],
                "robot": robot, "views": args.views,
                "width": args.width, "height": args.height, "out_dir": str(out_dir)}
        plan_path = out_dir / "plan.json"
        plan_path.write_text(json.dumps(plan, indent=2))
        print(f"rendering {len(chosen)} object(s) ... ", end="", flush=True)
        started = time.time()
        result, error = run_worker([sys.executable, __file__, "--worker", "--plan", str(plan_path)],
                                   out_dir / "render.log", args.timeout, RESULT_TAG)
        images = (result or {}).get("images", {})
        print(f"{'done' if result else 'FAILED: ' + str(error)} ({time.time() - started:.0f}s)")
    else:
        error = "no object matched anything in the catalogue"

    # 6. report.
    report = build_report(args.request, task, objects, images, out_dir, error, robot)
    print(f"\nreport: {report.relative_to(REPO_ROOT)}")
    return 0 if images else 1


if __name__ == "__main__":
    sys.exit(main())
