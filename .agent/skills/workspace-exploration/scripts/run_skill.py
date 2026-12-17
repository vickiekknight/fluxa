"""Top-level skill orchestrator: NL description (or `--robot`) -> discovered_config.json.

Usage:
    python scripts/run_skill.py "train the ur5e to lift a mug on a table"
    python scripts/run_skill.py --robot seeed_rebot_devarm

Delegates robot-only probe execution & caching to `robot-library`'s
`robot_probes.ensure_robot_probes()` (stored under
`robot-library/outputs/cache/<robot_id>/probes/`), then applies any task-specific
constraints (such as `surface == "table"` clamping `z_lo >= 0.0`) and writes
`workspace-exploration/outputs/discovered_config.json`.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import traceback

_SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SKILLS_DIR = os.path.dirname(_SKILL_ROOT)
sys.path.insert(0, _SKILL_ROOT)
sys.path.insert(0, _SKILLS_DIR)
sys.path.insert(0, os.path.join(_SKILLS_DIR, "robot-library", "scripts"))

from common.task_parser import parse_task_description, SUPPORTED_TASK_TYPES  # noqa: E402
from helpers.io import save_json  # noqa: E402
from robot_catalog import get_robot_spec  # noqa: E402
from robot_probes import ensure_robot_probes, probe_cache_dir  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_UNSUPPORTED = 2
TABLE_HEIGHT = 0.0


def _build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("description", type=str, nargs="?", default=None,
                   help="Natural-language task description (optional if --robot is set).")
    p.add_argument("--robot", type=str, default=None,
                   help="Explicit robot ID or query token (bypasses NL robot parsing).")
    p.add_argument("--force", action="store_true",
                   help="Re-run all robot probes even if a valid cache already exists.")
    p.add_argument("--num_envs", type=int, default=512)
    p.add_argument("--n_samples", type=int, default=4000)
    p.add_argument("--n_targets", type=int, default=512,
                   help="Targets for the success-threshold probe.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--voxel-size", type=float, default=None)
    p.add_argument("--skip-validation", action="store_true",
                   help="Skip FK validation (CuRobo check) in Pass 1.")
    p.add_argument("--n_validate", type=int, default=50)
    p.add_argument("--no-llm-parser", action="store_true",
                   help="Force deterministic keyword parsing instead of Gemini.")
    p.add_argument("--python", type=str, default=sys.executable)
    return p


def _report_unsupported(task_spec, user_description: str):
    bar = "=" * 66
    print(f"\n{bar}")
    print("Task understood, but not supported by workspace-exploration")
    print(bar)
    print(f"  description : {user_description!r}")
    print(f"  parsed as   : task_type={task_spec.task_type!r} (via {task_spec.parsed_by})")
    print(f"  supported   : {sorted(SUPPORTED_TASK_TYPES)}")
    print("  No probes ran; discovered_config.json was not modified.")
    print(f"{bar}\n")


def main(args) -> int:
    if not args.description and not args.robot:
        print("Error: provide either a natural-language description or --robot <id>.")
        return EXIT_ERROR

    task_spec = None
    if args.description:
        task_spec = parse_task_description(args.description, use_llm=not args.no_llm_parser)
        save_json(task_spec.model_dump(), "outputs/task_spec.json")
        print(f"Parsed: {task_spec.task_type} on {task_spec.robot_name} (via {task_spec.parsed_by})")
        if task_spec.objects:
            print(f"Objects: {task_spec.objects}")
        if task_spec.constraints:
            print(f"Constraints: {task_spec.constraints}")
        if task_spec.task_type not in SUPPORTED_TASK_TYPES:
            _report_unsupported(task_spec, args.description)
            return EXIT_UNSUPPORTED
        robot_query = args.robot or task_spec.robot_name
    else:
        robot_query = args.robot

    spec = get_robot_spec(robot_query)
    robot_id = spec["robot_id"]

    # Retrieve or compute cached robot-only probes in robot-library/outputs/cache/<robot_id>/probes/
    cached = ensure_robot_probes(
        spec,
        force=args.force,
        num_envs=args.num_envs,
        n_samples=args.n_samples,
        n_targets=args.n_targets,
        seed=args.seed,
        voxel_size=args.voxel_size,
        skip_validation=args.skip_validation,
        n_validate=args.n_validate,
        python_exe=args.python,
    )

    # Apply task-specific workspace constraints (e.g. table surface floor clamp) on a copy
    out_cfg = copy.deepcopy(cached)
    if task_spec and task_spec.constraints.get("surface") == "table":
        ws = (out_cfg.get("probes") or {}).get("workspace")
        if ws and ws.get("z"):
            ws["z"] = [max(float(ws["z"][0]), TABLE_HEIGHT), float(ws["z"][1])]

    save_json(out_cfg, "outputs/discovered_config.json")

    bar = "=" * 66
    print(f"\n{bar}")
    print(f"Discovered config ({robot_id})")
    print(bar)
    probes = out_cfg.get("probes", {})
    for name in ("workspace", "joint_limits", "controller_gains", "success_threshold", "dr_outer_fence"):
        print(f"  {name:<18} {'present' if probes.get(name) else 'MISSING'}")
    print(f"\n  robot cache : {probe_cache_dir(spec)}")
    print("  handoff     : outputs/discovered_config.json")
    print(f"{bar}")
    return EXIT_OK


if __name__ == "__main__":
    _args = _build_parser().parse_args()
    try:
        sys.exit(main(_args))
    except Exception:
        traceback.print_exc()
        sys.exit(EXIT_ERROR)
