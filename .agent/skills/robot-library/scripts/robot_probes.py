"""Per-robot cached probe orchestrator and lookup API for `robot-library`.

Runs (on demand) and caches the robot-only probes from `workspace-exploration`
directly next to each robot's cuRobo cache under:

    outputs/cache/<robot_id>/probes/
      ├── discovered_config.json   (workspace + voxel metadata, joint_limits,
      │                             controller_gains, success_threshold, dr_outer_fence)
      ├── voxel_map.npz            (3D reachable + reachable_from_above voxel grid)
      ├── safe_configs.npy         (self-collision-free joint configurations)
      └── meta.json                (cache fingerprint: version, USD size & mtime)

Downstream skills (`env-builder`, `reward-designer`, `workspace-exploration`'s
`run_skill.py`) call `ensure_robot_probes(spec_or_id)` or
`load_cached_probes(spec_or_id)` instead of re-probing the same robot from scratch.

Pure Python at import time (holds no GPU); spawns `workspace-exploration`'s
`run_probe.py` subprocesses only on cache miss or `--force`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

from robot_catalog import (
    CACHE_DIR,
    CRAWLER_VERSION,
    SKILL_ROOT,
    get_robot_spec,
    resolve_usd_path,
)

PROBE_CACHE_VERSION = 1

_SKILLS_DIR = SKILL_ROOT.parent
_WS_EXPLORATION_DIR = _SKILLS_DIR / "workspace-exploration"
_RUN_PROBE_SCRIPT = _WS_EXPLORATION_DIR / "scripts" / "run_probe.py"

REQUIRED_PROBE_SECTIONS = (
    "workspace",
    "joint_limits",
    "controller_gains",
    "success_threshold",
    "dr_outer_fence",
)


def probe_cache_dir(spec_or_id: dict | str) -> Path:
    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    return CACHE_DIR / spec["robot_id"] / "probes"


def _usd_fingerprint(spec: dict) -> dict:
    if spec.get("isaaclab_cfg") and not spec.get("usd_path"):
        return {"builtin": True, "isaaclab_cfg": spec["isaaclab_cfg"]}
    usd_abs = resolve_usd_path(spec)
    if not usd_abs or not Path(usd_abs).is_file():
        return {"builtin": False, "usd_size": None, "usd_mtime_ns": None}
    st = Path(usd_abs).stat()
    return {"builtin": False, "usd_size": st.st_size, "usd_mtime_ns": st.st_mtime_ns}


def _refresh_local_artifact_paths(cache_dir: Path, data: dict) -> dict:
    """Keep `voxel_map_path` and `safe_config_path` pointing at the current
    mount's resolved path (seamless across host `/home/.../fluxa` and container
    `/isaac-sim/fluxa`)."""
    probes = data.get("probes") or {}
    changed = False

    vmap_local = cache_dir / "voxel_map.npz"
    if probes.get("workspace") and vmap_local.is_file():
        want = str(vmap_local.resolve())
        if probes["workspace"].get("voxel_map_path") != want:
            probes["workspace"]["voxel_map_path"] = want
            changed = True

    safe_local = cache_dir / "safe_configs.npy"
    if probes.get("joint_limits") and safe_local.is_file():
        want = str(safe_local.resolve())
        if probes["joint_limits"].get("safe_config_path") != want:
            probes["joint_limits"]["safe_config_path"] = want
            changed = True

    if changed:
        cfg_path = cache_dir / "discovered_config.json"
        tmp = cache_dir / "discovered_config.json.tmp"
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(cfg_path)
    return data


def is_probe_cache_valid(
    spec_or_id: dict | str,
    *,
    required_sections: tuple[str, ...] = REQUIRED_PROBE_SECTIONS,
) -> bool:
    """Return True iff the cached probes for `spec_or_id` are up-to-date and complete."""
    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    cdir = probe_cache_dir(spec)
    cfg_path = cdir / "discovered_config.json"
    meta_path = cdir / "meta.json"
    if not cfg_path.is_file() or not meta_path.is_file():
        return False
    if not (cdir / "voxel_map.npz").is_file() or not (cdir / "safe_configs.npy").is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if meta.get("probe_cache_version") != PROBE_CACHE_VERSION:
        return False
    if meta.get("crawler_version") != CRAWLER_VERSION:
        return False

    fp = _usd_fingerprint(spec)
    for k, v in fp.items():
        if meta.get(k) != v:
            return False

    probes = data.get("probes") or {}
    return all(probes.get(sec) is not None for sec in required_sections)


def load_cached_probes(spec_or_id: dict | str) -> Optional[dict]:
    """Load the cached `discovered_config` dict for `spec_or_id`, or `None` if uncached/stale."""
    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    cdir = probe_cache_dir(spec)
    if not is_probe_cache_valid(spec):
        return None
    data = json.loads((cdir / "discovered_config.json").read_text(encoding="utf-8"))
    return _refresh_local_artifact_paths(cdir, data)


def load_cached_voxel_map(spec_or_id: dict | str):
    """Load the cached `VoxelReachabilityMap` for `spec_or_id`, or `None` if absent."""
    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    vpath = probe_cache_dir(spec) / "voxel_map.npz"
    if not vpath.is_file():
        return None
    if str(_WS_EXPLORATION_DIR) not in sys.path:
        sys.path.insert(0, str(_WS_EXPLORATION_DIR))
    from probes.workspace_probe import VoxelReachabilityMap
    return VoxelReachabilityMap.load(vpath)


def _run_probe_pass(label: str, argv: list[str], python_exe: str) -> None:
    bar = "-" * 66
    print(f"\n{bar}\n>>> {label}\n{bar}")
    cmd = [python_exe, str(_RUN_PROBE_SCRIPT)] + argv
    print(f"    {' '.join(cmd)}\n", flush=True)
    res = subprocess.run(cmd, cwd=str(_WS_EXPLORATION_DIR))
    if res.returncode != 0:
        raise RuntimeError(f"Probe pass {label!r} failed with exit code {res.returncode}")


def ensure_robot_probes(
    spec_or_id: dict | str,
    *,
    force: bool = False,
    num_envs: int = 512,
    n_samples: int = 4000,
    n_targets: int = 512,
    seed: int = 42,
    skip_validation: bool = False,
    n_validate: int = 50,
    voxel_size: Optional[float] = None,
    python_exe: str = sys.executable,
) -> dict:
    """Return the complete robot-level `discovered_config` dict for `spec_or_id`,
    running the 3 Isaac Sim probe passes on demand if not already cached."""
    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    rid = spec["robot_id"]
    cdir = probe_cache_dir(spec)

    if not force:
        cached = load_cached_probes(spec)
        if cached is not None:
            print(f"[robot_probes] Cache HIT for {rid!r} -> {cdir / 'discovered_config.json'}")
            return cached

    cdir.mkdir(parents=True, exist_ok=True)
    # Remove any stale discovered_config.json before rebuilding cleanly
    cfg_path = cdir / "discovered_config.json"
    if cfg_path.is_file():
        cfg_path.unlink()

    common = [
        "--robot", rid,
        "--out-dir", str(cdir.resolve()),
        "--num_envs", str(int(num_envs)),
        "--n_samples", str(int(n_samples)),
        "--seed", str(int(seed)),
        "--n_validate", str(int(n_validate)),
    ]
    if voxel_size is not None:
        common += ["--voxel-size", str(float(voxel_size))]

    # Pass 1 (gravity OFF): joint limits -> safe-filtered workspace + 3D voxel map
    p1_args = common + ["--write-config"] + ([] if skip_validation else ["--validate-fk"])
    _run_probe_pass(f"[{rid}] Pass 1/3: joint limits + workspace voxel map (gravity off)", p1_args, python_exe)

    # Pass 2 (gravity ON): controller gains sweep
    p2_args = common + ["--controller-gains"]
    _run_probe_pass(f"[{rid}] Pass 2/3: controller gains sweep (gravity on)", p2_args, python_exe)

    # Pass 3 (gravity ON): success threshold (+ beyond-nominal) + live PhysX DR outer-fence sweeps
    p3_args = common + ["--success-threshold", "--n_targets", str(int(n_targets)), "--dr-bounds"]
    _run_probe_pass(f"[{rid}] Pass 3/3: success threshold + DR outer-fence bounds (gravity on)", p3_args, python_exe)

    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    data = _refresh_local_artifact_paths(cdir, data)

    meta = {
        "probe_cache_version": PROBE_CACHE_VERSION,
        "crawler_version": CRAWLER_VERSION,
        "robot_id": rid,
        **_usd_fingerprint(spec),
        "num_envs": int(num_envs),
        "n_samples": int(n_samples),
        "n_targets": int(n_targets),
        "seed": int(seed),
    }
    meta_tmp = cdir / "meta.json.tmp"
    meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    meta_tmp.replace(cdir / "meta.json")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description="Run and cache robot-only probes for any robot-library spec.")
    ap.add_argument("--robot", type=str, required=True, help="Robot ID or token (e.g. 'ur5e', 'seeed_rebot_devarm')")
    ap.add_argument("--force", action="store_true", help="Re-run all probes even if cache is valid")
    ap.add_argument("--num_envs", type=int, default=512)
    ap.add_argument("--n_samples", type=int, default=4000)
    ap.add_argument("--n_targets", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--voxel-size", type=float, default=None)
    ap.add_argument("--skip-validation", action="store_true")
    args = ap.parse_args()

    cfg = ensure_robot_probes(
        args.robot,
        force=args.force,
        num_envs=args.num_envs,
        n_samples=args.n_samples,
        n_targets=args.n_targets,
        seed=args.seed,
        voxel_size=args.voxel_size,
        skip_validation=args.skip_validation,
    )
    probes = cfg.get("probes") or {}
    ws = probes.get("workspace") or {}
    cg = probes.get("controller_gains") or {}
    st = probes.get("success_threshold") or {}
    dr = probes.get("dr_outer_fence") or {}
    print(f"\nCached probe summary for {cfg['robot']['name']}:")
    print(f"  workspace:         voxels={ws.get('n_reachable_voxels')} (from_above={ws.get('n_reachable_from_above_voxels')}, fill={ws.get('aabb_fill_ratio')})")
    print(f"  controller_gains:  Kp={cg.get('kp')}, Kd={cg.get('kd')} (feasible={cg.get('n_feasible')}/{cg.get('n_candidates')})")
    print(f"  success_threshold: {st.get('threshold_m')} m ({st.get('statistic')}, conv={st.get('convergence_rate')})")
    print(f"  dr_outer_fence:    delay={dr.get('action_delay_steps')}, payload={dr.get('payload_mass_kg')}, kp_scale={dr.get('robot_kp_scale')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
