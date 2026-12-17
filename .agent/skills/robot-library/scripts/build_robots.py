"""Scan downloaded robot sources, classify every asset, auto-attach two-finger
grippers onto bare arms, and write `outputs/assets.jsonl` + `outputs/robots.jsonl`.

Run inside the container, from the repo root on the host (needs only OpenUSD,
no GPU or running Isaac Sim, finishes in ~2 seconds):

    docker compose exec -T fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/robot-library/scripts/build_robots.py

If any folder has only URDF/MJCF files and hasn't been converted yet, run
`convert_robots.py` first (or pass `--convert` to run it automatically).
"""
import argparse
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SCRIPTS.parent.parent))   # .agent/skills, for common/

from attach_gripper import attach_gripper  # noqa: E402
from convert_robots import discover_conversion_jobs  # noqa: E402
from physx_sanitize import ensure_physx_flat_hierarchy  # noqa: E402
from robot_catalog import (  # noqa: E402
    ASSETS_PATH,
    COMPOSED_DIR,
    CRAWLER_VERSION,
    OUT_DIR,
    REJECTS_PATH,
    REPO_ROOT,
    ROBOTS_PATH,
    SCAN_INFO_PATH,
    builtin_franka_spec,
    tokens_for,
    write_jsonl,
)
from sources import DEFAULT_SOURCES, Source, asset_of, load_manifest, load_sources, missing_files  # noqa: E402
from usd_robot_facts import Usd, analyze_stage  # noqa: E402

SKIP_USD_SUBDIRS = {
    "Payload", "Topology", "Props", "Materials", "Geometry",
    "Components", "meshes", "configuration", "objects", "usd_composed",
}


def _repo_rel(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def _select_primary_per_dir(usd_files: list[Path]) -> list[Path]:
    """Keep one primary entry USD per leaf directory (preferring valid defaultPrim
    and shortest filename so variant copies like `*_no_meshes.usda` or `mesh.usd`
    without a defaultPrim don't duplicate the same asset)."""
    by_parent: dict[Path, list[Path]] = defaultdict(list)
    for p in usd_files:
        by_parent[p.parent].append(p)

    chosen: list[Path] = []
    for parent in sorted(by_parent):
        cands = sorted(by_parent[parent], key=lambda x: (len(x.stem), x.name))
        picked = None
        for cand in cands:
            st = Usd.Stage.Open(str(cand))
            if st and st.GetDefaultPrim():
                picked = cand
                break
        if picked is not None:
            chosen.append(picked)
    return chosen


def discover_asset_usds(asset_dir: Path) -> list[Path]:
    """Find primary entry USD file(s) inside `asset_dir`."""
    for preferred in ("usd_structured", "usd", "usd_converted"):
        sub = asset_dir / preferred
        if not sub.is_dir():
            continue
        cands = [
            p for p in sorted(sub.rglob("*"))
            if p.is_file()
            and p.suffix.lower() in (".usd", ".usda", ".usdc")
            and not any(part.startswith(".") or part in SKIP_USD_SUBDIRS
                        for part in p.relative_to(asset_dir).parts[:-1])
        ]
        selected = _select_primary_per_dir(cands)
        if selected:
            return selected

    fallback = [
        p for p in sorted(asset_dir.rglob("*"))
        if p.is_file()
        and p.suffix.lower() in (".usd", ".usda", ".usdc")
        and not any(part.startswith(".") or part in SKIP_USD_SUBDIRS
                    for part in p.relative_to(asset_dir).parts[:-1])
    ]
    return _select_primary_per_dir(fallback)


def _matching_urdf(asset_dir: Path, usd_path: Path) -> str | None:
    """Return repo-relative URDF path if `asset_dir` ships a matching `.urdf`."""
    urdfs = sorted(asset_dir.rglob("*.urdf"))
    if not urdfs:
        return None
    for u in urdfs:
        if u.stem == usd_path.stem:
            return _repo_rel(u)
    return _repo_rel(urdfs[0]) if len(urdfs) == 1 else None


def _entry_id(asset_dir: Path, usd_path: Path, total_in_folder: int) -> str:
    if total_in_folder <= 1:
        return asset_dir.name
    stem = usd_path.stem
    if stem in ("model", "scene"):
        stem = usd_path.parent.name
    if stem == asset_dir.name:
        return asset_dir.name
    return f"{asset_dir.name}_{stem}"


def _build_robot_row(
    *,
    robot_id: str,
    source_id: str,
    revision: str,
    composition: str,
    arm_asset_id: str,
    gripper_asset_id: str | None,
    usd_path: Path,
    urdf_path: str | None,
    spec: dict,
    extra_token_sources: tuple[str, ...] = (),
) -> dict:
    toks = tokens_for(robot_id, arm_asset_id, gripper_asset_id or "", usd_path.stem, *extra_token_sources)
    cache_rel = _repo_rel(OUT_DIR / "cache" / robot_id)
    return {
        "robot_id": robot_id,
        "source": source_id,
        "revision": revision,
        "crawler_version": CRAWLER_VERSION,
        "composition": composition,
        "arm_asset_id": arm_asset_id,
        "gripper_asset_id": gripper_asset_id,
        "usd_path": _repo_rel(usd_path),
        "urdf_path": urdf_path,
        "isaaclab_cfg": None,
        **spec,
        "tokens": toks,
        "cache_dir": cache_rel,
    }


def build_catalogue(sources: list[Source], *, assets_filter=None) -> tuple[list[dict], list[dict], list[dict]]:
    asset_rows: list[dict] = []
    robot_rows: list[dict] = [builtin_franka_spec()]
    rejects: list[dict] = []

    bare_arms: list[dict] = []
    grippers: list[dict] = []
    filter_set = set(assets_filter) if assets_filter else None

    for source in sources:
        if not source.local_dir.is_dir():
            continue
        manifest = load_manifest(source)
        incomplete = {asset_of(p) for p in missing_files(source, manifest)} if manifest else set()

        for asset_dir in sorted(d for d in source.local_dir.iterdir()
                                if d.is_dir() and not d.name.startswith(".")):
            if filter_set and asset_dir.name not in filter_set:
                continue
            if asset_dir.name in incomplete:
                rejects.append({
                    "source": source.repo_id,
                    "asset_id": asset_dir.name,
                    "reason": "asset folder download is incomplete",
                })
                continue

            usds = discover_asset_usds(asset_dir)
            if not usds:
                # Non-USD unactuated scene/prop (e.g. MJCF room environment).
                mjcfs = sorted(asset_dir.rglob("*.xml"))
                entry_rel = _repo_rel(mjcfs[0]) if mjcfs else _repo_rel(asset_dir)
                asset_rows.append({
                    "asset_id": asset_dir.name,
                    "folder": asset_dir.name,
                    "source": source.repo_id,
                    "revision": source.revision,
                    "crawler_version": CRAWLER_VERSION,
                    "entry_path": entry_rel,
                    "morphology": "static_or_prop",
                    "usable_for_fluxa": False,
                    "skip_reason": "no USD articulation or actuated robot model (unactuated scene/prop)",
                    "rigid_bodies": 0,
                    "movable_joints": 0,
                    "mass_kg": None,
                    "tokens": tokens_for(asset_dir.name),
                })
                continue

            for usd_path in usds:
                aid = _entry_id(asset_dir, usd_path, len(usds))
                try:
                    stage = Usd.Stage.Open(str(usd_path))
                    errs = stage.GetCompositionErrors() if stage else ["Stage.Open returned None"]
                    if errs:
                        rejects.append({
                            "source": source.repo_id,
                            "asset_id": aid,
                            "usd_path": _repo_rel(usd_path),
                            "reason": f"USD composition error: {errs[0]}",
                        })
                        continue
                    facts = analyze_stage(stage)
                except Exception as err:
                    rejects.append({
                        "source": source.repo_id,
                        "asset_id": aid,
                        "usd_path": _repo_rel(usd_path),
                        "reason": f"{type(err).__name__}: {err}",
                    })
                    continue

                morph = facts["morphology"]
                asset_row = {
                    "asset_id": aid,
                    "folder": asset_dir.name,
                    "source": source.repo_id,
                    "revision": source.revision,
                    "crawler_version": CRAWLER_VERSION,
                    "entry_path": _repo_rel(usd_path),
                    "morphology": morph,
                    "usable_for_fluxa": bool(facts["usable_for_fluxa"]),
                    "skip_reason": facts.get("skip_reason"),
                    "rigid_bodies": facts["rigid_bodies"],
                    "movable_joints": facts["movable_joints"],
                    "mass_kg": facts.get("mass_kg"),
                    "tokens": tokens_for(aid, asset_dir.name, usd_path.stem),
                }
                asset_rows.append(asset_row)

                urdf_rel = _matching_urdf(asset_dir, usd_path)
                is_converted = "usd_converted" in usd_path.relative_to(asset_dir).parts

                if morph == "arm_two_finger":
                    spawn_usd = ensure_physx_flat_hierarchy(usd_path, COMPOSED_DIR / "_sanitized")
                    robot_rows.append(_build_robot_row(
                        robot_id=aid,
                        source_id=source.repo_id,
                        revision=source.revision,
                        composition="converted_urdf" if is_converted else "native",
                        arm_asset_id=aid,
                        gripper_asset_id=None,
                        usd_path=spawn_usd,
                        urdf_path=urdf_rel,
                        spec=facts["robot_spec"],
                        extra_token_sources=(asset_dir.name,),
                    ))
                elif morph == "arm_bare":
                    bare_arms.append({
                        "asset_id": aid,
                        "folder": asset_dir.name,
                        "source": source.repo_id,
                        "revision": source.revision,
                        "usd_path": usd_path,
                        "urdf_path": urdf_rel,
                    })
                elif morph == "gripper_two_finger":
                    grippers.append({
                        "asset_id": aid,
                        "folder": asset_dir.name,
                        "source": source.repo_id,
                        "revision": source.revision,
                        "usd_path": usd_path,
                    })

    # Auto-attach every discovered standalone 2-finger gripper onto every bare arm.
    COMPOSED_DIR.mkdir(parents=True, exist_ok=True)
    for arm in bare_arms:
        for grip in grippers:
            composed_id = f"{arm['asset_id']}__{grip['asset_id']}"
            out_usd = COMPOSED_DIR / f"{composed_id}.usda"
            try:
                attach_gripper(arm["usd_path"], grip["usd_path"], out_usd)
                c_stage = Usd.Stage.Open(str(out_usd))
                c_errs = c_stage.GetCompositionErrors() if c_stage else ["Stage.Open returned None"]
                if c_errs:
                    raise RuntimeError(f"Composed USD has composition errors: {c_errs[0]}")
                c_facts = analyze_stage(c_stage)
                if c_facts["morphology"] != "arm_two_finger":
                    raise RuntimeError(
                        f"Composed USD classified as {c_facts['morphology']!r} instead of 'arm_two_finger'"
                    )
                robot_rows.append(_build_robot_row(
                    robot_id=composed_id,
                    source_id=arm["source"],
                    revision=arm["revision"],
                    composition="attached_gripper",
                    arm_asset_id=arm["asset_id"],
                    gripper_asset_id=grip["asset_id"],
                    usd_path=out_usd,
                    urdf_path=None,
                    spec=c_facts["robot_spec"],
                    extra_token_sources=(arm["folder"], grip["folder"]),
                ))
            except Exception as err:
                rejects.append({
                    "source": arm["source"],
                    "asset_id": composed_id,
                    "usd_path": _repo_rel(out_usd),
                    "reason": f"Gripper attachment failed ({type(err).__name__}: {err})",
                })

    asset_rows.sort(key=lambda r: (r["source"], r["asset_id"]))
    robot_rows.sort(key=lambda r: (r["robot_id"] != "franka", r["robot_id"]))
    return asset_rows, robot_rows, rejects


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES))
    parser.add_argument("--assets", nargs="+", default=None)
    parser.add_argument("--convert", action="store_true",
                        help="Run convert_robots.py automatically first if non-USD robots need conversion")
    args = parser.parse_args(argv)

    started = time.time()
    sources = load_sources(args.sources)
    pending_conv = discover_conversion_jobs(sources, assets=args.assets)
    if pending_conv:
        if args.convert:
            rc = subprocess.run(
                [sys.executable, str(_SCRIPTS / "convert_robots.py"), "--sources", str(args.sources)],
                check=False,
            ).returncode
            if rc != 0:
                return rc
        else:
            names = ", ".join(f"{j['asset_id']}/{j['src_path'].name}" for j in pending_conv)
            print(f"Note: {len(pending_conv)} unconverted non-USD robot(s) ({names}); "
                  f"run convert_robots.py or pass --convert.")

    asset_rows, robot_rows, rejects = build_catalogue(sources, assets_filter=args.assets)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(ASSETS_PATH, asset_rows)
    write_jsonl(ROBOTS_PATH, robot_rows)
    write_jsonl(REJECTS_PATH, rejects)

    morph_counts = Counter(r["morphology"] for r in asset_rows)
    comp_counts = Counter(r["composition"] for r in robot_rows)
    info = {
        "crawler_version": CRAWLER_VERSION,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "assets_scanned": len(asset_rows),
        "morphologies": dict(sorted(morph_counts.items())),
        "usable_robots": len(robot_rows),
        "compositions": dict(sorted(comp_counts.items())),
        "rejects": len(rejects),
        "seconds": round(time.time() - started, 2),
    }
    SCAN_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"Scanned {len(asset_rows)} asset entries in {info['seconds']}s ({len(rejects)} rejects)")
    print("  morphologies: " + ", ".join(f"{k}={v}" for k, v in sorted(morph_counts.items())))
    print(f"\nBuilt {len(robot_rows)} usable two-finger manipulation robot specs -> {ROBOTS_PATH}")
    for r in robot_rows:
        g = r["gripper"]
        print(
            f"  - {r['robot_id']:48s} [{r['composition']:16s}] "
            f"arm={len(r['arm_joint_names'])}dof ee={r['ee_body_name']:14s} "
            f"jaw_gap={g['max_opening_m']:.3f}m reach~={r['reach_est_m']:.2f}m"
        )
    if rejects:
        for rej in rejects:
            print(f"  REJECT {rej.get('asset_id')}: {rej['reason']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
