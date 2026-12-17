"""Auto-convert URDF-only or MJCF-only asset folders into OpenUSD.

Run inside the container, from the repo root on the host:

    docker compose exec -T fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/robot-library/scripts/convert_robots.py

Scans every downloaded asset folder in `cfg/sources.yaml`:
  - Folders that already ship native USD entry files (`usd/`, `usd_structured/`,
    or top-level `.usd/.usda/.usdc`) are left untouched.
  - Folders with no native USD files are converted automatically into
    `<asset_dir>/usd_converted/<stem>/<stem>.usd` using Isaac Lab's
    `UrdfConverter` (for `.urdf`) or `MjcfConverter` (for MuJoCo `.xml`).

`fix_base` and mesh `package://` paths are resolved algorithmically from the XML
structure — zero hardcoded robot names or folder lists.
"""
import argparse
import os
import re
import sys
import traceback
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import DEFAULT_SOURCES, load_sources, safe_join  # noqa: E402

SKIP_USD_DIRS = {
    "Payload", "Topology", "Props", "Materials", "Geometry",
    "Components", "meshes", "usd_converted", "usd_composed",
}
_PACKAGE_URI_RE = re.compile(r"package://([^/\"'\s]+)/([^\"'\s]+)")


def _parse_xml_safe(xml_path: Path) -> ET.Element:
    """Parse XML after rejecting DTD / ENTITY declarations (XXE defense)."""
    text = xml_path.read_text(encoding="utf-8", errors="replace")
    upper = text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        raise ValueError(f"Refusing XML with DOCTYPE/ENTITY declarations: {xml_path}")
    return ET.fromstring(text)


def native_usd_entries(asset_dir: Path) -> list[Path]:
    """Return native (non-converted, non-sublayer) USD files inside `asset_dir`."""
    entries = []
    for p in sorted(asset_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".usd", ".usda", ".usdc"):
            continue
        rel_parts = p.relative_to(asset_dir).parts
        if any(part.startswith(".") or part in SKIP_USD_DIRS for part in rel_parts[:-1]):
            continue
        entries.append(p)
    return entries


def infer_fix_base_from_urdf(urdf_path: Path) -> bool:
    """Infer whether a URDF describes a fixed-base robot or a floating walker.

    Pure topological rule (no robot names):
      1. Build the directed link graph from `<joint>` parent -> child.
      2. If the root link has no `<inertial>` and no `<collision>` (an empty
         world/base anchor welded by a fixed joint to the first real link), it
         is a fixed-base anchor (`fix_base = True`).
      3. Count how many independent actuated branches (>= 3 movable DoF each)
         split out before a >= 4-DoF serial trunk forms. Walkers (quadrupeds,
         bipeds/humanoids) split into >= 2 multi-DoF limbs from their root/torso
         (`fix_base = False`); serial manipulators and grippers stay fixed
         (`fix_base = True`).
    """
    root = _parse_xml_safe(urdf_path)
    links = {el.attrib["name"]: el for el in root.findall("link") if "name" in el.attrib}
    children = defaultdict(list)
    has_parent = set()
    for j in root.findall("joint"):
        jtype = j.attrib.get("type", "fixed")
        parent_el = j.find("parent")
        child_el = j.find("child")
        if parent_el is None or child_el is None:
            continue
        p_name = parent_el.attrib.get("link")
        c_name = child_el.attrib.get("link")
        if p_name and c_name:
            children[p_name].append((c_name, jtype))
            has_parent.add(c_name)

    roots = [name for name in links if name not in has_parent]
    if not roots:
        return True
    root_name = roots[0]
    root_el = links.get(root_name)
    if root_el is not None and root_el.find("inertial") is None and root_el.find("collision") is None:
        # Empty anchor link welded to the base (standard ROS/URDF fixed-base idiom).
        out_edges = children.get(root_name, [])
        if out_edges and all(jtype == "fixed" for _, jtype in out_edges):
            return True

    def subtree_dof(link_name: str) -> int:
        total = 0
        for child_name, jtype in children.get(link_name, []):
            movable = 1 if jtype in ("revolute", "continuous", "prismatic") else 0
            total += movable + subtree_dof(child_name)
        return total

    # Collapse zero-DoF fixed wrappers at the root, then check limb branching.
    cursor = root_name
    while True:
        edges = children.get(cursor, [])
        if len(edges) == 1 and edges[0][1] == "fixed":
            cursor = edges[0][0]
        else:
            break

    major_branches = [c for c, jtype in children.get(cursor, [])
                      if (1 if jtype in ("revolute", "continuous", "prismatic") else 0) + subtree_dof(c) >= 3]
    if len(major_branches) >= 2:
        return False
    return True


def infer_fix_base_from_mjcf(mjcf_path: Path) -> bool:
    """Floating-base MJCF models declare `<freejoint>` or `<joint type='free'>`."""
    root = _parse_xml_safe(mjcf_path)
    if root.findall(".//freejoint"):
        return False
    for j in root.findall(".//joint"):
        if j.attrib.get("type") == "free":
            return False
    return True


def resolve_urdf_package_paths(urdf_path: Path, asset_dir: Path, staged_path: Path) -> Path:
    """Rewrite `package://<pkg>/<rel>` to filesystem paths inside `asset_dir` when present."""
    text = urdf_path.read_text(encoding="utf-8")

    def _replace(match: re.Match) -> str:
        pkg, rel = match.group(1), match.group(2)
        candidates = [
            asset_dir / rel,
            asset_dir.parent / pkg / rel,
        ]
        for cand in candidates:
            try:
                resolved = cand.resolve()
                if resolved.is_file() and resolved.is_relative_to(asset_dir.parent.resolve()):
                    return os.path.relpath(resolved, staged_path.parent.resolve())
            except OSError:
                continue
        return match.group(0)

    patched = _PACKAGE_URI_RE.sub(_replace, text)
    if patched == text:
        return urdf_path
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    staged_path.write_text(patched, encoding="utf-8")
    return staged_path


def discover_conversion_jobs(sources, *, assets=None, force: bool = False) -> list[dict]:
    """Find every URDF/MJCF in non-USD folders that needs conversion to USD."""
    asset_filter = set(assets) if assets else None
    jobs = []
    for source in sources:
        if not source.local_dir.is_dir():
            continue
        for asset_dir in sorted(d for d in source.local_dir.iterdir()
                                if d.is_dir() and not d.name.startswith(".")):
            if asset_filter and asset_dir.name not in asset_filter:
                continue
            if native_usd_entries(asset_dir):
                continue

            urdfs = sorted(p for p in asset_dir.rglob("*.urdf")
                           if "usd_converted" not in p.relative_to(asset_dir).parts)
            if urdfs:
                for urdf in urdfs:
                    stem = urdf.stem
                    out_dir = safe_join(asset_dir, f"usd_converted/{stem}")
                    out_usd = out_dir / f"{stem}.usd"
                    if out_usd.is_file() and not force:
                        continue
                    jobs.append({
                        "kind": "urdf",
                        "asset_id": asset_dir.name,
                        "asset_dir": asset_dir,
                        "src_path": urdf,
                        "out_dir": out_dir,
                        "out_usd": out_usd,
                        "fix_base": infer_fix_base_from_urdf(urdf),
                    })
                continue

            mjcfs = sorted(p for p in asset_dir.rglob("*.xml")
                           if "usd_converted" not in p.relative_to(asset_dir).parts)
            for mjcf in mjcfs:
                try:
                    root = _parse_xml_safe(mjcf)
                except Exception:
                    continue
                if root.tag != "mujoco":
                    continue
                # Skip partial MJCF include fragments or unactuated room/prop scenes.
                if root.find("worldbody") is None:
                    continue
                actuators = root.find("actuator")
                if actuators is None or len(list(actuators)) == 0:
                    continue
                stem = mjcf.stem
                out_dir = safe_join(asset_dir, f"usd_converted/{stem}")
                out_usd = out_dir / f"{stem}.usd"
                if out_usd.is_file() and not force:
                    continue
                jobs.append({
                    "kind": "mjcf",
                    "asset_id": asset_dir.name,
                    "asset_dir": asset_dir,
                    "src_path": mjcf,
                    "out_dir": out_dir,
                    "out_usd": out_usd,
                    "fix_base": infer_fix_base_from_mjcf(mjcf),
                })
    return jobs


def run_conversions(jobs: list[dict]) -> list[dict]:
    """Run `UrdfConverter` / `MjcfConverter` inside headless Isaac Sim."""
    from isaaclab.sim.converters import (
        MjcfConverter,
        MjcfConverterCfg,
        UrdfConverter,
        UrdfConverterCfg,
    )

    results = []
    for job in jobs:
        out_dir: Path = job["out_dir"]
        out_usd: Path = job["out_usd"]
        src_path: Path = job["src_path"]
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            if job["kind"] == "urdf":
                staged = out_dir / f"_resolved_{src_path.name}"
                effective_urdf = resolve_urdf_package_paths(src_path, job["asset_dir"], staged)
                gains = UrdfConverterCfg.JointDriveCfg.NaturalFrequencyGainsCfg(
                    natural_frequency=10.0,
                    damping_ratio=1.0,
                )
                cfg = UrdfConverterCfg(
                    asset_path=str(effective_urdf),
                    usd_dir=str(out_dir),
                    usd_file_name=out_usd.name,
                    force_usd_conversion=True,
                    make_instanceable=True,
                    fix_base=job["fix_base"],
                    merge_fixed_joints=True,
                    convert_mimic_joints_to_normal_joints=True,
                    joint_drive=UrdfConverterCfg.JointDriveCfg(
                        drive_type="force",
                        target_type="position",
                        gains=gains,
                    ),
                )
                converter = UrdfConverter(cfg)
                if staged.is_file():
                    staged.unlink()
            else:
                import omni.kit.app
                manager = omni.kit.app.get_app().get_extension_manager()
                if not manager.is_extension_enabled("isaacsim.asset.importer.mjcf"):
                    manager.set_extension_enabled_immediate("isaacsim.asset.importer.mjcf", True)
                cfg = MjcfConverterCfg(
                    asset_path=str(src_path),
                    usd_dir=str(out_dir),
                    usd_file_name=out_usd.name,
                    force_usd_conversion=True,
                    make_instanceable=True,
                    fix_base=job["fix_base"],
                    import_sites=True,
                )
                converter = MjcfConverter(cfg)

            print(
                f"  converted [{job['kind']}] {job['asset_id']}/{src_path.name} "
                f"(fix_base={job['fix_base']}) -> {converter.usd_path}",
                flush=True,
            )
            results.append({**job, "status": "ok", "usd_path": converter.usd_path})
        except Exception as err:
            traceback.print_exc()
            results.append({**job, "status": "error", "error": f"{type(err).__name__}: {err}"})
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES))
    parser.add_argument("--assets", nargs="+", default=None)
    parser.add_argument("--force", action="store_true", help="Re-convert even if usd_converted output exists")
    parser.add_argument("--dry-run", action="store_true", help="List conversion jobs without launching Isaac Sim")
    args = parser.parse_args(argv)

    sources = load_sources(args.sources)
    jobs = discover_conversion_jobs(sources, assets=args.assets, force=args.force)
    if not jobs:
        print("No non-USD folders need conversion (all up to date).")
        return 0

    print(f"Found {len(jobs)} non-USD conversion job(s):")
    for job in jobs:
        print(f"  - [{job['kind']}] {job['asset_id']}: {job['src_path'].name} (fix_base={job['fix_base']})")
    if args.dry_run:
        return 0

    from isaaclab.app import AppLauncher
    AppLauncher(headless=True)
    code = 0
    try:
        results = run_conversions(jobs)
        errors = [r for r in results if r["status"] != "ok"]
        if errors:
            for e in errors:
                print(f"ERROR converting {e['src_path']}: {e['error']}", file=sys.stderr)
            code = 1
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
