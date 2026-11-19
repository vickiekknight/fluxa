"""Asset-library catalogue test. No GPU, no Isaac Sim, no network, a few seconds.

Run inside the container, from the repo root on the host:
    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/tests/test_catalog.py

Builds small synthetic SimReady-style assets in a throwaway /tmp directory, so
it needs none of the real download and writes nothing into the skill.

Covers:
  1. search words: camelCase, acronyms, variant codes, Wikidata class labels
  2. kinds: rigid / articulated / static / compound
  3. sources: ignore patterns; missing means absent or the wrong size
  4. a rigid asset is read with PhysX enabled and Newton disabled even when
     its file defaults the other way; colliders inside instances are found;
     mass, size, materials, labels and licence come through
  5. an articulated asset: joint limits read; a likely-radians limit, a
     metadata mass mismatch, an impossible density, a joint attached to the
     world and a joint connecting nothing become warnings
  6. a folder missing a payload (an unfinished download) and a folder that
     is not a package are rejected, not catalogued
  7. re-runs reuse unchanged entries; a new package_hash or an older
     CRAWLER_VERSION is read again; rejects are retried every run
  8. with a manifest, a folder still downloading is skipped and its last
     good entry kept
"""
import json
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

# build_catalog first: importing it (via usd_facts) is what puts usd-core's
# pxr on sys.path.
import build_catalog  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from catalog import CRAWLER_VERSION, classify, read_jsonl, tokens_for, write_jsonl  # noqa: E402
from sources import Source, load_sources, missing_files, save_manifest  # noqa: E402

FAILURES = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          f"{('  -- ' + detail) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(label)


def close(a, b, tol=1e-4):
    return a is not None and b is not None and all(abs(x - y) <= tol for x, y in zip(a, b))


def make_asset(local_dir, name, bodies, joints=(), meta=None, labels=None,
               missing_payload=False):
    """A SimReady-shaped folder: packaging marker, root_usds listing, and a
    root USD whose rigid bodies exist only in the PhysX "Enabled" variant.

    The file defaults to PhysX *Disabled* and Newton *Enabled* -- the reverse
    of real SimReady assets -- and Newton's variant adds a decoy rigid body,
    so the crawler only gets the right answer by selecting variants itself.

    bodies: (name, cube size m, collider mass kg or None, instanced collider?)
    joints: (name, body0, body1, lower deg, upper deg) revolute joints; a body
            of None leaves that side unconnected (the world)
    """
    asset = local_dir / name
    root_rel = f"simready_usd/sm_{name}_01.usda"
    (asset / ".metadata").mkdir(parents=True)
    (asset / "simready_usd").mkdir()
    (asset / "com.nvidia.simready.packaging.json").write_text(json.dumps(
        {"license": "CC-BY-4.0", "package_hash": {"sha256": f"hash-{name}-1"}}))
    (asset / ".metadata" / "com.nvidia.simready.root_usds.json").write_text(
        json.dumps({"entries": [root_rel]}))

    stage = Usd.Stage.CreateNew(str(asset / root_rel))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/RootNode").GetPrim()
    stage.SetDefaultPrim(root)
    metadata = {"Variants": {"Physics": {
        engine: {"activateOption": "Enabled", "prim": "/RootNode", "variantSetName": engine}
        for engine in ("PhysX", "Newton")}}}
    metadata.update(meta or {})
    stage.GetRootLayer().customLayerData = {"SimReady_Metadata": metadata}

    material = UsdShade.Material.Define(stage, "/RootNode/PhysicsMaterials/steel")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateDensityAttr(7800.0)
    api.CreateStaticFrictionAttr(0.5)
    api.CreateDynamicFrictionAttr(0.4)
    api.CreateRestitutionAttr(0.1)

    body_paths = []
    for body_name, size, mass, instanced in bodies:
        half = size / 2
        body = UsdGeom.Xform.Define(stage, f"/RootNode/Geometry/{body_name}")
        body.AddTranslateOp().Set(Gf.Vec3d(0, 0, half))          # resting on z = 0
        UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(
            material, materialPurpose="physics")
        if instanced:
            shape_path = f"/Prototypes/{body_name}/shape"
            UsdGeom.Xform.Define(stage, f"/Prototypes/{body_name}")
        else:
            shape_path = f"/RootNode/Geometry/{body_name}/shape"
        cube = UsdGeom.Cube.Define(stage, shape_path)
        cube.CreateSizeAttr(size)
        cube.CreateExtentAttr([Gf.Vec3f(-half, -half, -half), Gf.Vec3f(half, half, half)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if mass is not None:
            UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(mass)
        if instanced:
            collider = stage.DefinePrim(f"/RootNode/Geometry/{body_name}/collider", "Xform")
            collider.GetReferences().AddInternalReference(f"/Prototypes/{body_name}")
            collider.SetInstanceable(True)
        body_paths.append(body.GetPath())

    for joint_name, body0, body1, lower, upper in joints:
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/RootNode/Joints/{joint_name}")
        if body0:
            joint.CreateBody0Rel().SetTargets([f"/RootNode/Geometry/{body0}"])
        if body1:
            joint.CreateBody1Rel().SetTargets([f"/RootNode/Geometry/{body1}"])
        joint.CreateAxisAttr("Z")
        joint.CreateLowerLimitAttr(lower)
        joint.CreateUpperLimitAttr(upper)

    if labels:
        root.CreateAttribute("semantics:labels:wikidata_class",
                             Sdf.ValueTypeNames.TokenArray).Set(labels)
    if missing_payload:
        root.GetPayloads().AddPayload("./payloads/missing.usda")

    variant_sets = root.GetVariantSets()
    physx = variant_sets.AddVariantSet("PhysX")
    for option in ("Disabled", "Enabled"):
        physx.AddVariant(option)
    physx.SetVariantSelection("Enabled")
    with physx.GetVariantEditContext():
        for path in body_paths:
            UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(path))
    physx.SetVariantSelection("Disabled")

    newton = variant_sets.AddVariantSet("Newton")
    for option in ("Disabled", "Enabled"):
        newton.AddVariant(option)
    newton.SetVariantSelection("Enabled")
    with newton.GetVariantEditContext():
        UsdPhysics.RigidBodyAPI.Apply(stage.DefinePrim("/RootNode/NewtonDecoy", "Xform"))

    stage.GetRootLayer().Save()
    return asset


def write_sources(tmp, local_dir):
    path = tmp / "sources.yaml"
    path.write_text(
        "sources:\n"
        "  - repo_id: test/assets\n"
        "    revision: \"rev1\"\n"
        f"    local_dir: {local_dir}\n"
        "    ignore_patterns: [\"*/source_assets/*.png\"]\n")
    return path


def scenario_words_and_kinds():
    print("\n--- Scenario 1-2: search words and kinds --------------------------")
    cases = {
        "handTool_hammer_rubberMallet_a01": ["hand", "tool", "hammer", "rubber", "mallet"],
        "IV_pole_b03": ["iv", "pole"],
        "CT_injection_system_a01": ["ct", "injection", "system"],
        "food_beverage_beerBottle_j01": ["food", "beverage", "beer", "bottle"],
        "handTool_socket_5_8in_a01": ["hand", "tool", "socket", "5", "8", "in"],
    }
    for asset_id, expected in cases.items():
        got = tokens_for(asset_id)
        check(f"words of {asset_id}", got == expected, str(got))
    got = tokens_for("bin_waste_a01", {"wikidata_class": ["waste container"]})
    check("Wikidata class appended, no repeats",
          got == ["bin", "waste", "container"], str(got))
    got = tokens_for("IV_pole_a01", {"wikidata_class": ["IV poles & carts", "X-ray machine"]})
    check("label punctuation dropped, hyphenated words kept",
          got == ["iv", "pole", "poles", "carts", "x-ray", "machine"], str(got))

    revolute, fixed = {"type": "revolute"}, {"type": "fixed"}
    for label, args, expected in [
        ("no bodies is static", (0, []), "static"),
        ("one body, no joints is rigid", (1, []), "rigid"),
        ("a moving joint is articulated", (3, [fixed, revolute]), "articulated"),
        ("fixed joints only is compound", (2, [fixed]), "compound"),
        ("loose bodies are compound", (2, []), "compound"),
    ]:
        check(label, classify(*args) == expected, classify(*args))


def scenario_sources(tmp):
    print("\n--- Scenario 3: sources ------------------------------------------")
    local = tmp / "src"
    (local / "a").mkdir(parents=True)
    (local / "a" / "right.usda").write_text("12345")
    (local / "a" / "short.usda").write_text("1")
    source = Source(repo_id="r", revision="v", local_dir=local,
                    ignore_patterns=("*/source_assets/*.png",))
    check("source_assets PNG ignored", source.is_ignored("a/simready_usd/source_assets/t.png"))
    check("Textures PNG kept", not source.is_ignored("a/simready_usd/Textures/t.png"))
    manifest = {"a/right.usda": 5, "a/short.usda": 5, "a/absent.usda": 3,
                "a/simready_usd/source_assets/t.png": 9, "README.md": 1}
    missing = missing_files(source, manifest)
    check("missing = absent or wrong size, never ignored files",
          set(missing) == {"a/short.usda", "a/absent.usda", "README.md"}, str(sorted(missing)))
    check("assets filter keeps only that folder",
          set(missing_files(source, manifest, {"a"})) == {"a/short.usda", "a/absent.usda"})


def scenario_crawl(tmp):
    print("\n--- Scenario 4-8: crawl, rejects, re-runs, manifest ---------------")
    local = tmp / "assets"
    local.mkdir()
    out = tmp / "out"
    make_asset(local, "box_test_a01", bodies=[("box", 0.1, 0.5, True)],
               labels=["cardboard box"],
               meta={"mass": 0.5, "asset_extents": Gf.Vec3f(0.1, 0.1, 0.1), "rigid_body_count": 1})
    # 200 kg in a 0.2 m cube is 25,000 kg/m^3: denser than any material.
    make_asset(local, "bin_test_a01",
               bodies=[("body", 0.2, 200.0, False), ("lid", 0.05, 0.2, False)],
               joints=[("lid_joint", "body", "lid", 0.0, 1.2),
                       ("lid_to_world", None, "lid", 0.0, 90.0),
                       ("orphan", None, None, 0.0, 90.0)],
               meta={"mass": 9.0, "rigid_body_count": 2})
    make_asset(local, "broken_test_a01", bodies=[("box", 0.1, 0.5, False)], missing_payload=True)
    (local / "notes").mkdir()
    sources = write_sources(tmp, local)
    argv = ["--sources", str(sources), "--out-dir", str(out)]

    counts = build_catalog.main(argv)
    rows = {row["asset_id"]: row for row in read_jsonl(out / "catalog.jsonl")}
    rejects = {row["asset_id"]: row["reason"] for row in read_jsonl(out / "rejects.jsonl")}
    check("two catalogued, two rejected", counts["read"] == 2 and counts["rejected"] == 2, str(counts))

    box = rows.get("box_test_a01", {})
    check("PhysX enabled, Newton disabled, despite the file's defaults",
          box.get("variants") == {"PhysX": "Enabled", "Newton": "Disabled"}, str(box.get("variants")))
    check("one rigid body: PhysX's, not Newton's decoy", box.get("rigid_bodies") == 1,
          str(box.get("rigid_bodies")))
    check("kind rigid", box.get("kind") == "rigid", str(box.get("kind")))
    check("collider inside an instance found", box.get("colliders") == {"cube": 1},
          str(box.get("colliders")))
    check("mass from the collider", box.get("mass_kg") == 0.5 and box.get("mass_source") == "scene",
          f"{box.get('mass_kg')} {box.get('mass_source')}")
    check("size and resting origin", close(box.get("size_m"), [0.1, 0.1, 0.1])
          and close(box.get("bbox_min_m"), [-0.05, -0.05, 0.0]),
          f"{box.get('size_m')} {box.get('bbox_min_m')}")
    check("physics material through the binding",
          [m["name"] for m in box.get("physics_materials", [])] == ["steel"]
          and box["physics_materials"][0]["static_friction"] == 0.5, str(box.get("physics_materials")))
    check("labels and words", box.get("labels") == {"wikidata_class": ["cardboard box"]}
          and box.get("tokens") == ["box", "test", "cardboard"], f"{box.get('labels')} {box.get('tokens')}")
    check("licence and package hash", box.get("license") == "CC-BY-4.0"
          and box.get("package_hash") == "hash-box_test_a01-1")
    check("metadata agrees, so no warnings", box.get("warnings") == [], str(box.get("warnings")))

    bin_ = rows.get("bin_test_a01", {})
    joint = (bin_.get("joints") or [{}])[0]
    check("kind articulated", bin_.get("kind") == "articulated", str(bin_.get("kind")))
    check("joint read", joint.get("type") == "revolute" and joint.get("upper") == 1.2
          and joint.get("units") == "deg" and joint.get("body0") == "Geometry/body", str(joint))
    warnings = " | ".join(w["message"] for w in bin_.get("warnings", []))
    codes = {w["code"] for w in bin_.get("warnings", [])}
    check("warnings carry stable codes",
          codes == {"joint_maybe_radians", "metadata_mass_mismatch", "impossible_density",
                    "joint_to_world", "joint_no_bodies"}, str(sorted(codes)))
    check("1.2 deg range flagged as maybe radians", "radians" in warnings, warnings)
    check("metadata mass mismatch flagged", "metadata says 9" in warnings, warnings)
    check("impossible density flagged", "denser than any material" in warnings, warnings)
    check("joint attached to the world flagged",
          "lid_to_world (revolute) attaches its body to the world" in warnings, warnings)
    check("joint with no bodies flagged", "orphan connects no bodies" in warnings, warnings)

    check("missing payload rejected as a composition error",
          "composition error" in rejects.get("broken_test_a01", ""), rejects.get("broken_test_a01", ""))
    check("non-package folder rejected", "not a SimReady package" in rejects.get("notes", ""),
          rejects.get("notes", ""))

    counts = build_catalog.main(argv)
    check("re-run reuses both entries and retries both rejects",
          counts["unchanged"] == 2 and counts["read"] == 0 and counts["rejected"] == 2, str(counts))

    marker = local / "box_test_a01" / "com.nvidia.simready.packaging.json"
    marker.write_text(json.dumps({"license": "CC-BY-4.0", "package_hash": {"sha256": "hash-2"}}))
    counts = build_catalog.main(argv)
    check("new package_hash is read again", counts["read"] == 1 and counts["unchanged"] == 1, str(counts))

    stale = read_jsonl(out / "catalog.jsonl")
    for row in stale:
        if row["asset_id"] == "bin_test_a01":
            row["crawler_version"] = CRAWLER_VERSION - 1
    write_jsonl(out / "catalog.jsonl", stale)
    counts = build_catalog.main(argv)
    check("older crawler version is read again", counts["read"] == 1 and counts["unchanged"] == 1,
          str(counts))

    source = load_sources(sources)[0]
    save_manifest(source, {"box_test_a01/simready_usd/not_here_yet.usd": 10})
    counts = build_catalog.main(argv)
    rows = {row["asset_id"]: row for row in read_jsonl(out / "catalog.jsonl")}
    check("asset still downloading is skipped", counts["still downloading"] == 1, str(counts))
    check("and its last good entry is kept", "box_test_a01" in rows)


def main():
    print("=" * 70)
    with tempfile.TemporaryDirectory(prefix="fluxa_catalog_test_") as tmp:
        tmp = Path(tmp)
        for name, fn in [("words and kinds", scenario_words_and_kinds),
                         ("sources", lambda: scenario_sources(tmp)),
                         ("crawl", lambda: scenario_crawl(tmp))]:
            try:
                fn()
            except Exception as exc:  # a crash is a failure, not an abort
                import traceback
                traceback.print_exc()
                check(f"{name} ran without crashing", False, repr(exc))

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for label in FAILURES:
            print(f"  - {label}")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
