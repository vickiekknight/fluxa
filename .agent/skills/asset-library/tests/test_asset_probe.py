"""Asset-probe test: everything but the simulation. No GPU, a few seconds.

Run inside the container, from the repo root on the host:
    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/tests/test_asset_probe.py

The simulation itself is checked by running asset_probe.py on real assets;
this covers what decides the verdict around it.

Covers:
  1. convexity: a box is solid (exact volume); a tube -- a mug's wall -- is
     not; a mesh that isn't watertight gets a voxel estimate, never above
     1.0; an asset is as convex as its least convex collider
  2. collision choice: hull at or above 0.9 solidity, decomposition below
     it or when unknown
  3. assess: each measurement becomes the right problem code, and only the
     blocking ones make an asset unusable
  4. specs: a spec is reused only for the same package, revision, probe
     version, Isaac Sim version and collision shape; saved and loaded unchanged
  5. --from-search: every pool member once, train before holdout
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

# convexity first: importing it (via usd_facts) puts usd-core's pxr on sys.path.
from convexity import CONVEX_SOLIDITY, convexity, recommend_collision  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics, Vt, Gf  # noqa: E402

from asset_probe import _assets_from_search  # noqa: E402
from asset_spec import (  # noqa: E402
    PROBE_VERSION, PROBLEM_CODES, assess, is_current, load_spec, save_spec,
)

FAILURES = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          f"{('  -- ' + detail) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(label)


def stage_with(*meshes):
    """An in-memory stage whose default prim holds one collider per trimesh."""
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/RootNode")
    root.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))     # must not change solidity
    stage.SetDefaultPrim(root.GetPrim())
    for i, mesh in enumerate(meshes):
        usd_mesh = UsdGeom.Mesh.Define(stage, f"/RootNode/collider_{i}")
        usd_mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in mesh.vertices]))
        usd_mesh.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
        usd_mesh.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(mesh.faces).ravel()])
        UsdPhysics.CollisionAPI.Apply(usd_mesh.GetPrim())
    return stage


def scenario_convexity():
    print("\n--- Scenario 1-2: convexity and collision choice --------------------")
    box = trimesh.creation.box((0.1, 0.1, 0.1))
    # Outer radius 5 cm, inner 4 cm: 1 - (4/5)^2 = 0.36 of its hull.
    tube = trimesh.creation.annulus(r_min=0.04, r_max=0.05, height=0.1, sections=64)
    # Not watertight the way SimReady meshes are -- a defect, not a missing
    # side: a duplicated face gives three faces on its edges. Still encloses
    # the box, so the voxel fill can measure it.
    holed = trimesh.Trimesh(box.vertices, np.vstack([box.faces, box.faces[:1]]))

    result = convexity(stage_with(box))
    check("box is solid, exactly", result["solidity"] == 1.0 and result["method"] == "exact", str(result))
    result = convexity(stage_with(tube))
    check("tube is hollow (~0.36)", abs(result["solidity"] - 0.36) < 0.03, str(result["solidity"]))
    result = convexity(stage_with(holed))
    check("mesh that isn't watertight: voxel estimate, at most 1.0",
          result["method"] == "voxel" and 0.8 <= result["solidity"] <= 1.0, str(result))
    result = convexity(stage_with(box, tube))
    check("asset is as convex as its least convex collider",
          abs(result["solidity"] - 0.36) < 0.03 and len(result["colliders"]) == 2, str(result["solidity"]))

    check("convex -> hull", recommend_collision(0.96) == "convex_hull")
    check("threshold is inclusive", recommend_collision(CONVEX_SOLIDITY) == "convex_hull")
    check("concave -> decomposition", recommend_collision(0.54) == "convex_decomposition")
    check("unknown -> decomposition", recommend_collision(None) == "convex_decomposition")


def measured(**settle):
    base = {"settled_fraction": 1.0, "time_to_settle_s": 0.4, "fell_through_fraction": 0.0,
            "sink_max_m": 0.001, "drift_max_m": 0.003, "tipped_fraction": 0.0, "tilt_max_deg": 1.0}
    base.update(settle)
    return {"status": "ok", "seconds": 3.0, "settle": base, "mass": {"physx_kg": 0.1}}


ROW = {"asset_id": "dishware_mug_a01", "source": "nvidia/simready-assets", "revision": "rev1",
       "package_hash": "hash1", "mass_kg": 0.1, "bbox_min_m": [-0.05, -0.04, 0.0]}


def codes(problems):
    return [p["code"] for p in problems]


def scenario_assess():
    print("\n--- Scenario 3: assess -----------------------------------------------")
    problems, usable = assess(measured(), ROW)
    check("a clean run is usable, no problems", usable and problems == [], str(problems))
    for label, kwargs, code, blocking in [
        ("falling through", {"fell_through_fraction": 1 / 16}, "falls_through", True),
        ("sinking 8 mm", {"sink_max_m": 0.008}, "sinks", True),
        ("half not at rest", {"settled_fraction": 0.5}, "does_not_settle", True),
        ("drifting 5 cm", {"drift_max_m": 0.05}, "drifts", False),
        ("resting 17 mm high", {"rest_height_error_m": 0.017}, "rests_high", False),
        ("tipping in half the envs", {"tipped_fraction": 0.5}, "tips_over", False),
    ]:
        problems, usable = assess(measured(**kwargs), ROW)
        check(f"{label} -> {code}{' (blocking)' if blocking else ''}",
              codes(problems) == [code] and usable is not blocking, f"{codes(problems)} usable={usable}")
    heavy = measured()
    heavy["mass"]["physx_kg"] = 0.2
    problems, usable = assess(heavy, ROW)
    check("mass off by 2x -> mass_mismatch, still usable",
          codes(problems) == ["mass_mismatch"] and usable, str(problems))
    problems, usable = assess({"status": "failed", "error": "boom"}, ROW)
    check("failed worker -> spawn_failed, unusable", codes(problems) == ["spawn_failed"] and not usable)
    problems, usable = assess(measured(), ROW, {"solidity": 0.5, "method": "voxel"})
    check("voxel convexity is noted, not blocking", codes(problems) == ["convexity_estimated"] and usable)
    check("every code is documented", all(c in PROBLEM_CODES for c in
                                          ("falls_through", "sinks", "rests_high", "does_not_settle", "drifts",
                                           "tips_over", "mass_mismatch", "spawn_failed",
                                           "convexity_estimated", "not_probed")))


def scenario_specs(tmp):
    print("\n--- Scenario 4-5: specs and --from-search ------------------------------")
    sim = "5.1.0-rc.19"
    spec = {"asset_id": "dishware_mug_a01", "package_hash": "hash1", "revision": "rev1",
            "probe_version": PROBE_VERSION, "isaac_sim": sim,
            "collision": {"shape": "convex_decomposition"}, "usable": True, "problems": []}
    check("same package, revision, versions, shape: current",
          is_current(spec, ROW, "convex_decomposition", sim))
    check("another collision shape: not current", not is_current(spec, ROW, "sdf", sim))
    check("new package hash: not current", not is_current(spec, {**ROW, "package_hash": "hash2"},
                                                           "convex_decomposition", sim))
    check("older probe version: not current",
          not is_current({**spec, "probe_version": PROBE_VERSION - 1}, ROW, "convex_decomposition", sim))
    check("measured on another Isaac Sim: not current",
          not is_current(spec, ROW, "convex_decomposition", "5.0.0-rc.45"))
    check("spec from before versions were recorded: not current",
          not is_current({k: v for k, v in spec.items() if k != "isaac_sim"}, ROW,
                         "convex_decomposition", sim))
    check("no spec: not current", not is_current(None, ROW, "convex_decomposition", sim))
    save_spec(spec, spec_dir=tmp)
    check("saved and loaded unchanged", load_spec("dishware_mug_a01", spec_dir=tmp) == spec)

    search_json = tmp / "search.json"
    search_json.write_text(json.dumps([
        {"pool": {"train": ["mug_a", "mug_b"], "holdout": ["mug_c"]}},
        {"pool": {"train": ["mug_b", "cup_a"], "holdout": []}},
    ]))
    check("every pool member once, train before holdout",
          _assets_from_search(search_json) == ["mug_a", "mug_b", "mug_c", "cup_a"],
          str(_assets_from_search(search_json)))


def main():
    print("=" * 70)
    with tempfile.TemporaryDirectory(prefix="fluxa_probe_test_") as tmp:
        for name, fn in [("convexity", scenario_convexity), ("assess", scenario_assess),
                         ("specs", lambda: scenario_specs(Path(tmp)))]:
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
