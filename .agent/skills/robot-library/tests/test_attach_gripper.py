"""Unit tests for `attach_gripper.py`, `robot_catalog.py`, and `sources.safe_join`.

Runs on synthetic USDs in `/tmp` — no GPU, no running Isaac Sim, < 1s:

    docker compose exec -T fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/robot-library/tests/test_attach_gripper.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from attach_gripper import attach_gripper  # noqa: E402
from robot_catalog import resolve_robot_id, tokens_for  # noqa: E402
from sources import safe_join  # noqa: E402
from usd_robot_facts import Gf, Usd, UsdGeom, UsdPhysics, analyze_stage  # noqa: E402

FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  -- {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(label)


def _write_synthetic_bare_arm(path: Path) -> None:
    """6-DoF bare arm whose root body is named 'base' and distal flange points along +X."""
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, "/BareArm").GetPrim()
    st.SetDefaultPrim(root)

    prev = None
    for i in range(7):
        name = "base" if i == 0 else f"link{i}"
        xf = UsdGeom.Xform.Define(st, f"/BareArm/{name}")
        xf.AddTranslateOp().Set(Gf.Vec3d(0.12 * i, 0.0, 0.4))
        bp = xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(bp)
        UsdPhysics.MassAPI.Apply(bp).CreateMassAttr(1.5)
        if i == 0:
            UsdPhysics.ArticulationRootAPI.Apply(bp)
            wfix = UsdPhysics.FixedJoint.Define(st, "/BareArm/world_fix")
            wfix.CreateBody1Rel().SetTargets([bp.GetPath()])
        cube = UsdGeom.Cube.Define(st, f"/BareArm/{name}/geom")
        cube.CreateSizeAttr(1.0)
        cube.AddScaleOp().Set(Gf.Vec3f(0.10, 0.06, 0.06))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if prev is not None:
            rj = UsdPhysics.RevoluteJoint.Define(st, f"/BareArm/arm_j{i}")
            rj.CreateBody0Rel().SetTargets([prev.GetPath()])
            rj.CreateBody1Rel().SetTargets([bp.GetPath()])
            rj.CreateAxisAttr("X" if i == 6 else "Z")
            rj.CreateLowerLimitAttr(-360.0 if i == 6 else -160.0)
            rj.CreateUpperLimitAttr(360.0 if i == 6 else 160.0)
            drv = UsdPhysics.DriveAPI.Apply(rj.GetPrim(), "angular")
            drv.CreateStiffnessAttr(3.0)
            drv.CreateDampingAttr(0.3)
        prev = bp
    st.GetRootLayer().Save()


def _write_synthetic_gripper(path: Path) -> None:
    """Standalone 2-finger gripper whose palm body is ALSO named 'base', fingers pointing +Z."""
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, "/Gripper").GetPrim()
    st.SetDefaultPrim(root)

    base_xf = UsdGeom.Xform.Define(st, "/Gripper/base")
    base_p = base_xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(base_p)
    UsdPhysics.ArticulationRootAPI.Apply(base_p)
    UsdPhysics.MassAPI.Apply(base_p).CreateMassAttr(0.5)
    c0 = UsdGeom.Cube.Define(st, "/Gripper/base/housing")
    c0.CreateSizeAttr(1.0)
    c0.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.02))
    c0.AddScaleOp().Set(Gf.Vec3f(0.07, 0.07, 0.04))
    UsdPhysics.CollisionAPI.Apply(c0.GetPrim())

    wfix = UsdPhysics.FixedJoint.Define(st, "/Gripper/world_fix")
    wfix.CreateBody0Rel().SetTargets([root.GetPath()])
    wfix.CreateBody1Rel().SetTargets([base_p.GetPath()])

    for side, y0, rot in (
        ("left", 0.012, Gf.Quatf(1.0, Gf.Vec3f(0, 0, 0))),
        ("right", -0.012, Gf.Quatf(0.0, Gf.Vec3f(0, 0, 1.0))),
    ):
        f_xf = UsdGeom.Xform.Define(st, f"/Gripper/finger_{side}")
        f_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, y0, 0.08))
        fp = f_xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(fp)
        UsdPhysics.MassAPI.Apply(fp).CreateMassAttr(0.05)
        fc = UsdGeom.Cube.Define(st, f"/Gripper/finger_{side}/pad")
        fc.CreateSizeAttr(1.0)
        fc.AddScaleOp().Set(Gf.Vec3f(0.02, 0.012, 0.05))
        UsdPhysics.CollisionAPI.Apply(fc.GetPrim())

        pj = UsdPhysics.PrismaticJoint.Define(st, f"/Gripper/jaw_{side}")
        pj.CreateBody0Rel().SetTargets([base_p.GetPath()])
        pj.CreateBody1Rel().SetTargets([fp.GetPath()])
        pj.CreateAxisAttr("Y")
        pj.CreateLowerLimitAttr(0.0)
        pj.CreateUpperLimitAttr(0.035)
        pj.CreateLocalRot0Attr().Set(rot)
        drv = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
        drv.CreateStiffnessAttr(300.0)
        drv.CreateDampingAttr(15.0)

    st.GetRootLayer().Save()


def test_composition(tmp: Path) -> None:
    print("\n--- Scenario 1: bare arm + standalone 2-finger gripper composition ---")
    arm_usd = tmp / "arm.usda"
    grip_usd = tmp / "gripper.usda"
    out_usd = tmp / "composed" / "arm__gripper.usda"
    _write_synthetic_bare_arm(arm_usd)
    _write_synthetic_gripper(grip_usd)

    attach_gripper(arm_usd, grip_usd, out_usd)
    st = Usd.Stage.Open(str(out_usd))
    check("composed stage opens with zero composition errors", len(st.GetCompositionErrors()) == 0, str(st.GetCompositionErrors()))

    art_roots = [str(p.GetPath()) for p in Usd.PrimRange(st.GetDefaultPrim()) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    check("single unified ArticulationRootAPI on /Robot", art_roots == ["/Robot"], str(art_roots))

    grip_wfix = st.GetPrimAtPath("/Robot/Gripper/world_fix")
    check("standalone gripper's world fixed joint is removed or disabled",
          (not grip_wfix or not grip_wfix.IsValid())
          or UsdPhysics.Joint(grip_wfix).GetJointEnabledAttr().Get() is False)
    body_depths = [
        len(p.GetPath().pathString.strip("/").split("/"))
        for p in Usd.PrimRange(st.GetDefaultPrim())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    check("all rigid bodies sit 1 level below /Robot for ContactSensor regex compatibility",
          bool(body_depths) and all(d == 2 for d in body_depths), str(body_depths))

    facts = analyze_stage(st)
    check("composed robot classifies as arm_two_finger", facts["morphology"] == "arm_two_finger" and facts["usable_for_fluxa"], str(facts))
    spec = facts["robot_spec"]
    check("unique ee_body_name='gripper_palm' avoids colliding with arm 'base'",
          spec["ee_body_name"] == "gripper_palm" and spec["base_body_name"] == "base",
          f"ee={spec['ee_body_name']} base={spec['base_body_name']}")
    check("6 arm joints + 2 driven gripper joints preserved",
          len(spec["arm_joint_names"]) == 6 and set(spec["gripper"]["joint_names"]) == {"jaw_left", "jaw_right"},
          str(spec))


def test_security_and_resolution(tmp: Path) -> None:
    print("\n--- Scenario 2: path boundary validation & token resolution ---")
    for bad in ("../escape.usd", "/etc/passwd", "sub/../../outside", "a\\b.usd", ""):
        rejected = False
        try:
            safe_join(tmp, bad)
        except ValueError:
            rejected = True
        check(f"safe_join rejects {bad!r}", rejected)

    fake_reg = {
        "franka": {"tokens": tokens_for("franka", "panda")},
        "universal_robots_ur5e__robotiq_2f85_v4": {"tokens": tokens_for("universal_robots_ur5e", "robotiq_2f85_v4")},
        "seeed_rebot_devarm": {"tokens": tokens_for("seeed_rebot_devarm")},
        "robotstudio_so101": {"tokens": tokens_for("robotstudio_so101")},
    }
    check("resolves 'ur5e'", resolve_robot_id("ur5e", fake_reg) == "universal_robots_ur5e__robotiq_2f85_v4")
    check("resolves 'devarm'", resolve_robot_id("devarm", fake_reg) == "seeed_rebot_devarm")
    check("resolves 'so101'", resolve_robot_id("so101", fake_reg) == "robotstudio_so101")
    check("resolves 'panda'", resolve_robot_id("panda", fake_reg) == "franka")
    check("returns None for unknown robot", resolve_robot_id("unitree_g1", fake_reg) is None)


def main() -> int:
    print("=" * 70)
    with tempfile.TemporaryDirectory(prefix="fluxa_robot_test_") as tmp:
        # Note: test_robot_facts.py lives next door; this file tests attach_gripper + catalog + safe_join.
        test_composition(Path(tmp))
        test_security_and_resolution(Path(tmp))
    print("\n" + "=" * 70)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
