"""Unit tests for `usd_robot_facts.py` on synthetic OpenUSD stages.

No GPU, no running Isaac Sim, no downloaded files needed — runs in < 1s:

    docker compose exec -T fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/robot-library/tests/test_robot_facts.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from usd_robot_facts import Gf, Usd, UsdGeom, UsdPhysics, analyze_stage  # noqa: E402

FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  -- {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(label)


def _new_stage() -> tuple[Usd.Stage, Usd.Prim]:
    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, "/Asset").GetPrim()
    st.SetDefaultPrim(root)
    return st, root


def _add_body(st: Usd.Stage, path: str, pos=(0.0, 0.0, 0.0), box_size=(0.06, 0.06, 0.12), box_offset=(0.0, 0.0, 0.0), mass=1.0):
    xf = UsdGeom.Xform.Define(st, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    prim = xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    cube = UsdGeom.Cube.Define(st, f"{path}/geom")
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*box_offset))
    cube.AddScaleOp().Set(Gf.Vec3f(*box_size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return prim


def _pin_to_world(st: Usd.Stage, joint_path: str, body_prim: Usd.Prim):
    fj = UsdPhysics.FixedJoint.Define(st, joint_path)
    fj.CreateBody1Rel().SetTargets([body_prim.GetPath()])


def _add_rev_joint(st: Usd.Stage, path: str, b0: Usd.Prim, b1: Usd.Prim, *, axis="Z", lo=-180.0, hi=180.0, kp_deg=2.0, kd_deg=0.2, local_pos0=(0, 0, 0)):
    rj = UsdPhysics.RevoluteJoint.Define(st, path)
    rj.CreateBody0Rel().SetTargets([b0.GetPath()])
    rj.CreateBody1Rel().SetTargets([b1.GetPath()])
    rj.CreateAxisAttr(axis)
    rj.CreateLowerLimitAttr(float(lo))
    rj.CreateUpperLimitAttr(float(hi))
    rj.CreateLocalPos0Attr().Set(Gf.Vec3f(*local_pos0))
    if kp_deg is not None:
        drv = UsdPhysics.DriveAPI.Apply(rj.GetPrim(), "angular")
        drv.CreateStiffnessAttr(float(kp_deg))
        drv.CreateDampingAttr(float(kd_deg))
        drv.CreateMaxForceAttr(50.0)
    return rj


def _add_pris_joint(st: Usd.Stage, path: str, b0: Usd.Prim, b1: Usd.Prim, *, axis="Y", lo=0.0, hi=0.04, kp=400.0, kd=20.0, rot0=None):
    pj = UsdPhysics.PrismaticJoint.Define(st, path)
    pj.CreateBody0Rel().SetTargets([b0.GetPath()])
    pj.CreateBody1Rel().SetTargets([b1.GetPath()])
    pj.CreateAxisAttr(axis)
    pj.CreateLowerLimitAttr(float(lo))
    pj.CreateUpperLimitAttr(float(hi))
    if rot0 is not None:
        pj.CreateLocalRot0Attr().Set(rot0)
    drv = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
    drv.CreateStiffnessAttr(float(kp))
    drv.CreateDampingAttr(float(kd))
    drv.CreateMaxForceAttr(80.0)
    return pj


def test_non_arm_morphologies():
    print("\n--- Scenario 1: non-arm morphologies (prop, quadruped, humanoid, 4-finger hand, mechanism) ---")
    st, _ = _new_stage()
    UsdGeom.Cube.Define(st, "/Asset/mesh")
    r_prop = analyze_stage(st)
    check("static mesh -> static_or_prop", r_prop["morphology"] == "static_or_prop" and not r_prop["usable_for_fluxa"])

    st, root = _new_stage()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    trunk = _add_body(st, "/Asset/trunk", (0, 0, 0.4), (0.6, 0.3, 0.15))
    for leg_i, (lx, ly) in enumerate(((0.25, 0.15), (0.25, -0.15), (-0.25, 0.15), (-0.25, -0.15))):
        prev = trunk
        for j_i in range(3):
            link = _add_body(st, f"/Asset/leg{leg_i}_{j_i}", (lx, ly, 0.3 - 0.1 * j_i), (0.05, 0.05, 0.1))
            _add_rev_joint(st, f"/Asset/j_leg{leg_i}_{j_i}", prev, link)
            prev = link
    r_quad = analyze_stage(st)
    check("floating 4x3-DoF skeleton -> quadruped", r_quad["morphology"] == "quadruped" and not r_quad["usable_for_fluxa"], str(r_quad))

    st, root = _new_stage()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    pelvis = _add_body(st, "/Asset/pelvis", (0, 0, 0.9), (0.3, 0.2, 0.2))
    for side, y in (("L", 0.12), ("R", -0.12)):
        prev = pelvis
        for k in range(5):
            b = _add_body(st, f"/Asset/leg_{side}_{k}", (0, y, 0.75 - 0.15 * k))
            _add_rev_joint(st, f"/Asset/j_leg_{side}_{k}", prev, b)
            prev = b
    torso = _add_body(st, "/Asset/torso", (0, 0, 1.2), (0.3, 0.25, 0.35))
    _add_rev_joint(st, "/Asset/waist", pelvis, torso)
    for side, y in (("L", 0.22), ("R", -0.22)):
        prev = torso
        for k in range(4):
            b = _add_body(st, f"/Asset/arm_{side}_{k}", (0.1 * k, y, 1.2))
            _add_rev_joint(st, f"/Asset/j_arm_{side}_{k}", prev, b)
            prev = b
    r_hum = analyze_stage(st)
    check("biped + torso + 2 arms -> humanoid_or_biped", r_hum["morphology"] == "humanoid_or_biped", str(r_hum))

    st, root = _new_stage()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    palm = _add_body(st, "/Asset/palm", (0, 0, 0), (0.08, 0.08, 0.04))
    _pin_to_world(st, "/Asset/world_fix", palm)
    for f_i in range(4):
        prev = palm
        for k in range(4):
            b = _add_body(st, f"/Asset/f{f_i}_{k}", (0.02 * f_i, 0, 0.04 + 0.03 * k), (0.015, 0.015, 0.025))
            _add_rev_joint(st, f"/Asset/jf{f_i}_{k}", prev, b)
            prev = b
    r_hand = analyze_stage(st)
    check("palm-sized 4x4-DoF hand -> hand_multi_finger", r_hand["morphology"] == "hand_multi_finger", str(r_hand))

    st, root = _new_stage()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    gnd = _add_body(st, "/Asset/gnd", (0, 0, 0))
    _pin_to_world(st, "/Asset/wfix", gnd)
    prev = gnd
    for k in range(4):
        b = _add_body(st, f"/Asset/bar_{k}", (0.1 * (k + 1), 0, 0))
        _add_rev_joint(st, f"/Asset/jb_{k}", prev, b, kp_deg=None, kd_deg=None)
        prev = b
    r_mech = analyze_stage(st)
    check("unactuated passive chain -> mechanism", r_mech["morphology"] == "mechanism", str(r_mech))


def test_arms_and_grippers():
    print("\n--- Scenario 2: 2-finger arm, bare arm, open/close & unit conversion ---")
    st, root = _new_stage()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    base = _add_body(st, "/Asset/link0", (0, 0, 0), (0.12, 0.12, 0.1))
    _pin_to_world(st, "/Asset/root_fix", base)
    prev = base
    for i in range(1, 7):
        b = _add_body(st, f"/Asset/link{i}", (0, 0, 0.12 * i), (0.06, 0.06, 0.12))
        _add_rev_joint(st, f"/Asset/j{i}", prev, b, lo=-150.0, hi=150.0, kp_deg=2.0, kd_deg=0.2)
        prev = b
    lf = _add_body(st, "/Asset/left_finger", (0, 0.01, 0.82), (0.02, 0.012, 0.06))
    rf = _add_body(st, "/Asset/right_finger", (0, -0.01, 0.82), (0.02, 0.012, 0.06))
    _add_pris_joint(st, "/Asset/finger_l", prev, lf, axis="Y", lo=0.0, hi=0.04)
    _add_pris_joint(st, "/Asset/finger_r", prev, rf, axis="Y", lo=0.0, hi=0.04, rot0=Gf.Quatf(0.0, Gf.Vec3f(0.0, 0.0, 1.0)))

    r_arm = analyze_stage(st)
    check("6-DoF + 2 prismatic jaws -> arm_two_finger", r_arm["morphology"] == "arm_two_finger" and r_arm["usable_for_fluxa"])
    spec = r_arm["robot_spec"]
    check("arm joints extracted in proximal->distal order", spec["arm_joint_names"] == [f"j{i}" for i in range(1, 7)], str(spec["arm_joint_names"]))
    check("ee_body_name is the wrist rigid body", spec["ee_body_name"] == "link6", spec["ee_body_name"])
    check("open_pos=0.04 and close_pos=0.0 measured from 3D jaw separation",
          spec["gripper"]["open_pos"] == {"finger_l": 0.04, "finger_r": 0.04}
          and spec["gripper"]["close_pos"] == {"finger_l": 0.0, "finger_r": 0.0},
          str(spec["gripper"]))
    expected_kp_rad = 2.0 * (180.0 / math.pi)
    check("USD angular stiffness converted from N*m/deg to N*m/rad",
          abs(spec["actuators"]["arm"]["stiffness"] - expected_kp_rad) < 0.05,
          f"{spec['actuators']['arm']['stiffness']} vs {expected_kp_rad}")

    st_bare, root_b = _new_stage()
    UsdPhysics.ArticulationRootAPI.Apply(root_b)
    prev = _add_body(st_bare, "/Asset/b0", (0, 0, 0), (0.12, 0.12, 0.1))
    _pin_to_world(st_bare, "/Asset/rfix", prev)
    for i in range(1, 7):
        b = _add_body(st_bare, f"/Asset/b{i}", (0, 0, 0.12 * i), (0.06, 0.06, 0.10))
        _add_rev_joint(st_bare, f"/Asset/aj{i}", prev, b, lo=-360.0 if i == 6 else -170.0, hi=360.0 if i == 6 else 170.0)
        prev = b
    r_bare = analyze_stage(st_bare)
    check("6-DoF arm without fingers -> arm_bare", r_bare["morphology"] == "arm_bare", str(r_bare))
    fl = r_bare["bare_arm_spec"]["flange"]
    check("distal flange points outward along +Z at tip of b6",
          fl["distal_body_name"] == "b6" and fl["outward_w"][2] > 0.95 and abs(fl["flange_pos_w"][2] - 0.77) < 0.02,
          str(fl))


def main() -> int:
    print("=" * 70)
    test_non_arm_morphologies()
    test_arms_and_grippers()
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
