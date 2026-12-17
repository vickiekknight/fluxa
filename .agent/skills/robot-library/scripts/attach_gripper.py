"""100% algorithmic OpenUSD flange attachment: welds a standalone two-finger
gripper USD onto a bare manipulation arm USD into one unified PhysX articulation.

    composed_usd = attach_gripper(arm_usd, gripper_usd, out_usd)

How it works (zero hardcoded link names, offsets, or rotations):
  1. `usd_robot_facts.analyze_stage` locates the bare arm's distal tool flange
     frame (`flange_pos_w`, `outward_w`) and the standalone gripper's base body
     and finger approach vector (`approach_world`).
  2. References both USDs as siblings (`/Robot/Arm`, `/Robot/Gripper`) under a
     unified `/Robot` defaultPrim, rotating and translating `/Robot/Gripper` so
     its mounting base sits flush on `flange_pos_w` with its fingers pointing
     along `outward_w`.
  3. Strips nested `PhysicsArticulationRootAPI` schemas from both children and
     applies a single `PhysicsArticulationRootAPI` on `/Robot` so PhysX builds
     one unified articulation tree.
  4. Disables the standalone gripper's world-pinning fixed joint and welds the
     arm's distal body -> `/Robot/gripper_palm` -> the gripper's base body via
     `PhysicsFixedJoint`s, filtering flange-to-housing self-collision pairs.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from physx_sanitize import (  # noqa: E402
    apply_cluster_collision_filters,
    ensure_physx_flat_hierarchy,
    flatten_rigid_body_hierarchy,
)
from usd_robot_facts import Gf, Usd, UsdGeom, UsdPhysics, _to_quatd, analyze_stage  # noqa: E402


def _quatf(qd: Gf.Quatd) -> Gf.Quatf:
    im = qd.GetImaginary()
    return Gf.Quatf(float(qd.GetReal()), Gf.Vec3f(float(im[0]), float(im[1]), float(im[2])))


def _vec3f(vd: Gf.Vec3d) -> Gf.Vec3f:
    return Gf.Vec3f(float(vd[0]), float(vd[1]), float(vd[2]))


def _rel_ref_path(target_usd: Path, composed_usd: Path) -> str:
    """Portable relative asset path from `composed_usd`'s folder to `target_usd`."""
    return os.path.relpath(target_usd.resolve(), composed_usd.resolve().parent).replace("\\", "/")


def _matrix_from_pos_quat(pos: Gf.Vec3d, quat: Gf.Quatd) -> Gf.Matrix4d:
    m = Gf.Matrix4d(1.0)
    m.SetRotate(quat)
    m.SetTranslateOnly(pos)
    return m


def _local_pose_in_body(target_world: Gf.Matrix4d, body_world: Gf.Matrix4d) -> tuple[Gf.Vec3f, Gf.Quatf]:
    """Express `target_world` frame inside `body_world` (`M_local * M_body = M_target`)."""
    rel = target_world * body_world.GetInverse()
    rel_ortho = rel.RemoveScaleShear()
    pos = rel_ortho.ExtractTranslation()
    quat = rel_ortho.ExtractRotationQuat().GetNormalized()
    return _vec3f(pos), _quatf(quat)


def attach_gripper(arm_usd: str | Path, gripper_usd: str | Path, out_usd: str | Path) -> Path:
    """Compose `arm_usd` (bare arm) + `gripper_usd` (standalone 2-finger gripper)
    into `out_usd` and return `Path(out_usd)`."""
    arm_path = Path(arm_usd).resolve()
    grip_path = Path(gripper_usd).resolve()
    out_path = Path(out_usd).resolve()
    sanitized_dir = out_path.parent / "_sanitized"
    arm_path = ensure_physx_flat_hierarchy(arm_path, sanitized_dir)
    grip_path = ensure_physx_flat_hierarchy(grip_path, sanitized_dir)

    arm_stage = Usd.Stage.Open(str(arm_path))
    if not arm_stage or not arm_stage.GetDefaultPrim():
        raise ValueError(f"Cannot open bare arm USD: {arm_path}")
    arm_facts = analyze_stage(arm_stage)
    if arm_facts["morphology"] != "arm_bare":
        raise ValueError(f"Expected morphology='arm_bare' for {arm_path}, got {arm_facts['morphology']!r}")

    grip_stage = Usd.Stage.Open(str(grip_path))
    if not grip_stage or not grip_stage.GetDefaultPrim():
        raise ValueError(f"Cannot open gripper USD: {grip_path}")
    grip_facts = analyze_stage(grip_stage)
    if grip_facts["morphology"] != "gripper_two_finger":
        raise ValueError(
            f"Expected morphology='gripper_two_finger' for {grip_path}, got {grip_facts['morphology']!r}"
        )

    flange = arm_facts["bare_arm_spec"]["flange"]
    gspec = grip_facts["gripper_asset_spec"]

    flange_pos_w = Gf.Vec3d(*flange["flange_pos_w"])
    outward_w = Gf.Vec3d(*flange["outward_w"]).GetNormalized()
    approach_g = Gf.Vec3d(*gspec["approach_world"]).GetNormalized()

    # Rotation aligning the gripper's finger approach axis with the arm flange's outward normal.
    rot_align = Gf.Rotation(approach_g, outward_w)
    quat_align = rot_align.GetQuat().GetNormalized()

    grip_xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    gbase_src_prim = grip_stage.GetPrimAtPath(gspec["base_body_path"])
    gbase_pos_in_src = grip_xc.GetLocalToWorldTransform(gbase_src_prim).ExtractTranslation()
    # Place `/Robot/Gripper` so its base rigid body lands right on `flange_pos_w`.
    grip_root_translate = flange_pos_w - rot_align.TransformDir(gbase_pos_in_src)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    robot_xform = UsdGeom.Xform.Define(stage, "/Robot")
    robot_prim = robot_xform.GetPrim()
    stage.SetDefaultPrim(robot_prim)

    arm_xform = UsdGeom.Xform.Define(stage, "/Robot/Arm")
    arm_prim = arm_xform.GetPrim()
    arm_prim.GetReferences().AddReference(_rel_ref_path(arm_path, out_path))

    grip_xform = UsdGeom.Xform.Define(stage, "/Robot/Gripper")
    grip_prim = grip_xform.GetPrim()
    grip_prim.GetReferences().AddReference(_rel_ref_path(grip_path, out_path))
    grip_xform.AddTranslateOp().Set(grip_root_translate)
    grip_xform.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(_quatf(quat_align))

    # Strip nested ArticulationRootAPI schemas on children and place one unified
    # ArticulationRootAPI on `/Robot`.
    for sub_root in (arm_prim, grip_prim):
        for p in Usd.PrimRange(sub_root):
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                if p.IsInstanceable():
                    p.SetInstanceable(False)
                p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.ArticulationRootAPI.Apply(robot_prim)

    # Map source prim paths into composed `/Robot/Arm/...` and `/Robot/Gripper/...` paths.
    arm_dp_path = str(arm_stage.GetDefaultPrim().GetPath())
    grip_dp_path = str(grip_stage.GetDefaultPrim().GetPath())

    def _in_arm(src_path: str) -> str:
        rel = src_path[len(arm_dp_path):].lstrip("/")
        return f"/Robot/Arm/{rel}" if rel else "/Robot/Arm"

    def _in_grip(src_path: str) -> str:
        rel = src_path[len(grip_dp_path):].lstrip("/")
        return f"/Robot/Gripper/{rel}" if rel else "/Robot/Gripper"

    distal_composed_path = _in_arm(flange["distal_body_path"])
    gbase_composed_path = _in_grip(gspec["base_body_path"])
    arm_base_composed_path = _in_arm(arm_facts["bare_arm_spec"]["base_body_path"])

    # Disable ALL world-pinning joints inside both `/Robot/Arm` and `/Robot/Gripper`,
    # then author one unified `/Robot/root_joint` fixing the arm's base body to `/Robot`
    # with `ArticulationRootAPI` so multi-env offsets (`init_state.pos` / `env_origins`)
    # translate the entire articulation without disjointed-joint warnings.
    for sub_root in (arm_prim, grip_prim):
        for p in Usd.PrimRange(sub_root):
            if not p.IsA(UsdPhysics.Joint):
                continue
            j = UsdPhysics.Joint(p)
            t0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
            t1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
            b0_prim = stage.GetPrimAtPath(t0[0]) if t0 else None
            b1_prim = stage.GetPrimAtPath(t1[0]) if t1 else None
            b0_is_body = bool(b0_prim and b0_prim.IsValid() and b0_prim.HasAPI(UsdPhysics.RigidBodyAPI))
            b1_is_body = bool(b1_prim and b1_prim.IsValid() and b1_prim.HasAPI(UsdPhysics.RigidBodyAPI))
            if not (b0_is_body and b1_is_body):
                if p.IsInstanceable():
                    p.SetInstanceable(False)
                j.CreateJointEnabledAttr(False)

    base_fix = UsdPhysics.FixedJoint.Define(stage, "/Robot/root_joint")
    base_body_prim = stage.GetPrimAtPath(arm_base_composed_path)
    xc_now = UsdGeom.XformCache(Usd.TimeCode.Default())
    m_base = xc_now.GetLocalToWorldTransform(base_body_prim).RemoveScaleShear()
    base_fix.CreateBody0Rel().SetTargets([robot_prim.GetPath()])
    base_fix.CreateBody1Rel().SetTargets([base_body_prim.GetPath()])
    base_fix.CreateLocalPos0Attr().Set(_vec3f(m_base.ExtractTranslation()))
    base_fix.CreateLocalRot0Attr().Set(_quatf(m_base.ExtractRotationQuat().GetNormalized()))
    base_fix.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    base_fix.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

    # Define `/Robot/gripper_palm`: a lightweight adapter rigid body at the flange
    # providing a guaranteed-unique `ee_body_name = "gripper_palm"` in `robot.body_names`.
    palm_xform = UsdGeom.Xform.Define(stage, "/Robot/gripper_palm")
    palm_xform.AddTranslateOp().Set(flange_pos_w)
    palm_xform.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(_quatf(quat_align))
    palm_prim = palm_xform.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(palm_prim)
    mass_api = UsdPhysics.MassAPI.Apply(palm_prim)
    mass_api.CreateMassAttr(0.01)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-5, 1e-5, 1e-5))

    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    distal_prim = stage.GetPrimAtPath(distal_composed_path)
    gbase_prim = stage.GetPrimAtPath(gbase_composed_path)
    m_distal = xc.GetLocalToWorldTransform(distal_prim)
    m_palm = xc.GetLocalToWorldTransform(palm_prim)
    m_gbase = xc.GetLocalToWorldTransform(gbase_prim)

    # Weld 1: distal arm link <-> `/Robot/gripper_palm`
    j_flange = UsdPhysics.FixedJoint.Define(stage, "/Robot/flange_to_palm_joint")
    j_flange.CreateBody0Rel().SetTargets([distal_prim.GetPath()])
    j_flange.CreateBody1Rel().SetTargets([palm_prim.GetPath()])
    lp0, lr0 = _local_pose_in_body(m_palm, m_distal)
    j_flange.CreateLocalPos0Attr().Set(lp0)
    j_flange.CreateLocalRot0Attr().Set(lr0)
    j_flange.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    j_flange.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

    # Weld 2: `/Robot/gripper_palm` <-> gripper base body
    j_grip = UsdPhysics.FixedJoint.Define(stage, "/Robot/palm_to_gripper_joint")
    j_grip.CreateBody0Rel().SetTargets([palm_prim.GetPath()])
    j_grip.CreateBody1Rel().SetTargets([gbase_prim.GetPath()])
    gp0, gr0 = _local_pose_in_body(m_gbase, m_palm)
    j_grip.CreateLocalPos0Attr().Set(gp0)
    j_grip.CreateLocalRot0Attr().Set(gr0)
    j_grip.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    j_grip.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

    # Filter collisions across the welded wrist/palm/gripper-housing cluster,
    # rest-pose overlapping seams, and between the arm's distal wrist link and
    # all links of the attached gripper assembly (so flange/camera/EOAT brackets
    # cannot jam the 4-bar linkage when self-collisions are enabled).
    grip_body_paths = [
        str(p.GetPath()) for p in Usd.PrimRange(grip_prim)
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
        and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False
    ]
    seam_pairs = [(distal_composed_path, gbp) for gbp in grip_body_paths]
    apply_cluster_collision_filters(stage, extra_pairs=seam_pairs)

    stage_tmp = out_path.with_name(f"_raw_{out_path.stem}.usda")
    if stage_tmp.exists():
        stage_tmp.unlink()
    stage.GetRootLayer().Export(str(stage_tmp))
    # Flatten composed `/Robot` so every rigid body sits directly 1 level under
    # `/Robot/<body_name>` (required by Isaac Lab's `{ENV_REGEX_NS}/Robot/.*`
    # ContactSensor regex) and all disabled child world-joints are removed.
    flatten_rigid_body_hierarchy(stage_tmp, out_path)
    stage_tmp.unlink(missing_ok=True)
    return out_path
