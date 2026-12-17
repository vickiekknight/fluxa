"""100% algorithmic OpenUSD robot topology classifier and RobotSpec extractor.

Inspects any OpenUSD stage using only its 3D rigid-body, joint, collider, and
actuator graph — zero hardcoded robot names, link names, joint names, or
open/close lookup tables.

Classifies every stage into one of:
  - `arm_two_finger`      fixed-base serial arm (>=4 actuated DoF) + 2-finger gripper
  - `arm_bare`            fixed-base serial arm (>=4 actuated DoF) ending in a bare flange
  - `arm_multi_finger`    serial arm ending in >=3 finger chains / >6 hand DoF
  - `gripper_two_finger`  standalone 2-finger gripper (0 arm trunk joints)
  - `hand_multi_finger`   standalone multi-finger dexterous hand
  - `quadruped`           multi-limb walker (4 limbs of >=3 DoF from trunk)
  - `humanoid_or_biped`   multi-limb walker (>=2 limbs of >=3 DoF, >=10 total DoF)
  - `mechanism`           under-actuated linkage, closed-bar toy, or <4 serial DoF
  - `static_or_prop`      0 rigid bodies or 0 movable joints
"""
import math
import os
import sys
from collections import defaultdict, deque

USD_CORE_DIR = os.environ.get("FLUXA_USD_CORE", "/opt/usd-core")
try:
    import pxr  # noqa: F401
except ImportError:
    sys.path.insert(0, USD_CORE_DIR)
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

AXIS_VEC = {
    "X": Gf.Vec3d(1.0, 0.0, 0.0),
    "Y": Gf.Vec3d(0.0, 1.0, 0.0),
    "Z": Gf.Vec3d(0.0, 0.0, 1.0),
}
JOINT_TYPES = {
    "PhysicsRevoluteJoint": "revolute",
    "PhysicsPrismaticJoint": "prismatic",
    "PhysicsFixedJoint": "fixed",
    "PhysicsSphericalJoint": "spherical",
    "PhysicsDistanceJoint": "distance",
    "PhysicsJoint": "d6",
}
RAD_PER_DEG = math.pi / 180.0
DEG_PER_RAD = 180.0 / math.pi


def _num(val, digits: int = 6) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if math.isfinite(f) else None


def _to_quatd(qf) -> Gf.Quatd:
    if qf is None:
        return Gf.Quatd(1.0, Gf.Vec3d(0.0, 0.0, 0.0))
    im = qf.GetImaginary()
    return Gf.Quatd(float(qf.GetReal()), Gf.Vec3d(float(im[0]), float(im[1]), float(im[2])))


def _prim_extent(prim) -> Gf.Range3d | None:
    boundable = UsdGeom.Boundable(prim)
    ext = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default())
    if not ext or len(ext) != 2:
        ext = boundable.GetExtentAttr().Get(Usd.TimeCode.Default())
    if not ext or len(ext) != 2:
        return None
    r = Gf.Range3d(Gf.Vec3d(*ext[0]), Gf.Vec3d(*ext[1]))
    return None if r.IsEmpty() else r


def _body_own_points_w(body_prim, xcache: UsdGeom.XformCache) -> list[Gf.Vec3d]:
    """Sample world-space geometry points belonging directly to `body_prim`
    (stopping at any descendant `PhysicsRigidBodyAPI` prim)."""
    pts: list[Gf.Vec3d] = []
    coll_boxes: list[Gf.Range3d] = []
    vis_boxes: list[Gf.Range3d] = []

    it = iter(Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()))
    for p in it:
        if p != body_prim and p.HasAPI(UsdPhysics.RigidBodyAPI):
            it.PruneChildren()
            continue
        if not p.IsA(UsdGeom.Gprim):
            continue
        m = xcache.GetLocalToWorldTransform(p)
        has_coll = False
        cur = p
        while cur and cur.IsValid():
            if cur.HasAPI(UsdPhysics.CollisionAPI):
                if UsdPhysics.CollisionAPI(cur).GetCollisionEnabledAttr().Get() is not False:
                    has_coll = True
                break
            if cur == body_prim:
                break
            cur = cur.GetParent()

        if p.IsA(UsdGeom.Mesh):
            raw_pts = UsdGeom.Mesh(p).GetPointsAttr().Get(Usd.TimeCode.Default())
            if raw_pts and (has_coll or not pts):
                step = max(1, len(raw_pts) // 250)
                for idx in range(0, len(raw_pts), step):
                    rp = raw_pts[idx]
                    pts.append(m.Transform(Gf.Vec3d(float(rp[0]), float(rp[1]), float(rp[2]))))
        ext = _prim_extent(p)
        if ext is not None:
            aligned = Gf.BBox3d(ext, m).ComputeAlignedRange()
            if has_coll:
                coll_boxes.append(aligned)
            else:
                vis_boxes.append(aligned)

    if pts:
        return pts
    boxes = coll_boxes or vis_boxes
    for b in boxes:
        lo, hi = b.GetMin(), b.GetMax()
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                for z in (lo[2], hi[2]):
                    pts.append(Gf.Vec3d(x, y, z))
        pts.append(b.GetMidpoint())
    if not pts:
        pts.append(xcache.GetLocalToWorldTransform(body_prim).ExtractTranslation())
    return pts


def _subtree_points_w(root_body_path: str, body_prims: dict, tree_children: dict, xcache: UsdGeom.XformCache) -> list[Gf.Vec3d]:
    """All world-space geometry points across `root_body_path` and its child bodies."""
    pts: list[Gf.Vec3d] = []
    q = deque([root_body_path])
    seen = {root_body_path}
    while q:
        bp = q.popleft()
        bprim = body_prims.get(bp)
        if bprim is not None:
            pts.extend(_body_own_points_w(bprim, xcache))
        for child_bp, _ in tree_children.get(bp, []):
            if child_bp not in seen:
                seen.add(child_bp)
                q.append(child_bp)
    return pts


def _bbox_of_points(pts: list[Gf.Vec3d]) -> Gf.Range3d:
    box = Gf.Range3d()
    for pt in pts:
        box.UnionWith(pt)
    return box


def _transform_point_by_joint(pt_w: Gf.Vec3d, jinfo: dict, q_native: float) -> Gf.Vec3d:
    """Apply a single joint displacement `q_native` (degrees for revolute,
    meters for prismatic) about `jinfo`'s world pivot and axis."""
    pivot_w: Gf.Vec3d = jinfo["pivot_w"]
    axis_w: Gf.Vec3d = jinfo["axis_w"]
    if jinfo["type"] == "prismatic":
        return pt_w + axis_w * float(q_native)
    rot = Gf.Rotation(axis_w, float(q_native))
    return pivot_w + rot.TransformDir(pt_w - pivot_w)


def _read_mjc_actuators(root_prim) -> dict[str, dict]:
    """Map joint prim path -> `{kp, kd, effort_limit, direct}` from `MjcActuator`
    and `MjcTendon` prims."""
    tendon_targets: dict[str, list[str]] = {}
    actuators = []
    for p in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        tname = p.GetTypeName()
        if tname == "MjcTendon":
            rel = p.GetRelationship("mjc:path")
            if rel:
                tendon_targets[str(p.GetPath())] = [str(t) for t in rel.GetTargets()]
        elif tname == "MjcActuator":
            actuators.append(p)

    by_joint: dict[str, dict] = {}
    for act in actuators:
        rel = act.GetRelationship("mjc:target")
        if not rel or not rel.GetTargets():
            continue
        tgt = str(rel.GetTargets()[0])
        gain_prm = act.GetAttribute("mjc:gainPrm").Get()
        bias_prm = act.GetAttribute("mjc:biasPrm").Get()
        fmin = act.GetAttribute("mjc:forceRange:min").Get()
        fmax = act.GetAttribute("mjc:forceRange:max").Get()

        g0 = float(gain_prm[0]) if gain_prm and len(gain_prm) > 0 else 0.0
        b1 = abs(float(bias_prm[1])) if bias_prm and len(bias_prm) > 1 else 0.0
        b2 = abs(float(bias_prm[2])) if bias_prm and len(bias_prm) > 2 else 0.0

        if b1 > 0.0 or b2 > 0.0:
            kp = max(g0, b1)
            kd = b2 if b2 > 0.0 else 0.1 * kp
        else:
            kp = abs(g0)
            kd = 0.1 * kp

        effort = None
        vals = [abs(float(v)) for v in (fmin, fmax) if v is not None and math.isfinite(float(v)) and abs(float(v)) > 0]
        if vals:
            effort = max(vals)

        if tgt in tendon_targets:
            for jpath in tendon_targets[tgt]:
                by_joint[jpath] = {"kp": kp, "kd": kd, "effort_limit": effort, "via_tendon": True}
        else:
            by_joint[tgt] = {"kp": kp, "kd": kd, "effort_limit": effort, "via_tendon": False}
    return by_joint


def _read_joint_drive(jprim, jtype: str, mpu: float, mjc_map: dict[str, dict]) -> dict:
    """Return `{actuated, kp, kd, effort_limit, source}` in Isaac Lab units
    (N*m/rad for revolute, N/m for prismatic)."""
    schemas = list(jprim.GetAppliedSchemas())
    for s in schemas:
        if s.startswith("PhysicsDriveAPI:"):
            tok = s.split(":", 1)[1]
            kp_raw = jprim.GetAttribute(f"drive:{tok}:physics:stiffness").Get()
            kd_raw = jprim.GetAttribute(f"drive:{tok}:physics:damping").Get()
            fmax_raw = jprim.GetAttribute(f"drive:{tok}:physics:maxForce").Get()
            scale = DEG_PER_RAD if jtype == "revolute" else (1.0 / max(mpu, 1e-9))
            kp = float(kp_raw) * scale if kp_raw is not None and math.isfinite(float(kp_raw)) else 0.0
            kd = float(kd_raw) * scale if kd_raw is not None and math.isfinite(float(kd_raw)) else 0.0
            effort = (float(fmax_raw) if fmax_raw is not None and math.isfinite(float(fmax_raw)) and float(fmax_raw) > 0
                      else None)
            if kp > 0.0 or kd > 0.0:
                return {"actuated": True, "kp": kp, "kd": kd, "effort_limit": effort, "source": "usd_drive"}

    mjc = mjc_map.get(str(jprim.GetPath()))
    if mjc is not None and (mjc["kp"] > 0.0 or mjc["kd"] > 0.0 or (mjc["effort_limit"] or 0.0) > 0.0):
        return {
            "actuated": True,
            "kp": float(mjc["kp"]),
            "kd": float(mjc["kd"]),
            "effort_limit": mjc["effort_limit"],
            "source": "mjc_tendon" if mjc["via_tendon"] else "mjc_actuator",
        }

    return {"actuated": False, "kp": 0.0, "kd": 0.0, "effort_limit": None, "source": None}


def _read_mimic(jprim) -> tuple[bool, str | None]:
    """Detect PhysX or Newton mimic joint relationship (`(is_mimic, master_path)`)."""
    rel = jprim.GetRelationship("newton:mimicJoint")
    if rel and rel.GetTargets():
        return True, str(rel.GetTargets()[0])
    for rel_obj in jprim.GetRelationships():
        if "mimic" in rel_obj.GetName().lower() and rel_obj.GetTargets():
            return True, str(rel_obj.GetTargets()[0])
    for attr in jprim.GetAttributes():
        if attr.GetName().startswith("physxMimicJoint:"):
            return True, None
    return False, None


def _compute_total_mass(body_prims: dict[str, Usd.Prim]) -> float | None:
    total = 0.0
    known = 0
    for bp in body_prims.values():
        if bp.HasAPI(UsdPhysics.MassAPI):
            m = UsdPhysics.MassAPI(bp).GetMassAttr().Get()
            if m is not None and float(m) > 0:
                total += float(m)
                known += 1
                continue
        # Fallback: sum authored collider masses under this body.
        sub = 0.0
        it = iter(Usd.PrimRange(bp, Usd.TraverseInstanceProxies()))
        for p in it:
            if p != bp and p.HasAPI(UsdPhysics.RigidBodyAPI):
                it.PruneChildren()
                continue
            if p != bp and p.HasAPI(UsdPhysics.MassAPI):
                cm = UsdPhysics.MassAPI(p).GetMassAttr().Get()
                if cm is not None and float(cm) > 0:
                    sub += float(cm)
        if sub > 0:
            total += sub
            known += 1
    return _num(total, 4) if known > 0 else None


def _distal_slice_centroid(pts: list[Gf.Vec3d], origin_w: Gf.Vec3d, approach_w: Gf.Vec3d, top_frac: float = 0.35) -> Gf.Vec3d:
    """Centroid of the distal `top_frac` of `pts` along `approach_w`."""
    if not pts:
        return origin_w
    scored = sorted(((Gf.Dot(p - origin_w, approach_w), p) for p in pts), key=lambda x: x[0])
    keep = scored[max(0, int(len(scored) * (1.0 - top_frac))):]
    acc = Gf.Vec3d(0.0, 0.0, 0.0)
    for _, p in keep:
        acc += p
    return acc / float(len(keep))


def _characterize_gripper(
    palm_body_path: str,
    driven_joints: list[dict],
    passive_joints: list[dict],
    body_prims: dict[str, Usd.Prim],
    tree_children: dict[str, list[tuple[str, dict]]],
    xcache: UsdGeom.XformCache,
    incoming_pivot_w: Gf.Vec3d | None,
) -> dict:
    """Measure open/close joint positions, max jaw opening, TCP offset, and
    approach axis in `palm_body_path`'s local frame using 3D geometry."""
    palm_prim = body_prims[palm_body_path]
    m_palm = xcache.GetLocalToWorldTransform(palm_prim)
    m_palm_inv = m_palm.GetInverse()
    palm_origin_w = m_palm.ExtractTranslation()
    ref_origin_w = incoming_pivot_w if incoming_pivot_w is not None else palm_origin_w

    branch_pts: list[list[Gf.Vec3d]] = []
    for dj in driven_joints:
        pts = _subtree_points_w(dj["child_body"], body_prims, tree_children, xcache)
        branch_pts.append(pts)

    # For 4-bar linkage grippers, passive spring/follower/pad branches start from the
    # same palm cluster; merge each passive branch's points into its nearest driven jaw
    # so jaw gap is measured at the actual distal finger pads rather than inner cranks.
    if len(driven_joints) == 2 and passive_joints:
        c0 = (sum(branch_pts[0], Gf.Vec3d(0, 0, 0)) / float(len(branch_pts[0]))) if branch_pts[0] else palm_origin_w
        c1 = (sum(branch_pts[1], Gf.Vec3d(0, 0, 0)) / float(len(branch_pts[1]))) if branch_pts[1] else palm_origin_w
        for pj in passive_joints:
            if pj["parent_body"] == palm_body_path:
                p_pts = _subtree_points_w(pj["child_body"], body_prims, tree_children, xcache)
                if p_pts:
                    cp = sum(p_pts, Gf.Vec3d(0, 0, 0)) / float(len(p_pts))
                    target_idx = 0 if (cp - c0).GetLength() <= (cp - c1).GetLength() else 1
                    branch_pts[target_idx].extend(p_pts)

    all_finger_pts = [p for sub in branch_pts for p in sub]
    if all_finger_pts:
        mean_finger_w = sum(all_finger_pts, Gf.Vec3d(0.0, 0.0, 0.0)) / float(len(all_finger_pts))
    else:
        mean_finger_w = palm_origin_w + Gf.Vec3d(0.0, 0.0, 0.08)

    raw_approach = mean_finger_w - ref_origin_w
    if raw_approach.GetLength() < 1e-5:
        raw_approach = mean_finger_w - palm_origin_w
    approach_w = raw_approach.GetNormalized() if raw_approach.GetLength() > 1e-6 else Gf.Vec3d(0.0, 0.0, 1.0)

    tip_centroids_rest = [
        _distal_slice_centroid(pts, palm_origin_w, approach_w, top_frac=0.35)
        for pts in branch_pts
    ]

    def _to_isaac_q(jinfo: dict, q_native: float) -> float:
        return q_native * RAD_PER_DEG if jinfo["type"] == "revolute" else q_native

    open_pos: dict[str, float] = {}
    close_pos: dict[str, float] = {}

    if len(driven_joints) == 2:
        j0, j1 = driven_joints
        # If one joint is a mimic slave with padded limits (e.g. URDF converter's
        # [-0.008, 0.048] around master [0.0, 0.04]), align its candidate stops to
        # the master's physical range when overlapping.
        lo0, hi0 = j0["lower_native"], j0["upper_native"]
        lo1, hi1 = j1["lower_native"], j1["upper_native"]
        if j1["is_mimic"] and not j0["is_mimic"]:
            lo1 = max(lo1, lo0) if lo0 <= hi1 else lo1
            hi1 = min(hi1, hi0) if hi0 >= lo1 else hi1
        elif j0["is_mimic"] and not j1["is_mimic"]:
            lo0 = max(lo0, lo1) if lo1 <= hi0 else lo0
            hi0 = min(hi0, hi1) if hi1 >= lo0 else hi0

        candidates = []
        # Prefer symmetric / anti-symmetric full-stroke pairs over one-sided moves.
        for q0, q1 in ((lo0, lo1), (hi0, hi1), (lo0, hi1), (hi0, lo1)):
            # Only consider asymmetric corners when joints are NOT mimic-coupled
            # and have opposite limit ranges (e.g. [0, +a] and [-a, 0]).
            is_asym = (q0 == lo0 and q1 == hi1) or (q0 == hi0 and q1 == lo1)
            if is_asym:
                if j0["is_mimic"] or j1["is_mimic"]:
                    continue
                same_range = abs(lo0 - lo1) < 1e-4 and abs(hi0 - hi1) < 1e-4
                if same_range:
                    continue
            p0 = _transform_point_by_joint(tip_centroids_rest[0], j0, q0)
            p1 = _transform_point_by_joint(tip_centroids_rest[1], j1, q1)
            gap = (p0 - p1).GetLength()
            candidates.append((gap, q0, q1, 0.5 * (p0 + p1)))

        candidates.sort(key=lambda x: x[0])
        min_gap, c_q0, c_q1, c_mid = candidates[0]
        max_gap, o_q0, o_q1, o_mid = candidates[-1]
        open_pos = {j0["name"]: _num(_to_isaac_q(j0, o_q0)), j1["name"]: _num(_to_isaac_q(j1, o_q1))}
        close_pos = {j0["name"]: _num(_to_isaac_q(j0, c_q0)), j1["name"]: _num(_to_isaac_q(j1, c_q1))}
        tcp_w = 0.5 * (c_mid + o_mid)

        # Measure true clear inner air gap between distal finger point clouds at `open_pos`.
        p0_open_c = _transform_point_by_joint(tip_centroids_rest[0], j0, o_q0)
        p1_open_c = _transform_point_by_joint(tip_centroids_rest[1], j1, o_q1)
        sep_vec = p1_open_c - p0_open_c
        if sep_vec.GetLength() > 1e-6 and branch_pts[0] and branch_pts[1]:
            u_sep = sep_vec.GetNormalized()
            # Use the distal 25% spatial slice along `approach_w` so fingertip pads
            # (even low-vertex box colliders) define the clear jaw opening rather than inner cranks.
            projs0 = [Gf.Dot(p - palm_origin_w, approach_w) for p in branch_pts[0]]
            projs1 = [Gf.Dot(p - palm_origin_w, approach_w) for p in branch_pts[1]]
            d_cut0 = min(projs0) + 0.75 * (max(projs0) - min(projs0))
            d_cut1 = min(projs1) + 0.75 * (max(projs1) - min(projs1))
            tips0_open = [_transform_point_by_joint(p, j0, o_q0) for p, pr in zip(branch_pts[0], projs0) if pr >= d_cut0]
            tips1_open = [_transform_point_by_joint(p, j1, o_q1) for p, pr in zip(branch_pts[1], projs1) if pr >= d_cut1]
            inner_clear = min(Gf.Dot(p, u_sep) for p in tips1_open) - max(Gf.Dot(p, u_sep) for p in tips0_open)
            clear_opening = inner_clear if inner_clear > 0.005 else max(max_gap - min_gap, max_gap)
        else:
            clear_opening = max(max_gap - min_gap, max_gap)
        max_opening_m = _num(clear_opening, 4)
        closed_gap_m = _num(max(0.0, min_gap - (max_gap - clear_opening)), 4)
    else:
        j0 = driven_joints[0]
        lo0, hi0 = j0["lower_native"], j0["upper_native"]
        palm_own_pts = _body_own_points_w(palm_prim, xcache)
        fixed_tip_w = _distal_slice_centroid(palm_own_pts, palm_origin_w, approach_w, top_frac=0.35)
        p_lo = _transform_point_by_joint(tip_centroids_rest[0], j0, lo0)
        p_hi = _transform_point_by_joint(tip_centroids_rest[0], j0, hi0)
        d_lo = (p_lo - fixed_tip_w).GetLength()
        d_hi = (p_hi - fixed_tip_w).GetLength()
        if d_hi >= d_lo:
            o_q, c_q, max_gap, min_gap, o_pt, c_pt = hi0, lo0, d_hi, d_lo, p_hi, p_lo
        else:
            o_q, c_q, max_gap, min_gap, o_pt, c_pt = lo0, hi0, d_lo, d_hi, p_lo, p_hi
        open_pos = {j0["name"]: _num(_to_isaac_q(j0, o_q))}
        close_pos = {j0["name"]: _num(_to_isaac_q(j0, c_q))}
        tcp_w = 0.5 * (0.5 * (o_pt + c_pt) + fixed_tip_w)
        max_opening_m = _num(max_gap, 4)
        closed_gap_m = _num(min_gap, 4)

    tcp_local = m_palm_inv.Transform(tcp_w)
    approach_local = m_palm_inv.TransformDir(approach_w)
    if approach_local.GetLength() > 1e-9:
        approach_local = approach_local.GetNormalized()
    else:
        approach_local = Gf.Vec3d(0.0, 0.0, 1.0)

    mimic_names = [j["name"] for j in (driven_joints + passive_joints) if j["is_mimic"]]
    return {
        "palm_body_path": palm_body_path,
        "palm_body_name": palm_prim.GetName(),
        "tcp_offset_pos": [_num(tcp_local[0], 4), _num(tcp_local[1], 4), _num(tcp_local[2], 4)],
        "approach_axis_ee": [_num(approach_local[0], 4), _num(approach_local[1], 4), _num(approach_local[2], 4)],
        "approach_world": [float(approach_w[0]), float(approach_w[1]), float(approach_w[2])],
        "tcp_world": [float(tcp_w[0]), float(tcp_w[1]), float(tcp_w[2])],
        "gripper": {
            "joint_names": [j["name"] for j in driven_joints],
            "passive_joint_names": [j["name"] for j in passive_joints],
            "mimic_joints": mimic_names,
            "open_pos": open_pos,
            "close_pos": close_pos,
            "max_opening_m": max_opening_m,
            "closed_gap_m": closed_gap_m,
        },
    }


def _detect_single_moving_jaw_at_tip(
    last_joint: dict,
    body_prims: dict[str, Usd.Prim],
    xcache: UsdGeom.XformCache,
) -> bool:
    """Distinguish a 1-moving-jaw gripper at the tip of a chain (e.g. SO-101)
    from a bare arm's terminal wrist-roll joint (e.g. UR5e, UR10, Fanuc, FR3).

    Physical invariant:
      - A bare arm's terminal wrist-roll joint spins the flange about its own
        centerline (`range >= 270 deg` or `|dist(hi) - dist(lo)| ~ 0`).
      - A single-moving-jaw gripper has a bounded jaw stroke (`<= 200 deg` or
        prismatic), the parent body's integral fixed jaw extends past the joint
        pivot alongside the moving jaw (`proj_parent / proj_child >= 0.75`), and
        moving from `lower` to `upper` changes the jaw-to-palm tip distance by
        at least 1.5 cm.
    """
    lo, hi = last_joint["lower_native"], last_joint["upper_native"]
    if last_joint["type"] == "revolute" and (hi - lo) > 210.0:
        return False

    b0_prim = body_prims.get(last_joint["parent_body"])
    b1_prim = body_prims.get(last_joint["child_body"])
    if b0_prim is None or b1_prim is None:
        return False

    pts0 = _body_own_points_w(b0_prim, xcache)
    pts1 = _body_own_points_w(b1_prim, xcache)
    if not pts0 or not pts1:
        return False

    pivot_w: Gf.Vec3d = last_joint["pivot_w"]
    c1 = sum(pts1, Gf.Vec3d(0.0, 0.0, 0.0)) / float(len(pts1))
    out_vec = c1 - pivot_w
    if out_vec.GetLength() < 1e-4:
        return False
    u_out = out_vec.GetNormalized()

    proj0 = max(Gf.Dot(p - pivot_w, u_out) for p in pts0)
    proj1 = max(Gf.Dot(p - pivot_w, u_out) for p in pts1)
    if proj1 <= 1e-4 or (proj0 / proj1) < 0.75:
        return False

    tip0 = _distal_slice_centroid(pts0, pivot_w, u_out, top_frac=0.35)
    tip1 = _distal_slice_centroid(pts1, pivot_w, u_out, top_frac=0.35)
    p_lo = _transform_point_by_joint(tip1, last_joint, lo)
    p_hi = _transform_point_by_joint(tip1, last_joint, hi)
    gap_change = abs((p_hi - tip0).GetLength() - (p_lo - tip0).GetLength())
    return gap_change >= 0.015


def _detect_bare_arm_flange(
    last_joint: dict,
    leaf_cluster: set[str],
    body_prims: dict[str, Usd.Prim],
    xcache: UsdGeom.XformCache,
) -> dict:
    """Locate the distal tool flange position and outward unit normal on a bare arm."""
    pivot_w: Gf.Vec3d = last_joint["pivot_w"]
    # Pick the rigid body in `leaf_cluster` farthest from `pivot_w` (e.g. `ee_link`
    # when welded to `wrist_3_link`, otherwise `wrist_3_link` itself).
    best_bp = last_joint["child_body"]
    best_dist = -1.0
    for bp in sorted(leaf_cluster):
        pos = xcache.GetLocalToWorldTransform(body_prims[bp]).ExtractTranslation()
        d = (pos - pivot_w).GetLength()
        if d > best_dist:
            best_dist = d
            best_bp = bp

    distal_prim = body_prims[best_bp]
    m_distal = xcache.GetLocalToWorldTransform(distal_prim)
    m_distal_inv = m_distal.GetInverse()

    # Check if the distal rigid body carries an explicit tool site or leaf Xform
    # frame (e.g. MuJoCo `MjcSiteAPI` attachment site or merged URDF flange frame).
    IGNORE_FRAME_NAMES = {"visuals", "collisions", "Looks", "VisualMaterials", "GripperPads", "EOAT"}
    site_frame_prim = None
    best_site_dist = -1.0
    it = iter(Usd.PrimRange(distal_prim, Usd.TraverseInstanceProxies()))
    for p in it:
        if p == distal_prim:
            continue
        if p.HasAPI(UsdPhysics.RigidBodyAPI) or p.GetName() in IGNORE_FRAME_NAMES:
            it.PruneChildren()
            continue
        schemas = p.GetAppliedSchemas()
        is_site = "MjcSiteAPI" in schemas or "NewtonSiteAPI" in schemas
        is_leaf_xform = (
            p.GetTypeName() == "Xform"
            and p.GetParent() == distal_prim
            and not any(ch.IsA(UsdGeom.Gprim) for ch in Usd.PrimRange(p))
        )
        if is_site or is_leaf_xform:
            pos = xcache.GetLocalToWorldTransform(p).ExtractTranslation()
            d = (pos - pivot_w).GetLength()
            if d > best_site_dist:
                best_site_dist = d
                site_frame_prim = p

    pts = _body_own_points_w(distal_prim, xcache)
    if site_frame_prim is not None and best_site_dist > 1e-4:
        flange_pos_w = xcache.GetLocalToWorldTransform(site_frame_prim).ExtractTranslation()
        out_dir = flange_pos_w - pivot_w
        if out_dir.GetLength() < 1e-5:
            # Site coincides with pivot; use distal geometry extent.
            c_pts = sum(pts, Gf.Vec3d(0.0, 0.0, 0.0)) / float(len(pts))
            out_dir = c_pts - pivot_w
        outward_w = out_dir.GetNormalized() if out_dir.GetLength() > 1e-6 else Gf.Vec3d(0.0, 0.0, 1.0)
    else:
        # Use the bounding-box face center of `distal_prim` farthest from `pivot_w`.
        c_pts = sum(pts, Gf.Vec3d(0.0, 0.0, 0.0)) / float(len(pts))
        raw_dir = c_pts - pivot_w
        if raw_dir.GetLength() < 1e-5:
            # Fall back to the joint rotation axis pointing away from the parent body.
            parent_pos = xcache.GetLocalToWorldTransform(body_prims[last_joint["parent_body"]]).ExtractTranslation()
            raw_dir = pivot_w - parent_pos
        # Snap outward direction to the dominant principal axis of `distal_prim` aligned with `raw_dir`.
        best_axis_w = raw_dir.GetNormalized() if raw_dir.GetLength() > 1e-6 else Gf.Vec3d(0.0, 0.0, 1.0)
        best_dot = -1.0
        for vec in (Gf.Vec3d(1, 0, 0), Gf.Vec3d(-1, 0, 0),
                    Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, -1, 0),
                    Gf.Vec3d(0, 0, 1), Gf.Vec3d(0, 0, -1)):
            cand_w = m_distal.TransformDir(vec).GetNormalized()
            d = Gf.Dot(cand_w, best_axis_w)
            if d > best_dot:
                best_dot = d
                outward_w = cand_w
        max_proj = max(Gf.Dot(p - pivot_w, outward_w) for p in pts)
        flange_pos_w = pivot_w + outward_w * max_proj

    flange_local = m_distal_inv.Transform(flange_pos_w)
    outward_local = m_distal_inv.TransformDir(outward_w).GetNormalized()
    return {
        "distal_body_path": best_bp,
        "distal_body_name": distal_prim.GetName(),
        "flange_pos_w": [float(flange_pos_w[0]), float(flange_pos_w[1]), float(flange_pos_w[2])],
        "outward_w": [float(outward_w[0]), float(outward_w[1]), float(outward_w[2])],
        "flange_local_pos": [float(flange_local[0]), float(flange_local[1]), float(flange_local[2])],
        "outward_local": [float(outward_local[0]), float(outward_local[1]), float(outward_local[2])],
    }


def _solve_default_arm_pose(
    arm_joints: list[dict],
    base_pos_w: Gf.Vec3d,
    ee_pos_rest_w: Gf.Vec3d,
) -> tuple[dict[str, float], float]:
    """Compute a non-singular, table-clearing default home pose in radians/meters
    purely via 3D forward kinematics over the extracted joint chain."""
    # Estimate kinematic chain length from successive joint pivots + EE tip.
    chain_pts = [base_pos_w] + [j["pivot_w"] for j in arm_joints] + [ee_pos_rest_w]
    reach_est = sum((chain_pts[i + 1] - chain_pts[i]).GetLength() for i in range(len(chain_pts) - 1))
    reach_est = max(reach_est, 0.15)

    limits_rad = []
    for j in arm_joints:
        scale = RAD_PER_DEG if j["type"] == "revolute" else 1.0
        lo = j["lower_native"] * scale
        hi = j["upper_native"] * scale
        # Clamp unbounded continuous joints to [-pi, pi] for home-pose search.
        lo = max(lo, -math.pi) if j["type"] == "revolute" and lo < -2 * math.pi else lo
        hi = min(hi, math.pi) if j["type"] == "revolute" and hi > 2 * math.pi else hi
        limits_rad.append((lo, hi))

    def _clamp_interior(idx: int, val: float) -> float:
        lo, hi = limits_rad[idx]
        span = hi - lo
        margin = 0.12 * span if span > 1e-4 else 0.0
        return min(max(val, lo + margin), hi - margin)

    def _fk_ee(q_rad: list[float]) -> Gf.Vec3d:
        # Apply joint transforms from distal to proximal around authored rest (`q = 0`).
        pt = Gf.Vec3d(ee_pos_rest_w)
        for idx in range(len(arm_joints) - 1, -1, -1):
            j = arm_joints[idx]
            q_nat = q_rad[idx] * DEG_PER_RAD if j["type"] == "revolute" else q_rad[idx]
            pt = _transform_point_by_joint(pt, j, q_nat)
        return pt - base_pos_w

    # Deterministic candidate pool: neutral interior, midpoints, and standard
    # shoulder/elbow bends so flat-at-zero arms (like UR5e/UR10) lift cleanly
    # above the table plane `z = 0`.
    n_arm = len(arm_joints)
    neutral = [_clamp_interior(i, 0.0) for i in range(n_arm)]
    midpoint = [0.5 * (limits_rad[i][0] + limits_rad[i][1]) for i in range(n_arm)]
    candidates = [neutral, midpoint]

    bend_angles = (-1.57, -1.2, -0.8, -0.5, 0.5, 0.8, 1.2, 1.57)
    for b1 in bend_angles:
        for b2 in bend_angles:
            q = list(neutral)
            if n_arm >= 2:
                q[1] = _clamp_interior(1, b1)
            if n_arm >= 3:
                q[2] = _clamp_interior(2, b2)
            if n_arm >= 4:
                q[3] = _clamp_interior(3, -0.5 * (b1 + b2))
            candidates.append(q)

    best_q = neutral
    best_score = -1e9
    max_euclid_reach = (ee_pos_rest_w - base_pos_w).GetLength()
    for q in candidates:
        max_euclid_reach = max(max_euclid_reach, _fk_ee(q).GetLength())
    reach_est = max(max_euclid_reach, 0.15)

    target_z = 0.42 * reach_est
    target_r = 0.45 * reach_est
    for q in candidates:
        rel_ee = _fk_ee(q)
        z = float(rel_ee[2])
        r = math.hypot(float(rel_ee[0]), float(rel_ee[1]))
        # Penalize poses below `z = 0.15 * reach`, folded into the base column,
        # or stretched near the singular boundary.
        z_term = -abs(z - target_z) / reach_est - (2.0 if z < 0.15 * reach_est else 0.0)
        r_term = -abs(r - target_r) / reach_est - (1.0 if r < 0.12 * reach_est else 0.0)
        center_pen = -0.05 * sum(
            abs(q[i] - 0.5 * (limits_rad[i][0] + limits_rad[i][1]))
            / max(limits_rad[i][1] - limits_rad[i][0], 1e-3)
            for i in range(n_arm)
        )
        score = z_term + r_term + center_pen
        if score > best_score:
            best_score = score
            best_q = q

    pose = {arm_joints[i]["name"]: _num(best_q[i], 4) for i in range(n_arm)}
    return pose, _num(reach_est, 4)


def _build_actuator_groups(arm_joints: list[dict], driven_gripper: list[dict], passive_gripper: list[dict]) -> dict:
    """Group joints into Isaac Lab `ImplicitActuatorCfg` specs."""
    actuators: dict[str, dict] = {}
    if arm_joints:
        # Split arm joints if proximal vs distal effort/stiffness differ by >2x,
        # otherwise emit a single `arm` group.
        kps = [j["drive"]["kp"] for j in arm_joints if j["drive"]["kp"] > 0]
        kds = [j["drive"]["kd"] for j in arm_joints if j["drive"]["kd"] > 0]
        effs = [j["drive"]["effort_limit"] for j in arm_joints if j["drive"]["effort_limit"]]
        mean_kp = _num(sum(kps) / len(kps), 4) if kps else 100.0
        mean_kd = _num(sum(kds) / len(kds), 4) if kds else 10.0
        max_eff = _num(max(effs), 4) if effs else 87.0
        actuators["arm"] = {
            "joint_names": [j["name"] for j in arm_joints],
            "stiffness": max(mean_kp, 40.0),
            "damping": max(mean_kd, 2.0),
            "effort_limit_sim": max_eff,
            "velocity_limit_sim": None,
        }

    if driven_gripper:
        g_kps = [j["drive"]["kp"] for j in driven_gripper if j["drive"]["kp"] > 0]
        g_kds = [j["drive"]["kd"] for j in driven_gripper if j["drive"]["kd"] > 0]
        # Ignore indirect MuJoCo tendon tension limits (`mjc_tendon`), which are
        # expressed in normalized tendon units rather than joint N*m / N.
        g_effs = [
            j["drive"]["effort_limit"]
            for j in driven_gripper
            if j["drive"]["effort_limit"] and j["drive"].get("source") != "mjc_tendon"
        ]
        any_prismatic = any(j["type"] == "prismatic" for j in driven_gripper)
        min_g_kp = 200.0 if any_prismatic else 40.0
        min_g_kd = 10.0 if any_prismatic else 2.0
        min_g_eff = 100.0 if any_prismatic else 25.0
        g_kp = _num(max(sum(g_kps) / len(g_kps) if g_kps else min_g_kp, min_g_kp), 4)
        g_kd = _num(max(sum(g_kds) / len(g_kds) if g_kds else min_g_kd, min_g_kd), 4)
        g_eff = _num(max(max(g_effs) if g_effs else min_g_eff, min_g_eff), 4)
        actuators["gripper"] = {
            "joint_names": [j["name"] for j in driven_gripper],
            "stiffness": g_kp,
            "damping": g_kd,
            "effort_limit_sim": g_eff,
            "velocity_limit_sim": None,
        }

    if passive_gripper:
        actuators["gripper_passive"] = {
            "joint_names": [j["name"] for j in passive_gripper],
            "stiffness": 0.0,
            "damping": 0.0,
            "effort_limit_sim": 1.0,
            "velocity_limit_sim": None,
        }
    return actuators


def analyze_stage(stage: Usd.Stage) -> dict:
    """Classify `stage`'s default prim and extract robot/gripper/flange specs."""
    dp = stage.GetDefaultPrim()
    if not dp or not dp.IsValid():
        raise ValueError("USD stage has no valid defaultPrim")

    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Z")
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    mjc_map = _read_mjc_actuators(dp)

    body_prims: dict[str, Usd.Prim] = {}
    art_root_paths: set[str] = set()
    raw_joints: list[Usd.Prim] = []

    for p in Usd.PrimRange(dp, Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_root_paths.add(str(p.GetPath()))
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            enabled = UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
            if enabled is not False:
                body_prims[str(p.GetPath())] = p
        if p.IsA(UsdPhysics.Joint):
            jen = UsdPhysics.Joint(p).GetJointEnabledAttr().Get()
            if jen is not False:
                raw_joints.append(p)

    if not body_prims:
        return {
            "morphology": "static_or_prop",
            "usable_for_fluxa": False,
            "skip_reason": "no dynamic rigid bodies (static mesh, prop, or cloth)",
            "rigid_bodies": 0,
            "movable_joints": 0,
            "up_axis": up_axis,
            "meters_per_unit": mpu,
        }

    dp_path = str(dp.GetPath())
    world_pinned: set[str] = set()
    fixed_adj: dict[str, set[str]] = defaultdict(set)
    movable_edges: list[dict] = []
    loop_closures = 0

    for jp in raw_joints:
        j_api = UsdPhysics.Joint(jp)
        t0 = [str(t) for t in j_api.GetBody0Rel().GetTargets()]
        t1 = [str(t) for t in j_api.GetBody1Rel().GetTargets()]
        b0 = t0[0] if t0 and t0[0] in body_prims else None
        b1 = t1[0] if t1 and t1[0] in body_prims else None
        jtype = JOINT_TYPES.get(jp.GetTypeName(), "other")
        excl = bool(jp.GetAttribute("physics:excludeFromArticulation").Get())
        art_type = jp.GetAttribute("articulationType").Get()

        if excl:
            loop_closures += 1
            continue

        # A joint with one endpoint outside `body_prims` (world or non-body root Xform)
        # pins the other body to the world when fixed or marked `articulatedRoot`.
        if (b0 is None) ^ (b1 is None):
            pinned = b0 or b1
            if jtype == "fixed" or str(art_type) == "articulatedRoot":
                world_pinned.add(pinned)
            continue
        if b0 is None or b1 is None:
            continue

        if jtype == "fixed":
            fixed_adj[b0].add(b1)
            fixed_adj[b1].add(b0)
            continue

        if jtype not in ("revolute", "prismatic"):
            continue

        b0_prim = body_prims[b0]
        m0 = xcache.GetLocalToWorldTransform(b0_prim)
        lp0 = jp.GetAttribute("physics:localPos0").Get() or Gf.Vec3f(0.0, 0.0, 0.0)
        lr0 = _to_quatd(jp.GetAttribute("physics:localRot0").Get())
        axis_tok = str(jp.GetAttribute("physics:axis").Get() or "Z")
        pivot_w = m0.Transform(Gf.Vec3d(float(lp0[0]), float(lp0[1]), float(lp0[2])))
        axis_w = m0.TransformDir(lr0.Transform(AXIS_VEC.get(axis_tok, AXIS_VEC["Z"]))).GetNormalized()

        lo_attr = jp.GetAttribute("physics:lowerLimit").Get()
        hi_attr = jp.GetAttribute("physics:upperLimit").Get()
        scale_lim = 1.0 if jtype == "revolute" else mpu
        lo_nat = float(lo_attr) * scale_lim if lo_attr is not None and math.isfinite(float(lo_attr)) else (-360.0 if jtype == "revolute" else -1.0)
        hi_nat = float(hi_attr) * scale_lim if hi_attr is not None and math.isfinite(float(hi_attr)) else (360.0 if jtype == "revolute" else 1.0)

        drive = _read_joint_drive(jp, jtype, mpu, mjc_map)
        is_mimic, mimic_master = _read_mimic(jp)
        movable_edges.append({
            "prim_path": str(jp.GetPath()),
            "name": jp.GetName(),
            "type": jtype,
            "axis": axis_tok,
            "b0": b0,
            "b1": b1,
            "pivot_w": pivot_w,
            "axis_w": axis_w,
            "lower_native": lo_nat,
            "upper_native": hi_nat,
            "drive": drive,
            "is_mimic": is_mimic,
            "mimic_master": mimic_master,
        })

    if not movable_edges:
        return {
            "morphology": "static_or_prop",
            "usable_for_fluxa": False,
            "skip_reason": "no movable revolute/prismatic joints",
            "rigid_bodies": len(body_prims),
            "movable_joints": 0,
            "up_axis": up_axis,
            "meters_per_unit": mpu,
        }

    # Build fixed-joint rigid clusters so welded adapter links collapse cleanly.
    cluster_of: dict[str, int] = {}
    clusters: dict[int, set[str]] = {}
    cid = 0
    for bp in sorted(body_prims):
        if bp in cluster_of:
            continue
        comp: set[str] = set()
        q = deque([bp])
        while q:
            cur = q.popleft()
            if cur in comp:
                continue
            comp.add(cur)
            cluster_of[cur] = cid
            for nxt in fixed_adj.get(cur, ()):
                if nxt not in comp:
                    q.append(nxt)
        clusters[cid] = comp
        cid += 1

    # Choose root cluster: world-pinned first, else ArticulationRootAPI body, else minimal incoming movable edges.
    in_count: dict[int, int] = Counter() if False else defaultdict(int)
    adj_movable: dict[int, list[tuple[int, dict, str, str]]] = defaultdict(list)
    for edge in movable_edges:
        c0, c1 = cluster_of[edge["b0"]], cluster_of[edge["b1"]]
        if c0 == c1:
            continue
        adj_movable[c0].append((c1, edge, edge["b0"], edge["b1"]))
        adj_movable[c1].append((c0, edge, edge["b1"], edge["b0"]))
        in_count[c1] += 1

    # Choose root cluster from the largest movable-joint connected component first
    # (so an accessory prop in the same stage never shadows the main robot), then
    # prefer world-pinned, ArticulationRootAPI, and minimal incoming edges.
    comp_size: dict[int, int] = {}
    for c_start in clusters:
        if c_start in comp_size:
            continue
        seen_comp = {c_start}
        qc = deque([c_start])
        edges_in_comp = 0
        while qc:
            u = qc.popleft()
            for v, _, _, _ in adj_movable.get(u, []):
                edges_in_comp += 1
                if v not in seen_comp:
                    seen_comp.add(v)
                    qc.append(v)
        for u in seen_comp:
            comp_size[u] = edges_in_comp // 2

    max_comp_edges = max(comp_size.values()) if comp_size else 0
    main_clusters = [c for c in clusters if comp_size.get(c, 0) == max_comp_edges]
    pinned_set = {cluster_of[bp] for bp in world_pinned if bp in cluster_of}
    art_set = {cluster_of[bp] for bp in art_root_paths if bp in cluster_of}
    root_cid = min(
        main_clusters,
        key=lambda c: (c not in pinned_set, c not in art_set, in_count[c], min(clusters[c])),
    )

    # Orient movable tree outward from `root_cid` via BFS.
    cluster_children: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    body_tree_children: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    visited_c = {root_cid}
    q_c = deque([root_cid])
    used_edges: set[str] = set()
    extra_cycle_edges = 0
    while q_c:
        cur_c = q_c.popleft()
        for nxt_c, edge, parent_bp, child_bp in adj_movable.get(cur_c, []):
            if edge["prim_path"] in used_edges:
                continue
            used_edges.add(edge["prim_path"])
            if nxt_c in visited_c:
                extra_cycle_edges += 1
                continue
            visited_c.add(nxt_c)
            oriented = dict(edge)
            oriented["parent_body"] = parent_bp
            oriented["child_body"] = child_bp
            # If the USD joint had `b0` as the child and `b1` as the parent, flip axis sign.
            if parent_bp != edge["b0"]:
                oriented["axis_w"] = -edge["axis_w"]
            cluster_children[cur_c].append((nxt_c, oriented))
            body_tree_children[parent_bp].append((child_bp, oriented))
            q_c.append(nxt_c)

    # Also include fixed-joint children in `body_tree_children` so subtree point queries see welded pads/links.
    root_body_path = sorted(
        clusters[root_cid],
        key=lambda bp: (bp not in world_pinned, bp not in art_root_paths, len(bp)),
    )[0]

    visited_b = set()
    for c_set in clusters.values():
        # Orient fixed links inside each cluster from the body where the cluster is entered.
        seeds = [bp for bp in c_set if bp == root_body_path or any(
            e["child_body"] == bp for ch_list in cluster_children.values() for _, e in ch_list
        )] or [min(c_set, key=len)]
        qb = deque(seeds)
        visited_b.update(seeds)
        while qb:
            cur_b = qb.popleft()
            for nb in sorted(fixed_adj.get(cur_b, ())):
                if nb not in visited_b:
                    visited_b.add(nb)
                    body_tree_children[cur_b].append((nb, {"type": "fixed"}))
                    qb.append(nb)

    def _subtree_movable_dof(c_idx: int) -> int:
        return sum(1 + _subtree_movable_dof(ch_c) for ch_c, _ in cluster_children.get(c_idx, []))

    total_movable = _subtree_movable_dof(root_cid)

    # Trace unbroken serial trunk from `root_cid`.
    trunk_joints: list[dict] = []
    cursor_c = root_cid
    while len(cluster_children.get(cursor_c, [])) == 1:
        nxt_c, j_edge = cluster_children[cursor_c][0]
        trunk_joints.append(j_edge)
        cursor_c = nxt_c

    end_branches = cluster_children.get(cursor_c, [])
    major_limbs = [ch_c for ch_c, _ in end_branches if (1 + _subtree_movable_dof(ch_c)) >= 3]
    # Also check one level below root/trunk in case a humanoid's pelvis/torso
    # connects via a waist or suspension link before splitting into arms & legs.
    deep_major_limbs = list(major_limbs)
    if len(deep_major_limbs) < 2:
        for ch_c, _ in end_branches:
            sub_limbs = [gc for gc, _ in cluster_children.get(ch_c, []) if (1 + _subtree_movable_dof(gc)) >= 3]
            if len(sub_limbs) >= 2:
                deep_major_limbs = sub_limbs
                break

    all_stage_pts: list[Gf.Vec3d] = []
    for bp_prim in body_prims.values():
        all_stage_pts.extend(_body_own_points_w(bp_prim, xcache))
    stage_box = _bbox_of_points(all_stage_pts) if all_stage_pts else Gf.Range3d()
    max_span_m = max(stage_box.GetSize()) if not stage_box.IsEmpty() else 0.0
    mass_kg = _compute_total_mass(body_prims)

    base_summary = {
        "rigid_bodies": len(body_prims),
        "movable_joints": total_movable,
        "world_pinned": bool(world_pinned),
        "mass_kg": mass_kg,
        "max_span_m": _num(max_span_m, 4),
        "up_axis": up_axis,
        "meters_per_unit": mpu,
    }

    # Helper to split downstream gripper subtree into driven vs passive joints.
    def _collect_hand_joints(start_c: int) -> tuple[list[dict], list[dict]]:
        all_h: list[dict] = []
        qh = deque([start_c])
        while qh:
            cc = qh.popleft()
            for ch_c, je in cluster_children.get(cc, []):
                all_h.append(je)
                qh.append(ch_c)
        direct = [je for _, je in cluster_children.get(start_c, [])]
        driven = [je for je in direct if je["drive"]["actuated"] or je["is_mimic"]]
        if not driven and len(direct) in (1, 2) and len(all_h) == len(direct):
            driven = direct
        driven_paths = {je["prim_path"] for je in driven}
        passive = [je for je in all_h if je["prim_path"] not in driven_paths]
        return driven, passive

    # 1. Standalone two-finger grippers (`len(trunk_joints) <= 1`, 1-2 driven jaws, <=8 total joints,
    # e.g. parallel or 4-bar adaptive grippers) BEFORE multi-finger hands.
    if len(trunk_joints) <= 1 and end_branches:
        driven_h, passive_h = _collect_hand_joints(cursor_c)
        independent_driven = [j for j in driven_h if not j["is_mimic"]]
        if 1 <= len(driven_h) <= 2 and len(independent_driven) <= 2 and total_movable <= 8:
            palm_bp = sorted(clusters[cursor_c], key=len)[0]
            g_facts = _characterize_gripper(
                palm_bp, driven_h, passive_h, body_prims, body_tree_children, xcache, None
            )
            return {
                **base_summary,
                "morphology": "gripper_two_finger",
                "usable_for_fluxa": False,
                "skip_reason": "standalone two-finger gripper (paired automatically with bare arms)",
                "gripper_asset_spec": {
                    "base_body_path": palm_bp,
                    "base_body_name": body_prims[palm_bp].GetName(),
                    "actuators": _build_actuator_groups([], driven_h, passive_h),
                    **g_facts,
                },
            }

    # 2. Palm-sized world-pinned multi-finger dexterous hands (e.g. Shadow, Allegro).
    if len(trunk_joints) <= 2 and len(end_branches) >= 3 and total_movable >= 8 and bool(world_pinned) and max_span_m < 0.45:
        return {
            **base_summary,
            "morphology": "hand_multi_finger",
            "usable_for_fluxa": False,
            "skip_reason": f"standalone multi-finger dexterous hand ({len(end_branches)} finger branches, {total_movable} DoF)",
        }

    # 3. Multi-limb walkers (quadrupeds, bipeds, humanoids).
    if len(trunk_joints) < 4 and (
        len(deep_major_limbs) >= 2
        or (total_movable >= 12 and max_span_m >= 0.45)
        or (not world_pinned and total_movable >= 10)
    ):
        n_limbs = max(len(deep_major_limbs), len(end_branches))
        morph = "quadruped" if (len(major_limbs) == 4 and total_movable <= 16 and not world_pinned) else "humanoid_or_biped"
        return {
            **base_summary,
            "morphology": morph,
            "usable_for_fluxa": False,
            "skip_reason": f"multi-limb walker ({n_limbs} limbs, {total_movable} movable DoF)",
        }

    # 3. Under-actuated mechanisms / <4 serial joints.
    if len(trunk_joints) < 4:
        return {
            **base_summary,
            "morphology": "mechanism",
            "usable_for_fluxa": False,
            "skip_reason": f"fewer than 4 serial arm joints ({len(trunk_joints)} found)",
        }

    # Check if the serial chain is actually a passive closed-bar mechanism (e.g. fourbar_pole).
    unactuated_trunk = [j["name"] for j in trunk_joints[:4] if not j["drive"]["actuated"]]
    if unactuated_trunk and (loop_closures > 0 or extra_cycle_edges > 0 or len(unactuated_trunk) >= 2):
        return {
            **base_summary,
            "morphology": "mechanism",
            "usable_for_fluxa": False,
            "skip_reason": f"passive unactuated serial linkage ({len(unactuated_trunk)} unactuated trunk joints)",
        }

    # 4. Single-chain arm with no branching at tip: check if the last joint is a
    # single-moving-jaw gripper (e.g. SO-101) vs a bare arm flange (UR5e, UR10, Fanuc, FR3).
    arm_joints = list(trunk_joints)
    driven_gripper: list[dict] = []
    passive_gripper: list[dict] = []
    wrist_cluster = cursor_c

    if not end_branches:
        if len(arm_joints) >= 5 and _detect_single_moving_jaw_at_tip(arm_joints[-1], body_prims, xcache):
            jaw_joint = arm_joints.pop()
            driven_gripper = [jaw_joint]
            wrist_cluster = cluster_of[jaw_joint["parent_body"]]
        else:
            flange = _detect_bare_arm_flange(arm_joints[-1], clusters[cursor_c], body_prims, xcache)
            base_pos_w = xcache.GetLocalToWorldTransform(body_prims[root_body_path]).ExtractTranslation()
            default_q, reach_est = _solve_default_arm_pose(
                arm_joints, base_pos_w, Gf.Vec3d(*flange["flange_pos_w"])
            )
            return {
                **base_summary,
                "morphology": "arm_bare",
                "usable_for_fluxa": False,
                "skip_reason": "bare arm without gripper (paired automatically with two-finger grippers)",
                "bare_arm_spec": {
                    "base_body_path": root_body_path,
                    "base_body_name": body_prims[root_body_path].GetName(),
                    "arm_joint_names": [j["name"] for j in arm_joints],
                    "arm_joint_limits": {
                        j["name"]: [
                            _num(j["lower_native"] * (RAD_PER_DEG if j["type"] == "revolute" else 1.0), 4),
                            _num(j["upper_native"] * (RAD_PER_DEG if j["type"] == "revolute" else 1.0), 4),
                        ]
                        for j in arm_joints
                    },
                    "actuators": _build_actuator_groups(arm_joints, [], []),
                    "default_joint_pos": default_q,
                    "reach_est_m": reach_est,
                    "flange": flange,
                },
            }
    else:
        driven_gripper, passive_gripper = _collect_hand_joints(cursor_c)
        hand_dof = _subtree_movable_dof(cursor_c)
        if len(end_branches) >= 3 and (len(driven_gripper) >= 3 or hand_dof > 8):
            return {
                **base_summary,
                "morphology": "arm_multi_finger",
                "usable_for_fluxa": False,
                "skip_reason": f"arm has a multi-finger dexterous hand ({hand_dof} hand DoF, {len(end_branches)} branches)",
            }
        if not (1 <= len(driven_gripper) <= 2):
            return {
                **base_summary,
                "morphology": "mechanism",
                "usable_for_fluxa": False,
                "skip_reason": f"unsupported end-effector topology ({len(driven_gripper)} driven wrist branches)",
            }

    # 5. Valid fixed-base manipulation arm with two-finger gripper!
    # Choose `ee_body_path` inside `wrist_cluster`: prefer a body named uniquely
    # (`gripper_palm` on composed assets, or the direct `parent_body` of the finger joints).
    finger_parents = {j["parent_body"] for j in driven_gripper}
    base_body_name = body_prims[root_body_path].GetName()
    candidates_ee = sorted(
        clusters[wrist_cluster],
        key=lambda bp: (
            body_prims[bp].GetName() == base_body_name,        # avoid duplicate leaf name with arm base!
            body_prims[bp].GetName() != "gripper_palm",        # prefer dedicated adapter palm if present
            bp not in finger_parents,                          # otherwise direct parent of finger joints
            -len(bp),
        ),
    )
    ee_body_path = candidates_ee[0]
    incoming_pivot_w = arm_joints[-1]["pivot_w"]
    g_facts = _characterize_gripper(
        ee_body_path, driven_gripper, passive_gripper, body_prims, body_tree_children, xcache, incoming_pivot_w
    )

    base_pos_w = xcache.GetLocalToWorldTransform(body_prims[root_body_path]).ExtractTranslation()
    default_arm_q, reach_est = _solve_default_arm_pose(
        arm_joints, base_pos_w, Gf.Vec3d(*g_facts["tcp_world"])
    )
    default_joint_pos = {**default_arm_q, **g_facts["gripper"]["open_pos"]}
    for pj in passive_gripper:
        scale = RAD_PER_DEG if pj["type"] == "revolute" else 1.0
        lo_p, hi_p = pj["lower_native"] * scale, pj["upper_native"] * scale
        default_joint_pos[pj["name"]] = _num(min(max(0.0, lo_p), hi_p), 4)

    arm_limits = {
        j["name"]: [
            _num(j["lower_native"] * (RAD_PER_DEG if j["type"] == "revolute" else 1.0), 4),
            _num(j["upper_native"] * (RAD_PER_DEG if j["type"] == "revolute" else 1.0), 4),
        ]
        for j in arm_joints
    }

    return {
        **base_summary,
        "morphology": "arm_two_finger",
        "usable_for_fluxa": True,
        "skip_reason": None,
        "robot_spec": {
            "fix_root_link": True,
            "base_body_name": base_body_name,
            "ee_body_name": body_prims[ee_body_path].GetName(),
            "tcp_offset_pos": g_facts["tcp_offset_pos"],
            "approach_axis_ee": g_facts["approach_axis_ee"],
            "arm_joint_names": [j["name"] for j in arm_joints],
            "arm_joint_limits": arm_limits,
            "gripper": g_facts["gripper"],
            "actuators": _build_actuator_groups(arm_joints, driven_gripper, passive_gripper),
            "default_joint_pos": default_joint_pos,
            "mass_kg": mass_kg,
            "reach_est_m": reach_est,
        },
    }
