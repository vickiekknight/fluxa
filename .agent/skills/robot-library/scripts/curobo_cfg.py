"""On-demand automatic cuRobo URDF, collision-sphere, and MotionGen config generator.

Turns any `RobotSpec` from `robot_catalog.py` into a complete cuRobo robot
configuration cached under `outputs/cache/<robot_id>/curobo/`:
  - `robot.urdf`  kinematic tree exported directly from the sanitized OpenUSD
                  stage (preserving exact USD body frames, non-identity
                  `localPos1`/`localRot1` joint frames, and base-to-root frame
                  alignment so cuRobo coordinates match `body_pos_w - root_pos_w`).
  - `robot.yml`   cuRobo `robot_cfg` with inline 3D collision spheres fitted
                  automatically from each body's USD collision primitives
                  (`Mesh`, `Cube`, `Cylinder`, `Capsule`, `Sphere`), locked
                  non-arm gripper joints, `cspace` retract config, and
                  topological + rest-pose `self_collision_ignore` pairs.
  - `meta.json`   cache fingerprint (`curobo_cache_version`, `crawler_version`,
                  USD file size & mtime, sphere counts).

Zero per-robot hardcoded joint lists, link names, or sphere tables.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import yaml

USD_CORE_DIR = os.environ.get("FLUXA_USD_CORE", "/opt/usd-core")
try:
    import pxr  # noqa: F401
except ImportError:
    if Path(USD_CORE_DIR).is_dir():
        sys.path.insert(0, USD_CORE_DIR)

from robot_catalog import (  # noqa: E402
    CACHE_DIR,
    CRAWLER_VERSION,
    get_robot_spec,
    load_robots,
    resolve_usd_path,
)

CUROBO_CACHE_VERSION = 1

_AXIS_NP = {
    "X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}


# ---------------------------------------------------------------------------
# SE(3) & rotation helpers (column-vector convention matching URDF & trimesh)
# ---------------------------------------------------------------------------

def _quat_wxyz_to_mat3(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _gf_quat_to_mat3(qf) -> np.ndarray:
    if qf is None:
        return np.eye(3, dtype=np.float64)
    im = qf.GetImaginary()
    return _quat_wxyz_to_mat3(float(qf.GetReal()), float(im[0]), float(im[1]), float(im[2]))


def _make_se3(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = pos
    return t


def _inv_rigid_se3(t: np.ndarray) -> np.ndarray:
    r_inv = t[:3, :3].T
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r_inv
    out[:3, 3] = -(r_inv @ t[:3, 3])
    return out


def _gf_matrix_to_col_se3(m_gf, mpu: float = 1.0) -> np.ndarray:
    """Convert row-vector OpenUSD `Gf.Matrix4d` to column-vector 4x4 matrix in meters."""
    t = np.array(m_gf, dtype=np.float64).T
    t[:3, 3] *= mpu
    return t


def _mat3_to_urdf_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix to URDF extrinsic `(roll, pitch, yaw)`
    satisfying `R = R_z(yaw) @ R_y(pitch) @ R_x(roll)`."""
    # Orthonormalize via polar/SVD guard against float drift.
    u, _, vt = np.linalg.svd(rot)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt

    r20 = float(np.clip(r[2, 0], -1.0, 1.0))
    if abs(r20) < 1.0 - 1e-11:
        pitch = math.asin(-r20)
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    elif r20 <= -1.0 + 1e-11:  # pitch = +pi/2
        pitch = 0.5 * math.pi
        yaw = 0.0
        roll = math.atan2(float(r[0, 1]), float(r[1, 1]))
    else:  # pitch = -pi/2
        pitch = -0.5 * math.pi
        yaw = 0.0
        roll = math.atan2(-float(r[0, 1]), float(r[1, 1]))
    return (roll, pitch, yaw)


def _fmt_vec(vals) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


# ---------------------------------------------------------------------------
# USD collision primitive extraction & sphere fitting
# ---------------------------------------------------------------------------

def _axis_align_rot(axis_tok: str) -> np.ndarray:
    """Rotation matrix mapping +Z (trimesh cylinder/capsule axis) onto `axis_tok`."""
    tok = (axis_tok or "Z").upper()
    if tok == "X":
        # Rotate +Z -> +X (+90 deg about Y)
        return np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    if tok == "Y":
        # Rotate +Z -> +Y (-90 deg about X)
        return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64)


def _extract_body_spheres(
    body_prim,
    t_w_from_body: np.ndarray,
    xcache,
    mpu: float,
    *,
    is_gripper_link: bool = False,
) -> list[dict]:
    """Fit 3D collision spheres in `body_prim`'s local frame from its USD
    `CollisionAPI` geometry primitives (`Sphere`, `Capsule`, `Cube`, `Cylinder`, `Mesh`)."""
    from pxr import Usd, UsdGeom, UsdPhysics
    import trimesh
    from curobo.geom.sphere_fit import SphereFitType, fit_spheres_to_mesh

    t_body_from_w = np.linalg.inv(t_w_from_body)
    exact_spheres: list[dict] = []
    meshes: list[trimesh.Trimesh] = []

    it = iter(Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()))
    for p in it:
        if p != body_prim and p.HasAPI(UsdPhysics.RigidBodyAPI):
            it.PruneChildren()
            continue
        if not p.IsA(UsdGeom.Gprim):
            continue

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
        if not has_coll:
            continue

        t_body_from_gp = t_body_from_w @ _gf_matrix_to_col_se3(
            xcache.GetLocalToWorldTransform(p), mpu
        )
        lin = t_body_from_gp[:3, :3]
        scales = np.linalg.norm(lin, axis=0)
        max_scale = float(np.max(scales)) if np.all(np.isfinite(scales)) else 1.0
        tname = p.GetTypeName()

        if tname == "Sphere":
            r_raw = float(UsdGeom.Sphere(p).GetRadiusAttr().Get() or 0.05) * mpu
            r = r_raw * max_scale
            c = t_body_from_gp[:3, 3]
            if r > 1e-4:
                exact_spheres.append({
                    "center": [round(float(c[0]), 6), round(float(c[1]), 6), round(float(c[2]), 6)],
                    "radius": round(float(r), 6),
                })
        elif tname == "Capsule":
            cap = UsdGeom.Capsule(p)
            r_raw = float(cap.GetRadiusAttr().Get() or 0.02) * mpu
            h_raw = float(cap.GetHeightAttr().Get() or 0.05) * mpu
            ax_tok = str(cap.GetAxisAttr().Get() or "Z").upper()
            ax_idx = {"X": 0, "Y": 1, "Z": 2}.get(ax_tok, 2)
            perp_scales = [scales[i] for i in range(3) if i != ax_idx]
            r = r_raw * float(max(perp_scales) if perp_scales else max_scale)
            # Sample endpoints in gprim-local coordinates so t_body_from_gp applies axis scale & rotation.
            u_local = _AXIS_NP.get(ax_tok, _AXIS_NP["Z"])
            n_seg = max(2, int(math.ceil((h_raw * float(scales[ax_idx])) / max(0.85 * r, 0.008))) + 1)
            ts = np.linspace(-0.5 * h_raw, 0.5 * h_raw, n_seg) if h_raw > 1e-6 else np.array([0.0])
            for s in ts:
                pt_local = np.append(u_local * float(s), 1.0)
                c = (t_body_from_gp @ pt_local)[:3]
                if r > 1e-4:
                    exact_spheres.append({
                        "center": [round(float(c[0]), 6), round(float(c[1]), 6), round(float(c[2]), 6)],
                        "radius": round(float(r), 6),
                    })
        elif tname == "Cube":
            size = float(UsdGeom.Cube(p).GetSizeAttr().Get() or 2.0) * mpu
            box = trimesh.creation.box(extents=[size, size, size])
            box.apply_transform(t_body_from_gp)
            meshes.append(box)
        elif tname == "Cylinder":
            cyl_prim = UsdGeom.Cylinder(p)
            r_raw = float(cyl_prim.GetRadiusAttr().Get() or 0.02) * mpu
            h_raw = float(cyl_prim.GetHeightAttr().Get() or 0.05) * mpu
            ax_tok = str(cyl_prim.GetAxisAttr().Get() or "Z").upper()
            cyl = trimesh.creation.cylinder(radius=max(r_raw, 1e-4), height=max(h_raw, 1e-4), sections=16)
            t_align = _make_se3(_axis_align_rot(ax_tok), np.zeros(3, dtype=np.float64))
            cyl.apply_transform(t_body_from_gp @ t_align)
            meshes.append(cyl)
        elif tname == "Mesh":
            ugm = UsdGeom.Mesh(p)
            pts_attr = ugm.GetPointsAttr().Get(Usd.TimeCode.Default())
            if not pts_attr or len(pts_attr) < 4:
                continue
            verts = np.asarray(pts_attr, dtype=np.float64) * mpu
            # Transform vertices into body_prim's local frame.
            ones = np.ones((verts.shape[0], 1), dtype=np.float64)
            verts_body = (t_body_from_gp @ np.hstack([verts, ones]).T).T[:, :3]

            counts = ugm.GetFaceVertexCountsAttr().Get(Usd.TimeCode.Default())
            indices = ugm.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.Default())
            tris: list[list[int]] = []
            if counts and indices:
                cursor = 0
                n_idx = len(indices)
                n_v = verts_body.shape[0]
                for cnt in counts:
                    c_int = int(cnt)
                    if cursor + c_int > n_idx:
                        break
                    if c_int >= 3:
                        i0 = int(indices[cursor])
                        for k in range(1, c_int - 1):
                            i1 = int(indices[cursor + k])
                            i2 = int(indices[cursor + k + 1])
                            if 0 <= i0 < n_v and 0 <= i1 < n_v and 0 <= i2 < n_v:
                                tris.append([i0, i1, i2])
                    cursor += c_int

            tm = None
            if tris:
                cand = trimesh.Trimesh(vertices=verts_body, faces=np.asarray(tris, dtype=np.int64), process=True)
                if len(cand.faces) >= 4:
                    tm = cand
            if tm is None:
                try:
                    tm = trimesh.points.PointCloud(verts_body).convex_hull
                except Exception:
                    tm = None
            if tm is not None and len(tm.vertices) >= 4 and len(tm.faces) >= 4:
                meshes.append(tm)

    fitted_spheres: list[dict] = []
    if meshes:
        combined = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
        extents = np.asarray(combined.extents, dtype=np.float64)
        diag = float(np.linalg.norm(extents))
        if diag > 1e-4:
            if is_gripper_link:
                n_spheres = int(np.clip(round(diag / 0.025), 2, 6))
                surf_r = float(np.clip(0.04 * float(np.min(extents)), 0.0015, 0.0035))
            else:
                n_spheres = int(np.clip(round(diag / 0.04), 4, 12))
                surf_r = float(np.clip(0.04 * float(np.min(extents)), 0.002, 0.0045))

            pts, rads = fit_spheres_to_mesh(
                combined,
                n_spheres=n_spheres,
                surface_sphere_radius=surf_r,
                fit_type=SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE,
            )
            if pts is None or len(pts) == 0:
                pts, rads = fit_spheres_to_mesh(
                    combined,
                    n_spheres=n_spheres,
                    surface_sphere_radius=surf_r,
                    fit_type=SphereFitType.SAMPLE_SURFACE,
                )
            if pts is not None and rads is not None:
                rads_flat = np.ravel(np.asarray(rads, dtype=np.float64))
                pts_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
                for pt, rad in zip(pts_arr, rads_flat):
                    if np.all(np.isfinite(pt)) and math.isfinite(float(rad)) and float(rad) > 1e-4:
                        fitted_spheres.append({
                            "center": [round(float(pt[0]), 6), round(float(pt[1]), 6), round(float(pt[2]), 6)],
                            "radius": round(float(rad), 6),
                        })

    return exact_spheres + fitted_spheres


# ---------------------------------------------------------------------------
# Stage -> URDF + cuRobo dictionary builder
# ---------------------------------------------------------------------------

def _indent_xml(elem: ET.Element, level: int = 0) -> None:
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
        for ch in elem:
            _indent_xml(ch, level + 1)
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = i
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = i


def _add_symmetric_ignore(ignore_map: dict[str, set[str]], a: str, b: str) -> None:
    if a == b:
        return
    # cuRobo needs each unordered pair listed once (`a: [b]` is sufficient,
    # keeping canonical lexicographic order avoids duplicate entries).
    lo, hi = (a, b) if a < b else (b, a)
    ignore_map[lo].add(hi)


def _prune_2hop_rest_sphere_overlaps(
    robot_dict: dict,
    hop_dist: dict[tuple[str, str], int],
    gripper_links: set[str],
) -> None:
    """Audit fitted spheres on `CudaRobotModel` around `retract_config` and
    ignore any `<= 2`-hop adjacent seam pairs (or wrist-to-gripper mount pairs)
    whose sphere approximations touch at rest.

    Never ignores `>= 3`-hop arm-to-base pairs so folded-arm self-collisions
    remain active.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return
        from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
        from curobo.types.base import TensorDeviceType
        from curobo.types.robot import RobotConfig
    except Exception:
        return

    import copy
    kin = robot_dict["robot_cfg"]["kinematics"]
    tensor_args = TensorDeviceType()
    rcfg = RobotConfig.from_dict(copy.deepcopy(robot_dict["robot_cfg"]), tensor_args)
    kmodel = CudaRobotModel(rcfg.kinematics)

    n_dof = len(kmodel.joint_names)
    retract = kin["cspace"]["retract_config"][:n_dof]
    q0 = torch.tensor(retract, device=tensor_args.device, dtype=torch.float32).unsqueeze(0)

    # Test retract pose plus small +/- 0.05 rad local perturbations.
    rng = torch.Generator(device=tensor_args.device).manual_seed(0)
    jitter = (torch.rand((15, n_dof), generator=rng, device=tensor_args.device) - 0.5) * 0.10
    q_batch = torch.cat([q0, q0 + jitter], dim=0)
    # Clamp to joint limits
    jl = kmodel.get_joint_limits()
    q_batch = torch.clamp(q_batch, min=jl.position[0].unsqueeze(0), max=jl.position[1].unsqueeze(0))

    state = kmodel.get_state(q_batch)
    spheres = state.link_spheres_tensor.detach().cpu().numpy()  # (B, S, 4)

    # Map each sphere index -> link_name from RobotConfig's link_sphere_idx_map
    sphere_to_link: list[str] = []
    sph_cfg = kin["collision_spheres"]
    for lname in kin["collision_link_names"]:
        n_s = len(sph_cfg.get(lname, []))
        if lname == "attached_object":
            n_s = int(kin.get("extra_collision_spheres", {}).get("attached_object", 0))
        sphere_to_link.extend([lname] * n_s)

    if len(sphere_to_link) != spheres.shape[1]:
        return

    ignore_sets: dict[str, set[str]] = defaultdict(set)
    for k, vals in kin["self_collision_ignore"].items():
        for v in vals:
            _add_symmetric_ignore(ignore_sets, k, v)

    # Vectorized pairwise sphere penetration check across the 16 rest-neighborhood configs.
    centers = spheres[:, :, :3]  # (B, S, 3)
    radii = spheres[:, :, 3]     # (B, S)
    valid = radii > 0.0
    diff = centers[:, :, None, :] - centers[:, None, :, :]
    dists = np.linalg.norm(diff, axis=-1)  # (B, S, S)
    rad_sum = radii[:, :, None] + radii[:, None, :] + 0.002  # 2 mm safety margin
    penetrating = (dists < rad_sum) & valid[:, :, None] & valid[:, None, :]
    any_pen = np.any(penetrating, axis=0)  # (S, S)

    ii, jj = np.where(np.triu(any_pen, k=1))
    for i_s, j_s in zip(ii.tolist(), jj.tolist()):
        la, lb = sphere_to_link[i_s], sphere_to_link[j_s]
        if la == lb or la == "attached_object" or lb == "attached_object":
            continue
        d_hop = hop_dist.get((la, lb), 999)
        both_distal = (la in gripper_links or lb in gripper_links) and d_hop <= 3
        if d_hop <= 2 or both_distal:
            _add_symmetric_ignore(ignore_sets, la, lb)

    kin["self_collision_ignore"] = {
        k: sorted(vals) for k, vals in sorted(ignore_sets.items()) if vals
    }


def _build_from_usd_spec(spec: dict, out_dir: Path) -> tuple[Path, dict]:
    """Generate `robot.urdf`, `robot.yml`, and `meta.json` for a USD-backed `RobotSpec`."""
    from pxr import Usd, UsdGeom, UsdPhysics

    usd_abs = resolve_usd_path(spec)
    if not usd_abs or not Path(usd_abs).is_file():
        raise FileNotFoundError(f"USD file not found for {spec['robot_id']!r}: {usd_abs}")

    stage = Usd.Stage.Open(usd_abs)
    dp = stage.GetDefaultPrim()
    if not dp or not dp.IsValid():
        raise ValueError(f"USD stage {usd_abs} has no valid defaultPrim")

    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())

    # 1. Collect enabled rigid bodies and assign unique URDF link names.
    body_prims: dict[str, Usd.Prim] = {}
    link_name_of: dict[str, str] = {}
    used_names: set[str] = set()
    for p in Usd.PrimRange(dp, Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            if UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is False:
                continue
            bp_path = str(p.GetPath())
            body_prims[bp_path] = p
            base_nm = p.GetName()
            nm = base_nm
            suffix = 2
            while nm in used_names:
                nm = f"{base_nm}_{suffix}"
                suffix += 1
            used_names.add(nm)
            link_name_of[bp_path] = nm

    # Locate base_body_path & ee_body_path
    base_body_name = spec["base_body_name"]
    ee_body_name = spec["ee_body_name"]
    base_body_path = next((k for k, v in link_name_of.items() if v == base_body_name), None)
    ee_body_path = next((k for k, v in link_name_of.items() if v == ee_body_name), None)
    if base_body_path is None:
        raise ValueError(f"base_body_name {base_body_name!r} not found in {usd_abs}: {sorted(link_name_of.values())}")
    if ee_body_path is None:
        raise ValueError(f"ee_body_name {ee_body_name!r} not found in {usd_abs}: {sorted(link_name_of.values())}")

    # 2. Collect non-excluded joints and authored FilteredPairsAPI pairs.
    filtered_link_pairs: list[tuple[str, str]] = []
    for bp_path, bp in body_prims.items():
        if bp.HasAPI(UsdPhysics.FilteredPairsAPI):
            rel = UsdPhysics.FilteredPairsAPI(bp).GetFilteredPairsRel()
            if rel:
                for tgt in rel.GetTargets():
                    tp = str(tgt)
                    if tp in link_name_of:
                        filtered_link_pairs.append((link_name_of[bp_path], link_name_of[tp]))

    joint_type_map = {
        "PhysicsFixedJoint": "fixed",
        "PhysicsRevoluteJoint": "revolute",
        "PhysicsPrismaticJoint": "prismatic",
    }
    adj: dict[str, list[tuple[str, Usd.Prim, str]]] = defaultdict(list)
    for p in Usd.PrimRange(dp, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdPhysics.Joint):
            continue
        if UsdPhysics.Joint(p).GetJointEnabledAttr().Get() is False:
            continue
        if bool(p.GetAttribute("physics:excludeFromArticulation").Get()):
            continue
        jtype = joint_type_map.get(p.GetTypeName())
        if jtype is None:
            continue
        t0 = [str(t) for t in UsdPhysics.Joint(p).GetBody0Rel().GetTargets()]
        t1 = [str(t) for t in UsdPhysics.Joint(p).GetBody1Rel().GetTargets()]
        b0 = t0[0] if t0 and t0[0] in body_prims else None
        b1 = t1[0] if t1 and t1[0] in body_prims else None
        if b0 is None or b1 is None or b0 == b1:
            continue
        adj[b0].append((b1, p, jtype))
        adj[b1].append((b0, p, jtype))

    # Prioritize arm joints + fixed joints so spanning tree never drops an arm joint on closed mechanisms.
    arm_joint_set = set(spec["arm_joint_names"])
    for k in adj:
        adj[k].sort(key=lambda item: (0 if item[1].GetName() in arm_joint_set else (1 if item[2] == "fixed" else 2), item[1].GetName()))

    # 3. BFS kinematic tree from base_body_path.
    visited = {base_body_path}
    tree_edges: list[tuple[str, str, Usd.Prim, str]] = []
    tree_children_names: dict[str, list[tuple[str, str]]] = defaultdict(list)
    welded_adj: dict[str, set[str]] = defaultdict(set)
    one_hop_adj: dict[str, set[str]] = defaultdict(set)

    q_bfs = deque([base_body_path])
    while q_bfs:
        parent_p = q_bfs.popleft()
        for child_p, jp, jtype in adj.get(parent_p, []):
            la, lb = link_name_of[parent_p], link_name_of[child_p]
            one_hop_adj[la].add(lb)
            one_hop_adj[lb].add(la)
            if jtype == "fixed":
                welded_adj[la].add(lb)
                welded_adj[lb].add(la)
            if child_p in visited:
                continue
            visited.add(child_p)
            tree_edges.append((parent_p, child_p, jp, jtype))
            tree_children_names[la].append((lb, jtype))
            q_bfs.append(child_p)

    # Identify gripper subtree (descendants of `ee_body_name`, plus `ee_body_name` itself).
    gripper_links: set[str] = {ee_body_name}
    qg = deque([ee_body_name])
    while qg:
        cur = qg.popleft()
        for ch_nm, _ in tree_children_names.get(cur, []):
            if ch_nm not in gripper_links:
                gripper_links.add(ch_nm)
                qg.append(ch_nm)

    # Compute welded clusters + kinematic hop distances over welded clusters for self-collision ignores.
    cluster_of: dict[str, int] = {}
    clusters: dict[int, set[str]] = {}
    cid = 0
    for bp_path in visited:
        lnm = link_name_of[bp_path]
        if lnm in cluster_of:
            continue
        comp: set[str] = set()
        qc = deque([lnm])
        while qc:
            u = qc.popleft()
            if u in comp:
                continue
            comp.add(u)
            cluster_of[u] = cid
            for v in welded_adj.get(u, ()):
                if v not in comp:
                    qc.append(v)
        clusters[cid] = comp
        cid += 1

    cluster_graph: dict[int, set[int]] = defaultdict(set)
    for la, nbrs in one_hop_adj.items():
        if la not in cluster_of:
            continue
        for lb in nbrs:
            if lb in cluster_of and cluster_of[la] != cluster_of[lb]:
                cluster_graph[cluster_of[la]].add(cluster_of[lb])
                cluster_graph[cluster_of[lb]].add(cluster_of[la])

    hop_dist: dict[tuple[str, str], int] = {}
    for c_src, links_src in clusters.items():
        dist_c = {c_src: 0}
        qd = deque([c_src])
        while qd:
            u = qd.popleft()
            for v in cluster_graph.get(u, ()):
                if v not in dist_c:
                    dist_c[v] = dist_c[u] + 1
                    qd.append(v)
        for c_dst, d_val in dist_c.items():
            for la in links_src:
                for lb in clusters[c_dst]:
                    hop_dist[(la, lb)] = d_val

    # 4. Build URDF XML document.
    robot_el = ET.Element("robot", {"name": spec["robot_id"]})

    def _add_link_el(lname: str) -> None:
        link_el = ET.SubElement(robot_el, "link", {"name": lname})
        inertial_el = ET.SubElement(link_el, "inertial")
        ET.SubElement(inertial_el, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        ET.SubElement(inertial_el, "mass", {"value": "0.01"})
        ET.SubElement(
            inertial_el,
            "inertia",
            {"ixx": "1e-5", "ixy": "0", "ixz": "0", "iyy": "1e-5", "iyz": "0", "izz": "1e-5"},
        )

    # Check if base_body_name has a non-identity rotation relative to defaultPrim `/Robot`
    # (e.g. UR5e's 180-deg Z rotation on `/Robot/base`).
    t_w_dp = _gf_matrix_to_col_se3(xcache.GetLocalToWorldTransform(dp), mpu)
    t_w_base = _gf_matrix_to_col_se3(xcache.GetLocalToWorldTransform(body_prims[base_body_path]), mpu)
    r_dp_from_base = t_w_dp[:3, :3].T @ t_w_base[:3, :3]
    if float(np.linalg.norm(r_dp_from_base - np.eye(3))) > 1e-4:
        urdf_base_link = "__robot_root"
        _add_link_el(urdf_base_link)
        _add_link_el(base_body_name)
        j_root = ET.SubElement(robot_el, "joint", {"name": "__robot_root_to_base", "type": "fixed"})
        ET.SubElement(j_root, "parent", {"link": urdf_base_link})
        ET.SubElement(j_root, "child", {"link": base_body_name})
        ET.SubElement(
            j_root,
            "origin",
            {"xyz": "0 0 0", "rpy": _fmt_vec(_mat3_to_urdf_rpy(r_dp_from_base))},
        )
    else:
        urdf_base_link = base_body_name
        _add_link_el(base_body_name)

    for bp_path in visited:
        if bp_path != base_body_path:
            _add_link_el(link_name_of[bp_path])

    movable_in_tree: list[str] = []
    movable_limits: dict[str, tuple[float, float]] = {}
    used_joint_names: set[str] = {"__robot_root_to_base"}

    for parent_p, child_p, jp, jtype in tree_edges:
        parent_nm = link_name_of[parent_p]
        child_nm = link_name_of[child_p]
        raw_jname = jp.GetName()
        jname = raw_jname
        if jname in used_joint_names:
            suffix = 2
            while f"{raw_jname}_{suffix}" in used_joint_names:
                suffix += 1
            jname = f"{raw_jname}_{suffix}"
        used_joint_names.add(jname)

        t0_targets = [str(t) for t in UsdPhysics.Joint(jp).GetBody0Rel().GetTargets()]
        b0_path = t0_targets[0] if t0_targets else parent_p

        lp0 = jp.GetAttribute("physics:localPos0").Get()
        lr0 = jp.GetAttribute("physics:localRot0").Get()
        lp1 = jp.GetAttribute("physics:localPos1").Get()
        lr1 = jp.GetAttribute("physics:localRot1").Get()

        p0 = np.array([float(lp0[0]), float(lp0[1]), float(lp0[2])], dtype=np.float64) * mpu if lp0 is not None else np.zeros(3)
        p1 = np.array([float(lp1[0]), float(lp1[1]), float(lp1[2])], dtype=np.float64) * mpu if lp1 is not None else np.zeros(3)
        r0 = _gf_quat_to_mat3(lr0)
        r1 = _gf_quat_to_mat3(lr1)

        if parent_p == b0_path:
            t_p_jp = _make_se3(r0, p0)
            t_c_jc = _make_se3(r1, p1)
            axis_sign = 1.0
        else:
            t_p_jp = _make_se3(r1, p1)
            t_c_jc = _make_se3(r0, p0)
            axis_sign = -1.0
        t_jc_c = _inv_rigid_se3(t_c_jc)

        if jtype == "fixed":
            t_p_c = t_p_jp @ t_jc_c
            jel = ET.SubElement(robot_el, "joint", {"name": jname, "type": "fixed"})
            ET.SubElement(jel, "parent", {"link": parent_nm})
            ET.SubElement(jel, "child", {"link": child_nm})
            ET.SubElement(
                jel,
                "origin",
                {"xyz": _fmt_vec(t_p_c[:3, 3]), "rpy": _fmt_vec(_mat3_to_urdf_rpy(t_p_c[:3, :3]))},
            )
            continue

        # Revolute or prismatic joint
        movable_in_tree.append(jname)
        ax_tok = str(jp.GetAttribute("physics:axis").Get() or "Z").upper()
        axis_j = axis_sign * _AXIS_NP.get(ax_tok, _AXIS_NP["Z"])

        # Prefer RobotSpec's validated arm limits when available; convert USD limits otherwise.
        if jname in (spec.get("arm_joint_limits") or {}):
            lo_val, hi_val = [float(x) for x in spec["arm_joint_limits"][jname]]
        else:
            lo_raw = jp.GetAttribute("physics:lowerLimit").Get()
            hi_raw = jp.GetAttribute("physics:upperLimit").Get()
            scale = (math.pi / 180.0) if jtype == "revolute" else mpu
            default_lim = 2.0 * math.pi if jtype == "revolute" else 1.0
            lo_val = float(lo_raw) * scale if lo_raw is not None and math.isfinite(float(lo_raw)) else -default_lim
            hi_val = float(hi_raw) * scale if hi_raw is not None and math.isfinite(float(hi_raw)) else default_lim
            if jtype == "revolute":
                lo_val = max(lo_val, -2.0 * math.pi)
                hi_val = min(hi_val, 2.0 * math.pi)
        if hi_val - lo_val < 1e-4:
            mid = 0.5 * (lo_val + hi_val)
            lo_val, hi_val = mid - 1e-3, mid + 1e-3
        movable_limits[jname] = (lo_val, hi_val)

        vel_lim = 3.14 if jtype == "revolute" else 1.0
        eff_lim = 100.0
        for act in (spec.get("actuators") or {}).values():
            if jname in (act.get("joint_names") or []):
                if act.get("velocity_limit_sim") is not None:
                    vel_lim = max(float(act["velocity_limit_sim"]), 0.1)
                if act.get("effort_limit_sim") is not None:
                    eff_lim = max(float(act["effort_limit_sim"]), 1.0)
                break

        if float(np.linalg.norm(t_jc_c[:3, 3])) <= 1e-7:
            # Pure rotation difference R_1: absorb directly without an extra link.
            r_origin = t_p_jp[:3, :3] @ t_jc_c[:3, :3]
            p_origin = t_p_jp[:3, 3]
            axis_urdf = t_c_jc[:3, :3] @ axis_j
            axis_urdf = axis_urdf / max(float(np.linalg.norm(axis_urdf)), 1e-12)

            jel = ET.SubElement(robot_el, "joint", {"name": jname, "type": jtype})
            ET.SubElement(jel, "parent", {"link": parent_nm})
            ET.SubElement(jel, "child", {"link": child_nm})
            ET.SubElement(
                jel,
                "origin",
                {"xyz": _fmt_vec(p_origin), "rpy": _fmt_vec(_mat3_to_urdf_rpy(r_origin))},
            )
            ET.SubElement(jel, "axis", {"xyz": _fmt_vec(axis_urdf)})
            ET.SubElement(
                jel,
                "limit",
                {
                    "lower": f"{lo_val:.8g}",
                    "upper": f"{hi_val:.8g}",
                    "effort": f"{eff_lim:.8g}",
                    "velocity": f"{vel_lim:.8g}",
                },
            )
        else:
            # Non-zero child joint pivot offset (`localPos1 != 0`): insert massless pivot frame
            # so `child_nm`'s URDF link origin stays identical to its USD body origin.
            pivot_nm = f"__pivot_{jname}"
            _add_link_el(pivot_nm)

            jel = ET.SubElement(robot_el, "joint", {"name": jname, "type": jtype})
            ET.SubElement(jel, "parent", {"link": parent_nm})
            ET.SubElement(jel, "child", {"link": pivot_nm})
            ET.SubElement(
                jel,
                "origin",
                {"xyz": _fmt_vec(t_p_jp[:3, 3]), "rpy": _fmt_vec(_mat3_to_urdf_rpy(t_p_jp[:3, :3]))},
            )
            ET.SubElement(jel, "axis", {"xyz": _fmt_vec(axis_j)})
            ET.SubElement(
                jel,
                "limit",
                {
                    "lower": f"{lo_val:.8g}",
                    "upper": f"{hi_val:.8g}",
                    "effort": f"{eff_lim:.8g}",
                    "velocity": f"{vel_lim:.8g}",
                },
            )

            jfix = ET.SubElement(robot_el, "joint", {"name": f"__offset_{jname}", "type": "fixed"})
            ET.SubElement(jfix, "parent", {"link": pivot_nm})
            ET.SubElement(jfix, "child", {"link": child_nm})
            ET.SubElement(
                jfix,
                "origin",
                {"xyz": _fmt_vec(t_jc_c[:3, 3]), "rpy": _fmt_vec(_mat3_to_urdf_rpy(t_jc_c[:3, :3]))},
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    urdf_path = out_dir / "robot.urdf"
    _indent_xml(robot_el)
    urdf_xml = '<?xml version="1.0"?>\n' + ET.tostring(robot_el, encoding="unicode") + "\n"
    urdf_path.write_text(urdf_xml, encoding="utf-8")

    # 5. Extract collision spheres per link in the tree.
    collision_spheres: dict[str, list[dict]] = {}
    collision_link_names: list[str] = []
    for bp_path in visited:
        lname = link_name_of[bp_path]
        t_w_body = _gf_matrix_to_col_se3(xcache.GetLocalToWorldTransform(body_prims[bp_path]), mpu)
        spheres = _extract_body_spheres(
            body_prims[bp_path],
            t_w_body,
            xcache,
            mpu,
            is_gripper_link=(lname in gripper_links),
        )
        if spheres:
            collision_spheres[lname] = spheres
            collision_link_names.append(lname)

    collision_link_names.append("attached_object")

    # 6. Build structural self-collision ignore map (plus minimal PhysX-parity relaxed map).
    structural_ignore: dict[str, set[str]] = defaultdict(set)
    coll_set = set(collision_link_names)

    # 1-hop joint-connected pairs & welded cluster pairs (what PhysX automatically excludes)
    for la, nbrs in one_hop_adj.items():
        if la in coll_set:
            for lb in nbrs:
                if lb in coll_set:
                    _add_symmetric_ignore(structural_ignore, la, lb)
    for comp in clusters.values():
        comp_coll = [x for x in comp if x in coll_set]
        for i in range(len(comp_coll)):
            for j in range(i + 1, len(comp_coll)):
                _add_symmetric_ignore(structural_ignore, comp_coll[i], comp_coll[j])
    for la, lb in filtered_link_pairs:
        if la in coll_set and lb in coll_set:
            _add_symmetric_ignore(structural_ignore, la, lb)

    # Attached object ignores EE, gripper subtree, and EE's 1-hop wrist neighbors
    for gl in gripper_links:
        if gl in coll_set:
            _add_symmetric_ignore(structural_ignore, gl, "attached_object")
    for nbr in one_hop_adj.get(ee_body_name, ()):
        if nbr in coll_set:
            _add_symmetric_ignore(structural_ignore, nbr, "attached_object")

    relaxed_ignore_dict = {
        k: sorted(vals) for k, vals in sorted(structural_ignore.items()) if vals
    }

    # For motion planning (`self_collision_ignore`), also ignore gripper-internal jaw/pad pairs.
    planning_ignore: dict[str, set[str]] = defaultdict(set)
    for k, vals in structural_ignore.items():
        planning_ignore[k].update(vals)
    grip_coll = sorted(g for g in gripper_links if g in coll_set)
    for i in range(len(grip_coll)):
        for j in range(i + 1, len(grip_coll)):
            _add_symmetric_ignore(planning_ignore, grip_coll[i], grip_coll[j])

    self_collision_buffer = {lname: 0.0 for lname in collision_link_names}

    # 7. Build lock_joints & cspace in exact arm_joint_names order.
    arm_joints = list(spec["arm_joint_names"])
    missing_arm = [j for j in arm_joints if j not in movable_in_tree]
    if missing_arm:
        raise ValueError(f"Arm joints {missing_arm} missing from exported URDF tree for {spec['robot_id']!r}")

    default_q = spec.get("default_joint_pos") or {}
    lock_joints: dict[str, float] = {}
    for jname in movable_in_tree:
        if jname not in arm_joint_set:
            lo_j, hi_j = movable_limits[jname]
            q_val = float(default_q.get(jname, 0.0))
            lock_joints[jname] = round(float(np.clip(q_val, lo_j, hi_j)), 6)

    cspace_joints = arm_joints + list(lock_joints.keys())
    retract_config: list[float] = []
    for jname in cspace_joints:
        lo_j, hi_j = movable_limits[jname]
        q_val = float(lock_joints[jname] if jname in lock_joints else default_q.get(jname, 0.5 * (lo_j + hi_j)))
        # Keep retract strictly inside joint limits for MotionGen trajectory optimization
        span = hi_j - lo_j
        pad = min(0.01 * span, 0.005)
        retract_config.append(round(float(np.clip(q_val, lo_j + pad, hi_j - pad)), 6))

    robot_dict = {
        "robot_cfg": {
            "kinematics": {
                "use_usd_kinematics": False,
                "urdf_path": str(urdf_path.resolve()),
                "asset_root_path": str(out_dir.resolve()),
                "base_link": urdf_base_link,
                "ee_link": ee_body_name,
                "collision_link_names": collision_link_names,
                "collision_spheres": collision_spheres,
                "collision_sphere_buffer": 0.002,
                "extra_collision_spheres": {"attached_object": 4},
                "use_global_cumul": True,
                "self_collision_ignore": {
                    k: sorted(vals) for k, vals in sorted(planning_ignore.items()) if vals
                },
                "self_collision_buffer": self_collision_buffer,
                "mesh_link_names": [ln for ln in collision_link_names if ln != "attached_object"],
                "lock_joints": lock_joints if lock_joints else None,
                "extra_links": {
                    "attached_object": {
                        "parent_link_name": ee_body_name,
                        "link_name": "attached_object",
                        "fixed_transform": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                        "joint_type": "FIXED",
                        "joint_name": "attach_joint",
                    }
                },
                "cspace": {
                    "joint_names": cspace_joints,
                    "retract_config": retract_config,
                    "null_space_weight": [1.0] * len(cspace_joints),
                    "cspace_distance_weight": [1.0] * len(cspace_joints),
                    "max_acceleration": 15.0,
                    "max_jerk": 500.0,
                },
            }
        }
    }

    # Prune <=2-hop seam sphere overlaps at retract_config when CUDA/cuRobo is present.
    _prune_2hop_rest_sphere_overlaps(robot_dict, hop_dist, gripper_links)

    yml_path = out_dir / "robot.yml"
    yml_tmp = out_dir / "robot.yml.tmp"
    yml_tmp.write_text(yaml.safe_dump(robot_dict, sort_keys=False), encoding="utf-8")
    yml_tmp.replace(yml_path)

    st = Path(usd_abs).stat()
    meta = {
        "curobo_cache_version": CUROBO_CACHE_VERSION,
        "crawler_version": CRAWLER_VERSION,
        "robot_id": spec["robot_id"],
        "usd_size": st.st_size,
        "usd_mtime_ns": st.st_mtime_ns,
        "base_link": urdf_base_link,
        "ee_link": ee_body_name,
        "arm_joint_names": arm_joints,
        "locked_joint_names": list(lock_joints.keys()),
        "n_collision_links": len(collision_spheres),
        "n_spheres_total": sum(len(v) for v in collision_spheres.values()),
        "relaxed_self_collision_ignore": relaxed_ignore_dict,
    }
    meta_tmp = out_dir / "meta.json.tmp"
    meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    meta_tmp.replace(out_dir / "meta.json")
    return yml_path, robot_dict


def _build_builtin_franka(spec: dict, out_dir: Path) -> tuple[Path, dict]:
    """Wrap cuRobo's stock `franka.yml` into `outputs/cache/franka/curobo/robot.yml`
    so `ensure_curobo_config('franka')` follows the exact same cache contract."""
    from curobo.util_file import get_assets_path, get_robot_configs_path, join_path, load_yaml

    stock = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
    kin = stock["robot_cfg"]["kinematics"]
    # Resolve relative urdf_path and spheres file so the cached YAML is self-contained.
    kin["urdf_path"] = join_path(get_assets_path(), kin["urdf_path"])
    kin["asset_root_path"] = join_path(get_assets_path(), kin.get("asset_root_path", ""))
    if isinstance(kin.get("collision_spheres"), str):
        sph = load_yaml(join_path(get_robot_configs_path(), kin["collision_spheres"]))
        kin["collision_spheres"] = sph.get("collision_spheres", sph)

    relaxed = {
        "panda_link0": ["panda_link1"],
        "panda_link1": ["panda_link2"],
        "panda_link2": ["panda_link3"],
        "panda_link3": ["panda_link4"],
        "panda_link4": ["panda_link5", "panda_link8"],
        "panda_link5": ["panda_link6"],
        "panda_link6": ["panda_link7"],
        "panda_link7": ["panda_hand", "panda_leftfinger", "panda_rightfinger", "attached_object"],
        "panda_hand": ["panda_leftfinger", "panda_rightfinger", "attached_object"],
        "panda_leftfinger": ["panda_rightfinger", "attached_object"],
        "panda_rightfinger": ["attached_object"],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    yml_path = out_dir / "robot.yml"
    yml_tmp = out_dir / "robot.yml.tmp"
    yml_tmp.write_text(yaml.safe_dump(stock, sort_keys=False), encoding="utf-8")
    yml_tmp.replace(yml_path)

    meta = {
        "curobo_cache_version": CUROBO_CACHE_VERSION,
        "crawler_version": CRAWLER_VERSION,
        "robot_id": spec["robot_id"],
        "builtin": True,
        "base_link": kin["base_link"],
        "ee_link": kin["ee_link"],
        "arm_joint_names": list(spec["arm_joint_names"]),
        "n_collision_links": len(kin["collision_spheres"]),
        "n_spheres_total": sum(len(v) for v in kin["collision_spheres"].values()),
        "relaxed_self_collision_ignore": relaxed,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return yml_path, stock


# ---------------------------------------------------------------------------
# Public cache-aware API
# ---------------------------------------------------------------------------

def curobo_cache_dir(spec_or_id: dict | str) -> Path:
    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    return CACHE_DIR / spec["robot_id"] / "curobo"


def _is_cache_valid(spec: dict, out_dir: Path) -> bool:
    yml_path = out_dir / "robot.yml"
    meta_path = out_dir / "meta.json"
    if not yml_path.is_file() or not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if meta.get("curobo_cache_version") != CUROBO_CACHE_VERSION:
        return False
    if meta.get("crawler_version") != CRAWLER_VERSION:
        return False
    if meta.get("builtin"):
        try:
            data = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
            return Path(data["robot_cfg"]["kinematics"]["urdf_path"]).is_file()
        except Exception:
            return False

    urdf_path = out_dir / "robot.urdf"
    if not urdf_path.is_file():
        return False
    usd_abs = resolve_usd_path(spec)
    if not usd_abs or not Path(usd_abs).is_file():
        return False
    st = Path(usd_abs).stat()
    return meta.get("usd_size") == st.st_size and meta.get("usd_mtime_ns") == st.st_mtime_ns


def _refresh_local_urdf_paths(out_dir: Path, yml_path: Path) -> dict:
    """Ensure `urdf_path` and `asset_root_path` in `robot.yml` match the current
    filesystem mount (so host `/home/.../fluxa` and container `/isaac-sim/fluxa`
    share cached configs seamlessly)."""
    data = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    urdf_local = out_dir / "robot.urdf"
    if urdf_local.is_file():
        kin = data["robot_cfg"]["kinematics"]
        want_urdf = str(urdf_local.resolve())
        want_root = str(out_dir.resolve())
        if kin.get("urdf_path") != want_urdf or kin.get("asset_root_path") != want_root:
            kin["urdf_path"] = want_urdf
            kin["asset_root_path"] = want_root
            yml_tmp = out_dir / "robot.yml.tmp"
            yml_tmp.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            yml_tmp.replace(yml_path)
    return data


def ensure_curobo_config(spec_or_id: dict | str, *, force: bool = False) -> Path:
    """Return path to `outputs/cache/<robot_id>/curobo/robot.yml`, generating
    the URDF and fitted collision spheres on demand if not already cached."""
    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    out_dir = curobo_cache_dir(spec)
    yml_path = out_dir / "robot.yml"

    if not force and _is_cache_valid(spec, out_dir):
        _refresh_local_urdf_paths(out_dir, yml_path)
        return yml_path

    if spec.get("isaaclab_cfg") and not spec.get("usd_path"):
        yml_path, _ = _build_builtin_franka(spec, out_dir)
        return yml_path

    yml_path, _ = _build_from_usd_spec(spec, out_dir)
    return yml_path


def load_curobo_robot_dict(
    spec_or_id: dict | str,
    *,
    force: bool = False,
    relax_self_collision: bool = False,
) -> dict:
    """Load the complete `{"robot_cfg": ...}` dictionary for `spec_or_id`.

    When `relax_self_collision=True`, replaces `self_collision_ignore` with only
    1-hop joint-connected, welded, and USD `FilteredPairsAPI` pairs (matching
    PhysX's exact self-collision pair set for labeler validation).
    """
    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    yml_path = ensure_curobo_config(spec, force=force)
    out_dir = yml_path.parent
    data = _refresh_local_urdf_paths(out_dir, yml_path)
    if relax_self_collision:
        meta_path = out_dir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if "relaxed_self_collision_ignore" in meta:
                data["robot_cfg"]["kinematics"]["self_collision_ignore"] = meta["relaxed_self_collision_ignore"]
    return data


def load_curobo_robot_cfg(spec_or_id: dict | str, *, tensor_args=None, force: bool = False):
    """Instantiate a `curobo.types.robot.RobotConfig` for `spec_or_id`."""
    from curobo.types.base import TensorDeviceType
    from curobo.types.robot import RobotConfig

    t_args = tensor_args if tensor_args is not None else TensorDeviceType()
    data = load_curobo_robot_dict(spec_or_id, force=force)
    return RobotConfig.from_dict(data["robot_cfg"], t_args)


def make_curobo_kinematics(spec_or_id: dict | str, *, tensor_args=None, force: bool = False):
    """Instantiate a `CudaRobotModel` kinematics solver for `spec_or_id`."""
    from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel

    rcfg = load_curobo_robot_cfg(spec_or_id, tensor_args=tensor_args, force=force)
    return CudaRobotModel(rcfg.kinematics)


def make_curobo_world(
    spec_or_id: dict | str,
    *,
    world_model: dict | None = None,
    activation_distance: float = 0.0,
    relax_self_collision: bool = False,
    force: bool = False,
):
    """Instantiate a `RobotWorld` collision & distance model for `spec_or_id`."""
    from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig

    rdict = load_curobo_robot_dict(
        spec_or_id,
        force=force,
        relax_self_collision=relax_self_collision,
    )
    cfg = RobotWorldConfig.load_from_config(
        robot_config=rdict,
        world_model=world_model,
        self_collision_activation_distance=activation_distance,
    )
    return RobotWorld(cfg)


def make_curobo_motion_gen(
    spec_or_id: dict | str,
    *,
    world_model: dict | None = None,
    tensor_args=None,
    warmup: bool = True,
    use_cuda_graph: bool = False,
    num_ik_seeds: int = 32,
    num_trajopt_seeds: int = 4,
    force: bool = False,
    **kwargs,
):
    """Instantiate (and optionally warm up) a `MotionGen` planner for `spec_or_id`
    (used by `reward-designer`'s Phase 0 key-pose feasibility filter)."""
    from curobo.types.base import TensorDeviceType
    from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

    t_args = tensor_args if tensor_args is not None else TensorDeviceType()
    rdict = load_curobo_robot_dict(spec_or_id, force=force)
    mg_cfg = MotionGenConfig.load_from_robot_config(
        robot_cfg=rdict,
        world_model=world_model,
        tensor_args=t_args,
        use_cuda_graph=use_cuda_graph,
        num_ik_seeds=num_ik_seeds,
        num_trajopt_seeds=num_trajopt_seeds,
        **kwargs,
    )
    mg = MotionGen(mg_cfg)
    if warmup:
        mg.warmup()
    return mg


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate on-demand cuRobo URDF and sphere configs.")
    ap.add_argument("--robot", type=str, default=None, help="Robot ID or query token (e.g. 'ur5e', 'so101')")
    ap.add_argument("--all", action="store_true", help="Generate cuRobo configs for all catalogued robots")
    ap.add_argument("--force", action="store_true", help="Regenerate even if cached")
    args = ap.parse_args()

    targets = load_robots() if args.all else [get_robot_spec(args.robot or "franka")]
    for spec in targets:
        yml = ensure_curobo_config(spec, force=args.force)
        meta = json.loads((yml.parent / "meta.json").read_text(encoding="utf-8"))
        print(
            f"{spec['robot_id']:44s} -> {yml}  "
            f"(links={meta['n_collision_links']}, spheres={meta['n_spheres_total']}, "
            f"base={meta['base_link']}, ee={meta['ee_link']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
