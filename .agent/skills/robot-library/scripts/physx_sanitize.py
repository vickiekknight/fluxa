"""Sanitize OpenUSD robot stages for PhysX / Isaac Lab compatibility.

MuJoCo-exported `usd_structured` assets (used across `newton-assets`) nest child
`PhysicsRigidBodyAPI` prims inside parent `PhysicsRigidBodyAPI` prims with
parent-relative transforms (`/base/shoulder/upper_arm/...`). Omniverse PhysX
(`omni.physicsschema.plugin`) rejects nested rigid bodies without xformstack
resets, and `!resetXformStack!` breaks multi-environment cloning (`env_origins`).

`ensure_physx_flat_hierarchy(usd_path, out_dir)` detects nested `RigidBodyAPI`
prims algorithmically and, when present, flattens and reparents rigid bodies
bottom-up under `/<defaultPrim>/Links/<body_name>`, preserving every mesh,
collider, and joint world transform to machine precision and remapping all USD
relationships (`body0`, `body1`, `filteredPairs`, `mjc:target`, `mjc:path`,
`newton:mimicJoint`). Stages that are already flat are returned untouched.
"""
from collections import defaultdict, deque
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from usd_robot_facts import RAD_PER_DEG, Gf, Usd, UsdGeom, UsdPhysics, _read_joint_drive, _read_mjc_actuators  # noqa: E402
from pxr import Sdf  # noqa: E402


def _body_collision_aabb_w(body_prim: Usd.Prim, xcache: UsdGeom.XformCache, pad: float = 0.008) -> Gf.Range3d:
    """World-space collision AABB of `body_prim`'s own colliders, padded by `pad` meters."""
    box = Gf.Range3d()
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
        boundable = UsdGeom.Boundable(p)
        ext = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default()) or boundable.GetExtentAttr().Get()
        if not ext or len(ext) != 2:
            continue
        r = Gf.Range3d(Gf.Vec3d(*ext[0]), Gf.Vec3d(*ext[1]))
        if not r.IsEmpty():
            box.UnionWith(Gf.BBox3d(r, xcache.GetLocalToWorldTransform(p)).ComputeAlignedRange())
    if box.IsEmpty():
        return box
    pvec = Gf.Vec3d(pad, pad, pad)
    return Gf.Range3d(box.GetMin() - pvec, box.GetMax() + pvec)


def apply_cluster_collision_filters(stage: Usd.Stage, extra_pairs: list[tuple[str, str]] | None = None) -> None:
    """Filter collisions across welded FixedJoint clusters, their immediate
    joint neighbors, and any links whose colliders already overlap in the
    stage's authored rest pose."""
    dp = stage.GetDefaultPrim()
    if not dp or not dp.IsValid():
        return

    bodies: dict[str, Usd.Prim] = {}
    fixed_adj: dict[str, set[str]] = defaultdict(set)
    movable_neighbors: dict[str, set[str]] = defaultdict(set)

    for p in Usd.PrimRange(dp):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            if UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False:
                bodies[str(p.GetPath())] = p
    for p in Usd.PrimRange(dp):
        if not p.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(p)
        if j.GetJointEnabledAttr().Get() is False:
            continue
        t0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        t1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        b0 = t0[0] if t0 and t0[0] in bodies else None
        b1 = t1[0] if t1 and t1[0] in bodies else None
        if not (b0 and b1):
            continue
        if p.IsA(UsdPhysics.FixedJoint):
            fixed_adj[b0].add(b1)
            fixed_adj[b1].add(b0)
        else:
            movable_neighbors[b0].add(b1)
            movable_neighbors[b1].add(b0)

    pair_map: dict[str, set[str]] = defaultdict(set)

    visited: set[str] = set()
    for start_bp in sorted(bodies):
        if start_bp in visited:
            continue
        cluster: set[str] = set()
        q = deque([start_bp])
        while q:
            cur = q.popleft()
            if cur in cluster:
                continue
            cluster.add(cur)
            visited.add(cur)
            for nxt in fixed_adj.get(cur, ()):
                if nxt not in cluster:
                    q.append(nxt)
        cluster_neighbors: set[str] = set()
        for bp in cluster:
            cluster_neighbors.update(movable_neighbors.get(bp, ()))
        for bp in cluster:
            pair_map[bp].update((cluster | cluster_neighbors) - {bp})

    # Also filter any pair of rigid bodies whose colliders already overlap in the
    # authored rest pose (e.g. wrist housing / rear wrist camera / EOAT bracket seams).
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    aabbs = {bp: _body_collision_aabb_w(bprim, xcache) for bp, bprim in bodies.items()}
    bp_list = sorted(bodies)
    for i in range(len(bp_list)):
        bi = bp_list[i]
        box_i = aabbs[bi]
        if box_i.IsEmpty():
            continue
        for j_idx in range(i + 1, len(bp_list)):
            bj = bp_list[j_idx]
            box_j = aabbs[bj]
            if box_j.IsEmpty():
                continue
            inter = Gf.Range3d.GetIntersection(box_i, box_j)
            if not inter.IsEmpty():
                pair_map[bi].add(bj)
                pair_map[bj].add(bi)

    for a, b in (extra_pairs or ()):
        if a in bodies and b in bodies and a != b:
            pair_map[a].add(b)
            pair_map[b].add(a)

    for bp, targets_to_add in sorted(pair_map.items()):
        if not targets_to_add:
            continue
        bprim = bodies[bp]
        if bprim.IsInstanceable():
            continue
        fp = UsdPhysics.FilteredPairsAPI.Apply(bprim)
        existing = {str(t) for t in fp.GetFilteredPairsRel().GetTargets()}
        merged = sorted(existing | targets_to_add)
        if len(merged) != len(existing):
            fp.CreateFilteredPairsRel().SetTargets([Sdf.Path(m) for m in merged])


def has_nested_or_deep_rigid_bodies(stage: Usd.Stage) -> bool:
    """Return True if any enabled `PhysicsRigidBodyAPI` prim sits deeper than
    1 level below `defaultPrim`, OR if any movable joint lacks `PhysicsDriveAPI`
    (PhysX ignores runtime stiffness/targets on joints spawned without a DriveAPI)."""
    dp = stage.GetDefaultPrim()
    if not dp or not dp.IsValid():
        return False
    if _pinned_rigid_articulation_roots(stage):
        return True
    for p in Usd.PrimRange(dp, Usd.TraverseInstanceProxies()):
        if p == dp:
            continue
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            if UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False:
                if p.GetParent() != dp:
                    return True
        if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint):
            if not bool(p.GetAttribute("physics:excludeFromArticulation").Get()):
                if not any(s.startswith("PhysicsDriveAPI:") for s in p.GetAppliedSchemas()):
                    return True
    return False


has_nested_rigid_bodies = has_nested_or_deep_rigid_bodies


def _pinned_rigid_articulation_roots(stage: Usd.Stage) -> list[Usd.Prim]:
    """Rigid bodies carrying `ArticulationRootAPI` that are also pinned to a
    non-rigid prim (world or `defaultPrim`) by a fixed joint.

    PhysX treats such a pin as a maximal-coordinate constraint (floating
    articulation + external joint) rather than a fixed base, and Isaac Lab's
    cloner cannot relocate that joint's anchor per env.
    """
    dp = stage.GetDefaultPrim()
    if not dp or not dp.IsValid():
        return []
    roots = [p for p in Usd.PrimRange(dp)
             if p.HasAPI(UsdPhysics.ArticulationRootAPI) and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    out = []
    for r in roots:
        rp = str(r.GetPath())
        for p in Usd.PrimRange(dp):
            if not p.IsA(UsdPhysics.FixedJoint):
                continue
            j = UsdPhysics.Joint(p)
            if j.GetJointEnabledAttr().Get() is False:
                continue
            t0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
            t1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
            ends = t0 + t1
            other = [t for t in ends if t != rp]
            if rp in ends and all(not stage.GetPrimAtPath(t).HasAPI(UsdPhysics.RigidBodyAPI) for t in other):
                out.append(r)
                break
    return out


def hoist_articulation_root(stage: Usd.Stage) -> bool:
    """Move `ArticulationRootAPI` (and PhysX articulation attrs) from a pinned
    rigid base body up to `defaultPrim`, making the articulation fixed-base."""
    dp = stage.GetDefaultPrim()
    pinned = _pinned_rigid_articulation_roots(stage)
    if not pinned:
        return False
    for r in pinned:
        attrs = {a.GetName(): a.Get() for a in r.GetAttributes()
                 if a.GetName().startswith(("physics:articulation", "physxArticulation:"))
                 and a.HasAuthoredValue()}
        schemas = [s for s in r.GetAppliedSchemas() if "Articulation" in s]
        for s in schemas:
            r.RemoveAppliedSchema(s)
            if not dp.HasAPI(UsdPhysics.ArticulationRootAPI) or s != "PhysicsArticulationRootAPI":
                dp.AddAppliedSchema(s)
        for name, val in attrs.items():
            a = r.GetAttribute(name)
            dst = dp.CreateAttribute(name, a.GetTypeName())
            dst.Set(val)
            r.RemoveProperty(name)
    return True


def _quatf_from_matrix(m: Gf.Matrix4d) -> Gf.Quatf:
    qd = m.RemoveScaleShear().ExtractRotationQuat().GetNormalized()
    im = qd.GetImaginary()
    return Gf.Quatf(float(qd.GetReal()), Gf.Vec3f(float(im[0]), float(im[1]), float(im[2])))


def _vec3f(v: Gf.Vec3d) -> Gf.Vec3f:
    return Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))


def flatten_rigid_body_hierarchy(src_usd: str | Path, out_usd: str | Path) -> Path:
    """Flatten sublayers and un-nest all `RigidBodyAPI` prims under `/<root>/Links`."""
    src_path = Path(src_usd).resolve()
    out_path = Path(out_usd).resolve()
    src_stage = Usd.Stage.Open(str(src_path))
    if not src_stage or not src_stage.GetDefaultPrim():
        raise ValueError(f"Cannot open USD with defaultPrim: {src_path}")

    dp_name = src_stage.GetDefaultPrim().GetName()
    flat_layer = src_stage.Flatten()
    stage = Usd.Stage.Open(flat_layer)
    dp = stage.GetPrimAtPath(f"/{dp_name}")
    stage.SetDefaultPrim(dp)

    # Remove any top-level sibling PhysicsScene outside defaultPrim, and delete
    # any explicitly disabled joints (`physics:jointEnabled == False`) so PhysX
    # never instantiates ghost/world-pinning joints from composed sub-assets.
    root_layer = stage.GetRootLayer()
    for top in list(stage.GetPseudoRoot().GetChildren()):
        if top != dp and top.IsA(UsdPhysics.Scene):
            stage.RemovePrim(top.GetPath())
    disabled_joints = [
        p.GetPath() for p in Usd.PrimRange(dp)
        if p.IsA(UsdPhysics.Joint) and UsdPhysics.Joint(p).GetJointEnabledAttr().Get() is False
    ]
    for jp in disabled_joints:
        stage.RemovePrim(jp)

    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    m_dp_inv = xc.GetLocalToWorldTransform(dp).GetInverse()

    body_paths: list[str] = []
    rel_transforms: dict[str, tuple[Gf.Vec3d, Gf.Quatf, Gf.Vec3f]] = {}
    for p in Usd.PrimRange(dp):
        if p == dp:
            continue
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            if UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False:
                bp = str(p.GetPath())
                body_paths.append(bp)
                m_rel = xc.GetLocalToWorldTransform(p) * m_dp_inv
                scale = Gf.Vec3f(
                    float(m_rel.GetRow3(0).GetLength()),
                    float(m_rel.GetRow3(1).GetLength()),
                    float(m_rel.GetRow3(2).GetLength()),
                )
                pos = m_rel.ExtractTranslation()
                quat = _quatf_from_matrix(m_rel)
                rel_transforms[bp] = (pos, quat, scale)

    # Place every rigid body directly 1 level under `/<dp_name>/<unique_name>`
    # (matching Isaac Lab's `panda_instanceable.usd` so `{ENV_REGEX_NS}/Robot/.*`
    # matches every rigid body for ContactSensor and PhysX views).
    existing_top_non_bodies = {
        ch.GetName() for ch in dp.GetChildren()
        if not ch.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    used_names: set[str] = set(existing_top_non_bodies)
    old_to_new: dict[str, str] = {}
    for bp in sorted(body_paths, key=lambda s: (s.count("/"), s)):
        base_name = Path(bp).name
        cand = base_name
        if bp == f"/{dp_name}/{cand}" and cand not in (used_names - existing_top_non_bodies):
            used_names.add(cand)
            old_to_new[bp] = bp
            continue
        k = 1
        while cand in used_names:
            cand = f"{base_name}_{k}"
            k += 1
        used_names.add(cand)
        old_to_new[bp] = f"/{dp_name}/{cand}"

    # Reparent deepest rigid bodies first so moving a child never drags nested
    # sibling rigid bodies along with their parent.
    edit = Sdf.BatchNamespaceEdit()
    moves = [bp for bp in sorted(body_paths, key=lambda s: (-s.count("/"), s)) if old_to_new[bp] != bp]
    for bp in moves:
        edit.Add(Sdf.NamespaceEdit(Sdf.Path(bp), Sdf.Path(old_to_new[bp])))
    if moves and not root_layer.Apply(edit):
        raise RuntimeError(f"Failed to apply Sdf.BatchNamespaceEdit when flattening {src_path}")

    # Remap every relationship target (`physics:body0`, `physics:body1`, `filteredPairs`,
    # `mjc:target`, `mjc:path`, `newton:mimicJoint`, `material:binding`, etc.)
    # using longest-prefix matching!
    prefixes = sorted(old_to_new.items(), key=lambda kv: -len(kv[0]))

    def _remap_path(p_str: str) -> str:
        for old_p, new_p in prefixes:
            if p_str == old_p:
                return new_p
            if p_str.startswith(old_p + "/"):
                return new_p + p_str[len(old_p):]
        return p_str

    for prim in stage.Traverse():
        for rel in prim.GetRelationships():
            targets = rel.GetTargets()
            if not targets:
                continue
            new_targets = []
            changed = False
            for t in targets:
                mapped = _remap_path(str(t))
                if mapped != str(t):
                    changed = True
                new_targets.append(Sdf.Path(mapped))
            if changed:
                rel.SetTargets(new_targets)

    # Restore exact `defaultPrim`-relative transforms on every moved rigid body.
    for old_bp, new_bp in old_to_new.items():
        bprim = stage.GetPrimAtPath(new_bp)
        pos, quat, scale = rel_transforms[old_bp]
        for attr in list(bprim.GetAttributes()):
            if attr.GetName().startswith("xformOp:"):
                bprim.RemoveProperty(attr.GetName())
        xf = UsdGeom.Xformable(bprim)
        xf.ClearXformOpOrder()
        xf.SetResetXformStack(False)
        xf.AddTranslateOp().Set(pos)
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(quat)
        if any(abs(float(scale[i]) - 1.0) > 1e-5 for i in range(3)):
            xf.AddScaleOp().Set(scale)

    # Also ensure any world-pinning FixedJoint inside `dp` points `body0` at `dp`
    # (not `[]` global world origin) so moving `/World/envs/env_i/Robot` moves
    # the fixed joint anchor with the environment origin!
    xc_after = UsdGeom.XformCache(Usd.TimeCode.Default())
    m_dp_after_inv = xc_after.GetLocalToWorldTransform(dp).GetInverse()
    for p in Usd.PrimRange(dp):
        if not p.IsA(UsdPhysics.FixedJoint):
            continue
        j = UsdPhysics.FixedJoint(p)
        t0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        t1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        p0 = stage.GetPrimAtPath(t0[0]) if t0 else None
        p1 = stage.GetPrimAtPath(t1[0]) if t1 else None
        b0_body = bool(p0 and p0.IsValid() and p0.HasAPI(UsdPhysics.RigidBodyAPI))
        b1_body = bool(p1 and p1.IsValid() and p1.HasAPI(UsdPhysics.RigidBodyAPI))
        if not b0_body and b1_body:
            m_b1_rel = (xc_after.GetLocalToWorldTransform(p1) * m_dp_after_inv).RemoveScaleShear()
            j.CreateBody0Rel().SetTargets([dp.GetPath()])
            j.CreateLocalPos0Attr().Set(_vec3f(m_b1_rel.ExtractTranslation()))
            j.CreateLocalRot0Attr().Set(_quatf_from_matrix(m_b1_rel))
            j.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            j.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

    # Ensure every non-excluded movable joint carries `UsdPhysics.DriveAPI` so
    # PhysX creates an active joint drive that responds to Isaac Lab's
    # `ImplicitActuatorCfg` stiffness, damping, and position targets!
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    mjc_map = _read_mjc_actuators(dp)
    for p in Usd.PrimRange(dp):
        if not (p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)):
            continue
        if bool(p.GetAttribute("physics:excludeFromArticulation").Get()):
            continue
        if any(s.startswith("PhysicsDriveAPI:") for s in p.GetAppliedSchemas()):
            continue
        is_rev = p.IsA(UsdPhysics.RevoluteJoint)
        jtype = "revolute" if is_rev else "prismatic"
        drive_info = _read_joint_drive(p, jtype, mpu, mjc_map)
        tok = "angular" if is_rev else "linear"
        if p.IsInstanceable():
            p.SetInstanceable(False)
        drv = UsdPhysics.DriveAPI.Apply(p, tok)
        drv.CreateTypeAttr("force")
        usd_scale = RAD_PER_DEG if is_rev else mpu
        kp_val = float(drive_info["kp"]) * usd_scale if drive_info["actuated"] else 0.0
        kd_val = float(drive_info["kd"]) * usd_scale if drive_info["actuated"] else 0.0
        drv.CreateStiffnessAttr(kp_val)
        drv.CreateDampingAttr(kd_val)
        if drive_info["effort_limit"] is not None and drive_info.get("source") != "mjc_tendon":
            drv.CreateMaxForceAttr(float(drive_info["effort_limit"]))

    apply_cluster_collision_filters(stage)
    hoist_articulation_root(stage)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    stage.Export(str(out_path))
    return out_path


def ensure_physx_flat_hierarchy(usd_path: str | Path, sanitized_dir: Path) -> Path:
    """Return `Path(usd_path)` if already flat; otherwise write and return a
    flattened, PhysX-compatible USD under `sanitized_dir`."""
    src = Path(usd_path).resolve()
    st = Usd.Stage.Open(str(src))
    if not st or not has_nested_or_deep_rigid_bodies(st):
        return src
    digest = hashlib.sha1(f"v6:{src}:{src.stat().st_mtime_ns}".encode("utf-8")).hexdigest()[:10]
    out_usd = sanitized_dir / f"{src.stem}_{digest}.usdc"
    if not out_usd.is_file():
        flatten_rigid_body_hierarchy(src, out_usd)
    return out_usd
