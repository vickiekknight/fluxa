"""Read what the catalogue records about one SimReady asset from its USD.

    stage, variants = open_asset(root_usd)
    facts = read_facts(stage)

Needs only the OpenUSD Python bindings, not a running Isaac Sim. Isaac Sim's
Python has `pxr` only inside Kit, so outside it this uses usd-core from its
own folder (the Dockerfile installs it to /opt/usd-core) -- never from
site-packages, where a second pxr could shadow Kit's in the sim processes.
Inside Kit, Kit's own pxr is already importable and is used instead, so a sim
script should import this module after its app has started.

What the survey of downloaded assets showed (2026-11-05):
  - Colliders sit under instanceable prims, which a plain stage.Traverse()
    skips: without Usd.TraverseInstanceProxies() every asset had 0 colliders.
  - The root layer's customLayerData["SimReady_Metadata"] summarises mass,
    extents and rigid-body count. It matched the scene on every asset checked,
    but it is the publisher's claim, so the scene is read anyway and any
    disagreement becomes a warning instead of being trusted silently.
"""
import math
import os
import sys

USD_CORE_DIR = os.environ.get("FLUXA_USD_CORE", "/opt/usd-core")
try:
    import pxr  # noqa: F401
except ImportError:
    sys.path.insert(0, USD_CORE_DIR)
try:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
except ImportError as err:
    raise ImportError(
        f"OpenUSD bindings not found (looked in {USD_CORE_DIR}). Rebuild the image, or "
        f"install them into the running container: /isaac-sim/python.sh -m pip install "
        f"--target {USD_CORE_DIR} usd-core==26.11") from err

from catalog import WARNING_CODES  # noqa: E402

# The engine the catalogue describes an asset under: Isaac Lab 2.x is PhysX.
ENGINE = "PhysX"

JOINT_TYPES = {
    "PhysicsRevoluteJoint": "revolute",
    "PhysicsPrismaticJoint": "prismatic",
    "PhysicsFixedJoint": "fixed",
    "PhysicsSphericalJoint": "spherical",
    "PhysicsDistanceJoint": "distance",
    "PhysicsJoint": "generic",
}

# USD revolute limits are degrees. A range narrower than this is flagged:
# appliance_refrigerator_a01's shutter has 0..1.22, which reads like 70 deg
# written in radians.
SUSPICIOUS_REVOLUTE_RANGE_DEG = 5.0
# Scene vs metadata disagreement beyond this fraction is a warning.
METADATA_TOLERANCE = 0.05
# kg/m^3, just above osmium (~22,600), the densest material there is. Mass
# over bounding-box volume can only underestimate an object's density (the
# box holds air too), so anything above this is an authoring error: on
# 2026-11-05 it caught a 501-tonne exhaust manifold and a 34,000 kg/m^3 bulb.
MAX_PLAUSIBLE_DENSITY = 23_000.0

LABEL_PREFIX = "semantics:labels:"


def _num(value):
    """A finite float rounded for the catalogue, else None. USD stores
    float32, so 0.4 would otherwise read back as 0.4000000059604645."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, 6) if math.isfinite(value) else None


def _warn(warnings, code, message):
    """Record a catalogue warning. Codes are fixed (catalog.WARNING_CODES) so
    search can filter on them; an unknown one is a bug here, not in the data."""
    if code not in WARNING_CODES:
        raise ValueError(f"unknown warning code {code!r}; add it to catalog.WARNING_CODES")
    warnings.append({"code": code, "message": message})


def simready_metadata(stage):
    return dict(stage.GetRootLayer().customLayerData.get("SimReady_Metadata", {}))


def open_asset(root_usd):
    """Open root_usd with only the PhysX physics variant enabled.

    SimReady assets carry one variant set per engine (PhysX, Newton, MuJoCo),
    each Enabled/Disabled, listed under the metadata's Variants.Physics. The
    assets seen so far already default to PhysX only; the selection is made
    explicit so a publisher with other defaults reads the same way. It goes
    on the session layer, so nothing is written to the asset's files.

    Returns (stage, {variant set: selection}).
    """
    stage = Usd.Stage.Open(str(root_usd))
    engines = (simready_metadata(stage).get("Variants") or {}).get("Physics") or {}
    selections = {}
    with Usd.EditContext(stage, Usd.EditTarget(stage.GetSessionLayer())):
        for engine, spec in engines.items():
            prim = stage.GetPrimAtPath(spec.get("prim", "/"))
            name = spec.get("variantSetName", engine)
            if not prim or not prim.GetVariantSets().HasVariantSet(name):
                continue
            variant_set = prim.GetVariantSets().GetVariantSet(name)
            options = variant_set.GetVariantNames()
            enabled = spec.get("activateOption", "Enabled")
            choice = enabled if engine == ENGINE else next(
                (option for option in options if option != enabled), None)
            if choice in options:
                variant_set.SetVariantSelection(choice)
                selections[name] = choice
    return stage, selections


def _authored_mass(prim):
    """Mass in kg if authored; 0 means "derive it from density" in USD."""
    if not prim.HasAPI(UsdPhysics.MassAPI):
        return None
    mass = _num(UsdPhysics.MassAPI(prim).GetMassAttr().Get())
    return mass if mass else None


def _owning_body(prim, bodies):
    """Path of the nearest rigid-body ancestor (or prim itself), else None.
    PrimRange is pre-order, so ancestors are already in `bodies`."""
    while prim and prim.GetPath() not in bodies:
        prim = prim.GetParent()
    return prim.GetPath() if prim else None


def _add_collider(prim, bodies, colliders, materials):
    if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
        shape = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
    else:
        shape = prim.GetTypeName().lower()      # cube, sphere, capsule, ...
    colliders[shape] = colliders.get(shape, 0) + 1

    body = _owning_body(prim, bodies)
    if body is not None:
        mass = _authored_mass(prim)
        if mass is None:
            bodies[body]["unmassed_colliders"] += 1
        else:
            bodies[body]["collider_mass"] += mass

    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    if material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        api = UsdPhysics.MaterialAPI(material.GetPrim())
        materials[material.GetPrim().GetName()] = {
            "name": material.GetPrim().GetName(),
            "density": _num(api.GetDensityAttr().Get()),
            "static_friction": _num(api.GetStaticFrictionAttr().Get()),
            "dynamic_friction": _num(api.GetDynamicFrictionAttr().Get()),
            "restitution": _num(api.GetRestitutionAttr().Get()),
        }


def _target(relationship, root):
    """A joint body as a path relative to the default prim; None is the world."""
    targets = relationship.GetTargets()
    return str(targets[0].MakeRelativePath(root.GetPath())) if targets else None


def _joint(prim, root, meters_per_unit, warnings):
    joint = UsdPhysics.Joint(prim)
    kind = JOINT_TYPES.get(prim.GetTypeName(), prim.GetTypeName())
    info = {
        "name": prim.GetName(), "type": kind,
        "body0": _target(joint.GetBody0Rel(), root),
        "body1": _target(joint.GetBody1Rel(), root),
        "axis": None, "lower": None, "upper": None, "units": None,
        "drive": any(s.startswith("PhysicsDriveAPI") for s in prim.GetAppliedSchemas()),
    }
    # USD drops body targets that point outside an instance's prototype (it
    # logs "refers to a path outside the scope of the reference"); 5 SimReady
    # assets lose both bodies of a joint that way. One missing body means the
    # other is attached to the world, which pins a prop in place if fixed.
    if info["body0"] is None and info["body1"] is None:
        _warn(warnings, "joint_no_bodies",
              f"joint {prim.GetName()} connects no bodies, so it does nothing "
              f"in sim; the parts it should hold may come apart")
    elif info["body0"] is None or info["body1"] is None:
        _warn(warnings, "joint_to_world",
              f"joint {prim.GetName()} ({kind}) attaches its body to the world"
              + (", so that body can't move" if kind == "fixed" else ""))
    if kind in ("revolute", "prismatic"):
        typed = (UsdPhysics.RevoluteJoint if kind == "revolute" else UsdPhysics.PrismaticJoint)(prim)
        scale = 1.0 if kind == "revolute" else meters_per_unit
        lower = _num(typed.GetLowerLimitAttr().Get())
        upper = _num(typed.GetUpperLimitAttr().Get())
        info.update(
            axis=str(typed.GetAxisAttr().Get()),
            lower=None if lower is None else _num(lower * scale),
            upper=None if upper is None else _num(upper * scale),
            units="deg" if kind == "revolute" else "m",
        )
        if (kind == "revolute" and lower is not None and upper is not None
                and 0 < upper - lower < SUSPICIOUS_REVOLUTE_RANGE_DEG):
            _warn(
                warnings, "joint_maybe_radians",
                f"joint {prim.GetName()} turns only {upper - lower:.2f} deg; USD limits "
                f"are degrees, so it may have been authored in radians")
    return info


def read_facts(stage):
    """Physics, size and label facts for the stage's default prim, as
    JSON-ready values, plus warnings."""
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError("stage has no default prim")
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    up_axis = str(UsdGeom.GetStageUpAxis(stage))
    warnings = []

    bodies = {}          # path -> {kinematic, mass, collider_mass, unmassed_colliders}
    colliders, materials, labels, joints = {}, {}, {}, []
    articulation_root = False
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_root = True
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetPath()] = {
                "kinematic": bool(UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()),
                "mass": _authored_mass(prim), "collider_mass": 0.0, "unmassed_colliders": 0,
            }
        if prim.IsA(UsdPhysics.Joint):
            joints.append(_joint(prim, root, meters_per_unit, warnings))
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            _add_collider(prim, bodies, colliders, materials)
        for attr in prim.GetAttributes():
            if attr.GetName().startswith(LABEL_PREFIX):
                kind = attr.GetName()[len(LABEL_PREFIX):]
                labels.setdefault(kind, set()).update(str(v) for v in (attr.Get() or []))

    # A body's mass is its own authored mass, else the sum of its colliders'
    # -- but only if every collider has one; otherwise PhysX derives part of
    # it from density, which can't be read without simulating.
    mass, unknown = 0.0, 0
    for body in bodies.values():
        if body["mass"] is not None:
            mass += body["mass"]
        elif body["collider_mass"] > 0 and body["unmassed_colliders"] == 0:
            mass += body["collider_mass"]
        else:
            unknown += 1
    mass = _num(mass) if bodies and not unknown else None
    if unknown:
        _warn(warnings, "mass_unknown", f"{unknown} of {len(bodies)} rigid bodies have no authored mass "
                        f"(density only)")

    # Measured without the default prim's own transform: Isaac Lab places the
    # spawned prim itself. Purposes default + render leave out proxy/guide geometry.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeUntransformedBound(root).ComputeAlignedRange()
    if box.IsEmpty():
        bbox_min = bbox_max = size = None
        _warn(warnings, "no_geometry", "no geometry to measure a bounding box from")
    else:
        bbox_min = [_num(v * meters_per_unit) for v in box.GetMin()]
        bbox_max = [_num(v * meters_per_unit) for v in box.GetMax()]
        size = [_num(hi - lo) for lo, hi in zip(bbox_min, bbox_max)]
    xformable = UsdGeom.Xformable(root)
    if xformable and xformable.GetLocalTransformation() != Gf.Matrix4d(1.0):
        _warn(warnings, "root_transform", "default prim has its own transform; size is measured without it")
    if up_axis != "Z":
        _warn(warnings, "not_z_up", f"up axis is {up_axis}; Isaac Lab is Z-up")

    meta = simready_metadata(stage)
    meta_mass = _num(meta.get("mass"))
    mass_source = "scene" if mass is not None else None
    if mass is None and meta_mass:
        mass, mass_source = meta_mass, "metadata"
    elif mass is not None and meta_mass and abs(mass - meta_mass) > METADATA_TOLERANCE * meta_mass:
        _warn(warnings, "metadata_mass_mismatch", f"scene mass {mass:.4g} kg, metadata says {meta_mass:.4g} kg")
    if mass and size and all(side > 0 for side in size):
        density = mass / (size[0] * size[1] * size[2])
        if density > MAX_PLAUSIBLE_DENSITY:
            _warn(warnings, "impossible_density", f"mass {mass:.4g} kg in a {size} m box is at least "
                            f"{density:,.0f} kg/m^3, denser than any material: mass or "
                            f"scale is wrong")
    try:
        claimed = [float(v) for v in meta["asset_extents"]]
    except (KeyError, TypeError, ValueError):
        claimed = None
    if size and claimed and len(claimed) == 3 and any(
            abs(a - b) > max(METADATA_TOLERANCE * b, 0.001) for a, b in zip(size, claimed)):
        _warn(warnings, "metadata_size_mismatch", f"size {size} m, metadata asset_extents {[_num(v) for v in claimed]}")
    try:
        claimed_bodies = int(meta["rigid_body_count"])
    except (KeyError, TypeError, ValueError):
        claimed_bodies = None
    if claimed_bodies is not None and claimed_bodies != len(bodies):
        _warn(warnings, "metadata_body_count_mismatch", f"{len(bodies)} rigid bodies, metadata says {claimed_bodies}")

    return {
        "rigid_bodies": len(bodies),
        "kinematic_bodies": sum(body["kinematic"] for body in bodies.values()),
        "articulation_root": articulation_root,
        "joints": joints,
        "mass_kg": mass,
        "mass_source": mass_source,
        "size_m": size,
        "bbox_min_m": bbox_min,
        "bbox_max_m": bbox_max,
        "meters_per_unit": meters_per_unit,
        "up_axis": up_axis,
        "colliders": dict(sorted(colliders.items())),
        "physics_materials": sorted(materials.values(), key=lambda m: m["name"]),
        "labels": {kind: sorted(values) for kind, values in sorted(labels.items())},
        "warnings": warnings,
    }


def _prim_extent(prim):
    """Unscaled local (min, max) Vec3d of a Boundable prim from its geometry
    plugin first, falling back to its authored `extent` attribute. Several
    Isaac Nucleus props (DexCube) bake their xform scale into `extent`, which
    makes UsdGeom.BBoxCache apply that scale twice."""
    boundable = UsdGeom.Boundable(prim)
    ext = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default())
    if not ext or len(ext) != 2:
        ext = boundable.GetExtentAttr().Get(Usd.TimeCode.Default())
    if not ext or len(ext) != 2:
        return None
    return Gf.Range3d(Gf.Vec3d(*ext[0]), Gf.Vec3d(*ext[1]))


def _has_enabled_collider(prim, stop_prim):
    cur = prim
    while cur and cur.IsValid():
        if cur.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(cur).GetCollisionEnabledAttr().Get()
            if enabled is not False:
                return True
        if cur == stop_prim:
            break
        cur = cur.GetParent()
    return False


def reference_bounds(usd_path, variants=None):
    """Axis-aligned local bounding box of `usd_path` when referenced onto an
    Isaac Lab stage (Z-up, 1 m per unit), without the root prim's own
    transform: Isaac Lab overrides translation and orientation from
    `init_state`, and keeps `root_scale` unless `UsdFileCfg.scale` replaces it.

    Prefers collision geometry (`CollisionAPI`, including proxy/guide prims, so
    fixtures like SeattleLabTable report their tabletop collider rather than an
    overhead visual camera arch), falling back to default/render visuals.
    """
    src_stage = Usd.Stage.Open(str(usd_path))
    if src_stage is None or not src_stage.GetDefaultPrim():
        return None
    engines = (simready_metadata(src_stage).get("Variants") or {}).get("Physics") or {}

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    prim = stage.DefinePrim("/Asset")
    prim.GetReferences().AddReference(str(usd_path))

    for engine, spec in engines.items():
        rel_path = str(spec.get("prim", "/")).lstrip("/")
        target = stage.GetPrimAtPath(f"/Asset/{rel_path}" if rel_path and rel_path != src_stage.GetDefaultPrim().GetName() else "/Asset")
        name = spec.get("variantSetName", engine)
        if not target or not target.GetVariantSets().HasVariantSet(name):
            continue
        vset = target.GetVariantSets().GetVariantSet(name)
        options = vset.GetVariantNames()
        enabled = spec.get("activateOption", "Enabled")
        choice = enabled if engine == ENGINE else next((o for o in options if o != enabled), None)
        if choice in options:
            vset.SetVariantSelection(choice)
    for name, choice in (variants or {}).items():
        if prim.GetVariantSets().HasVariantSet(name):
            prim.GetVariantSets().GetVariantSet(name).SetVariantSelection(choice)

    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    root_world = xcache.GetLocalToWorldTransform(prim)
    root_scale = [_num(root_world.GetRow3(i).GetLength()) or 1.0 for i in range(3)]
    root_inv = root_world.GetInverse()

    coll_box, vis_box = Gf.Range3d(), Gf.Range3d()
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Gprim):
            continue
        img = UsdGeom.Imageable(p)
        ext = _prim_extent(p)
        if ext is None or ext.IsEmpty():
            continue
        rel = xcache.GetLocalToWorldTransform(p) * root_inv
        aligned = Gf.BBox3d(ext, rel).ComputeAlignedRange()
        if _has_enabled_collider(p, prim):
            coll_box.UnionWith(aligned)
        if img.ComputeVisibility(Usd.TimeCode.Default()) != UsdGeom.Tokens.invisible:
            if img.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                vis_box.UnionWith(aligned)

    chosen, source = (coll_box, "collision") if not coll_box.IsEmpty() else (vis_box, "visual")
    if chosen.IsEmpty():
        return None
    lo = [_num(v) for v in chosen.GetMin()]
    hi = [_num(v) for v in chosen.GetMax()]
    return {
        "bbox_min_m": lo,
        "bbox_max_m": hi,
        "size_m": [_num(b - a) for a, b in zip(lo, hi)],
        "root_scale": root_scale,
        "source": source,
    }
