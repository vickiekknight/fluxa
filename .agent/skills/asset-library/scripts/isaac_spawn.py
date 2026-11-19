"""Spawn catalogue assets in Isaac Lab with their settings actually applied.

    cfg = rigid_object_cfg(row, collision="convex_decomposition", pos=(0.5, 0.0, 0.05))

Import only after AppLauncher has started Isaac Sim: Isaac Lab's modules need
a running app.

Why not a plain UsdFileCfg: Isaac Lab's schema helpers (`apply_nested`) skip
instanced prims entirely, instance roots included, and SimReady puts both the
rigid body and its colliders on instanced prims. So `rigid_props` and any
collision override silently do nothing. spawn_deinstanced turns the spawned
copy's instances into real prims first. Found building sdf_speed_test.py on
2026-11-15; the env builder needs the same thing.
"""
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass
from pxr import PhysxSchema, Usd, UsdPhysics

from sources import REPO_ROOT

# Isaac Lab's lift cube settings (lift/config/franka/joint_pos_env_cfg.py):
# the solver settings a manipulated rigid object gets there.
DEFAULT_RIGID_PROPS = dict(
    solver_position_iteration_count=16, solver_velocity_iteration_count=1,
    max_angular_velocity=1000.0, max_linear_velocity=1000.0,
    max_depenetration_velocity=5.0, disable_gravity=False,
)
# "sdf" keeps the asset's own collision, which for SimReady is SDF.
COLLISION_SHAPES = ("sdf", "convex_decomposition", "convex_hull")


def collision_override(shape):
    """The Isaac Lab mesh-collision cfg for a shape; None keeps the asset's own."""
    if shape not in COLLISION_SHAPES:
        raise ValueError(f"unknown collision shape {shape!r}; one of {COLLISION_SHAPES}")
    return {
        "sdf": None,
        "convex_decomposition": sim_utils.ConvexDecompositionPropertiesCfg(),
        "convex_hull": sim_utils.ConvexHullPropertiesCfg(),
    }[shape]


@configclass
class CatalogUsdFileCfg(sim_utils.UsdFileCfg):
    # Collision approximation for every mesh collider; None keeps the asset's own.
    collision_override: object = None


@sim_utils.clone
def spawn_deinstanced(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """spawn_from_usd, then de-instance, then apply rigid_props and the
    collision override. Runs on env_0; @clone copies the result to the other
    envs."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg.replace(rigid_props=None),
                                    translation=translation, orientation=orientation, **kwargs)
    while True:
        instances = [p for p in Usd.PrimRange(prim) if p.IsInstance()]
        if not instances:
            break
        for instance in instances:
            instance.SetInstanceable(False)
    if cfg.rigid_props is not None:
        sim_utils.modify_rigid_body_properties(prim_path, cfg.rigid_props)
    if cfg.collision_override is not None:
        for p in Usd.PrimRange(prim):
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                sim_utils.modify_mesh_collision_properties(str(p.GetPath()), cfg.collision_override)
                if p.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI):
                    p.RemoveAPI(PhysxSchema.PhysxSDFMeshCollisionAPI)
    return prim


def usd_file_cfg(row, collision="sdf", rigid_props=None):
    """The spawner cfg for any catalogue row: `cfg.func(prim_path, cfg, translation=...)`
    spawns it de-instanced, with rigid_props on every rigid body and the
    collision override on every mesh collider."""
    return CatalogUsdFileCfg(
        func=spawn_deinstanced,
        usd_path=str(REPO_ROOT / row["root_usd"]),
        variants=row["variants"] or None,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(**(rigid_props or DEFAULT_RIGID_PROPS)),
        collision_override=collision_override(collision),
    )


def rigid_object_cfg(row, collision="sdf", pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0),
                     rigid_props=None, prim_path="{ENV_REGEX_NS}/Object"):
    """A RigidObjectCfg for a catalogue row (kind "rigid"), placed at pos."""
    if row["kind"] != "rigid":
        raise ValueError(f"{row['asset_id']} is {row['kind']}; RigidObjectCfg takes one rigid body")
    return RigidObjectCfg(
        prim_path=prim_path,
        init_state=RigidObjectCfg.InitialStateCfg(pos=list(pos), rot=list(rot)),
        spawn=usd_file_cfg(row, collision, rigid_props),
    )


def collider_approximations(stage, prim_path):
    """{approximation: count} of the colliders under prim_path, as the stage
    has them -- to check an override took instead of trusting it did."""
    counts = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path), Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            kind = (str(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get())
                    if p.HasAPI(UsdPhysics.MeshCollisionAPI) else p.GetTypeName().lower())
            counts[kind] = counts.get(kind, 0) + 1
    return counts
