"""How convex an asset's collision meshes are, to choose its collision shape.

    result = convexity(stage)            # stage from usd_facts.open_asset
    shape = recommend_collision(result["solidity"])

Solidity is a mesh's volume over its convex hull's volume: 1.0 for a box or a
can, low for anything a hull would fill in (a mug's inside, a bowl, the gap
between a hammer's head and handle). The SDF speed test (2026-11-15) put
convex_hull at the cube's speed and convex_decomposition at 1.36x, against
2.44x for SDF, so: convex shapes get a hull, concave ones a decomposition.

Measured on 2026-11-15: dishware_mug_a01 0.09, kitchenware_bowl_k01 0.19,
kitchenware_mug_a01 0.45, tool_hammer_a03 0.54 (voxel), food_beverage_can_c01
0.96, box_flat_brown_b15 1.09 (voxel, clamped to 1.0).

Uses trimesh (in the container, from cuRobo) and usd_facts's pxr.
"""
import numpy as np
import trimesh

import usd_facts  # noqa: F401  -- outside Kit, this is what makes pxr importable
from pxr import Usd, UsdGeom, UsdPhysics

# At or above this solidity a convex hull loses little shape. Between the can
# (0.96) and the most solid concave asset measured (0.54).
CONVEX_SOLIDITY = 0.9
# Voxel pitch, as a fraction of a mesh's largest extent, when the mesh isn't
# watertight and has no exact volume. Voxels round surfaces outward, so thin
# shapes can come out above 1.0; those are clamped.
VOXEL_FRACTION = 1 / 64


def _collider_meshes(stage):
    """(path, trimesh) of every mesh collider, in the default prim's frame."""
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    to_root = cache.GetLocalToWorldTransform(root).GetInverse()
    meshes = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not (prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh)):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        # USD matrices act on row vectors: p' = p @ M.
        matrix = np.array(cache.GetLocalToWorldTransform(prim) * to_root)
        points = points @ matrix[:3, :3] + matrix[3, :3]
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        faces, start = [], 0
        for count in counts:                       # fan-triangulate each polygon
            faces += [(indices[start], indices[start + j], indices[start + j + 1])
                      for j in range(1, count - 1)]
            start += count
        if faces:
            meshes.append((str(prim.GetPath()), trimesh.Trimesh(points, np.array(faces), process=True)))
    return meshes


def solidity_of(mesh):
    """(solidity, method) of one trimesh; (None, None) if its hull is flat."""
    hull_volume = mesh.convex_hull.volume
    if hull_volume <= 0:
        return None, None
    if mesh.is_volume:
        volume, method = mesh.volume, "exact"
    else:
        volume, method = mesh.voxelized(max(mesh.extents) * VOXEL_FRACTION).fill().volume, "voxel"
    return round(min(volume / hull_volume, 1.0), 3), method


def convexity(stage):
    """Solidity of each mesh collider, and of the asset: the least solid
    collider, because each collider gets its own approximation and the most
    concave one decides how much shape a hull would lose."""
    colliders = []
    for path, mesh in _collider_meshes(stage):
        value, method = solidity_of(mesh)
        colliders.append({"path": path, "solidity": value, "method": method,
                          "watertight": bool(mesh.is_watertight)})
    known = [c["solidity"] for c in colliders if c["solidity"] is not None]
    return {
        "solidity": min(known) if known else None,
        "method": ("voxel" if any(c["method"] == "voxel" for c in colliders) else "exact") if known else None,
        "colliders": colliders,
    }


def recommend_collision(solidity):
    """convex_hull for convex shapes, convex_decomposition otherwise -- and when
    the solidity is unknown, since a decomposition can't lose much shape."""
    return "convex_hull" if solidity is not None and solidity >= CONVEX_SOLIDITY else "convex_decomposition"
