"""Unit tests for Checkpoint 3 upgrades (runs without Isaac Sim).

Covers:
  1. `VoxelReachabilityMap` (`build_voxel_map`, `is_reachable` with and without
     `from_above`, `sample_points`, `save`/`load` roundtrip, and `aabb_fill_ratio`).
  2. `assemble_dr_outer_fence` & `OuterFenceDRBounds` Pydantic validation across
     multiple catalogued `RobotSpec`s.
  3. Backward compatibility of `DiscoveredConfig` schema.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

_WS_ROOT = Path(__file__).resolve().parent.parent
_SKILLS = _WS_ROOT.parent
sys.path.insert(0, str(_WS_ROOT))
sys.path.insert(0, str(_SKILLS))
sys.path.insert(0, str(_SKILLS / "robot-library" / "scripts"))

from common.schemas import DiscoveredConfig, OuterFenceDRBounds  # noqa: E402
from probes.dr_bounds_probe import assemble_dr_outer_fence  # noqa: E402
from probes.workspace_probe import (  # noqa: E402
    VoxelReachabilityMap,
    build_voxel_map,
    compute_radial_reach_metrics,
    fit_aabb,
)
from robot_catalog import get_robot_spec  # noqa: E402


def test_voxel_map_reachable_and_from_above():
    # Hollow spherical shell at radius 0.5 m: AABB overstates volume massively,
    # center (0, 0, 0) is inside AABB yet UNREACHABLE in the voxel grid!
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(4000, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pts = (0.5 * dirs).astype(np.float32)

    # Top hemisphere (z > 0.1) points downward (-Z); bottom hemisphere points sideways (+X)
    app = np.zeros_like(pts)
    top_mask = pts[:, 2] > 0.1
    app[top_mask] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    app[~top_mask] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    vmap = build_voxel_map(pts, app, voxel_size=0.05, top_down_cone_deg=30.0)
    assert vmap.n_reachable > 0
    assert 0 < vmap.n_reachable_from_above < vmap.n_reachable

    # Origin (0,0,0) is inside the AABB [-0.5, 0.5]^3, yet NOT reachable in voxel grid!
    assert vmap.is_reachable(np.array([0.0, 0.0, 0.0])) is False
    assert vmap.is_reachable(np.array([0.0, 0.0, 0.48]), from_above=True) is True
    assert vmap.is_reachable(np.array([0.0, 0.0, -0.48]), from_above=False) is True
    assert vmap.is_reachable(np.array([0.0, 0.0, -0.48]), from_above=True) is False

    # Sampled points from `from_above=True` must all lie in upper hemisphere (z > 0)
    top_samples = vmap.sample_points(100, from_above=True, rng=np.random.default_rng(1))
    assert top_samples.shape == (100, 3)
    assert float(top_samples[:, 2].min()) > 0.0

    # Save / load roundtrip
    with tempfile.TemporaryDirectory() as td:
        p = vmap.save(Path(td) / "voxel_map.npz")
        vmap2 = VoxelReachabilityMap.load(p)
        assert vmap2.shape == vmap.shape
        assert vmap2.n_reachable == vmap.n_reachable
        assert vmap2.n_reachable_from_above == vmap.n_reachable_from_above
        np.testing.assert_array_equal(vmap2.reachable_from_above, vmap.reachable_from_above)

    # Radial reach metrics
    rad = compute_radial_reach_metrics(pts)
    assert 0.4 < rad["nominal_reach_radius_m"] <= rad["max_reach_radius_m"] + 1e-4
    aabb = fit_aabb(pts)
    aabb_vol = (aabb["x"][1] - aabb["x"][0]) * (aabb["y"][1] - aabb["y"][0]) * (aabb["z"][1] - aabb["z"][0])
    assert vmap.reachable_volume_m3 < 0.7 * aabb_vol


def test_dr_outer_fence_and_schema_compat():
    for rid in ("franka", "seeed_rebot_devarm", "universal_robots_ur5e__robotiq_2f85_v4"):
        spec = get_robot_spec(rid)
        fence = assemble_dr_outer_fence(
            spec,
            nominal_kp=400.0,
            nominal_kd=40.0,
            feasible_kp_range=(150.0, 1200.0),
            feasible_kd_range=(15.0, 160.0),
            nominal_reach_radius_m=0.5,
            max_reach_radius_m=0.7,
            success_threshold_m=0.008,
            max_stable_delay_steps=3,
            max_holdable_payload_kg=2.0,
            max_stable_joint_friction=0.3,
            max_stable_joint_armature=0.1,
        )
        validated = OuterFenceDRBounds.model_validate(fence)
        assert validated.robot_kp_scale[0] < 1.0 < validated.robot_kp_scale[1]
        assert validated.action_delay_steps == (0, 3)
        assert validated.beyond_nominal_xy_radius_m[1] > validated.object_pose_xy_radius_m[1]

    # Backward compatibility: minimal legacy discovered_config.json still validates
    legacy = {
        "robot": {"name": "franka"},
        "probes": {
            "workspace": {"x": [-0.8, 0.8], "y": [-0.8, 0.8], "z": [0.0, 1.1]},
            "controller_gains": {
                "kp": 2400.0, "kd": 100.0, "default_kp": 80.0, "default_kd": 4.0,
                "n_candidates": 1000, "n_feasible": 300,
                "steady_state_error_rad": 0.005, "settling_steps": 15, "seed": 42,
            },
        },
    }
    cfg = DiscoveredConfig.model_validate(legacy)
    assert cfg.robot.name == "franka"
    assert cfg.probes.dr_outer_fence is None


if __name__ == "__main__":
    test_voxel_map_reachable_and_from_above(); print("✓ voxel_map_reachable_and_from_above")
    test_dr_outer_fence_and_schema_compat(); print("✓ dr_outer_fence_and_schema_compat")
    print("\nALL CHECKPOINT 3 UNIT TESTS PASSED")
