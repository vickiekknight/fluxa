"""Workspace probe: discovers reachable end-effector region and 3D voxel reachability map via batched FK.

Algorithm:
1. Sample N arm-joint configurations within joint limits (holding gripper/passive
   joints at their default pose), or consume pre-filtered self-collision-free
   configs from `joint_limits_probe`.
2. Write configs to parallel envs and read back EE positions & orientations in
   the world-aligned robot-base frame (`body_pos_w - root_pos_w`).
3. Rotate `approach_axis_ee` by each config's EE orientation to test top-down
   approachability (`approach_w_z <= -cos(top_down_cone_deg)`).
4. Build a 3D `VoxelReachabilityMap` (`reachable`, `reachable_from_above`,
   `sample_counts`, `approach_down_cos_min`), compute radial reach metrics
   (nominal core reach vs. outer/beyond-nominal shell), and fit the AABB.
"""
from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


@dataclass
class VoxelReachabilityMap:
    """3D voxel grid recording reachable and top-down-reachable EE voxels."""

    origin: np.ndarray                 # (3,) float32 world-aligned base-frame corner of voxel (0,0,0)
    voxel_size: float                  # edge length in meters
    reachable: np.ndarray              # (nx, ny, nz) bool
    reachable_from_above: np.ndarray   # (nx, ny, nz) bool
    sample_counts: np.ndarray          # (nx, ny, nz) int32
    approach_down_cos_min: np.ndarray  # (nx, ny, nz) float32; min approach_w_z (-1 = straight down)
    top_down_cone_deg: float = 30.0

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(s) for s in self.reachable.shape)

    @property
    def n_reachable(self) -> int:
        return int(self.reachable.sum())

    @property
    def n_reachable_from_above(self) -> int:
        return int(self.reachable_from_above.sum())

    @property
    def reachable_volume_m3(self) -> float:
        return float(self.n_reachable) * (self.voxel_size ** 3)

    @property
    def reachable_from_above_volume_m3(self) -> float:
        return float(self.n_reachable_from_above) * (self.voxel_size ** 3)

    def _voxel_centers(self, mask: np.ndarray) -> np.ndarray:
        idx = np.argwhere(mask)
        if idx.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return (self.origin[None, :] + (idx.astype(np.float32) + 0.5) * float(self.voxel_size)).astype(np.float32)

    def is_reachable(self, points_xyz: np.ndarray, *, from_above: bool = False) -> np.ndarray:
        """Query whether 3D points `(M, 3)` (or `(3,)`) fall inside a reachable voxel."""
        pts = np.asarray(points_xyz, dtype=np.float32)
        single = pts.ndim == 1
        if single:
            pts = pts[None, :]
        idx = np.floor((pts - self.origin[None, :]) / float(self.voxel_size)).astype(np.int64)
        nx, ny, nz = self.shape
        in_bounds = (
            (idx[:, 0] >= 0) & (idx[:, 0] < nx)
            & (idx[:, 1] >= 0) & (idx[:, 1] < ny)
            & (idx[:, 2] >= 0) & (idx[:, 2] < nz)
        )
        grid = self.reachable_from_above if from_above else self.reachable
        out = np.zeros(pts.shape[0], dtype=bool)
        if np.any(in_bounds):
            valid_idx = idx[in_bounds]
            out[in_bounds] = grid[valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]]
        return bool(out[0]) if single else out

    def sample_points(
        self,
        n: int,
        *,
        from_above: bool = False,
        z_range: Optional[tuple[float, float]] = None,
        min_count: int = 1,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Uniformly sample `n` 3D points inside occupied voxels (with optional
        top-down, z-band, and density filters)."""
        grid = self.reachable_from_above if from_above else self.reachable
        mask = grid & (self.sample_counts >= int(min_count))
        centers = self._voxel_centers(mask)
        if z_range is not None and centers.shape[0] > 0:
            z_lo, z_hi = float(z_range[0]), float(z_range[1])
            keep = (centers[:, 2] >= z_lo) & (centers[:, 2] <= z_hi)
            centers = centers[keep]
        if centers.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        gen = rng if rng is not None else np.random.default_rng(0)
        chosen = centers[gen.integers(0, centers.shape[0], size=int(n))]
        jitter = gen.uniform(-0.5 * self.voxel_size, 0.5 * self.voxel_size, size=(int(n), 3)).astype(np.float32)
        return chosen + jitter

    def from_above_bounds(self) -> Optional[dict[str, tuple[float, float]]]:
        centers = self._voxel_centers(self.reachable_from_above)
        if centers.shape[0] == 0:
            return None
        half = 0.5 * float(self.voxel_size)
        return {
            "x": (float(centers[:, 0].min() - half), float(centers[:, 0].max() + half)),
            "y": (float(centers[:, 1].min() - half), float(centers[:, 1].max() + half)),
            "z": (float(centers[:, 2].min() - half), float(centers[:, 2].max() + half)),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            origin=self.origin.astype(np.float32),
            voxel_size=np.array([float(self.voxel_size)], dtype=np.float32),
            reachable=self.reachable.astype(bool),
            reachable_from_above=self.reachable_from_above.astype(bool),
            sample_counts=self.sample_counts.astype(np.int32),
            approach_down_cos_min=self.approach_down_cos_min.astype(np.float32),
            top_down_cone_deg=np.array([float(self.top_down_cone_deg)], dtype=np.float32),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "VoxelReachabilityMap":
        data = np.load(Path(path))
        return cls(
            origin=np.asarray(data["origin"], dtype=np.float32),
            voxel_size=float(data["voxel_size"][0]),
            reachable=np.asarray(data["reachable"], dtype=bool),
            reachable_from_above=np.asarray(data["reachable_from_above"], dtype=bool),
            sample_counts=np.asarray(data["sample_counts"], dtype=np.int32),
            approach_down_cos_min=np.asarray(data["approach_down_cos_min"], dtype=np.float32),
            top_down_cone_deg=float(data["top_down_cone_deg"][0]),
        )


def build_voxel_map(
    point_cloud: np.ndarray,
    approach_w: Optional[np.ndarray] = None,
    *,
    voxel_size: float = 0.05,
    top_down_cone_deg: float = 30.0,
) -> VoxelReachabilityMap:
    """Voxelize `point_cloud` `(N, 3)` and optionally mark voxels reachable
    from above where `approach_w[:, 2] <= -cos(top_down_cone_deg)`."""
    pts = np.asarray(point_cloud, dtype=np.float32)
    vs = float(voxel_size)
    if vs <= 0.0:
        raise ValueError(f"voxel_size must be > 0, got {vs}")
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(f"point_cloud must have shape (N>=1, 3), got {pts.shape}")

    pmin = pts.min(axis=0)
    pmax = pts.max(axis=0)
    # Snap origin to multiples of voxel_size for clean grid alignment
    origin = (np.floor(pmin / vs) * vs).astype(np.float32)
    hi_idx = np.floor((pmax - origin) / vs).astype(np.int64)
    shape = tuple(int(h) + 1 for h in hi_idx)

    idx = np.floor((pts - origin[None, :]) / vs).astype(np.int64)
    idx = np.clip(idx, 0, np.array(shape, dtype=np.int64) - 1)

    counts = np.zeros(shape, dtype=np.int32)
    np.add.at(counts, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)
    reachable = counts > 0

    down_cos_min = np.ones(shape, dtype=np.float32)
    reachable_from_above = np.zeros(shape, dtype=bool)
    if approach_w is not None:
        app = np.asarray(approach_w, dtype=np.float32)
        if app.shape == pts.shape:
            az = app[:, 2]
            np.minimum.at(down_cos_min, (idx[:, 0], idx[:, 1], idx[:, 2]), az)
            cos_thresh = -math.cos(math.radians(float(top_down_cone_deg)))
            reachable_from_above = reachable & (down_cos_min <= cos_thresh)

    return VoxelReachabilityMap(
        origin=origin,
        voxel_size=vs,
        reachable=reachable,
        reachable_from_above=reachable_from_above,
        sample_counts=counts,
        approach_down_cos_min=down_cos_min,
        top_down_cone_deg=float(top_down_cone_deg),
    )


def compute_radial_reach_metrics(point_cloud: np.ndarray) -> dict[str, float | tuple[float, float]]:
    """Compute nominal horizontal reach (p90), max 3D reach, and beyond-nominal shell."""
    pts = np.asarray(point_cloud, dtype=np.float32)
    r_xy = np.linalg.norm(pts[:, :2], axis=1)
    r_3d = np.linalg.norm(pts, axis=1)
    r_nom = float(np.percentile(r_xy, 90))
    r_max_xy = float(r_xy.max())
    r_max_3d = float(r_3d.max())
    return {
        "nominal_reach_radius_m": round(r_nom, 5),
        "max_reach_radius_m": round(r_max_3d, 5),
        "beyond_nominal_shell_m": (round(r_nom, 5), round(max(r_max_xy, r_nom + 1e-3), 5)),
    }


def _quat_rotate_vec(quat_wxyz: torch.Tensor, vec3: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector `vec3` `(3,)` by batch of `(w, x, y, z)` quaternions `(N, 4)`."""
    w = quat_wxyz[:, 0:1]
    xyz = quat_wxyz[:, 1:4]
    v = vec3.to(device=quat_wxyz.device, dtype=quat_wxyz.dtype).unsqueeze(0).expand_as(xyz)
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


@dataclass
class WorkspaceProbeResult:
    bounds: dict                                        # {"x": [min, max], "y": [...], "z": [...]}
    point_cloud: np.ndarray                             # shape (N, 3), EE positions in robot-base frame
    n_sampled: int
    n_valid: int
    runtime_seconds: float
    ee_frame: str
    approach_w: Optional[np.ndarray] = None             # shape (N, 3), world-space gripper approach axis
    voxel_map: Optional[VoxelReachabilityMap] = None
    nominal_reach_radius_m: Optional[float] = None
    max_reach_radius_m: Optional[float] = None
    beyond_nominal_shell_m: Optional[tuple[float, float]] = None
    aabb_fill_ratio: Optional[float] = None
    safe_filtered: bool = False


def sample_configs(lo: torch.Tensor, hi: torch.Tensor, num_envs: int,
                   generator: torch.Generator) -> torch.Tensor:
    """Sample joint configurations uniformly within [lo, hi]."""
    n_joints = lo.shape[0]
    u = torch.rand((num_envs, n_joints), generator=generator, device=lo.device)
    return lo + u * (hi - lo)


def fit_aabb(point_cloud: np.ndarray) -> dict:
    """Fit an axis-aligned bounding box to a point cloud `(N, 3)`."""
    return {
        "x": [float(point_cloud[:, 0].min()), float(point_cloud[:, 0].max())],
        "y": [float(point_cloud[:, 1].min()), float(point_cloud[:, 1].max())],
        "z": [float(point_cloud[:, 2].min()), float(point_cloud[:, 2].max())],
    }


def _aabb_volume(bounds: dict) -> float:
    dx = max(bounds["x"][1] - bounds["x"][0], 0.0)
    dy = max(bounds["y"][1] - bounds["y"][0], 0.0)
    dz = max(bounds["z"][1] - bounds["z"][0], 0.0)
    return float(dx * dy * dz)


def _clamp_finite_limits(lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Clamp any unbounded/non-finite continuous joint limits to [-pi, pi]."""
    bad_lo = (~torch.isfinite(lo)) | (lo < -2.0 * math.pi)
    bad_hi = (~torch.isfinite(hi)) | (hi > 2.0 * math.pi)
    lo_c = torch.where(bad_lo, torch.full_like(lo, -math.pi), lo)
    hi_c = torch.where(bad_hi, torch.full_like(hi, math.pi), hi)
    return lo_c, hi_c


def run_fk_batch(
    scene,
    robot,
    configs: torch.Tensor,
    ee_body_idx: int,
    *,
    approach_axis_ee: Optional[torch.Tensor] = None,
    return_approach: bool = False,
):
    """Write joint configs to sim, propagate kinematics, return EE positions
    in world-aligned robot-base frame (and optionally world approach vectors)."""
    zero_vel = torch.zeros_like(configs)
    robot.write_joint_state_to_sim(configs, zero_vel)
    scene.update(dt=0.0)

    ee_pos_w = robot.data.body_pos_w[:, ee_body_idx]
    base_pos_w = robot.data.root_pos_w
    ee_pos_rel = ee_pos_w - base_pos_w
    if not return_approach:
        return ee_pos_rel

    axis_vec = (
        approach_axis_ee
        if approach_axis_ee is not None
        else torch.tensor([0.0, 0.0, 1.0], device=configs.device, dtype=configs.dtype)
    )
    ee_quat_w = robot.data.body_quat_w[:, ee_body_idx]
    app_w = _quat_rotate_vec(ee_quat_w, axis_vec)
    app_w = app_w / torch.clamp(torch.linalg.norm(app_w, dim=-1, keepdim=True), min=1e-8)
    return ee_pos_rel, app_w


def workspace_probe(
    scene,
    robot,
    n_samples: int,
    seed: int = 0,
    ee_body_name: str = "panda_hand",
    *,
    arm_joint_names: Optional[Sequence[str]] = None,
    approach_axis_ee: Sequence[float] = (0.0, 0.0, 1.0),
    voxel_size: Optional[float] = None,
    top_down_cone_deg: float = 30.0,
    safe_configs: Optional[np.ndarray | torch.Tensor] = None,
    reach_est_m: Optional[float] = None,
) -> WorkspaceProbeResult:
    """Probe the reachable workspace and 3D voxel reachability map of any `robot`.

    When `safe_configs` is supplied (from `joint_limits_probe`), evaluates FK on
    those self-collision-free configurations so the voxel map excludes colliding
    poses. When `arm_joint_names` is supplied without `safe_configs`, varies only
    the arm joints while holding gripper/passive joints at `default_joint_pos`.
    """
    start = time.time()
    device = robot.device
    num_envs = scene.num_envs
    ee_body_idx = robot.body_names.index(ee_body_name)

    app_axis = torch.tensor(
        [float(approach_axis_ee[0]), float(approach_axis_ee[1]), float(approach_axis_ee[2])],
        device=device,
        dtype=torch.float32,
    )
    app_axis = app_axis / torch.clamp(torch.linalg.norm(app_axis), min=1e-8)

    all_ee_positions = []
    all_approach_w = []
    used_safe = False

    if safe_configs is not None and len(safe_configs) > 0:
        used_safe = True
        sc = torch.as_tensor(safe_configs, device=device, dtype=torch.float32)
        n_total = int(sc.shape[0])
        n_batches = (n_total + num_envs - 1) // num_envs
        for b in range(n_batches):
            chunk = sc[b * num_envs:(b + 1) * num_envs]
            k = int(chunk.shape[0])
            if k < num_envs:
                pad = chunk[-1:].expand(num_envs - k, -1)
                batch_q = torch.cat([chunk, pad], dim=0)
            else:
                batch_q = chunk
            ee_pos_rel, app_w = run_fk_batch(
                scene, robot, batch_q, ee_body_idx,
                approach_axis_ee=app_axis, return_approach=True,
            )
            all_ee_positions.append(ee_pos_rel[:k].cpu().numpy())
            all_approach_w.append(app_w[:k].cpu().numpy())
        n_actual = n_total
    else:
        n_batches = (n_samples + num_envs - 1) // num_envs
        n_actual = n_batches * num_envs
        joint_limits = robot.data.soft_joint_pos_limits[0]
        lo_all, hi_all = _clamp_finite_limits(joint_limits[:, 0], joint_limits[:, 1])
        rng = torch.Generator(device=device).manual_seed(seed)

        arm_idx_t = None
        if arm_joint_names:
            arm_ids, _ = robot.find_joints([f"^{re.escape(j)}$" for j in arm_joint_names], preserve_order=True)
            arm_idx_t = torch.tensor(arm_ids, device=device, dtype=torch.long)
            lo_arm = torch.index_select(lo_all, 0, arm_idx_t)
            hi_arm = torch.index_select(hi_all, 0, arm_idx_t)
            default_q = robot.data.default_joint_pos.clone()

        for _ in range(n_batches):
            if arm_idx_t is not None:
                arm_q = sample_configs(lo_arm, hi_arm, num_envs, rng)
                configs = default_q.clone()
                configs.index_copy_(1, arm_idx_t, arm_q)
            else:
                configs = sample_configs(lo_all, hi_all, num_envs, rng)

            ee_pos_rel, app_w = run_fk_batch(
                scene, robot, configs, ee_body_idx,
                approach_axis_ee=app_axis, return_approach=True,
            )
            all_ee_positions.append(ee_pos_rel.cpu().numpy())
            all_approach_w.append(app_w.cpu().numpy())

    point_cloud = np.concatenate(all_ee_positions, axis=0)
    approach_arr = np.concatenate(all_approach_w, axis=0)
    finite = np.isfinite(point_cloud).all(axis=1) & np.isfinite(approach_arr).all(axis=1)
    n_bad = int((~finite).sum())
    if n_bad:
        print(f"[workspace_probe] dropped {n_bad}/{len(finite)} non-finite FK samples")
        point_cloud, approach_arr = point_cloud[finite], approach_arr[finite]
    if point_cloud.shape[0] == 0:
        raise RuntimeError("workspace_probe: every FK sample was non-finite (unstable articulation)")
    bounds = fit_aabb(point_cloud)
    radial = compute_radial_reach_metrics(point_cloud)

    ref_reach = float(reach_est_m) if reach_est_m is not None else float(radial["max_reach_radius_m"])
    vs = float(voxel_size) if voxel_size is not None else (0.05 if ref_reach >= 0.5 else 0.025)
    vmap = build_voxel_map(
        point_cloud,
        approach_arr,
        voxel_size=vs,
        top_down_cone_deg=top_down_cone_deg,
    )
    aabb_vol = _aabb_volume(bounds)
    fill_ratio = float(vmap.reachable_volume_m3 / aabb_vol) if aabb_vol > 1e-9 else 0.0

    return WorkspaceProbeResult(
        bounds=bounds,
        point_cloud=point_cloud,
        n_sampled=n_actual,
        n_valid=int(point_cloud.shape[0]),
        runtime_seconds=time.time() - start,
        ee_frame=ee_body_name,
        approach_w=approach_arr,
        voxel_map=vmap,
        nominal_reach_radius_m=float(radial["nominal_reach_radius_m"]),
        max_reach_radius_m=float(radial["max_reach_radius_m"]),
        beyond_nominal_shell_m=tuple(radial["beyond_nominal_shell_m"]),
        aabb_fill_ratio=round(fill_ratio, 4),
        safe_filtered=used_safe,
    )
