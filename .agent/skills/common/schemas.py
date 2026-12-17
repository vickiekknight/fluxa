from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WorkspaceProbeResult(BaseModel):
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]
    # Extended fields added in robot-library Checkpoint 3 (optional for backward compat)
    ee_frame: Optional[str] = None
    voxel_map_path: Optional[str] = None
    voxel_size_m: Optional[float] = None
    voxel_grid_shape: Optional[tuple[int, int, int]] = None
    n_reachable_voxels: Optional[int] = None
    n_reachable_from_above_voxels: Optional[int] = None
    reachable_volume_m3: Optional[float] = None
    reachable_from_above_volume_m3: Optional[float] = None
    aabb_fill_ratio: Optional[float] = None
    from_above_bounds: Optional[dict[str, tuple[float, float]]] = None
    top_down_cone_deg: Optional[float] = None
    nominal_reach_radius_m: Optional[float] = None
    max_reach_radius_m: Optional[float] = None
    beyond_nominal_shell_m: Optional[tuple[float, float]] = None
    safe_filtered: bool = False


class JointLimitsProbeResult(BaseModel):
    n_sampled: int
    n_safe: int
    collision_rate: float
    seed: int
    joint_lower: list[float]
    joint_upper: list[float]
    safe_config_path: str
    arm_joint_names: Optional[list[str]] = None
    joint_names: Optional[list[str]] = None


class SuccessThresholdProbeResult(BaseModel):
    ee_frame: str
    threshold_m: float
    statistic: str
    position_error_percentiles_m: dict[str, float]
    orientation_error_percentiles_deg: Optional[dict[str, float]] = None
    n_targets: int
    n_measured: int
    convergence_rate: float
    physics_dt: float
    gravity_z: Optional[float] = None
    # PD gains the threshold was measured under (normally from
    # controller_gains_probe). Optional so configs written before this field
    # existed still validate.
    arm_stiffness: Optional[float] = None
    arm_damping: Optional[float] = None
    target_orientation_rpy: Optional[tuple[float, float, float]] = None
    units: str = "meters"
    seed: int
    # Beyond-nominal reach & boundary stress metrics (Checkpoint 3)
    outer_shell_threshold_m: Optional[float] = None
    outer_shell_convergence_rate: Optional[float] = None
    beyond_reach_clamped_rate: Optional[float] = None
    beyond_reach_max_err_m: Optional[float] = None

    @model_validator(mode="after")
    def _threshold_matches_statistic(self) -> "SuccessThresholdProbeResult":
        pct = self.position_error_percentiles_m
        if self.statistic not in pct:
            raise ValueError(
                f"statistic={self.statistic!r} not in percentiles {sorted(pct)}"
            )
        if abs(self.threshold_m - pct[self.statistic]) > 1e-9:
            raise ValueError(
                f"threshold_m={self.threshold_m} disagrees with "
                f"{self.statistic}={pct[self.statistic]}"
            )
        return self


class ControllerGainsProbeResult(BaseModel):
    kp: float
    kd: float
    default_kp: float
    default_kd: float
    n_candidates: int
    n_feasible: int
    steady_state_error_rad: float
    settling_steps: int
    seed: int
    feasible_kp_range: Optional[tuple[float, float]] = None
    feasible_kd_range: Optional[tuple[float, float]] = None
    kp_range: Optional[tuple[float, float]] = None
    kd_range: Optional[tuple[float, float]] = None


class OuterFenceDRBounds(BaseModel):
    """Outer-fence [lo, hi] bounds for every DR parameter consumed by
    `reward-designer` (RAPP search bounds and held-out set H bounds)."""

    robot_kp_scale: tuple[float, float]
    robot_kd_scale: tuple[float, float]
    action_delay_steps: tuple[int, int]
    joint_friction: tuple[float, float]
    joint_armature: tuple[float, float]
    payload_mass_kg: tuple[float, float]
    object_mass_kg: tuple[float, float]
    object_friction: tuple[float, float]
    object_scale: tuple[float, float]
    object_pose_xy_radius_m: tuple[float, float]
    beyond_nominal_xy_radius_m: tuple[float, float]
    scene_joint_friction: tuple[float, float]
    scene_joint_damping: tuple[float, float]
    obs_joint_pos_noise_rad: tuple[float, float]
    obs_joint_vel_noise_rad_s: tuple[float, float]
    obs_ee_pos_noise_m: tuple[float, float]
    measurements: dict[str, Any] = Field(default_factory=dict)


class RobotConfig(BaseModel):
    name: str
    ee_body_name: Optional[str] = None
    arm_joint_names: Optional[list[str]] = None
    gripper_max_opening_m: Optional[float] = None


class ProbeResults(BaseModel):
    workspace: Optional[WorkspaceProbeResult] = None
    joint_limits: Optional[JointLimitsProbeResult] = None
    success_threshold: Optional[SuccessThresholdProbeResult] = None
    controller_gains: Optional[ControllerGainsProbeResult] = None
    dr_outer_fence: Optional[OuterFenceDRBounds] = None
    model_config = ConfigDict(validate_assignment=True)


class DiscoveredConfig(BaseModel):
    robot: RobotConfig
    probes: ProbeResults
