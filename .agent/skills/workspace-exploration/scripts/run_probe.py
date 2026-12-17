"""Robot-agnostic probe runner for `workspace-exploration` & `robot-library`.

Spawns ANY robot registered in `robot-library` via `make_articulation_cfg(spec)`
and executes the requested probes (workspace + 3D voxel map, joint limits,
controller gains, success threshold + beyond-nominal checks, and live PhysX
outer-fence DR bounds).

Usage:
    ./python.sh .../run_probe.py --robot seeed_rebot_devarm --write-config --validate-fk
    ./python.sh .../run_probe.py --robot seeed_rebot_devarm --controller-gains
    ./python.sh .../run_probe.py --robot seeed_rebot_devarm --success-threshold --dr-bounds
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher

_SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SKILLS_DIR = os.path.dirname(_SKILL_ROOT)

# CLI args
parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default=None,
                    help="Robot ID or query token in robot-library (e.g. 'franka', "
                         "'seeed_rebot_devarm', 'ur5e'). Overrides default 'franka'.")
parser.add_argument("--out-dir", type=str, default=None,
                    help="Output directory for discovered_config.json and diagnostics. "
                         "Defaults to <workspace-exploration>/outputs.")
parser.add_argument("--num_envs", type=int, default=1000)
parser.add_argument("--n_samples", type=int, default=4000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--voxel-size", type=float, default=None,
                    help="Voxel edge length in meters (default: 0.05 for reach >= 0.5m, else 0.025).")
parser.add_argument("--top-down-cone-deg", type=float, default=30.0,
                    help="Cone half-angle from -Z for `reachable_from_above` voxel labeling.")
parser.add_argument("--validate-fk", action="store_true",
                    help="Run FK validation against CuRobo before probing.")
parser.add_argument("--n_validate", type=int, default=50,
                    help="Number of random configs for FK validation.")
parser.add_argument("--validate-collision", action="store_true",
                    help="Run collision validation against CuRobo before probing.")
parser.add_argument("--ee_body_name", type=str, default=None,
                    help="Override EE body name (defaults to RobotSpec['ee_body_name']).")
parser.add_argument("--write-config", action="store_true",
                    help="Record workspace and joint-limits sections into discovered_config.json.")
parser.add_argument("--task-spec", type=str, default=None,
                    help="Optional path to task_spec.json.")

# --- success-threshold probe ---
parser.add_argument("--success-threshold", action="store_true",
                    help="Run the success-threshold probe (gravity ON).")
parser.add_argument("--n_targets", type=int, default=500,
                    help="Targets for the success-threshold probe.")
parser.add_argument("--st_statistic", type=str, default="p90",
                    help="Percentile of error distribution to use as threshold.")
parser.add_argument("--validate-success-threshold", action="store_true",
                    help="Run CuRobo cross-validation of Phase A IK solve.")
parser.add_argument("--st-ignore-discovered-gains", action="store_true",
                    help="Ignore controller_gains in discovered_config.json.")

# --- controller-gains probe ---
parser.add_argument("--controller-gains", action="store_true",
                    help="Run the controller-gains probe (gravity ON).")
parser.add_argument("--cg_pos_tol", type=float, default=2e-2)
parser.add_argument("--cg_vel_tol", type=float, default=0.2)
parser.add_argument("--cg_n_steps", type=int, default=400)
parser.add_argument("--cg_settle_window", type=int, default=150)
parser.add_argument("--cg_kd_mult_hi", type=float, default=100.0)
parser.add_argument("--controller-gains-load-profile", action="store_true")
parser.add_argument("--cg_payloads_kg", type=float, nargs="+", default=[0.0, 1.5, 3.0])

# --- DR outer-fence bounds probe ---
parser.add_argument("--dr-bounds", action="store_true",
                    help="Run live PhysX DR outer-fence sweeps (gravity ON) and record "
                         "`dr_outer_fence` into discovered_config.json.")

parser.add_argument("--gravity_z", type=float, default=None,
                    help="Override gravity z. Default: -9.81 when gravity-on probes are set, else 0.0.")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

# Launch Omniverse BEFORE any isaaclab imports.
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

sys.path.insert(0, _SKILL_ROOT)
sys.path.insert(0, _SKILLS_DIR)
sys.path.insert(0, os.path.join(_SKILLS_DIR, "robot-library", "scripts"))

from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.sim import SimulationContext, SimulationCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

from robot_catalog import get_robot_spec, make_articulation_cfg  # noqa: E402
from probes.workspace_probe import workspace_probe  # noqa: E402
from probes.joint_limits_probe import joint_limits_probe  # noqa: E402
from probes.success_threshold_probe import success_threshold_probe  # noqa: E402
from probes.controller_gains_probe import controller_gains_probe, controller_gains_load_profile  # noqa: E402
from probes.dr_bounds_probe import dr_bounds_probe  # noqa: E402
from helpers.io import save_scatter_plot, save_json, load_json  # noqa: E402
from common.schemas import (  # noqa: E402
    DiscoveredConfig,
    RobotConfig,
    ProbeResults,
    WorkspaceProbeResult as WorkspaceSchema,
    JointLimitsProbeResult as JointLimitsSchema,
    SuccessThresholdProbeResult as SuccessThresholdSchema,
    ControllerGainsProbeResult as ControllerGainsSchema,
    OuterFenceDRBounds,
)

TABLE_HEIGHT = 0.0


def _resolve_out_paths(out_dir_arg: str | None) -> tuple[Path, Path]:
    """Return `(out_dir, diag_dir)` where `discovered_config.json` lives in
    `out_dir` and diagnostic plots/arrays live in `diag_dir`."""
    if out_dir_arg:
        base = Path(out_dir_arg).resolve()
        # Cache directories store `voxel_map.npz` / `safe_configs.npy` directly in `base`
        # and plots under `base / diagnostics`.
        diag = base / "diagnostics"
    else:
        base = Path(_SKILL_ROOT) / "outputs"
        diag = base / "diagnostics"
    base.mkdir(parents=True, exist_ok=True)
    diag.mkdir(parents=True, exist_ok=True)
    return base, diag


def _build_scene_cfg(robot_cfg):
    @configclass
    class RobotProbeSceneCfg(InteractiveSceneCfg):
        robot = robot_cfg
        contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*",
            history_length=0,
            track_air_time=False,
        )
    return RobotProbeSceneCfg


def _make_robot_schema(spec: dict) -> RobotConfig:
    return RobotConfig(
        name=spec["robot_id"],
        ee_body_name=spec["ee_body_name"],
        arm_joint_names=list(spec["arm_joint_names"]),
        gripper_max_opening_m=(spec.get("gripper") or {}).get("max_opening_m"),
    )


def _load_or_init_discovered(cfg_path: Path, spec: dict) -> DiscoveredConfig:
    existing = load_json(str(cfg_path))
    if existing is not None:
        discovered = DiscoveredConfig.model_validate(existing)
        discovered.robot = _make_robot_schema(spec)
        return discovered
    return DiscoveredConfig(robot=_make_robot_schema(spec), probes=ProbeResults())


def _save_error_hist(errors_m, path, threshold_m, statistic):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(errors_m * 100.0, bins=50, color="#4C72B0", alpha=0.85)
        ax.axvline(threshold_m * 100.0, color="crimson", ls="--",
                   label=f"{statistic} = {threshold_m * 100.0:.2f} cm")
        ax.set_xlabel("EE position error (cm)")
        ax.set_ylabel("count")
        ax.set_title("Success-threshold probe: oracle execution error")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
    except Exception as e:
        print(f"(skipped histogram: {e})")


def _save_gains_sweep_plot(cg_result, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        kp = cg_result.candidates_kp
        kd = cg_result.candidates_kd
        feasible = cg_result.candidates_feasible.astype(bool)
        err = cg_result.candidates_steady_state_error_rad
        err_cap = max(cg_result.steady_state_error_rad * 4, 1e-6)
        err_clipped = np.clip(err, None, err_cap)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        ax1.scatter(kp[~feasible], kd[~feasible], c=err_clipped[~feasible],
                    cmap="Blues", marker="x", s=25, alpha=0.6, vmin=0, vmax=err_cap, label="infeasible")
        sc = ax1.scatter(kp[feasible], kd[feasible], c=err_clipped[feasible],
                         cmap="Blues", marker="o", s=35, edgecolors="#333333",
                         linewidths=0.5, vmin=0, vmax=err_cap, label="feasible")
        ax1.scatter([cg_result.kp], [cg_result.kd], marker="*", s=300,
                    color="crimson", edgecolors="black", linewidths=0.8, zorder=5, label="discovered")
        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_xlabel("Kp")
        ax1.set_ylabel("Kd")
        ax1.set_title("Sweep: feasible region")
        ax1.legend(loc="best", fontsize=8)
        fig.colorbar(sc, ax=ax1, label="steady-state error (rad)")

        ax2.scatter(kp[~feasible], err[~feasible], c="#B0B0B0", s=20, alpha=0.5, marker="x", label="infeasible")
        ax2.scatter(kp[feasible], err[feasible], c="#4C72B0", s=25, label="feasible")
        ax2.scatter([cg_result.kp], [cg_result.steady_state_error_rad],
                    marker="*", s=300, color="crimson", edgecolors="black",
                    linewidths=0.8, zorder=5, label="discovered")
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlabel("Kp")
        ax2.set_ylabel("steady-state error (rad)")
        ax2.set_title("Error vs Kp")
        ax2.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"(skipped gains-sweep plot: {e})")


def _save_gains_cost_plot(cg_result, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        kp = cg_result.candidates_kp
        kd = cg_result.candidates_kd
        feasible = cg_result.candidates_feasible.astype(bool)
        cost = cg_result.candidates_steady_state_error_rad * cg_result.candidates_settling_steps
        discovered_cost = cg_result.steady_state_error_rad * cg_result.settling_steps
        cost_cap = max(discovered_cost * 4, 1e-6)
        cost_clipped = np.clip(cost, None, cost_cap)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        ax1.scatter(kp[~feasible], kd[~feasible], c=cost_clipped[~feasible],
                    cmap="Blues", marker="x", s=25, alpha=0.6, vmin=0, vmax=cost_cap, label="infeasible")
        sc = ax1.scatter(kp[feasible], kd[feasible], c=cost_clipped[feasible],
                         cmap="Blues", marker="o", s=35, edgecolors="#333333",
                         linewidths=0.5, vmin=0, vmax=cost_cap, label="feasible")
        ax1.scatter([cg_result.kp], [cg_result.kd], marker="*", s=300,
                    color="crimson", edgecolors="black", linewidths=0.8, zorder=5, label="discovered")
        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_xlabel("Kp")
        ax1.set_ylabel("Kd")
        ax1.set_title("Sweep: error x settling-steps cost")
        ax1.legend(loc="best", fontsize=8)
        fig.colorbar(sc, ax=ax1, label="total cost")

        ax2.scatter(kd[~feasible], cost[~feasible], c="#B0B0B0", s=20, alpha=0.5, marker="x", label="infeasible")
        ax2.scatter(kd[feasible], cost[feasible], c="#4C72B0", s=25, label="feasible")
        ax2.scatter([cg_result.kd], [discovered_cost],
                    marker="*", s=300, color="crimson", edgecolors="black",
                    linewidths=0.8, zorder=5, label="discovered")
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlabel("Kd")
        ax2.set_ylabel("total cost")
        ax2.set_title("Cost vs Kd")
        ax2.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"(skipped gains-cost plot: {e})")


def _save_gains_transient_plot(cg_result, pos_tol, vel_tol, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        kd = cg_result.representative_kd
        err = cg_result.representative_err_hist_rad
        vel = cg_result.representative_vel_hist_rad_s
        steps = np.arange(err.shape[0])
        order = np.argsort(kd)
        cmap = matplotlib.colormaps["Blues"]
        shades = cmap(np.linspace(0.35, 0.95, len(order)))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        for color, i in zip(shades, order):
            ax1.plot(steps, err[:, i], color=color, lw=1.6, label=f"Kd={kd[i]:.1f}")
            ax2.plot(steps, vel[:, i], color=color, lw=1.6, label=f"Kd={kd[i]:.1f}")
        ax1.axhline(pos_tol, color="crimson", ls="--", lw=1, label="pos_tol")
        ax1.set_xlabel("step")
        ax1.set_ylabel("position error (rad)")
        ax1.set_title(f"Transient at Kp~{cg_result.kp:.0f}: error")
        ax1.legend(loc="best", fontsize=7)
        ax2.axhline(vel_tol, color="crimson", ls="--", lw=1, label="vel_tol")
        ax2.set_xlabel("step")
        ax2.set_ylabel("joint velocity (rad/s)")
        ax2.set_title(f"Transient at Kp~{cg_result.kp:.0f}: velocity")
        ax2.legend(loc="best", fontsize=7)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"(skipped gains-transient plot: {e})")


def _save_gains_load_profile_plot(profile_result, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        payloads = profile_result.payload_masses_kg
        kp = [r.kp for r in profile_result.results]
        kd = [r.kd for r in profile_result.results]
        err = [r.steady_state_error_rad for r in profile_result.results]
        settle = [r.settling_steps for r in profile_result.results]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].plot(payloads, kp, "o-", color="#4C72B0"); axes[0].set_title("Kp vs load")
        axes[1].plot(payloads, kd, "o-", color="#4C72B0"); axes[1].set_title("Kd vs load")
        axes[2].plot(payloads, err, "o-", color="#4C72B0"); axes[2].set_title("Error vs load")
        axes[3].plot(payloads, settle, "o-", color="#4C72B0"); axes[3].set_title("Settling steps vs load")
        for ax in axes:
            ax.set_xlabel("EE payload (kg)")
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
    except Exception as e:
        print(f"(skipped gains-load-profile plot: {e})")


def main():
    task_spec = load_json(args_cli.task_spec) if args_cli.task_spec else None
    robot_query = args_cli.robot or (task_spec or {}).get("robot_name") or "franka"
    spec = get_robot_spec(robot_query)
    robot_id = spec["robot_id"]
    ee_body_name = args_cli.ee_body_name or (task_spec or {}).get("ee_body_name") or spec["ee_body_name"]
    arm_joint_names = list(spec["arm_joint_names"])
    approach_axis_ee = spec.get("approach_axis_ee") or [0.0, 0.0, 1.0]
    reach_est_m = float(spec.get("reach_est_m") or 0.85)

    out_dir, diag_dir = _resolve_out_paths(args_cli.out_dir)
    cfg_path = out_dir / "discovered_config.json"
    # Store safe_configs.npy & voxel_map.npz directly in `out_dir` when probing into a cache dir,
    # or under `diag_dir` when using workspace-exploration's default `outputs/`.
    artifact_dir = out_dir if args_cli.out_dir else diag_dir
    safe_cfg_path = artifact_dir / "safe_configs.npy"
    voxel_map_path = artifact_dir / "voxel_map.npz"

    print(f"Probing robot={robot_id!r} (ee={ee_body_name!r}, n_arm={len(arm_joint_names)}, "
          f"reach_est={reach_est_m:.2f}m, out_dir={out_dir})")

    need_gravity = bool(
        args_cli.success_threshold
        or args_cli.controller_gains
        or args_cli.controller_gains_load_profile
        or args_cli.dr_bounds
    )
    if args_cli.gravity_z is not None:
        gravity_z = float(args_cli.gravity_z)
    else:
        gravity_z = -9.81 if need_gravity else 0.0

    # Space parallel envs by >= 2.5x arm reach so large arms (UR10, Fanuc) never collide across envs.
    env_spacing = max(2.0, round(2.5 * reach_est_m, 2))
    robot_cfg = make_articulation_cfg(
        spec,
        prim_path="{ENV_REGEX_NS}/Robot",
        enable_self_collisions=True,
        activate_contact_sensors=True,
    )

    sim_cfg = SimulationCfg(device="cuda:0", gravity=(0.0, 0.0, gravity_z))
    sim = SimulationContext(sim_cfg)
    scene_cls = _build_scene_cfg(robot_cfg)
    scene = InteractiveScene(scene_cls(num_envs=args_cli.num_envs, env_spacing=env_spacing))
    sim.reset()

    robot = scene["robot"]
    print(f"Spawned {robot_id} x{scene.num_envs} (spacing={env_spacing}m, "
          f"{robot.num_joints} joints, {len(robot.body_names)} bodies)")

    # Optional cuRobo FK validation
    if args_cli.validate_fk:
        try:
            from tests.test_workspace_integration import run_integration_test
            run_integration_test(
                scene, robot,
                n_configs=min(args_cli.n_validate, scene.num_envs),
                seed=args_cli.seed,
                robot_name=robot_id,
            )
        except AssertionError as e:
            print(f"\n❌ FK Validation Failed! Continuing...\nError: {e}")

    # Optional cuRobo self-collision validation
    if args_cli.validate_collision:
        try:
            from tests.test_jointlimits_validation import run_jointlimits_validation
            run_jointlimits_validation(
                sim, scene, robot,
                n=min(args_cli.n_validate, scene.num_envs),
                seed=args_cli.seed,
                robot_name=robot_id,
            )
        except AssertionError:
            print("\n❌ Collision Validation Failed! (Recall threshold missed).")

    # --- Pass A (gravity OFF): joint-limits first -> self-collision-free workspace + voxel map ---
    ws_result = None
    jl_result = None
    if abs(gravity_z) < 1e-6:
        jl_result = joint_limits_probe(
            sim=sim, scene=scene, robot=robot,
            n_samples=args_cli.n_samples,
            seed=args_cli.seed,
            arm_joint_names=arm_joint_names,
        )
        print(f"\n=== Joint-Limits Probe Results ({robot_id}) ===")
        print(f"N sampled:      {jl_result.n_sampled}")
        print(f"N safe:         {jl_result.n_safe}")
        print(f"Collision rate: {jl_result.collision_rate:.1%}")
        print(f"Runtime:        {jl_result.runtime_seconds:.2f}s")
        np.save(safe_cfg_path, jl_result.safe_configs)

        ws_result = workspace_probe(
            scene=scene,
            robot=robot,
            n_samples=args_cli.n_samples,
            seed=args_cli.seed,
            ee_body_name=ee_body_name,
            arm_joint_names=arm_joint_names,
            approach_axis_ee=approach_axis_ee,
            voxel_size=args_cli.voxel_size,
            top_down_cone_deg=args_cli.top_down_cone_deg,
            safe_configs=jl_result.safe_configs if jl_result.n_safe > 0 else None,
            reach_est_m=reach_est_m,
        )
        ws_result.voxel_map.save(voxel_map_path)
        vm = ws_result.voxel_map
        print(f"\n=== Workspace & Voxel Reachability Results ({robot_id}) ===")
        print(f"N valid (safe-filtered={ws_result.safe_filtered}): {ws_result.n_valid}")
        print(f"Bounds (m): x={ws_result.bounds['x']}, y={ws_result.bounds['y']}, z={ws_result.bounds['z']}")
        print(f"Voxel map:  grid={vm.shape} @ {vm.voxel_size*100:.1f} cm | "
              f"reachable={vm.n_reachable} ({vm.reachable_volume_m3:.4f} m^3) | "
              f"from_above={vm.n_reachable_from_above} ({vm.reachable_from_above_volume_m3:.4f} m^3) | "
              f"AABB fill={ws_result.aabb_fill_ratio:.1%}")
        print(f"Radial reach: nominal_p90={ws_result.nominal_reach_radius_m:.3f}m, "
              f"max_3d={ws_result.max_reach_radius_m:.3f}m")
        save_scatter_plot(ws_result, str(diag_dir / "workspace_scatter.png"),
                          title_suffix=f"{robot_id}, run_probe.py")

        if args_cli.write_config:
            z_lo, z_hi = ws_result.bounds["z"]
            if task_spec and task_spec.get("constraints", {}).get("surface") == "table":
                z_lo = max(z_lo, TABLE_HEIGHT)

            discovered = _load_or_init_discovered(cfg_path, spec)
            discovered.probes.workspace = WorkspaceSchema(
                x=tuple(ws_result.bounds["x"]),
                y=tuple(ws_result.bounds["y"]),
                z=(z_lo, z_hi),
                ee_frame=ee_body_name,
                voxel_map_path=str(voxel_map_path.resolve()),
                voxel_size_m=float(vm.voxel_size),
                voxel_grid_shape=vm.shape,
                n_reachable_voxels=vm.n_reachable,
                n_reachable_from_above_voxels=vm.n_reachable_from_above,
                reachable_volume_m3=round(vm.reachable_volume_m3, 6),
                reachable_from_above_volume_m3=round(vm.reachable_from_above_volume_m3, 6),
                aabb_fill_ratio=ws_result.aabb_fill_ratio,
                from_above_bounds=vm.from_above_bounds(),
                top_down_cone_deg=float(vm.top_down_cone_deg),
                nominal_reach_radius_m=ws_result.nominal_reach_radius_m,
                max_reach_radius_m=ws_result.max_reach_radius_m,
                beyond_nominal_shell_m=ws_result.beyond_nominal_shell_m,
                safe_filtered=ws_result.safe_filtered,
            )
            discovered.probes.joint_limits = JointLimitsSchema(
                n_sampled=jl_result.n_sampled,
                n_safe=jl_result.n_safe,
                collision_rate=jl_result.collision_rate,
                seed=jl_result.seed,
                joint_lower=jl_result.joint_lower.tolist(),
                joint_upper=jl_result.joint_upper.tolist(),
                safe_config_path=str(safe_cfg_path.resolve()),
                arm_joint_names=jl_result.arm_joint_names,
                joint_names=jl_result.joint_names,
            )
            save_json(discovered.model_dump(), str(cfg_path))
            print(f"workspace & joint_limits written to {cfg_path}")

    # --- Controller-gains probe (gravity ON) ---
    cg_result = None
    if args_cli.controller_gains:
        cg_result = controller_gains_probe(
            sim=sim, scene=scene, robot=robot,
            arm_joint_names=arm_joint_names,
            seed=args_cli.seed,
            pos_tol=args_cli.cg_pos_tol,
            vel_tol=args_cli.cg_vel_tol,
            n_steps=args_cli.cg_n_steps,
            settle_window=args_cli.cg_settle_window,
            kd_range_mult=(0.5, args_cli.cg_kd_mult_hi),
        )
        print(f"\n=== Controller-Gains Probe Results ({robot_id}) ===")
        print(f"Discovered:       Kp={cg_result.kp:.2f}  Kd={cg_result.kd:.2f}")
        print(f"Feasible range:   Kp={cg_result.feasible_kp_range}  Kd={cg_result.feasible_kd_range}")
        print(f"Feasible:         {cg_result.n_feasible} / {cg_result.n_candidates}")
        print(f"Settling steps:   {cg_result.settling_steps} | err={cg_result.steady_state_error_rad:.5f} rad")
        np.save(
            diag_dir / "controller_gains_candidates.npy",
            np.stack([
                cg_result.candidates_kp,
                cg_result.candidates_kd,
                cg_result.candidates_feasible.astype(np.float32),
                cg_result.candidates_steady_state_error_rad,
                cg_result.candidates_settling_steps,
            ], axis=1),
        )
        _save_gains_sweep_plot(cg_result, str(diag_dir / "controller_gains_sweep.png"))
        _save_gains_cost_plot(cg_result, str(diag_dir / "controller_gains_cost.png"))
        _save_gains_transient_plot(cg_result, args_cli.cg_pos_tol, args_cli.cg_vel_tol,
                                   str(diag_dir / "controller_gains_transient.png"))

        discovered = _load_or_init_discovered(cfg_path, spec)
        discovered.probes.controller_gains = ControllerGainsSchema(
            kp=cg_result.kp,
            kd=cg_result.kd,
            default_kp=cg_result.default_kp,
            default_kd=cg_result.default_kd,
            n_candidates=cg_result.n_candidates,
            n_feasible=cg_result.n_feasible,
            steady_state_error_rad=cg_result.steady_state_error_rad,
            settling_steps=cg_result.settling_steps,
            seed=cg_result.seed,
            feasible_kp_range=cg_result.feasible_kp_range,
            feasible_kd_range=cg_result.feasible_kd_range,
            kp_range=tuple(float(v) for v in cg_result.kp_range),
            kd_range=tuple(float(v) for v in cg_result.kd_range),
        )
        save_json(discovered.model_dump(), str(cfg_path))
        print(f"controller_gains written to {cfg_path}")

    if args_cli.controller_gains_load_profile:
        profile_result = controller_gains_load_profile(
            sim=sim, scene=scene, robot=robot,
            payload_masses_kg=tuple(args_cli.cg_payloads_kg),
            ee_body_name=ee_body_name,
            arm_joint_names=arm_joint_names,
            seed=args_cli.seed,
            pos_tol=args_cli.cg_pos_tol,
            vel_tol=args_cli.cg_vel_tol,
            n_steps=args_cli.cg_n_steps,
            settle_window=args_cli.cg_settle_window,
            kd_range_mult=(0.5, args_cli.cg_kd_mult_hi),
        )
        _save_gains_load_profile_plot(profile_result, str(diag_dir / "controller_gains_load_profile.png"))

    # --- Success-threshold probe (gravity ON) ---
    st_result = None
    if args_cli.success_threshold:
        # Obtain reachable workspace points from saved safe_configs if available, else sample arm FK.
        cached_safe = np.load(safe_cfg_path) if safe_cfg_path.is_file() else None
        ws_for_st = workspace_probe(
            scene=scene,
            robot=robot,
            n_samples=max(args_cli.n_targets, 1000),
            seed=args_cli.seed,
            ee_body_name=ee_body_name,
            arm_joint_names=arm_joint_names,
            approach_axis_ee=approach_axis_ee,
            voxel_size=args_cli.voxel_size,
            safe_configs=cached_safe,
            reach_est_m=reach_est_m,
        )

        if args_cli.validate_success_threshold:
            try:
                from tests.test_success_threshold_validation import run_success_threshold_validation
                run_success_threshold_validation(
                    sim, scene, robot, ws_for_st.point_cloud,
                    n_configs=min(args_cli.n_validate, scene.num_envs),
                    seed=args_cli.seed,
                    ee_body_name=ee_body_name,
                    arm_joint_expr="|".join(f"^{j}$" for j in arm_joint_names),
                    robot_name=robot_id,
                )
            except AssertionError as e:
                print(f"\n❌ Success-Threshold Validation Failed! Continuing...\nError: {e}")

        st_kp = st_kd = None
        if not args_cli.st_ignore_discovered_gains:
            _cfg = load_json(str(cfg_path)) or {}
            _cg = (_cfg.get("probes") or {}).get("controller_gains")
            if _cg:
                st_kp, st_kd = _cg.get("kp"), _cg.get("kd")

        st_result = success_threshold_probe(
            sim=sim, scene=scene, robot=robot,
            workspace_points=ws_for_st.point_cloud,
            n_targets=args_cli.n_targets,
            seed=args_cli.seed,
            ee_body_name=ee_body_name,
            arm_joint_names=arm_joint_names,
            statistic=args_cli.st_statistic,
            arm_stiffness=st_kp,
            arm_damping=st_kd,
            probe_beyond_nominal=True,
        )
        print(f"\n=== Success-Threshold Probe Results ({robot_id}) ===")
        print(f"Threshold ({st_result.statistic}): {st_result.threshold_m * 100:.2f} cm  "
              f"| convergence={st_result.convergence_rate:.1%}")
        if st_result.outer_shell_threshold_m is not None:
            print(f"Outer-shell {st_result.statistic}: {st_result.outer_shell_threshold_m * 100:.2f} cm  "
                  f"| beyond-reach clamped={st_result.beyond_reach_clamped_rate:.1%}")
        np.save(diag_dir / "success_threshold_errors.npy", st_result.errors_m)
        _save_error_hist(st_result.errors_m, str(diag_dir / "success_threshold_hist.png"),
                         st_result.threshold_m, st_result.statistic)

        discovered = _load_or_init_discovered(cfg_path, spec)
        discovered.probes.success_threshold = SuccessThresholdSchema(
            ee_frame=st_result.ee_frame,
            threshold_m=st_result.threshold_m,
            statistic=st_result.statistic,
            position_error_percentiles_m=st_result.position_error_percentiles_m,
            n_targets=st_result.n_targets,
            n_measured=st_result.n_measured,
            convergence_rate=st_result.convergence_rate,
            physics_dt=st_result.physics_dt,
            gravity_z=st_result.gravity_z,
            arm_stiffness=st_result.arm_stiffness,
            arm_damping=st_result.arm_damping,
            units=st_result.units,
            seed=st_result.seed,
            outer_shell_threshold_m=st_result.outer_shell_threshold_m,
            outer_shell_convergence_rate=st_result.outer_shell_convergence_rate,
            beyond_reach_clamped_rate=st_result.beyond_reach_clamped_rate,
            beyond_reach_max_err_m=st_result.beyond_reach_max_err_m,
        )
        save_json(discovered.model_dump(), str(cfg_path))
        print(f"success_threshold written to {cfg_path}")

    # --- DR outer-fence bounds probe (gravity ON) ---
    if args_cli.dr_bounds:
        discovered = _load_or_init_discovered(cfg_path, spec)
        cg_sec = discovered.probes.controller_gains
        ws_sec = discovered.probes.workspace
        st_sec = discovered.probes.success_threshold

        nom_kp = cg_sec.kp if cg_sec else (cg_result.kp if cg_result else 100.0)
        nom_kd = cg_sec.kd if cg_sec else (cg_result.kd if cg_result else 10.0)
        feas_kp = cg_sec.feasible_kp_range if cg_sec else (cg_result.feasible_kp_range if cg_result else None)
        feas_kd = cg_sec.feasible_kd_range if cg_sec else (cg_result.feasible_kd_range if cg_result else None)
        r_nom = (ws_sec.nominal_reach_radius_m if ws_sec and ws_sec.nominal_reach_radius_m else 0.75 * reach_est_m)
        r_max = (ws_sec.max_reach_radius_m if ws_sec and ws_sec.max_reach_radius_m else reach_est_m)
        st_thr = st_sec.threshold_m if st_sec else (st_result.threshold_m if st_result else None)

        fence_dict = dr_bounds_probe(
            sim=sim,
            scene=scene,
            robot=robot,
            spec=spec,
            nominal_kp=nom_kp,
            nominal_kd=nom_kd,
            feasible_kp_range=feas_kp,
            feasible_kd_range=feas_kd,
            nominal_reach_radius_m=r_nom,
            max_reach_radius_m=r_max,
            success_threshold_m=st_thr,
            seed=args_cli.seed,
        )
        print(f"\n=== DR Outer-Fence Bounds ({robot_id}) ===")
        print(f"  kp_scale={fence_dict['robot_kp_scale']}  kd_scale={fence_dict['robot_kd_scale']}")
        print(f"  action_delay_steps={fence_dict['action_delay_steps']}  payload_kg={fence_dict['payload_mass_kg']}")
        print(f"  joint_friction={fence_dict['joint_friction']}  joint_armature={fence_dict['joint_armature']}")
        print(f"  obs_ee_pos_noise_m={fence_dict['obs_ee_pos_noise_m']}  "
              f"xy_radius={fence_dict['object_pose_xy_radius_m']} (beyond={fence_dict['beyond_nominal_xy_radius_m']})")

        discovered.probes.dr_outer_fence = OuterFenceDRBounds.model_validate(fence_dict)
        save_json(discovered.model_dump(), str(cfg_path))
        print(f"dr_outer_fence written to {cfg_path}")


if __name__ == "__main__":
    _rc = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        _rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
