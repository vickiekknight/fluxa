"""Success-threshold probe: discovers how close the EE must be to a target
to count as success, for any robot under gravity, plus beyond-nominal outer-shell
and out-of-reach stability checks.

Uses the world-aligned robot-origin frame (`body_pos_w - root_pos_w`, `body_quat_w`)
matching `workspace_probe`, `curobo_cfg`, and PhysX's world-frame geometric
Jacobians `get_jacobians()`, so it works identically even on robots whose base
prim has a non-identity authored rotation (such as UR5e).
"""
from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class SuccessThresholdProbeResult:
    threshold_m: float
    statistic: str
    position_error_percentiles_m: dict
    n_targets: int
    n_measured: int
    convergence_rate: float
    ee_frame: str
    physics_dt: float
    gravity_z: Optional[float]
    arm_stiffness: float
    arm_damping: float
    units: str
    seed: int
    runtime_seconds: float
    errors_m: np.ndarray
    targets_base: np.ndarray
    outer_shell_threshold_m: Optional[float] = None
    outer_shell_convergence_rate: Optional[float] = None
    beyond_reach_clamped_rate: Optional[float] = None
    beyond_reach_max_err_m: Optional[float] = None


def _read_gravity_z(sim) -> Optional[float]:
    try:
        return float(sim.cfg.gravity[2])
    except Exception:
        return None


def _percentiles(values: np.ndarray) -> dict:
    ps = [50, 75, 90, 95, 99]
    out = {f"p{p}": float(np.percentile(values, p)) for p in ps}
    out["mean"] = float(values.mean())
    out["max"] = float(values.max())
    return out


def _clamp_finite_q_lim(q_lim: torch.Tensor) -> torch.Tensor:
    out = q_lim.clone()
    bad_lo = (~torch.isfinite(out[..., 0])) | (out[..., 0] < -2.0 * math.pi)
    bad_hi = (~torch.isfinite(out[..., 1])) | (out[..., 1] > 2.0 * math.pi)
    out[..., 0] = torch.where(bad_lo, torch.full_like(out[..., 0], -math.pi), out[..., 0])
    out[..., 1] = torch.where(bad_hi, torch.full_like(out[..., 1], math.pi), out[..., 1])
    return out


def _ee_pose_world_aligned(robot, ee_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """EE position relative to `root_pos_w` and world orientation, aligned with
    `root_physx_view.get_jacobians()` and `workspace_probe`."""
    ee_pos_rel = robot.data.body_pos_w[:, ee_idx] - robot.data.root_pos_w
    ee_quat_w = robot.data.body_quat_w[:, ee_idx]
    return ee_pos_rel, ee_quat_w


def solve_kinematic_ik(sim, scene, robot, p_t, *, ee_idx, arm_ids_t, ee_jacobi_idx,
                       q_lim, default_q, zero_vel, dt, n_ik_iters=30):
    """Pure-kinematic DLS IK solve for target EE positions `p_t` (world-aligned
    robot-base frame). Teleports each iteration so measured == commanded."""
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

    num_envs = scene.num_envs
    ik_cfg = DifferentialIKControllerCfg(
        command_type="position", use_relative_mode=False, ik_method="dls",
    )
    diff_ik = DifferentialIKController(ik_cfg, num_envs=num_envs, device=robot.device)
    q_lim_safe = _clamp_finite_q_lim(q_lim)

    def _run_dls_from(q_seed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_cur = q_seed.clone()
        robot.write_joint_state_to_sim(q_cur, zero_vel)
        robot.set_joint_position_target(q_cur)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)

        cur_pos, cur_quat = _ee_pose_world_aligned(robot, ee_idx)
        diff_ik.reset()
        diff_ik.set_command(p_t, ee_pos=cur_pos, ee_quat=cur_quat)

        for _ in range(n_ik_iters):
            ee_pos, ee_quat = _ee_pose_world_aligned(robot, ee_idx)
            J = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_ids_t]
            q_arm = diff_ik.compute(ee_pos, ee_quat, J, q_cur[:, arm_ids_t])
            q_arm = torch.nan_to_num(q_arm, nan=0.0, posinf=math.pi, neginf=-math.pi)
            q_cur[:, arm_ids_t] = torch.clamp(q_arm, q_lim_safe[..., 0], q_lim_safe[..., 1])
            robot.write_joint_state_to_sim(q_cur, zero_vel)
            robot.set_joint_position_target(q_cur)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt)

        ee_pos, _ = _ee_pose_world_aligned(robot, ee_idx)
        return q_cur, torch.linalg.norm(ee_pos - p_t, dim=-1)

    q, residual = _run_dls_from(default_q)

    # Multi-start fallback for targets stuck in a 180-deg base/elbow local minimum:
    # retry once with base joint rotated by +pi (clamped to joint limits) and keep
    # whichever solution achieves the smaller kinematic residual.
    if (residual > 0.02).any() and arm_ids_t.numel() >= 1:
        q_alt_seed = default_q.clone()
        j0 = arm_ids_t[0]
        lo0, hi0 = q_lim_safe[:, 0, 0], q_lim_safe[:, 0, 1]
        shifted = q_alt_seed[:, j0] + math.pi
        shifted = torch.where(shifted > hi0, q_alt_seed[:, j0] - math.pi, shifted)
        q_alt_seed[:, j0] = torch.clamp(shifted, lo0, hi0)
        q2, res2 = _run_dls_from(q_alt_seed)
        better = res2 < residual
        q = torch.where(better.unsqueeze(-1), q2, q)
        residual = torch.where(better, res2, residual)
        # Re-seed diff_ik at the winning q for Phase B
        robot.write_joint_state_to_sim(q, zero_vel)
        robot.set_joint_position_target(q)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)
        cur_pos, cur_quat = _ee_pose_world_aligned(robot, ee_idx)
        diff_ik.reset()
        diff_ik.set_command(p_t, ee_pos=cur_pos, ee_quat=cur_quat)

    return q, residual, diff_ik


def _run_closed_loop_phase_b(
    sim, scene, robot, p_t, q_ik, diff_ik, *,
    ee_idx, arm_ids_t, ee_jacobi_idx, q_lim_safe, default_q, zero_vel,
    dt, decimation, n_control_steps, alpha, ee_settle_vel_tol,
    max_slew_rad_per_step: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-loop PD + DLS tracking under gravity from `default_q` toward `p_t`.

    Rate-limits the initial jump from `default_q` toward `q_ik` (`max_slew_rad_per_step`
    per control step) so high-Kp drives never inject an unphysical multi-radian impulse
    at step 0.
    """
    device = robot.device
    num_envs = scene.num_envs

    robot.write_joint_state_to_sim(default_q, zero_vel)
    q_goal = q_ik.clone()
    q_cmd = default_q.clone()

    control_dt = decimation * dt
    prev_ee_pos = None
    ee_vel = torch.zeros(num_envs, device=device)

    for _ in range(n_control_steps):
        # Slew q_cmd smoothly toward q_goal
        step_diff = torch.clamp(
            q_goal[:, arm_ids_t] - q_cmd[:, arm_ids_t],
            min=-max_slew_rad_per_step,
            max=max_slew_rad_per_step,
        )
        q_cmd[:, arm_ids_t] = torch.clamp(
            q_cmd[:, arm_ids_t] + step_diff, q_lim_safe[..., 0], q_lim_safe[..., 1]
        )
        robot.set_joint_position_target(q_cmd)
        for _ in range(decimation):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt)

        ee_pos, ee_quat = _ee_pose_world_aligned(robot, ee_idx)
        q_meas = robot.data.joint_pos[:, arm_ids_t]

        if prev_ee_pos is not None:
            ee_vel = torch.linalg.norm(ee_pos - prev_ee_pos, dim=-1) / control_dt
        prev_ee_pos = ee_pos.clone()

        J = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_ids_t]
        delta = diff_ik.compute(ee_pos, ee_quat, J, q_meas) - q_meas
        delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)
        q_goal[:, arm_ids_t] = torch.clamp(
            q_goal[:, arm_ids_t] + alpha * delta, q_lim_safe[..., 0], q_lim_safe[..., 1]
        )

    ee_pos, _ = _ee_pose_world_aligned(robot, ee_idx)
    err = torch.linalg.norm(ee_pos - p_t, dim=-1)
    finite = torch.isfinite(err) & torch.isfinite(robot.data.joint_pos).all(dim=-1)
    settled = finite & (ee_vel < ee_settle_vel_tol)
    return err, settled, finite


def success_threshold_probe(
    sim,
    scene,
    robot,
    workspace_points,
    *,
    n_targets: int,
    seed: int = 0,
    ee_body_name: str = "panda_hand",
    arm_joint_expr: str = "panda_joint.*",
    arm_joint_names: Optional[Sequence[str]] = None,
    statistic: str = "p90",
    n_ik_iters: int = 30,
    decimation: int = 2,
    n_control_steps: int = 300,
    alpha: float = 0.2,
    arm_stiffness: float = None,
    arm_damping: float = None,
    ee_settle_vel_tol: float = 1e-3,
    probe_beyond_nominal: bool = True,
) -> SuccessThresholdProbeResult:
    """Measure how close the EE settles to a target under gravity, plus outer-shell
    and beyond-nominal-reach stability metrics."""
    start = time.time()
    device = robot.device
    num_envs = scene.num_envs
    dt = sim.get_physics_dt()

    grav_z = _read_gravity_z(sim)
    if grav_z is not None and abs(grav_z) < 1e-6:
        print("⚠️  success-threshold probe: gravity is ~0. Run with gravity ON.")

    ee_idx = robot.body_names.index(ee_body_name)
    if arm_joint_names:
        arm_ids, _ = robot.find_joints([f"^{re.escape(j)}$" for j in arm_joint_names], preserve_order=True)
    else:
        arm_ids, _ = robot.find_joints(arm_joint_expr, preserve_order=True)
    arm_ids_t = torch.as_tensor(arm_ids, device=device, dtype=torch.long)

    if arm_stiffness is not None:
        robot.write_joint_stiffness_to_sim(arm_stiffness, joint_ids=arm_ids)
    if arm_damping is not None:
        robot.write_joint_damping_to_sim(arm_damping, joint_ids=arm_ids)
    applied_kp = float(robot.data.joint_stiffness[0, arm_ids_t].mean())
    applied_kd = float(robot.data.joint_damping[0, arm_ids_t].mean())
    print(f"[success-threshold] arm gains: Kp={applied_kp:.2f} Kd={applied_kd:.2f}"
          f"{' (from controller_gains_probe)' if arm_stiffness is not None else ' (as spawned)'}")

    ee_jacobi_idx = ee_idx - 1 if robot.is_fixed_base else ee_idx
    q_lim = robot.data.soft_joint_pos_limits[:, arm_ids_t, :]
    q_lim_safe = _clamp_finite_q_lim(q_lim)

    default_q = robot.data.default_joint_pos.clone()
    zero_vel = torch.zeros_like(default_q)

    pts = torch.as_tensor(np.asarray(workspace_points), device=device, dtype=torch.float32)
    n_batches = (n_targets + num_envs - 1) // num_envs
    n_actual = n_batches * num_envs
    cpu_gen = torch.Generator().manual_seed(seed)
    sample_idx = torch.randint(0, pts.shape[0], (n_actual,), generator=cpu_gen)
    torch.manual_seed(seed)

    err_chunks, tgt_chunks, settled_chunks = [], [], []

    for b in range(n_batches):
        p_t = pts[sample_idx[b * num_envs:(b + 1) * num_envs].to(device)]
        q_ik, _ik_residual, diff_ik = solve_kinematic_ik(
            sim, scene, robot, p_t,
            ee_idx=ee_idx, arm_ids_t=arm_ids_t, ee_jacobi_idx=ee_jacobi_idx,
            q_lim=q_lim_safe, default_q=default_q, zero_vel=zero_vel, dt=dt,
            n_ik_iters=n_ik_iters,
        )
        err, settled, _finite = _run_closed_loop_phase_b(
            sim, scene, robot, p_t, q_ik, diff_ik,
            ee_idx=ee_idx, arm_ids_t=arm_ids_t, ee_jacobi_idx=ee_jacobi_idx,
            q_lim_safe=q_lim_safe, default_q=default_q, zero_vel=zero_vel,
            dt=dt, decimation=decimation, n_control_steps=n_control_steps,
            alpha=alpha, ee_settle_vel_tol=ee_settle_vel_tol,
        )
        err_chunks.append(err)
        tgt_chunks.append(p_t.cpu())
        settled_chunks.append(settled.cpu())

    errors_raw = torch.cat(err_chunks).cpu().numpy()
    targets_raw = torch.cat(tgt_chunks).cpu().numpy()
    settled_raw = torch.cat(settled_chunks).cpu().numpy().astype(bool)

    finite_mask = np.isfinite(errors_raw)
    if not finite_mask.any():
        raise RuntimeError("success_threshold_probe: every target produced non-finite EE error")
    errors = errors_raw[finite_mask]
    targets = targets_raw[finite_mask]
    settled_all = settled_raw[finite_mask]

    n_measured = int(errors.shape[0])
    convergence_rate = float(settled_raw.mean())

    pct = _percentiles(errors)
    if statistic not in pct:
        raise ValueError(f"statistic must be one of {list(pct)}, got {statistic!r}")
    threshold = pct[statistic]

    # --- Beyond-nominal evaluation: outer reach shell + out-of-reach clamp check ---
    outer_shell_thr: Optional[float] = None
    outer_shell_conv: Optional[float] = None
    beyond_clamped_rate: Optional[float] = None
    beyond_max_err: Optional[float] = None

    if probe_beyond_nominal and n_measured >= 10:
        r_xy = np.linalg.norm(targets[:, :2], axis=1)
        shell_mask = r_xy >= np.percentile(r_xy, 90)
        if shell_mask.any():
            outer_shell_pct = _percentiles(errors[shell_mask])
            outer_shell_thr = float(outer_shell_pct[statistic])
            outer_shell_conv = float(settled_all[shell_mask].mean())

        # Push outer-shell targets radially 8% beyond max reach to verify the
        # probe + controller clamp cleanly without NaN/Instability during DR.
        r_3d = torch.linalg.norm(pts, dim=-1)
        top_k = min(num_envs, int(pts.shape[0]))
        _, top_idx = torch.topk(r_3d, k=top_k, largest=True)
        outer_pts = pts[top_idx]
        if top_k < num_envs:
            rep = (num_envs + top_k - 1) // top_k
            outer_pts = outer_pts.repeat(rep, 1)[:num_envs]
        p_beyond = outer_pts * 1.08

        q_b, _res_b, diff_ik_b = solve_kinematic_ik(
            sim, scene, robot, p_beyond,
            ee_idx=ee_idx, arm_ids_t=arm_ids_t, ee_jacobi_idx=ee_jacobi_idx,
            q_lim=q_lim_safe, default_q=default_q, zero_vel=zero_vel, dt=dt,
            n_ik_iters=n_ik_iters,
        )
        err_b, _set_b, finite_b = _run_closed_loop_phase_b(
            sim, scene, robot, p_beyond, q_b, diff_ik_b,
            ee_idx=ee_idx, arm_ids_t=arm_ids_t, ee_jacobi_idx=ee_jacobi_idx,
            q_lim_safe=q_lim_safe, default_q=default_q, zero_vel=zero_vel,
            dt=dt, decimation=decimation, n_control_steps=min(n_control_steps, 80),
            alpha=alpha, ee_settle_vel_tol=ee_settle_vel_tol,
        )
        r_max_val = float(r_3d.max().item())
        bounded_b = finite_b & (err_b < max(0.5 * r_max_val, 0.25))
        beyond_clamped_rate = float(bounded_b.float().mean().item())
        finite_errs = err_b[finite_b]
        beyond_max_err = float(finite_errs.max().item()) if finite_errs.numel() > 0 else float("inf")

    return SuccessThresholdProbeResult(
        threshold_m=threshold,
        statistic=statistic,
        position_error_percentiles_m=pct,
        n_targets=n_actual,
        n_measured=n_measured,
        convergence_rate=convergence_rate,
        ee_frame=ee_body_name,
        physics_dt=dt,
        gravity_z=grav_z,
        arm_stiffness=applied_kp,
        arm_damping=applied_kd,
        units="meters",
        seed=seed,
        runtime_seconds=time.time() - start,
        errors_m=errors,
        targets_base=targets,
        outer_shell_threshold_m=outer_shell_thr,
        outer_shell_convergence_rate=outer_shell_conv,
        beyond_reach_clamped_rate=beyond_clamped_rate,
        beyond_reach_max_err_m=beyond_max_err,
    )
