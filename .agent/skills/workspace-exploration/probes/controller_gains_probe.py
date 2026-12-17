"""Controller-gains probe: discovers the (Kp, Kd) PD gains that make any robot
arm track a commanded joint target smoothly under gravity -- not maximally
stiff, just the least-aggressive gain that settles cleanly without ringing --
and records the feasible (Kp, Kd) envelope for outer-fence DR bounds.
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
class ControllerGainsProbeResult:
    kp: float
    kd: float
    default_kp: float
    default_kd: float
    n_candidates: int
    n_feasible: int
    steady_state_error_rad: float
    settling_steps: int
    kp_range: tuple
    kd_range: tuple
    seed: int
    runtime_seconds: float
    candidates_kp: np.ndarray
    candidates_kd: np.ndarray
    candidates_feasible: np.ndarray
    candidates_steady_state_error_rad: np.ndarray
    candidates_settling_steps: np.ndarray
    representative_kp: np.ndarray
    representative_kd: np.ndarray
    representative_err_hist_rad: np.ndarray      # (n_steps, n_representative)
    representative_vel_hist_rad_s: np.ndarray    # (n_steps, n_representative)
    feasible_kp_range: Optional[tuple[float, float]] = None
    feasible_kd_range: Optional[tuple[float, float]] = None


def _resolve_arm_ids(robot, arm_joint_names: Optional[Sequence[str]], arm_joint_expr: str):
    if arm_joint_names:
        expr = [f"^{re.escape(j)}$" for j in arm_joint_names]
        return robot.find_joints(expr, preserve_order=True)
    return robot.find_joints(arm_joint_expr, preserve_order=True)


def _safe_step_target(default_q: torch.Tensor, arm_ids_t: torch.Tensor, q_lim_arm: torch.Tensor,
                      step_delta_rad: float, seed: int) -> torch.Tensor:
    """Build a joint-space step target guaranteed to stay strictly inside joint limits."""
    device = default_q.device
    n_arm = int(arm_ids_t.numel())
    cpu_gen = torch.Generator().manual_seed(seed)
    raw_step = step_delta_rad * (2.0 * torch.rand(n_arm, generator=cpu_gen, device="cpu").to(device) - 1.0)
    # Ensure non-trivial step magnitude on every joint
    sign = torch.where(raw_step >= 0.0, torch.ones_like(raw_step), -torch.ones_like(raw_step))
    raw_step = sign * torch.clamp(raw_step.abs(), min=0.25 * step_delta_rad)

    lo = q_lim_arm[:, 0]
    hi = q_lim_arm[:, 1]
    bad_lo = (~torch.isfinite(lo)) | (lo < -2.0 * math.pi)
    bad_hi = (~torch.isfinite(hi)) | (hi > 2.0 * math.pi)
    lo = torch.where(bad_lo, torch.full_like(lo, -math.pi), lo)
    hi = torch.where(bad_hi, torch.full_like(hi, math.pi), hi)

    q0_arm = default_q[0, arm_ids_t]
    span = torch.clamp(hi - lo, min=1e-3)
    margin = torch.minimum(0.05 * span, torch.full_like(span, 0.05))
    lo_safe = lo + margin
    hi_safe = hi - margin

    cand_pos = q0_arm + raw_step
    cand_neg = q0_arm - raw_step
    # Flip direction on any joint that would exceed its safe interior limit
    oob = (cand_pos < lo_safe) | (cand_pos > hi_safe)
    chosen = torch.where(oob, cand_neg, cand_pos)
    chosen = torch.clamp(chosen, lo_safe, hi_safe)

    q_target = default_q.clone()
    q_target[:, arm_ids_t] = chosen.unsqueeze(0).expand(default_q.shape[0], -1)
    return q_target


def controller_gains_probe(sim, scene, robot, *,
                           arm_joint_expr: str = "panda_joint.*",
                           arm_joint_names: Optional[Sequence[str]] = None,
                           step_delta_rad: float = 0.3,
                           n_steps: int = 400,
                           kp_range_mult: tuple = (0.25, 100.0),
                           kd_range_mult: tuple = (0.25, 100.0),
                           pos_tol: float = 2e-2,
                           vel_tol: float = 0.2,
                           settle_window: int = 150,
                           target_settle_steps: int = 45,
                           n_representative: int = 5,
                           kp_band_frac: float = 0.15,
                           default_kp: float = None,
                           default_kd: float = None,
                           seed: int = 0) -> ControllerGainsProbeResult:
    """Sweep (Kp, Kd) in parallel across envs; pick the least-aggressive feasible
    pair that settles smoothly within `target_settle_steps` (falling back to the
    fastest-settling feasible pair if none settles that fast), and record the
    feasible (Kp, Kd) envelope."""
    start = time.time()
    device = robot.device
    num_envs = scene.num_envs
    dt = sim.get_physics_dt()

    arm_ids, _ = _resolve_arm_ids(robot, arm_joint_names, arm_joint_expr)
    arm_ids_t = torch.as_tensor(arm_ids, device=device, dtype=torch.long)
    n_arm = len(arm_ids)

    if default_kp is None:
        default_kp = float(robot.data.joint_stiffness[0, arm_ids_t].mean())
    if default_kd is None:
        default_kd = float(robot.data.joint_damping[0, arm_ids_t].mean())
    default_kp = max(float(default_kp), 1.0)
    default_kd = max(float(default_kd), 0.1)

    kp_lo = default_kp * kp_range_mult[0]
    kp_hi = min(default_kp * kp_range_mult[1], max(default_kp * 15.0, 12000.0))
    kd_lo = default_kd * kd_range_mult[0]
    kd_hi = min(default_kd * kd_range_mult[1], max(default_kd * 15.0, 2000.0))

    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
    u = engine.draw(num_envs).to(device=device, dtype=torch.float32)
    log_kp_lo, log_kp_hi = math.log(kp_lo), math.log(kp_hi)
    log_kd_lo, log_kd_hi = math.log(kd_lo), math.log(kd_hi)
    kp_per_env = torch.exp(log_kp_lo + u[:, 0] * (log_kp_hi - log_kp_lo))
    kd_per_env = torch.exp(log_kd_lo + u[:, 1] * (log_kd_hi - log_kd_lo))

    stiffness = kp_per_env.unsqueeze(1).expand(num_envs, n_arm).contiguous()
    damping = kd_per_env.unsqueeze(1).expand(num_envs, n_arm).contiguous()
    robot.write_joint_stiffness_to_sim(stiffness, joint_ids=arm_ids)
    robot.write_joint_damping_to_sim(damping, joint_ids=arm_ids)

    default_q = robot.data.default_joint_pos.clone()
    zero_vel = torch.zeros_like(default_q)
    q_lim_arm = torch.index_select(robot.data.soft_joint_pos_limits[0], 0, arm_ids_t)
    q_target = _safe_step_target(default_q, arm_ids_t, q_lim_arm, step_delta_rad, seed)

    robot.write_joint_state_to_sim(default_q, zero_vel)
    robot.set_joint_position_target(q_target)

    err_hist = torch.empty(n_steps, num_envs, device=device)
    vel_hist = torch.empty(n_steps, num_envs, device=device)

    for t in range(n_steps):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)
        q_meas = robot.data.joint_pos[:, arm_ids_t]
        qdot_meas = robot.data.joint_vel[:, arm_ids_t]
        err_hist[t] = torch.linalg.norm(q_meas - q_target[:, arm_ids_t], dim=-1)
        vel_hist[t] = torch.linalg.norm(qdot_meas, dim=-1)

    finite_mask = torch.isfinite(err_hist).all(dim=0) & torch.isfinite(vel_hist).all(dim=0)
    is_ok = (err_hist < pos_tol) & (vel_hist < vel_tol)
    window = min(settle_window, n_steps)
    feasible = finite_mask & is_ok[-window:].all(dim=0)

    suffix_all_ok = torch.flip(
        torch.cummin(torch.flip(is_ok.int(), dims=[0]), dim=0).values, dims=[0]
    ).bool()
    fully_settled = finite_mask & suffix_all_ok.any(dim=0)
    settled_step = torch.argmax(suffix_all_ok.int(), dim=0)

    steady_state_error = torch.where(finite_mask, err_hist[-1], torch.full_like(err_hist[-1], 1e6))
    steady_state_vel = torch.where(finite_mask, vel_hist[-1], torch.full_like(vel_hist[-1], 1e6))
    settling_steps_all = torch.where(
        fully_settled, settled_step, torch.full_like(settled_step, n_steps)
    )

    big = float(kp_hi) * 10.0 + 1.0
    cost = settling_steps_all.to(torch.float32) * big + kp_per_env

    if feasible.any():
        idx_pool = feasible.nonzero(as_tuple=True)[0]
        # Prefer a smooth interior candidate (25th-percentile Kp among candidates
        # settling within `target_settle_steps`): avoids extreme >50k N*m/rad gains
        # while keeping real downward headroom inside `feasible_kp_range` for gain DR.
        smooth_pool = (feasible & (settling_steps_all <= int(target_settle_steps))).nonzero(as_tuple=True)[0]
        if smooth_pool.numel() > 0:
            order = torch.argsort(kp_per_env[smooth_pool])
            pick_pos = min(int(order.numel()) // 4, int(order.numel()) - 1)
            best_idx = smooth_pool[order[pick_pos]]
        else:
            best_idx = idx_pool[torch.argmin(cost[idx_pool])]
        feas_kp_range = (float(kp_per_env[idx_pool].min().item()), float(kp_per_env[idx_pool].max().item()))
        feas_kd_range = (float(kd_per_env[idx_pool].min().item()), float(kd_per_env[idx_pool].max().item()))
    else:
        final_pos_ok = int((steady_state_error < pos_tol).sum().item())
        final_vel_ok = int((steady_state_vel < vel_tol).sum().item())
        print(f"⚠️  controller-gains probe: no candidate settled within "
              f"n_steps={n_steps} (trailing {window}-step window). Final step: "
              f"{final_pos_ok}/{num_envs} met pos_tol={pos_tol}, "
              f"{final_vel_ok}/{num_envs} met vel_tol={vel_tol}. "
              f"Returning lowest-error finite candidate.")
        best_idx = torch.argmin(steady_state_error)
        best_kp_val = float(kp_per_env[best_idx].item())
        best_kd_val = float(kd_per_env[best_idx].item())
        feas_kp_range = (0.7 * best_kp_val, 1.3 * best_kp_val)
        feas_kd_range = (0.7 * best_kd_val, 1.3 * best_kd_val)

    ref_kp = float(kp_per_env[best_idx])
    in_band = (
        (kp_per_env > ref_kp * (1.0 - kp_band_frac))
        & (kp_per_env < ref_kp * (1.0 + kp_band_frac))
    )
    band_idx = in_band.nonzero(as_tuple=True)[0]
    if band_idx.numel() > 0:
        order = torch.argsort(kd_per_env[band_idx])
        n_reps = min(n_representative, int(band_idx.numel()))
        positions = torch.linspace(0, band_idx.numel() - 1, n_reps).round().long()
        rep_idx = band_idx[order[positions]]
    else:
        rep_idx = best_idx.unsqueeze(0)

    return ControllerGainsProbeResult(
        kp=float(kp_per_env[best_idx]),
        kd=float(kd_per_env[best_idx]),
        default_kp=default_kp,
        default_kd=default_kd,
        n_candidates=num_envs,
        n_feasible=int(feasible.sum().item()),
        steady_state_error_rad=float(steady_state_error[best_idx]),
        settling_steps=int(settled_step[best_idx]) if fully_settled[best_idx] else n_steps,
        kp_range=(kp_lo, kp_hi),
        kd_range=(kd_lo, kd_hi),
        seed=seed,
        runtime_seconds=time.time() - start,
        candidates_kp=kp_per_env.cpu().numpy(),
        candidates_kd=kd_per_env.cpu().numpy(),
        candidates_feasible=feasible.cpu().numpy(),
        candidates_steady_state_error_rad=steady_state_error.cpu().numpy(),
        candidates_settling_steps=settling_steps_all.cpu().numpy(),
        representative_kp=kp_per_env[rep_idx].cpu().numpy(),
        representative_kd=kd_per_env[rep_idx].cpu().numpy(),
        representative_err_hist_rad=err_hist[:, rep_idx].cpu().numpy(),
        representative_vel_hist_rad_s=vel_hist[:, rep_idx].cpu().numpy(),
        feasible_kp_range=feas_kp_range,
        feasible_kd_range=feas_kd_range,
    )


@dataclass
class ControllerGainsLoadProfileResult:
    payload_masses_kg: list
    ee_body_name: str
    results: list


def controller_gains_load_profile(sim, scene, robot, *,
                                  payload_masses_kg: tuple = (0.0, 1.5, 3.0),
                                  ee_body_name: str = "panda_hand",
                                  **gains_probe_kwargs) -> ControllerGainsLoadProfileResult:
    """Run controller_gains_probe once per end-effector payload mass."""
    device = robot.device
    num_envs = scene.num_envs
    ee_idx = robot.body_names.index(ee_body_name)

    arm_ids, _ = _resolve_arm_ids(
        robot,
        gains_probe_kwargs.get("arm_joint_names"),
        gains_probe_kwargs.get("arm_joint_expr", "panda_joint.*"),
    )
    arm_ids_t = torch.as_tensor(arm_ids, device=device, dtype=torch.long)
    baseline_kp = max(float(robot.data.joint_stiffness[0, arm_ids_t].mean()), 1.0)
    baseline_kd = max(float(robot.data.joint_damping[0, arm_ids_t].mean()), 0.1)

    baseline_masses = robot.root_physx_view.get_masses().clone()
    assert baseline_masses.shape[1] == len(robot.body_names), (
        f"root_physx_view link count ({baseline_masses.shape[1]}) doesn't "
        f"match robot.body_names ({len(robot.body_names)})"
    )
    indices = torch.arange(num_envs, device=baseline_masses.device, dtype=torch.int32)

    results = []
    try:
        for payload_kg in payload_masses_kg:
            masses = baseline_masses.clone()
            masses[:, ee_idx] = baseline_masses[:, ee_idx] + float(payload_kg)
            robot.root_physx_view.set_masses(masses, indices)
            res = controller_gains_probe(
                sim, scene, robot,
                default_kp=baseline_kp,
                default_kd=baseline_kd,
                **gains_probe_kwargs,
            )
            results.append(res)
    finally:
        robot.root_physx_view.set_masses(baseline_masses, indices)

    return ControllerGainsLoadProfileResult(
        payload_masses_kg=list(payload_masses_kg),
        ee_body_name=ee_body_name,
        results=results,
    )
