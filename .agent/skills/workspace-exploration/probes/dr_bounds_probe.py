"""Outer-fence DR bounds probe: empirically measures physical stability limits
for every domain-randomization parameter consumed by `reward-designer` (RAPP
DR search & held-out evaluation set `H`).

Runs three fast batched GPU PhysX sweeps under gravity at the robot's
discovered nominal PD gains `(kp_nom, kd_nom)`:
  1. **Action latency sweep** (`0 .. max_delay_probe` control steps) using
     `robot_dr.PerEnvActionDelayBuffer` -> finds `max_stable_delay_steps`.
  2. **EE payload mass sweep** (`root_physx_view.set_masses`) -> finds the
     heaviest EE payload the arm holds within tolerance without collapsing.
  3. **Joint friction & armature sweeps** (`set_per_env_gains`) -> finds the
     largest joint friction and armature the arm still tracks cleanly under.

Combines those live measurements with the feasible `(Kp, Kd)` envelope from
`controller_gains_probe`, the workspace reachability metrics, gripper jaw
opening from `RobotSpec`, and `success_threshold` into a validated
`OuterFenceDRBounds` dictionary.
"""
from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

_ROBOT_LIB_SCRIPTS = Path(__file__).resolve().parents[2] / "robot-library" / "scripts"
if str(_ROBOT_LIB_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_ROBOT_LIB_SCRIPTS))

from robot_dr import PerEnvActionDelayBuffer, set_per_env_gains  # noqa: E402
from probes.controller_gains_probe import _safe_step_target  # noqa: E402


def _extract_spec_effort_and_reach(spec: dict) -> tuple[float, float, float]:
    """Return `(arm_effort_limit_nm, reach_est_m, gripper_max_opening_m)` from `RobotSpec`."""
    eff_vals = []
    arm_set = set(spec.get("arm_joint_names") or [])
    for act in (spec.get("actuators") or {}).values():
        jnames = set(act.get("joint_names") or [])
        if (jnames & arm_set) and act.get("effort_limit_sim") is not None:
            eff_vals.append(float(act["effort_limit_sim"]))
    arm_eff = min(eff_vals) if eff_vals else 50.0
    reach = float(spec.get("reach_est_m") or 0.65)
    grip_open = float((spec.get("gripper") or {}).get("max_opening_m") or 0.08)
    return max(arm_eff, 1.0), max(reach, 0.15), max(grip_open, 0.015)


def assemble_dr_outer_fence(
    spec: dict,
    *,
    nominal_kp: float,
    nominal_kd: float,
    feasible_kp_range: Optional[tuple[float, float]] = None,
    feasible_kd_range: Optional[tuple[float, float]] = None,
    nominal_reach_radius_m: float = 0.55,
    max_reach_radius_m: float = 0.75,
    success_threshold_m: Optional[float] = None,
    max_stable_delay_steps: int = 3,
    max_holdable_payload_kg: Optional[float] = None,
    max_stable_joint_friction: float = 0.25,
    max_stable_joint_armature: float = 0.1,
    measurements: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Pure-Python outer-fence assembler (unit-testable without Isaac Sim)."""
    arm_eff, reach_est, grip_open = _extract_spec_effort_and_reach(spec)
    kp_nom = max(float(nominal_kp), 1.0)
    kd_nom = max(float(nominal_kd), 0.1)

    if feasible_kp_range is not None:
        kp_s_lo = max(0.2, min(0.95, float(feasible_kp_range[0]) / kp_nom))
        kp_s_hi = min(4.0, max(1.05, float(feasible_kp_range[1]) / kp_nom))
    else:
        kp_s_lo, kp_s_hi = 0.5, 2.0

    if feasible_kd_range is not None:
        kd_s_lo = max(0.2, min(0.95, float(feasible_kd_range[0]) / kd_nom))
        kd_s_hi = min(4.0, max(1.05, float(feasible_kd_range[1]) / kd_nom))
    else:
        kd_s_lo, kd_s_hi = 0.5, 2.0

    est_payload = max(0.15, min(15.0, 0.5 * arm_eff / (9.81 * reach_est)))
    m_max = float(max_holdable_payload_kg) if max_holdable_payload_kg is not None else est_payload
    m_max = max(0.1, m_max)
    obj_mass_hi = max(0.08, round(0.8 * m_max, 4))

    # Object scale bounded so nominal graspable objects never exceed 85% of max jaw opening
    # (normalized around a nominal object occupying ~50% of max jaw opening).
    scale_hi = round(min(1.6, max(1.15, 0.85 / 0.55)), 4)
    scale_lo = round(max(0.45, min(0.85, 0.012 / max(0.5 * grip_open, 0.015))), 4)
    if scale_lo >= scale_hi:
        scale_lo, scale_hi = 0.6, 1.35

    r_nom = max(float(nominal_reach_radius_m), 0.12)
    r_max = max(float(max_reach_radius_m), r_nom + 0.02)
    r_inner = round(max(0.08, 0.22 * r_nom), 4)

    # Scene articulated joint (drawer/door) resistance capped below 35% of arm stall force.
    stall_force_n = arm_eff / max(reach_est, 0.15)
    scene_fric_hi = round(max(0.5, min(20.0, 0.30 * stall_force_n)), 4)
    scene_damp_hi = round(max(0.5, min(15.0, 0.25 * stall_force_n)), 4)

    # Observation noise outer fences anchored to measured precision so signal-to-noise stays solvable.
    thr = float(success_threshold_m) if success_threshold_m is not None else 0.01
    ee_noise_hi = round(max(0.002, min(0.03, 0.5 * max(thr, 0.005))), 5)
    q_noise_hi = round(min(0.05, max(0.005, ee_noise_hi / max(reach_est, 0.2))), 5)
    qd_noise_hi = round(min(0.30, max(0.05, 6.0 * q_noise_hi)), 5)

    return {
        "robot_kp_scale": (round(kp_s_lo, 4), round(kp_s_hi, 4)),
        "robot_kd_scale": (round(kd_s_lo, 4), round(kd_s_hi, 4)),
        "action_delay_steps": (0, max(0, int(max_stable_delay_steps))),
        "joint_friction": (0.0, round(max(0.01, float(max_stable_joint_friction)), 5)),
        "joint_armature": (0.0, round(max(0.005, float(max_stable_joint_armature)), 5)),
        "payload_mass_kg": (0.0, round(m_max, 4)),
        "object_mass_kg": (0.02, obj_mass_hi),
        "object_friction": (0.15, 2.0),
        "object_scale": (scale_lo, scale_hi),
        "object_pose_xy_radius_m": (r_inner, round(r_nom, 4)),
        "beyond_nominal_xy_radius_m": (r_inner, round(r_max, 4)),
        "scene_joint_friction": (0.0, scene_fric_hi),
        "scene_joint_damping": (0.0, scene_damp_hi),
        "obs_joint_pos_noise_rad": (0.0, q_noise_hi),
        "obs_joint_vel_noise_rad_s": (0.0, qd_noise_hi),
        "obs_ee_pos_noise_m": (0.0, ee_noise_hi),
        "measurements": measurements or {},
    }


def _sweep_action_delay_stability(
    sim, scene, robot, *,
    arm_ids: list[int], arm_ids_t: torch.Tensor,
    q_init: torch.Tensor, q_target: torch.Tensor,
    max_delay_probe: int = 6,
    decimation: int = 2,
    n_control_steps: int = 120,
    err_tol: float = 0.06,
    vel_tol: float = 0.6,
) -> tuple[int, dict]:
    """Sweep integer action latency `0 .. max_delay_probe` in parallel envs."""
    device = robot.device
    num_envs = scene.num_envs
    dt = sim.get_physics_dt()
    n_arm = len(arm_ids)

    n_levels = max_delay_probe + 1
    env_delays = torch.arange(num_envs, device=device, dtype=torch.long) % n_levels
    buf = PerEnvActionDelayBuffer(
        max_delay_steps=max_delay_probe,
        num_envs=num_envs,
        action_dim=n_arm,
        device=device,
    )
    buf.set_delay_steps(env_delays)

    zero_vel = torch.zeros_like(q_init)
    robot.write_joint_state_to_sim(q_init, zero_vel)
    buf.reset(hold_value=q_init[:, arm_ids_t])

    cmd_arm = q_target[:, arm_ids_t].clone()
    full_target = q_init.clone()
    err_tail = torch.zeros(20, num_envs, device=device)
    vel_tail = torch.zeros(20, num_envs, device=device)

    for step in range(n_control_steps):
        delayed_arm = buf.compute(cmd_arm)
        full_target[:, arm_ids_t] = delayed_arm
        robot.set_joint_position_target(full_target)
        for _ in range(decimation):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt)
        if step >= n_control_steps - 20:
            k = step - (n_control_steps - 20)
            err_tail[k] = torch.linalg.norm(robot.data.joint_pos[:, arm_ids_t] - cmd_arm, dim=-1)
            vel_tail[k] = torch.linalg.norm(robot.data.joint_vel[:, arm_ids_t], dim=-1)

    finite = torch.isfinite(err_tail).all(dim=0) & torch.isfinite(vel_tail).all(dim=0)
    ok_env = finite & (err_tail.max(dim=0).values < err_tol) & (vel_tail.max(dim=0).values < vel_tol)

    per_delay: dict[str, dict] = {}
    max_stable = 0
    contiguous_ok = True
    for d in range(n_levels):
        mask = env_delays == d
        if not torch.any(mask):
            continue
        pass_rate = float(ok_env[mask].float().mean().item())
        med_err = float(err_tail[-1, mask].median().item())
        per_delay[str(d)] = {"pass_rate": round(pass_rate, 3), "median_err_rad": round(med_err, 5)}
        if contiguous_ok and pass_rate >= 0.8:
            max_stable = d
        else:
            contiguous_ok = False

    return max_stable, per_delay


def _sweep_payload_stability(
    sim, scene, robot, *,
    ee_idx: int, arm_ids_t: torch.Tensor,
    q_init: torch.Tensor, q_target: torch.Tensor,
    candidate_masses_kg: list[float],
    n_steps: int = 240,
    err_tol: float = 0.06,
    vel_tol: float = 0.5,
) -> tuple[float, dict]:
    """Sweep EE payload masses in parallel via `root_physx_view.set_masses`."""
    device = robot.device
    num_envs = scene.num_envs
    dt = sim.get_physics_dt()

    baseline_masses = robot.root_physx_view.get_masses().clone()
    if baseline_masses.shape[1] != len(robot.body_names):
        return float(candidate_masses_kg[min(2, len(candidate_masses_kg) - 1)]), {"skipped": "mass_index_mismatch"}

    n_levels = len(candidate_masses_kg)
    level_idx = torch.arange(num_envs, device=baseline_masses.device, dtype=torch.long) % n_levels
    masses_t = torch.tensor(candidate_masses_kg, device=baseline_masses.device, dtype=baseline_masses.dtype)
    assigned_payload = masses_t[level_idx]
    indices = torch.arange(num_envs, device=baseline_masses.device, dtype=torch.int32)

    try:
        mod_masses = baseline_masses.clone()
        mod_masses[:, ee_idx] = baseline_masses[:, ee_idx] + assigned_payload
        robot.root_physx_view.set_masses(mod_masses, indices)

        zero_vel = torch.zeros_like(q_init)
        robot.write_joint_state_to_sim(q_init, zero_vel)
        robot.set_joint_position_target(q_target)

        err_tail = torch.zeros(30, num_envs, device=device)
        vel_tail = torch.zeros(30, num_envs, device=device)
        for step in range(n_steps):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt)
            if step >= n_steps - 30:
                k = step - (n_steps - 30)
                err_tail[k] = torch.linalg.norm(robot.data.joint_pos[:, arm_ids_t] - q_target[:, arm_ids_t], dim=-1)
                vel_tail[k] = torch.linalg.norm(robot.data.joint_vel[:, arm_ids_t], dim=-1)
    finally:
        robot.root_physx_view.set_masses(baseline_masses, indices)

    finite = torch.isfinite(err_tail).all(dim=0) & torch.isfinite(vel_tail).all(dim=0)
    ok_env = finite & (err_tail.max(dim=0).values < err_tol) & (vel_tail.max(dim=0).values < vel_tol)

    level_idx_dev = level_idx.to(device=device)
    per_mass: dict[str, dict] = {}
    max_holdable = float(candidate_masses_kg[0])
    contiguous_ok = True
    for i, m_kg in enumerate(candidate_masses_kg):
        mask = level_idx_dev == i
        if not torch.any(mask):
            continue
        pass_rate = float(ok_env[mask].float().mean().item())
        med_err = float(err_tail[-1, mask].median().item())
        per_mass[f"{m_kg:.3f}kg"] = {"pass_rate": round(pass_rate, 3), "median_err_rad": round(med_err, 5)}
        if contiguous_ok and pass_rate >= 0.8:
            max_holdable = float(m_kg)
        else:
            contiguous_ok = False

    return max(max_holdable, 0.1), per_mass


def _sweep_joint_dynamics_stability(
    sim, scene, robot, *,
    arm_ids: list[int], arm_ids_t: torch.Tensor,
    q_init: torch.Tensor, q_target: torch.Tensor,
    friction_levels: list[float],
    armature_levels: list[float],
    n_steps: int = 240,
    err_tol: float = 0.06,
    vel_tol: float = 0.5,
) -> tuple[float, float, dict]:
    """Sweep joint friction and armature in two fast batched rollouts."""
    device = robot.device
    num_envs = scene.num_envs
    dt = sim.get_physics_dt()
    zero_vel = torch.zeros_like(q_init)

    def _run_1d(levels: list[float], mode: str) -> tuple[float, dict]:
        n_l = len(levels)
        lvl_idx = torch.arange(num_envs, device=device, dtype=torch.long) % n_l
        vals = torch.tensor(levels, device=device, dtype=torch.float32)[lvl_idx]
        if mode == "friction":
            set_per_env_gains(robot, joint_ids=arm_ids, friction=vals, armature=0.0)
        else:
            set_per_env_gains(robot, joint_ids=arm_ids, friction=0.0, armature=vals)

        robot.write_joint_state_to_sim(q_init, zero_vel)
        robot.set_joint_position_target(q_target)
        err_tail = torch.zeros(30, num_envs, device=device)
        vel_tail = torch.zeros(30, num_envs, device=device)
        for step in range(n_steps):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt)
            if step >= n_steps - 30:
                k = step - (n_steps - 30)
                err_tail[k] = torch.linalg.norm(robot.data.joint_pos[:, arm_ids_t] - q_target[:, arm_ids_t], dim=-1)
                vel_tail[k] = torch.linalg.norm(robot.data.joint_vel[:, arm_ids_t], dim=-1)

        finite = torch.isfinite(err_tail).all(dim=0) & torch.isfinite(vel_tail).all(dim=0)
        ok_env = finite & (err_tail.max(dim=0).values < err_tol) & (vel_tail.max(dim=0).values < vel_tol)
        info: dict[str, dict] = {}
        max_ok = float(levels[0])
        contiguous = True
        for i, v in enumerate(levels):
            mask = lvl_idx == i
            if not torch.any(mask):
                continue
            pr = float(ok_env[mask].float().mean().item())
            me = float(err_tail[-1, mask].median().item())
            info[f"{v:.4g}"] = {"pass_rate": round(pr, 3), "median_err_rad": round(me, 5)}
            if contiguous and pr >= 0.8:
                max_ok = float(v)
            else:
                contiguous = False
        return max_ok, info

    try:
        max_fric, fric_info = _run_1d(friction_levels, "friction")
        max_arma, arma_info = _run_1d(armature_levels, "armature")
    finally:
        set_per_env_gains(robot, joint_ids=arm_ids, friction=0.0, armature=0.0)

    return max_fric, max_arma, {"friction": fric_info, "armature": arma_info}


def dr_bounds_probe(
    sim,
    scene,
    robot,
    spec: dict,
    *,
    nominal_kp: float,
    nominal_kd: float,
    feasible_kp_range: Optional[tuple[float, float]] = None,
    feasible_kd_range: Optional[tuple[float, float]] = None,
    nominal_reach_radius_m: float = 0.55,
    max_reach_radius_m: float = 0.75,
    success_threshold_m: Optional[float] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run live PhysX stability sweeps under gravity to produce outer-fence DR bounds."""
    t0 = time.time()
    device = robot.device
    ee_idx = robot.body_names.index(spec["ee_body_name"])
    arm_names = list(spec["arm_joint_names"])
    arm_ids, _ = robot.find_joints([f"^{re.escape(j)}$" for j in arm_names], preserve_order=True)
    arm_ids_t = torch.tensor(arm_ids, device=device, dtype=torch.long)

    # Apply nominal discovered gains across all envs before sweeping DR axes.
    set_per_env_gains(robot, joint_ids=arm_ids, kp=float(nominal_kp), kd=float(nominal_kd))

    default_q = robot.data.default_joint_pos.clone()
    q_lim_arm = torch.index_select(robot.data.soft_joint_pos_limits[0], 0, arm_ids_t)
    q_target = _safe_step_target(default_q, arm_ids_t, q_lim_arm, step_delta_rad=0.25, seed=seed)

    # 1. Action latency outer fence
    max_delay, delay_meas = _sweep_action_delay_stability(
        sim, scene, robot,
        arm_ids=arm_ids, arm_ids_t=arm_ids_t,
        q_init=default_q, q_target=q_target,
        max_delay_probe=6,
    )

    # 2. EE payload mass outer fence (ladder scaled to robot's effort & reach)
    arm_eff, reach_est, _ = _extract_spec_effort_and_reach(spec)
    est_cap = max(0.3, min(15.0, 0.75 * arm_eff / (9.81 * reach_est)))
    payload_ladder = [
        round(est_cap * frac, 4)
        for frac in (0.0, 0.05, 0.12, 0.25, 0.45, 0.70, 1.0, 1.35)
    ]
    max_payload, payload_meas = _sweep_payload_stability(
        sim, scene, robot,
        ee_idx=ee_idx, arm_ids_t=arm_ids_t,
        q_init=default_q, q_target=q_target,
        candidate_masses_kg=payload_ladder,
    )

    # 3. Joint friction & armature outer fences
    fric_scale = max(0.2, min(4.0, arm_eff / 50.0))
    friction_levels = [round(f * fric_scale, 4) for f in (0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.50)]
    armature_levels = [0.0, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.40]
    max_fric, max_arma, dyn_meas = _sweep_joint_dynamics_stability(
        sim, scene, robot,
        arm_ids=arm_ids, arm_ids_t=arm_ids_t,
        q_init=default_q, q_target=q_target,
        friction_levels=friction_levels,
        armature_levels=armature_levels,
    )

    measurements = {
        "action_delay": delay_meas,
        "payload_kg": payload_meas,
        "joint_dynamics": dyn_meas,
        "runtime_seconds": round(time.time() - t0, 3),
    }

    return assemble_dr_outer_fence(
        spec,
        nominal_kp=nominal_kp,
        nominal_kd=nominal_kd,
        feasible_kp_range=feasible_kp_range,
        feasible_kd_range=feasible_kd_range,
        nominal_reach_radius_m=nominal_reach_radius_m,
        max_reach_radius_m=max_reach_radius_m,
        success_threshold_m=success_threshold_m,
        max_stable_delay_steps=max_delay,
        max_holdable_payload_kg=max_payload,
        max_stable_joint_friction=max_fric,
        max_stable_joint_armature=max_arma,
        measurements=measurements,
    )
