"""Per-environment robot domain randomization: PD gains, joint dynamics, action latency, and held-out actuator swaps.

Provides what `env-builder` and `reward-designer` (RDA + RAPP DR search and
locked held-out evaluation set `H`) require for any `RobotSpec`:

1. **Per-env PD gains & joint dynamics** (`set_per_env_gains`,
   `sample_per_env_gains`, `randomize_robot_gains_event`):
   - Writes per-env stiffness (`Kp`) and damping (`Kd`) across `env_ids` and
     target `joint_names` / `joint_ids`.
   - Correctly updates *both* `actuator.stiffness` / `actuator.damping` and
     PhysX simulation buffers (`write_joint_stiffness_to_sim` /
     `write_joint_damping_to_sim` for `ImplicitActuator` groups only), so the
     exact same DR call works seamlessly on nominal `ImplicitActuator` policies
     and on held-out `IdealPDActuator` / `DCMotor` test worlds without
     double-applying PhysX PD torques.
   - Optional per-env joint static/dynamic/viscous friction, armature, and
     effort-limit randomization.

2. **Per-env control-step action latency** (`PerEnvActionDelayBuffer`,
   `get_isaaclab_delayed_action_classes`, `make_delayed_robot_action_cfgs`,
   `set_per_env_action_delay`, `randomize_action_delay_event`):
   - Each parallel environment `i` has its own integer delay `d_i in [0, max_delay_steps]`.
   - Pre-fills reset history slots with the robot's current joint positions on
     `reset(env_ids)` so step `t = 0` after reset genuinely holds the reset
     pose for `d_i` steps and never leaks commands from a previous episode.
   - Preserves identical `action_dim` across DR rounds (required for PPO
     warm-starting).

3. **Held-out actuator & solver swap** (`make_heldout_articulation_cfg`):
   - Swaps `ImplicitActuatorCfg` to explicit `DCMotorCfg` or `IdealPDActuatorCfg`
     and overrides PhysX position/velocity solver iteration counts for `H`.

`torch` is used for tensor operations; `isaaclab` is imported lazily so unit
tests run without launching Isaac Sim.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Literal

import torch

from robot_catalog import get_robot_spec, make_articulation_cfg


# ---------------------------------------------------------------------------
# Pure-PyTorch per-env action delay buffer (works standalone & inside ActionTerm)
# ---------------------------------------------------------------------------

class PerEnvActionDelayBuffer:
    """Batched circular command buffer with independent integer step delay per env.

    Unlike an unseeded FIFO that echoes `u_0` immediately on step 0, calling
    `reset(env_ids, hold_value=q_init)` pre-populates all history slots for
    `env_ids` with `q_init`. An environment with `delay = d` therefore outputs
    `q_init` for steps `0 .. d-1` and outputs `u_0` on step `d`.
    """

    def __init__(self, max_delay_steps: int, num_envs: int, action_dim: int, device: str | torch.device = "cpu"):
        if max_delay_steps < 0:
            raise ValueError(f"max_delay_steps must be >= 0, got {max_delay_steps}")
        if num_envs < 1 or action_dim < 1:
            raise ValueError(f"num_envs ({num_envs}) and action_dim ({action_dim}) must be >= 1")
        self._max_delay = int(max_delay_steps)
        self._buf_len = self._max_delay + 1
        self._num_envs = int(num_envs)
        self._action_dim = int(action_dim)
        self._device = torch.device(device)

        self._buffer = torch.zeros(
            (self._buf_len, self._num_envs, self._action_dim),
            dtype=torch.float32,
            device=self._device,
        )
        self._delays = torch.zeros(self._num_envs, dtype=torch.long, device=self._device)
        self._num_pushes = torch.zeros(self._num_envs, dtype=torch.long, device=self._device)
        self._seeded = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)
        self._head: int = -1
        self._all_envs = torch.arange(self._num_envs, dtype=torch.long, device=self._device)

    @property
    def max_delay_steps(self) -> int:
        return self._max_delay

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def delays(self) -> torch.Tensor:
        """Current integer step delay tensor of shape `(num_envs,)`."""
        return self._delays

    def _normalize_env_ids(self, env_ids: Sequence[int] | torch.Tensor | slice | None) -> torch.Tensor | slice:
        if env_ids is None or env_ids == slice(None):
            return slice(None)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self._device, dtype=torch.long).view(-1)
        return torch.tensor(list(env_ids), device=self._device, dtype=torch.long)

    def set_delay_steps(
        self,
        delay_steps: int | Sequence[int] | torch.Tensor,
        env_ids: Sequence[int] | torch.Tensor | slice | None = None,
    ) -> None:
        """Assign integer latency `d_i in [0, max_delay_steps]` for `env_ids`."""
        ids = self._normalize_env_ids(env_ids)
        if isinstance(delay_steps, int):
            val = int(delay_steps)
            if val < 0 or val > self._max_delay:
                raise ValueError(f"delay_steps={val} outside [0, {self._max_delay}]")
            self._delays[ids] = val
            return

        t = torch.as_tensor(delay_steps, device=self._device)
        if t.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError(f"delay_steps tensor must have integer dtype, got {t.dtype}")
        t_long = t.to(dtype=torch.long).view(-1)
        if t_long.numel() > 0:
            lo = int(t_long.min().item())
            hi = int(t_long.max().item())
            if lo < 0 or hi > self._max_delay:
                raise ValueError(f"delay_steps range [{lo}, {hi}] outside [0, {self._max_delay}]")
        self._delays[ids] = t_long

    def reset(
        self,
        env_ids: Sequence[int] | torch.Tensor | slice | None = None,
        hold_value: torch.Tensor | None = None,
    ) -> None:
        """Clear buffered actions for `env_ids`, optionally pre-filling with `hold_value`."""
        ids = self._normalize_env_ids(env_ids)
        self._num_pushes[ids] = 0
        if hold_value is not None:
            hv = hold_value.to(device=self._device, dtype=self._buffer.dtype)
            if hv.dim() == 1:
                hv = hv.unsqueeze(0)
            self._buffer[:, ids, :] = hv.unsqueeze(0)
            self._seeded[ids] = True
        else:
            self._buffer[:, ids, :] = 0.0
            self._seeded[ids] = False

    def compute(self, command: torch.Tensor) -> torch.Tensor:
        """Push `command` `(num_envs, action_dim)` and return per-env delayed command."""
        if command.shape != (self._num_envs, self._action_dim):
            raise ValueError(
                f"Expected command shape {(self._num_envs, self._action_dim)}, got {tuple(command.shape)}"
            )
        cmd = command.to(device=self._device, dtype=self._buffer.dtype)
        self._head = (self._head + 1) % self._buf_len

        unseeded_first = (self._num_pushes == 0) & (~self._seeded)
        if torch.any(unseeded_first):
            self._buffer[:, unseeded_first, :] = cmd[unseeded_first].unsqueeze(0)

        self._buffer[self._head] = cmd
        self._num_pushes += 1

        # If seeded with hold_value at reset, any lag up to max_delay is immediately valid
        # (pointing into pre-filled hold_value slots before step `d`). If unseeded, clamp lag
        # to `num_pushes - 1`.
        max_valid_lag = torch.where(
            self._seeded,
            torch.full_like(self._num_pushes, self._max_delay),
            self._num_pushes - 1,
        )
        effective_lag = torch.minimum(self._delays, max_valid_lag)
        slot_idx = torch.remainder(self._head - effective_lag, self._buf_len)
        return self._buffer[slot_idx, self._all_envs].clone()


# ---------------------------------------------------------------------------
# Per-env PD gains & joint dynamics randomization
# ---------------------------------------------------------------------------

def _robot_num_envs(robot) -> int:
    n = getattr(robot, "num_instances", None)
    if n is not None:
        return int(n)
    return int(robot.num_envs)


def _resolve_env_ids_tensor(num_envs: int, env_ids: Sequence[int] | torch.Tensor | None, device) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(num_envs, device=device, dtype=torch.long)
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=device, dtype=torch.long).view(-1)
    return torch.tensor(list(env_ids), device=device, dtype=torch.long)


def _resolve_joint_ids_tensor(
    robot,
    joint_ids: Sequence[int] | torch.Tensor | slice | None,
    joint_names: Sequence[str] | str | None,
) -> torch.Tensor:
    device = robot.device
    if joint_names is not None:
        matched_ids, _ = robot.find_joints(joint_names, preserve_order=True)
        return torch.tensor(list(matched_ids), device=device, dtype=torch.long)
    if joint_ids is None or joint_ids == slice(None):
        return torch.arange(robot.num_joints, device=device, dtype=torch.long)
    if isinstance(joint_ids, torch.Tensor):
        return joint_ids.to(device=device, dtype=torch.long).view(-1)
    return torch.tensor(list(joint_ids), device=device, dtype=torch.long)


def _broadcast_param(
    val: float | torch.Tensor,
    n_envs: int,
    n_joints: int,
    device,
    name: str,
) -> torch.Tensor:
    """Broadcast scalar, `(n_envs,)`, `(n_joints,)`, or `(n_envs, n_joints)` to `(n_envs, n_joints)`."""
    if isinstance(val, (int, float)):
        return torch.full((n_envs, n_joints), float(val), device=device, dtype=torch.float32)
    t = torch.as_tensor(val, device=device, dtype=torch.float32)
    if t.dim() == 0:
        return t.expand(n_envs, n_joints).clone()
    if t.dim() == 1:
        if t.shape[0] == n_envs and n_envs != n_joints:
            return t.unsqueeze(1).expand(n_envs, n_joints).clone()
        if t.shape[0] == n_joints and n_envs != n_joints:
            return t.unsqueeze(0).expand(n_envs, n_joints).clone()
        if t.shape[0] == n_envs:
            # Ambiguous n_envs == n_joints 1D vector: treat as per-env scalar scale/value.
            return t.unsqueeze(1).expand(n_envs, n_joints).clone()
    if t.dim() == 2 and (t.shape == (n_envs, n_joints) or t.shape[0] in (1, n_envs) and t.shape[1] in (1, n_joints)):
        return t.expand(n_envs, n_joints).clone()
    raise ValueError(f"Cannot broadcast {name} with shape {tuple(t.shape)} to {(n_envs, n_joints)}")


def _is_implicit_actuator(actuator) -> bool:
    try:
        from isaaclab.actuators import ImplicitActuator
        return isinstance(actuator, ImplicitActuator)
    except ImportError:
        return bool(getattr(actuator, "is_implicit_model", False))


def set_per_env_gains(
    robot,
    *,
    env_ids: Sequence[int] | torch.Tensor | None = None,
    joint_ids: Sequence[int] | torch.Tensor | slice | None = None,
    joint_names: Sequence[str] | str | None = None,
    kp: float | torch.Tensor | None = None,
    kd: float | torch.Tensor | None = None,
    kp_scale: float | torch.Tensor | None = None,
    kd_scale: float | torch.Tensor | None = None,
    friction: float | torch.Tensor | None = None,
    armature: float | torch.Tensor | None = None,
    effort_limit: float | torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Set per-env PD gains and optional joint dynamics on an Isaac Lab `Articulation`.

    Either absolute `kp` / `kd` or multiplicative `kp_scale` / `kd_scale`
    (relative to `robot.data.default_joint_stiffness` / `default_joint_damping`)
    may be supplied. Updates both `robot.actuators[*]` tensors and PhysX buffers
    (for `ImplicitActuator` groups).
    """
    if kp is not None and kp_scale is not None:
        raise ValueError("Specify at most one of `kp` and `kp_scale`.")
    if kd is not None and kd_scale is not None:
        raise ValueError("Specify at most one of `kd` and `kd_scale`.")

    device = robot.device
    e_ids = _resolve_env_ids_tensor(_robot_num_envs(robot), env_ids, device)
    j_ids = _resolve_joint_ids_tensor(robot, joint_ids, joint_names)
    n_e, n_j = int(e_ids.numel()), int(j_ids.numel())
    applied: dict[str, torch.Tensor] = {}
    if n_e == 0 or n_j == 0:
        return applied

    # Compute desired (n_e, n_j) stiffness and damping matrices
    target_kp: torch.Tensor | None = None
    if kp is not None:
        target_kp = torch.clamp(_broadcast_param(kp, n_e, n_j, device, "kp"), min=0.0)
    elif kp_scale is not None:
        base_kp = robot.data.default_joint_stiffness[e_ids[:, None], j_ids[None, :]]
        target_kp = torch.clamp(base_kp * _broadcast_param(kp_scale, n_e, n_j, device, "kp_scale"), min=0.0)

    target_kd: torch.Tensor | None = None
    if kd is not None:
        target_kd = torch.clamp(_broadcast_param(kd, n_e, n_j, device, "kd"), min=0.0)
    elif kd_scale is not None:
        base_kd = robot.data.default_joint_damping[e_ids[:, None], j_ids[None, :]]
        target_kd = torch.clamp(base_kd * _broadcast_param(kd_scale, n_e, n_j, device, "kd_scale"), min=0.0)

    target_eff: torch.Tensor | None = None
    if effort_limit is not None:
        target_eff = torch.clamp(_broadcast_param(effort_limit, n_e, n_j, device, "effort_limit"), min=0.0)

    # Build lookup from global joint index -> column in [0, n_j)
    col_of_global = torch.full((robot.num_joints,), -1, device=device, dtype=torch.long)
    col_of_global[j_ids] = torch.arange(n_j, device=device, dtype=torch.long)

    if target_kp is not None or target_kd is not None or target_eff is not None:
        for actuator in robot.actuators.values():
            if isinstance(actuator.joint_indices, slice):
                act_global = torch.arange(robot.num_joints, device=device, dtype=torch.long)[actuator.joint_indices]
            else:
                act_global = actuator.joint_indices.to(device=device, dtype=torch.long)

            cols = col_of_global[act_global]
            mask = cols >= 0
            if not torch.any(mask):
                continue
            act_local_idx = torch.nonzero(mask, as_tuple=False).view(-1)
            matched_cols = cols[act_local_idx]
            is_imp = _is_implicit_actuator(actuator)

            if target_kp is not None:
                stiff = actuator.stiffness[e_ids].clone()
                stiff[:, act_local_idx] = target_kp[:, matched_cols]
                actuator.stiffness[e_ids] = stiff
                if is_imp:
                    robot.write_joint_stiffness_to_sim(stiff, joint_ids=actuator.joint_indices, env_ids=e_ids)

            if target_kd is not None:
                damp = actuator.damping[e_ids].clone()
                damp[:, act_local_idx] = target_kd[:, matched_cols]
                actuator.damping[e_ids] = damp
                if is_imp:
                    robot.write_joint_damping_to_sim(damp, joint_ids=actuator.joint_indices, env_ids=e_ids)

            if target_eff is not None:
                eff_mat = actuator.effort_limit[e_ids].clone()
                eff_mat[:, act_local_idx] = target_eff[:, matched_cols]
                actuator.effort_limit[e_ids] = eff_mat
                if hasattr(actuator, "effort_limit_sim") and actuator.effort_limit_sim is not None:
                    actuator.effort_limit_sim[e_ids] = eff_mat
                if is_imp:
                    robot.write_joint_effort_limit_to_sim(eff_mat, joint_ids=actuator.joint_indices, env_ids=e_ids)

    if target_kp is not None:
        applied["kp"] = target_kp
    if target_kd is not None:
        applied["kd"] = target_kd
    if target_eff is not None:
        applied["effort_limit"] = target_eff

    if friction is not None:
        fric = torch.clamp(_broadcast_param(friction, n_e, n_j, device, "friction"), min=0.0)
        if hasattr(robot, "write_joint_friction_coefficient_to_sim"):
            try:
                robot.write_joint_friction_coefficient_to_sim(
                    joint_friction_coeff=fric,
                    joint_dynamic_friction_coeff=fric,
                    joint_viscous_friction_coeff=None,
                    joint_ids=j_ids,
                    env_ids=e_ids,
                )
            except TypeError:
                robot.write_joint_friction_coefficient_to_sim(fric, joint_ids=j_ids, env_ids=e_ids)
        else:
            robot.write_joint_friction_to_sim(fric, joint_ids=j_ids, env_ids=e_ids)
        applied["friction"] = fric

    if armature is not None:
        arm_val = torch.clamp(_broadcast_param(armature, n_e, n_j, device, "armature"), min=0.0)
        robot.write_joint_armature_to_sim(arm_val, joint_ids=j_ids, env_ids=e_ids)
        applied["armature"] = arm_val

    return applied


def _sample_range(
    bounds: tuple[float, float],
    shape: tuple[int, ...],
    *,
    distribution: Literal["uniform", "log_uniform"] = "uniform",
    device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    lo, hi = float(bounds[0]), float(bounds[1])
    if hi < lo:
        raise ValueError(f"Invalid range ({lo}, {hi}): upper < lower")
    u = torch.rand(shape, device=device, dtype=torch.float32, generator=generator)
    if distribution == "log_uniform":
        if lo <= 0.0:
            raise ValueError(f"log_uniform requires lower bound > 0, got {lo}")
        log_lo, log_hi = math.log(lo), math.log(hi)
        return torch.exp(log_lo + u * (log_hi - log_lo))
    if distribution == "uniform":
        return lo + u * (hi - lo)
    raise ValueError(f"Unsupported distribution={distribution!r}; expected 'uniform' or 'log_uniform'")


def sample_per_env_gains(
    robot,
    *,
    env_ids: Sequence[int] | torch.Tensor | None = None,
    joint_names: Sequence[str] | str | None = None,
    kp_scale_range: tuple[float, float] | None = None,
    kd_scale_range: tuple[float, float] | None = None,
    friction_range: tuple[float, float] | None = None,
    armature_range: tuple[float, float] | None = None,
    per_joint: bool = False,
    distribution: Literal["uniform", "log_uniform"] = "uniform",
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Sample per-env (or per-env-per-joint) PD gain scales & joint dynamics and apply them."""
    device = robot.device
    e_ids = _resolve_env_ids_tensor(_robot_num_envs(robot), env_ids, device)
    j_ids = _resolve_joint_ids_tensor(robot, None, joint_names)
    n_e, n_j = int(e_ids.numel()), int(j_ids.numel())
    shape = (n_e, n_j) if per_joint else (n_e, 1)

    kp_s = _sample_range(kp_scale_range, shape, distribution=distribution, device=device, generator=generator) if kp_scale_range else None
    kd_s = _sample_range(kd_scale_range, shape, distribution=distribution, device=device, generator=generator) if kd_scale_range else None
    fric = _sample_range(friction_range, shape, distribution="uniform", device=device, generator=generator) if friction_range else None
    arma = _sample_range(armature_range, shape, distribution="uniform", device=device, generator=generator) if armature_range else None

    return set_per_env_gains(
        robot,
        env_ids=e_ids,
        joint_ids=j_ids,
        kp_scale=kp_s,
        kd_scale=kd_s,
        friction=fric,
        armature=arma,
    )


def randomize_robot_gains_event(
    env,
    env_ids: torch.Tensor | None,
    asset_name: str = "robot",
    joint_names: Sequence[str] | str | None = None,
    kp_scale_range: tuple[float, float] | None = (0.75, 1.25),
    kd_scale_range: tuple[float, float] | None = (0.75, 1.25),
    friction_range: tuple[float, float] | None = None,
    armature_range: tuple[float, float] | None = None,
    per_joint: bool = False,
    distribution: Literal["uniform", "log_uniform"] = "uniform",
) -> None:
    """Drop-in Isaac Lab `EventTermCfg(mode='reset')` callback for robot gain DR."""
    robot = env.scene[asset_name]
    sample_per_env_gains(
        robot,
        env_ids=env_ids,
        joint_names=joint_names,
        kp_scale_range=kp_scale_range,
        kd_scale_range=kd_scale_range,
        friction_range=friction_range,
        armature_range=armature_range,
        per_joint=per_joint,
        distribution=distribution,
    )


# ---------------------------------------------------------------------------
# Lazy Isaac Lab delayed ActionTerm classes & helpers
# ---------------------------------------------------------------------------

_DELAYED_CLASSES_CACHE: dict | None = None


def get_isaaclab_delayed_action_classes() -> dict:
    """Return `{DelayedJointPositionAction, DelayedJointPositionActionCfg,
    DelayedBinaryJointPositionAction, DelayedBinaryJointPositionActionCfg}`.

    Constructed lazily after `isaaclab` is importable inside Isaac Sim.
    """
    global _DELAYED_CLASSES_CACHE
    if _DELAYED_CLASSES_CACHE is not None:
        return _DELAYED_CLASSES_CACHE

    from isaaclab.envs.mdp.actions.actions_cfg import (
        BinaryJointPositionActionCfg,
        JointPositionActionCfg,
    )
    from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction
    from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
    from isaaclab.utils import configclass

    class DelayedJointPositionAction(JointPositionAction):
        """`JointPositionAction` with per-environment integer control-step delay.

        Preserves identical `action_dim` across DR rounds so RSL-RL PPO actor/critic
        weights warm-start without shape changes.
        """

        def __init__(self, cfg, env) -> None:
            super().__init__(cfg, env)
            self._delay_buffer = PerEnvActionDelayBuffer(
                max_delay_steps=int(cfg.max_delay_steps),
                num_envs=self.num_envs,
                action_dim=self._num_joints,
                device=self.device,
            )
            if int(cfg.initial_delay_steps) > 0:
                self._delay_buffer.set_delay_steps(int(cfg.initial_delay_steps))
            self._delayed_targets = torch.zeros_like(self._processed_actions)

        @property
        def delay_buffer(self) -> PerEnvActionDelayBuffer:
            return self._delay_buffer

        def set_delay_steps(
            self,
            delay_steps: int | Sequence[int] | torch.Tensor,
            env_ids: Sequence[int] | torch.Tensor | None = None,
        ) -> None:
            self._delay_buffer.set_delay_steps(delay_steps, env_ids=env_ids)

        def process_actions(self, actions: torch.Tensor) -> None:
            super().process_actions(actions)
            self._delayed_targets = self._delay_buffer.compute(self._processed_actions)

        def apply_actions(self) -> None:
            self._asset.set_joint_position_target(self._delayed_targets, joint_ids=self._joint_ids)

        def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
            super().reset(env_ids)
            ids = slice(None) if env_ids is None else env_ids
            # Seed history slots with the robot's current reset joint positions so
            # step 0 genuinely holds the reset pose for `d_i` steps.
            cur_q = self._asset.data.joint_pos[ids]
            if not isinstance(self._joint_ids, slice):
                j_t = torch.as_tensor(self._joint_ids, device=self.device, dtype=torch.long)
                cur_q = cur_q.index_select(-1, j_t)
            self._delay_buffer.reset(env_ids=env_ids, hold_value=cur_q)

    class DelayedBinaryJointPositionAction(BinaryJointPositionAction):
        """`BinaryJointPositionAction` with per-environment integer control-step delay."""

        def __init__(self, cfg, env) -> None:
            super().__init__(cfg, env)
            self._delay_buffer = PerEnvActionDelayBuffer(
                max_delay_steps=int(cfg.max_delay_steps),
                num_envs=self.num_envs,
                action_dim=self._num_joints,
                device=self.device,
            )
            if int(cfg.initial_delay_steps) > 0:
                self._delay_buffer.set_delay_steps(int(cfg.initial_delay_steps))
            self._delayed_targets = torch.zeros_like(self._processed_actions)

        @property
        def delay_buffer(self) -> PerEnvActionDelayBuffer:
            return self._delay_buffer

        def set_delay_steps(
            self,
            delay_steps: int | Sequence[int] | torch.Tensor,
            env_ids: Sequence[int] | torch.Tensor | None = None,
        ) -> None:
            self._delay_buffer.set_delay_steps(delay_steps, env_ids=env_ids)

        def process_actions(self, actions: torch.Tensor) -> None:
            super().process_actions(actions)
            self._delayed_targets = self._delay_buffer.compute(self._processed_actions)

        def apply_actions(self) -> None:
            self._asset.set_joint_position_target(self._delayed_targets, joint_ids=self._joint_ids)

        def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
            super().reset(env_ids)
            ids = slice(None) if env_ids is None else env_ids
            cur_q = self._asset.data.joint_pos[ids]
            if not isinstance(self._joint_ids, slice):
                j_t = torch.as_tensor(self._joint_ids, device=self.device, dtype=torch.long)
                cur_q = cur_q.index_select(-1, j_t)
            self._delay_buffer.reset(env_ids=env_ids, hold_value=cur_q)

    @configclass
    class DelayedJointPositionActionCfg(JointPositionActionCfg):
        class_type: type = DelayedJointPositionAction
        max_delay_steps: int = 4
        initial_delay_steps: int = 0

    @configclass
    class DelayedBinaryJointPositionActionCfg(BinaryJointPositionActionCfg):
        class_type: type = DelayedBinaryJointPositionAction
        max_delay_steps: int = 4
        initial_delay_steps: int = 0

    _DELAYED_CLASSES_CACHE = {
        "DelayedJointPositionAction": DelayedJointPositionAction,
        "DelayedJointPositionActionCfg": DelayedJointPositionActionCfg,
        "DelayedBinaryJointPositionAction": DelayedBinaryJointPositionAction,
        "DelayedBinaryJointPositionActionCfg": DelayedBinaryJointPositionActionCfg,
    }
    return _DELAYED_CLASSES_CACHE


def make_delayed_robot_action_cfgs(
    spec_or_id: dict | str,
    *,
    asset_name: str = "robot",
    arm_scale: float = 0.5,
    max_delay_steps: int = 4,
    initial_delay_steps: int = 0,
    use_binary_gripper: bool = True,
) -> dict:
    """Build `{arm_action: DelayedJointPositionActionCfg, gripper_action: ...}`
    directly from any `RobotSpec`."""
    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    cls = get_isaaclab_delayed_action_classes()
    DelayedArmCfg = cls["DelayedJointPositionActionCfg"]
    DelayedGripCfg = cls["DelayedBinaryJointPositionActionCfg"]

    arm_cfg = DelayedArmCfg(
        asset_name=asset_name,
        joint_names=[f"^{re.escape(j)}$" for j in spec["arm_joint_names"]],
        scale=float(arm_scale),
        use_default_offset=True,
        preserve_order=True,
        max_delay_steps=int(max_delay_steps),
        initial_delay_steps=int(initial_delay_steps),
    )
    out = {"arm_action": arm_cfg}

    grip = spec.get("gripper") or {}
    g_joints = list(grip.get("joint_names") or [])
    if g_joints:
        if use_binary_gripper:
            open_expr = {f"^{re.escape(k)}$": float(v) for k, v in (grip.get("open_pos") or {}).items()}
            close_expr = {f"^{re.escape(k)}$": float(v) for k, v in (grip.get("close_pos") or {}).items()}
            out["gripper_action"] = DelayedGripCfg(
                asset_name=asset_name,
                joint_names=[f"^{re.escape(j)}$" for j in g_joints],
                open_command_expr=open_expr,
                close_command_expr=close_expr,
                max_delay_steps=int(max_delay_steps),
                initial_delay_steps=int(initial_delay_steps),
            )
        else:
            out["gripper_action"] = DelayedArmCfg(
                asset_name=asset_name,
                joint_names=[f"^{re.escape(j)}$" for j in g_joints],
                scale=1.0,
                use_default_offset=True,
                preserve_order=True,
                max_delay_steps=int(max_delay_steps),
                initial_delay_steps=int(initial_delay_steps),
            )
    return out


def _iter_delayed_terms(env_or_manager, term_names: Sequence[str] | None = None):
    mgr = getattr(env_or_manager, "action_manager", env_or_manager)
    names = list(term_names) if term_names is not None else list(mgr.active_terms)
    for name in names:
        term = mgr.get_term(name)
        if hasattr(term, "set_delay_steps"):
            yield term


def set_per_env_action_delay(
    env_or_manager,
    delay_steps: int | Sequence[int] | torch.Tensor,
    *,
    env_ids: Sequence[int] | torch.Tensor | None = None,
    term_names: Sequence[str] | None = None,
) -> int:
    """Set per-env control-step latency across all delayed action terms.

    Returns the number of action terms updated.
    """
    updated = 0
    for term in _iter_delayed_terms(env_or_manager, term_names):
        term.set_delay_steps(delay_steps, env_ids=env_ids)
        updated += 1
    return updated


def randomize_action_delay_event(
    env,
    env_ids: torch.Tensor | None,
    delay_range: tuple[int, int] = (0, 2),
    term_names: Sequence[str] | None = None,
) -> None:
    """Drop-in Isaac Lab `EventTermCfg(mode='reset')` callback sampling integer
    per-env action latency in `[delay_range[0], delay_range[1]]` inclusive."""
    lo, hi = int(delay_range[0]), int(delay_range[1])
    if hi < lo or lo < 0:
        raise ValueError(f"Invalid delay_range={delay_range}")
    e_ids = _resolve_env_ids_tensor(env.num_envs, env_ids, env.device)
    if e_ids.numel() == 0:
        return
    sampled = torch.randint(lo, hi + 1, (int(e_ids.numel()),), device=env.device, dtype=torch.long)
    set_per_env_action_delay(env, sampled, env_ids=e_ids, term_names=term_names)


def make_heldout_articulation_cfg(
    spec_or_id: dict | str,
    *,
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    actuator_model: str = "dc_motor",
    solver_position_iteration_count: int = 16,
    solver_velocity_iteration_count: int = 4,
    enable_self_collisions: bool = True,
    activate_contact_sensors: bool = False,
):
    """Build an `ArticulationCfg` with swapped explicit actuator dynamics and
    solver iteration settings for `reward-designer`'s locked held-out test set `H`."""
    return make_articulation_cfg(
        spec_or_id,
        prim_path=prim_path,
        enable_self_collisions=enable_self_collisions,
        activate_contact_sensors=activate_contact_sensors,
        actuator_model=actuator_model,
        solver_position_iteration_count=solver_position_iteration_count,
        solver_velocity_iteration_count=solver_velocity_iteration_count,
    )
