"""Fast unit tests for `robot_dr.py` (no SimulationApp required).

Tests:
  1. `PerEnvActionDelayBuffer` per-env heterogeneous delays (`[0, 1, 3]`),
     seeded hold-value behavior on step 0, and single-env episode reset
     isolation (no action leak across episodes, no disturbance to sibling envs).
  2. `set_per_env_gains` & `sample_per_env_gains` routing on both implicit
     actuators (writes to PhysX sim AND actuator tensors) and explicit actuators
     (updates actuator tensors ONLY, avoiding double-PD stiffness in PhysX).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from robot_dr import (  # noqa: E402
    PerEnvActionDelayBuffer,
    sample_per_env_gains,
    set_per_env_gains,
)


class _MockActuator:
    def __init__(self, num_envs: int, joint_indices: list[int], kp: float, kd: float, eff: float, implicit: bool):
        self.joint_indices = torch.tensor(joint_indices, dtype=torch.long)
        n_j = len(joint_indices)
        self.stiffness = torch.full((num_envs, n_j), kp, dtype=torch.float32)
        self.damping = torch.full((num_envs, n_j), kd, dtype=torch.float32)
        self.effort_limit = torch.full((num_envs, n_j), eff, dtype=torch.float32)
        self.effort_limit_sim = self.effort_limit.clone() if implicit else None
        self.is_implicit_model = implicit


class _MockRobot:
    def __init__(self, num_envs: int = 4, implicit: bool = True):
        self.num_envs = num_envs
        self.num_joints = 5
        self.device = torch.device("cpu")
        self.joint_names = ["j1", "j2", "j3", "g1", "g2"]
        def_kp = torch.tensor([100.0, 100.0, 100.0, 400.0, 400.0], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)
        def_kd = torch.tensor([10.0, 10.0, 10.0, 20.0, 20.0], dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1)
        self.data = SimpleNamespace(
            default_joint_stiffness=def_kp,
            default_joint_damping=def_kd,
        )
        self.actuators = {
            "arm": _MockActuator(num_envs, [0, 1, 2], 100.0, 10.0, 80.0, implicit),
            "gripper": _MockActuator(num_envs, [3, 4], 400.0, 20.0, 50.0, implicit),
        }
        self.sim_kp_writes = []
        self.sim_kd_writes = []
        self.sim_fric_writes = []
        self.sim_arma_writes = []

    def find_joints(self, names, preserve_order: bool = True):
        if isinstance(names, str):
            names = [names]
        ids = [self.joint_names.index(n) for n in names]
        return ids, [self.joint_names[i] for i in ids]

    def write_joint_stiffness_to_sim(self, stiffness, joint_ids=None, env_ids=None):
        self.sim_kp_writes.append((stiffness.clone(), joint_ids, env_ids))

    def write_joint_damping_to_sim(self, damping, joint_ids=None, env_ids=None):
        self.sim_kd_writes.append((damping.clone(), joint_ids, env_ids))

    def write_joint_friction_coefficient_to_sim(self, joint_friction_coeff, **kwargs):
        self.sim_fric_writes.append((joint_friction_coeff.clone(), kwargs))

    def write_joint_armature_to_sim(self, armature, joint_ids=None, env_ids=None):
        self.sim_arma_writes.append((armature.clone(), joint_ids, env_ids))


def test_delay_buffer_per_env_and_reset():
    buf = PerEnvActionDelayBuffer(max_delay_steps=4, num_envs=3, action_dim=2, device="cpu")
    buf.set_delay_steps([0, 1, 3])
    hold = torch.tensor([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    buf.reset(hold_value=hold)

    # Stream commands u_t = [[100+t, 100+t], [200+t, 200+t], [300+t, 300+t]]
    outs = []
    for t in range(5):
        cmd = torch.tensor([[100.0 + t, 100.0 + t], [200.0 + t, 200.0 + t], [300.0 + t, 300.0 + t]])
        outs.append(buf.compute(cmd))

    # Env 0 (delay=0): immediate u_0, u_1, u_2, u_3, u_4
    assert [float(o[0, 0]) for o in outs] == [100.0, 101.0, 102.0, 103.0, 104.0]
    # Env 1 (delay=1): hold(20) at t=0, then u_0(200), u_1(201), u_2(202), u_3(203)
    assert [float(o[1, 0]) for o in outs] == [20.0, 200.0, 201.0, 202.0, 203.0]
    # Env 2 (delay=3): hold(30) for t=0,1,2, then u_0(300) at t=3, u_1(301) at t=4
    assert [float(o[2, 0]) for o in outs] == [30.0, 30.0, 30.0, 300.0, 301.0]

    # Reset ONLY env 2 mid-rollout with a new start pose (-5, -5) and delay=2;
    # env 0 and env 1 must continue uninterrupted!
    buf.reset(env_ids=[2], hold_value=torch.tensor([[-5.0, -5.0]]))
    buf.set_delay_steps([2], env_ids=[2])

    out5 = buf.compute(torch.tensor([[105.0, 105.0], [205.0, 205.0], [900.0, 900.0]]))
    out6 = buf.compute(torch.tensor([[106.0, 106.0], [206.0, 206.0], [901.0, 901.0]]))
    out7 = buf.compute(torch.tensor([[107.0, 107.0], [207.0, 207.0], [902.0, 902.0]]))

    assert float(out5[1, 0]) == 204.0 and float(out6[1, 0]) == 205.0  # env 1 unaffected
    assert float(out5[2, 0]) == -5.0 and float(out6[2, 0]) == -5.0    # env 2 holds new reset pose for 2 steps
    assert float(out7[2, 0]) == 900.0                                  # env 2 receives post-reset u_0 at step +2


def test_per_env_gains_implicit_vs_explicit():
    # 1. Implicit actuator: writes to BOTH actuator tensors and PhysX sim
    rob_imp = _MockRobot(num_envs=3, implicit=True)
    scales = torch.tensor([0.5, 1.0, 2.0])
    set_per_env_gains(
        rob_imp,
        joint_names=["j1", "j2", "j3"],
        kp_scale=scales,
        kd_scale=scales,
        friction=0.05,
        armature=0.01,
    )
    assert torch.allclose(rob_imp.actuators["arm"].stiffness[:, 0], torch.tensor([50.0, 100.0, 200.0]))
    assert torch.allclose(rob_imp.actuators["arm"].damping[:, 0], torch.tensor([5.0, 10.0, 20.0]))
    # Gripper untouched
    assert torch.allclose(rob_imp.actuators["gripper"].stiffness[:, 0], torch.tensor([400.0, 400.0, 400.0]))
    assert len(rob_imp.sim_kp_writes) == 1 and len(rob_imp.sim_kd_writes) == 1
    assert len(rob_imp.sim_fric_writes) == 1 and len(rob_imp.sim_arma_writes) == 1

    # 2. Explicit actuator (IdealPD / DCMotor): updates actuator tensors, ZERO PhysX stiffness writes
    rob_exp = _MockRobot(num_envs=4, implicit=False)
    gen = torch.Generator().manual_seed(7)
    sampled = sample_per_env_gains(
        rob_exp,
        env_ids=[1, 3],
        joint_names=["j1", "j2", "j3"],
        kp_scale_range=(0.6, 1.4),
        kd_scale_range=(0.8, 1.2),
        distribution="log_uniform",
        generator=gen,
    )
    assert sampled["kp"].shape == (2, 3)
    assert len(rob_exp.sim_kp_writes) == 0 and len(rob_exp.sim_kd_writes) == 0
    # Unselected envs 0 and 2 keep nominal stiffness 100.0
    assert float(rob_exp.actuators["arm"].stiffness[0, 0]) == 100.0
    assert float(rob_exp.actuators["arm"].stiffness[2, 0]) == 100.0
    assert torch.allclose(rob_exp.actuators["arm"].stiffness[[1, 3]], sampled["kp"])


if __name__ == "__main__":
    test_delay_buffer_per_env_and_reset()
    test_per_env_gains_implicit_vs_explicit()
    print("ALL test_robot_dr UNIT CHECKS PASSED")
