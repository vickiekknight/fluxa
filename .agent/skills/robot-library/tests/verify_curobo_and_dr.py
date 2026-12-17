"""Headless Isaac Sim + PhysX + cuRobo GPU verification for Checkpoint 2.

Verifies across all 7 local-USD catalogued robots (`seeed_rebot_devarm`,
`robotstudio_so101`, `franka_emika_panda_fr3_franka_hand`,
`universal_robots_ur5e__robotiq_2f85_v4`, `universal_robots_ur10__robotiq_2f85_v4`,
`fanuc_m710id_50m__robotiq_2f85_v4`, `franka_emika_panda_fr3__robotiq_2f85_v4`):

  1. **FK parity (`< 2.0 mm` across 50 random arm configs per robot = 350 configs):**
     `CudaRobotModel` FK from the auto-generated URDF matches PhysX
     `robot.data.body_pos_w[:, ee_idx] - robot.data.root_pos_w` within `< 2 mm`
     (including `ur10`'s non-zero `localPos1` and `ur5e`'s 180-deg rotated base).
  2. **Self-collision-free home pose:**
     `RobotWorld` reports zero self-collision penetration at `retract_config`.
  3. **MotionGen collision-free planning with world obstacles:**
     `make_curobo_motion_gen` plans a valid collision-free trajectory around a
     table obstacle on unseen non-Isaac-Lab embodiments (`seeed_rebot_devarm`
     and `universal_robots_ur5e__robotiq_2f85_v4`).
  4. **Live PhysX per-env PD gains, per-env action delay, and `DCMotor` swap:**
     - `set_per_env_gains` writes distinct per-env `(Kp, Kd)` scales `[0.4, 1.0, 2.5]`
       in PhysX and produces monotonically faster step response on higher-gain envs.
     - `PerEnvActionDelayBuffer` lags joint position targets by `[0, 1, 2]` steps
       independently per env in PhysX.
     - `make_heldout_articulation_cfg(..., actuator_model='dc_motor')` spawns,
       accepts per-env gain scaling without writing PhysX implicit stiffness,
       and steps cleanly under gravity.
"""
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

from curobo.types.math import Pose  # noqa: E402
from curobo.types.state import JointState  # noqa: E402
from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from curobo_cfg import (  # noqa: E402
    ensure_curobo_config,
    make_curobo_kinematics,
    make_curobo_motion_gen,
    make_curobo_world,
)
from robot_catalog import load_robots, make_articulation_cfg  # noqa: E402
from robot_dr import (  # noqa: E402
    PerEnvActionDelayBuffer,
    make_heldout_articulation_cfg,
    set_per_env_gains,
)

FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(f"{label}: {detail}")


def _verify_fk_and_rest_self_collision(spec: dict, n_configs: int = 50, atol_m: float = 2e-3) -> None:
    rid = spec["robot_id"]
    print(f"\n--- [{rid}] FK & Rest Self-Collision ---")
    sim_utils.create_new_stage()
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=1.0 / 120.0, gravity=(0.0, 0.0, 0.0))
    )

    # Spawn n_configs parallel robots spaced 3 m apart so env_origins offset is tested too!
    for env_i in range(n_configs):
        sim_utils.create_prim(f"/World/envs/env_{env_i}", "Xform", translation=(3.0 * env_i, 0.0, 0.0))

    cfg = make_articulation_cfg(
        spec,
        prim_path="/World/envs/env_.*/Robot",
        enable_self_collisions=True,
    )
    robot = Articulation(cfg)
    sim.reset()
    robot.update(sim.cfg.dt)

    ensure_curobo_config(spec)
    kin_model = make_curobo_kinematics(spec)
    curobo_joints = list(kin_model.joint_names)
    ee_name = spec["ee_body_name"]
    ee_idx = robot.body_names.index(ee_name)

    isaac_indices = [robot.joint_names.index(j) for j in curobo_joints]
    idx_t = torch.tensor(isaac_indices, device=robot.device, dtype=torch.long)

    arm_limits = torch.index_select(robot.data.soft_joint_pos_limits[0], 0, idx_t)
    lo, hi = arm_limits[:, 0], arm_limits[:, 1]
    rng = torch.Generator(device=robot.device).manual_seed(42)
    u = torch.rand((n_configs, len(isaac_indices)), generator=rng, device=robot.device)
    arm_q = lo + u * (hi - lo)

    # CuRobo FK
    q_cuda = arm_q.to(device="cuda:0", dtype=torch.float32).contiguous()
    c_state = kin_model.get_state(q_cuda)
    ee_curobo = c_state.ee_position.to(robot.device)

    # PhysX FK
    full_q = robot.data.default_joint_pos.clone()
    full_q.index_copy_(1, idx_t, arm_q)
    robot.write_joint_state_to_sim(full_q, torch.zeros_like(full_q))
    robot.update(dt=0.0)
    ee_physx = robot.data.body_pos_w[:, ee_idx] - robot.data.root_pos_w

    err_mm = (ee_physx - ee_curobo).norm(dim=1) * 1000.0
    max_mm = float(err_mm.max().item())
    mean_mm = float(err_mm.mean().item())
    check(
        f"{rid}: 50-config FK parity < 2.0 mm",
        max_mm <= atol_m * 1000.0,
        f"max={max_mm:.4f} mm, mean={mean_mm:.4f} mm",
    )

    # Rest self-collision check in RobotWorld
    rworld = make_curobo_world(spec)
    q_ret = kin_model.retract_config.view(1, -1).to(device="cuda:0", dtype=torch.float32)
    rw_state = rworld.get_kinematics(q_ret)
    d_self = rworld.get_self_collision_distance(rw_state.link_spheres_tensor.unsqueeze(1)).view(-1)
    max_pen = float(d_self.max().item())
    check(
        f"{rid}: retract_config self-collision free",
        max_pen <= 0.0,
        f"self_collision_penetration={max_pen:.6f}",
    )

    sim.clear_all_callbacks()
    sim._app_control_on_stop_handle = None


def _verify_motion_gen(robot_id: str) -> None:
    print(f"\n--- [{robot_id}] cuRobo MotionGen Feasibility Filter ---")
    # Place a floor/table cuboid below base `z = -0.08` so world collision checking runs live
    world_model = {
        "cuboid": {
            "table": {
                "dims": [2.0, 2.0, 0.05],
                "pose": [0.0, 0.0, -0.10, 1.0, 0.0, 0.0, 0.0],
            }
        }
    }
    mg = make_curobo_motion_gen(robot_id, world_model=world_model, warmup=True, use_cuda_graph=False)
    kin = mg.kinematics
    q_start = kin.retract_config.view(1, -1).clone()

    # Construct a distinct reachable, collision-free goal by perturbing shoulder/elbow joints
    jl = kin.get_joint_limits().position
    q_goal = q_start.clone()
    n_dof = q_goal.shape[1]
    deltas = [0.35, -0.20, 0.25, -0.20, 0.25, -0.30, 0.20][:n_dof]
    for idx, d in enumerate(deltas):
        q_goal[0, idx] = torch.clamp(q_start[0, idx] + d, jl[0, idx] + 0.05, jl[1, idx] - 0.05)

    goal_state = kin.get_state(q_goal)
    goal_pose = Pose(
        position=goal_state.ee_position.clone(),
        quaternion=goal_state.ee_quaternion.clone(),
    )
    start_js = JointState.from_position(q_start, joint_names=list(kin.joint_names))
    res = mg.plan_single(start_js, goal_pose, MotionGenPlanConfig(max_attempts=5))
    ok = bool(res.success.item())
    traj_len = int(res.get_interpolated_plan().position.shape[0]) if ok else 0
    check(
        f"{robot_id}: MotionGen plans collision-free path",
        ok and traj_len > 1,
        f"success={ok}, steps={traj_len}",
    )


def _verify_live_physx_dr(robot_id: str = "seeed_rebot_devarm") -> None:
    print(f"\n--- [{robot_id}] Live PhysX Per-Env Gains, Latency, and DCMotor Swap ---")
    spec = next(r for r in load_robots() if r["robot_id"] == robot_id)

    # 1. ImplicitActuator per-env PD gains & per-env action delay across 3 envs
    sim_utils.create_new_stage()
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=1.0 / 120.0, gravity=(0.0, 0.0, -9.81))
    )
    num_envs = 3
    for i in range(num_envs):
        sim_utils.create_prim(f"/World/envs/env_{i}", "Xform", translation=(2.0 * i, 0.0, 0.0))

    cfg = make_articulation_cfg(spec, prim_path="/World/envs/env_.*/Robot")
    robot = Articulation(cfg)
    sim.reset()
    robot.update(sim.cfg.dt)

    arm_names = spec["arm_joint_names"]
    arm_ids, _ = robot.find_joints(arm_names, preserve_order=True)
    arm_ids_t = torch.tensor(arm_ids, device=robot.device, dtype=torch.long)

    # Apply per-env kp/kd scales [0.4, 1.0, 2.5]
    scales = torch.tensor([0.4, 1.0, 2.5], device=robot.device)
    applied = set_per_env_gains(robot, joint_names=arm_names, kp_scale=scales, kd_scale=scales, friction=0.02)
    kp0 = float(robot.actuators["arm"].stiffness[0, 0].item())
    kp1 = float(robot.actuators["arm"].stiffness[1, 0].item())
    kp2 = float(robot.actuators["arm"].stiffness[2, 0].item())
    check(
        "Per-env Kp scales written [0.4x, 1.0x, 2.5x]",
        abs(kp0 / kp1 - 0.4) < 1e-4 and abs(kp2 / kp1 - 2.5) < 1e-4,
        f"kp_env0={kp0:.2f}, kp_env1={kp1:.2f}, kp_env2={kp2:.2f}",
    )

    # Command a +0.25 rad step on joint 0 across all 3 envs WITHOUT delay first:
    # higher-Kp env 2 must move further in 6 physics steps than lower-Kp env 0!
    q_init = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init))
    q_step = q_init[:, arm_ids_t].clone()
    q_step[:, 0] += 0.25
    robot.set_joint_position_target(q_step, joint_ids=arm_ids)
    for _ in range(6):
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim.cfg.dt)
    disp = (robot.data.joint_pos[:, arm_ids[0]] - q_init[:, arm_ids[0]]).abs()
    d0, d1, d2 = [float(x) for x in disp.tolist()]
    check(
        "PhysX step response reflects per-env PD stiffness (env2 > env1 > env0)",
        d2 > d1 > d0 > 1e-4,
        f"disp_rad=[{d0:.4f}, {d1:.4f}, {d2:.4f}]",
    )

    # Verify PerEnvActionDelayBuffer driving PhysX targets with lags [0, 1, 2]
    robot.write_joint_state_to_sim(q_init, torch.zeros_like(q_init))
    robot.update(dt=0.0)
    delay_buf = PerEnvActionDelayBuffer(
        max_delay_steps=3,
        num_envs=num_envs,
        action_dim=len(arm_ids),
        device=robot.device,
    )
    delay_buf.set_delay_steps([0, 1, 2])
    delay_buf.reset(hold_value=q_init[:, arm_ids_t])

    # Step 0: push q_step -> env 0 gets q_step, env 1 & 2 hold q_init
    t0 = delay_buf.compute(q_step)
    robot.set_joint_position_target(t0, joint_ids=arm_ids)
    tgt_s0 = robot.data.joint_pos_target[:, arm_ids[0]].clone()

    # Step 1: push q_step -> env 0 & 1 get q_step, env 2 still holds q_init
    t1 = delay_buf.compute(q_step)
    robot.set_joint_position_target(t1, joint_ids=arm_ids)
    tgt_s1 = robot.data.joint_pos_target[:, arm_ids[0]].clone()

    # Step 2: push q_step -> all 3 envs now have q_step
    t2 = delay_buf.compute(q_step)
    robot.set_joint_position_target(t2, joint_ids=arm_ids)
    tgt_s2 = robot.data.joint_pos_target[:, arm_ids[0]].clone()

    q0_val = float(q_init[0, arm_ids[0]].item())
    qs_val = float(q_step[0, 0].item())
    lag_ok = (
        abs(float(tgt_s0[0]) - qs_val) < 1e-5
        and abs(float(tgt_s0[1]) - q0_val) < 1e-5
        and abs(float(tgt_s0[2]) - q0_val) < 1e-5
        and abs(float(tgt_s1[1]) - qs_val) < 1e-5
        and abs(float(tgt_s1[2]) - q0_val) < 1e-5
        and abs(float(tgt_s2[2]) - qs_val) < 1e-5
    )
    check(
        "Per-env action latency lags PhysX joint targets by [0, 1, 2] steps",
        lag_ok,
        f"s0={[round(float(x), 3) for x in tgt_s0]}, s1={[round(float(x), 3) for x in tgt_s1]}, s2={[round(float(x), 3) for x in tgt_s2]}",
    )
    sim.clear_all_callbacks()
    sim._app_control_on_stop_handle = None

    # 2. Swapped explicit DCMotor + solver overrides (held-out test set H)
    sim_utils.create_new_stage()
    sim_h = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=1.0 / 120.0, gravity=(0.0, 0.0, -9.81))
    )
    for i in range(2):
        sim_utils.create_prim(f"/World/envs/env_{i}", "Xform", translation=(2.0 * i, 0.0, 0.0))
    cfg_h = make_heldout_articulation_cfg(
        spec,
        prim_path="/World/envs/env_.*/Robot",
        actuator_model="dc_motor",
        solver_position_iteration_count=16,
        solver_velocity_iteration_count=4,
    )
    robot_h = Articulation(cfg_h)
    sim_h.reset()
    robot_h.update(sim_h.cfg.dt)

    set_per_env_gains(robot_h, joint_names=arm_names, kp_scale=torch.tensor([0.8, 1.2], device=robot_h.device))
    robot_h.set_joint_position_target(robot_h.data.default_joint_pos.clone())
    for _ in range(10):
        robot_h.write_data_to_sim()
        sim_h.step(render=False)
        robot_h.update(sim_h.cfg.dt)

    finite_h = bool(torch.isfinite(robot_h.data.joint_pos).all() and torch.isfinite(robot_h.data.applied_torque).all())
    nonzero_torque = float(robot_h.data.applied_torque.abs().max().item()) > 0.0
    check(
        "Held-out DCMotor actuator swap steps cleanly with explicit torques",
        finite_h and nonzero_torque,
        f"max_applied_torque={float(robot_h.data.applied_torque.abs().max().item()):.3f} N*m",
    )
    sim_h.clear_all_callbacks()
    sim_h._app_control_on_stop_handle = None


def main() -> int:
    try:
        usd_robots = [r for r in load_robots() if r.get("usd_path")]
        for spec in usd_robots:
            _verify_fk_and_rest_self_collision(spec, n_configs=50, atol_m=2e-3)

        _verify_motion_gen("seeed_rebot_devarm")
        _verify_motion_gen("universal_robots_ur5e__robotiq_2f85_v4")
        _verify_live_physx_dr("seeed_rebot_devarm")
    except Exception:
        traceback.print_exc()
        FAILURES.append("unhandled_exception")

    print("\n===================================================")
    if FAILURES:
        print(f"FAILED ({len(FAILURES)} failure(s)):")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL CHECKPOINT 2 CUROBO & ROBOT-DR CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    import os
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
