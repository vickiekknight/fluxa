"""Headless Isaac Sim / PhysX spawn & actuation verification for `robot-library`.

Spawns every local-USD robot from `outputs/robots.jsonl` (native, converted
URDF, and auto-attached arm+gripper) under gravity (`-9.81 m/s^2`), verifies
unique `ee_body_name`, valid arm & gripper joints, finite physics stepping at
`default_joint_pos`, and live gripper open/close actuation.

Run inside the container (pause the background streaming Kit process if GPU
memory is tight):

    docker compose exec -T fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/robot-library/tests/verify_physx_spawn.py
"""
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from robot_catalog import load_robots, make_articulation_cfg  # noqa: E402

FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  -- {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(label)


def run_verification() -> int:
    specs = [s for s in load_robots() if s.get("usd_path")]
    print(f"\nSpawning {len(specs)} catalogued robots in PhysX under gravity ...")

    dt = 0.01
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device="cuda:0", gravity=(0.0, 0.0, -9.81)))

    handles: list[tuple[dict, Articulation]] = []
    for idx, spec in enumerate(specs):
        rid = spec["robot_id"]
        cfg = make_articulation_cfg(spec, prim_path=f"/World/Robot_{idx}")
        cfg.init_state.pos = (float(idx * 3.0), 0.0, 0.0)
        handles.append((spec, Articulation(cfg)))

    sim.reset()

    # Phase 1: hold default home pose under gravity for 50 steps.
    for spec, art in handles:
        art.write_joint_state_to_sim(art.data.default_joint_pos, art.data.default_joint_vel)
        art.set_joint_position_target(art.data.default_joint_pos)

    for _ in range(50):
        for _, art in handles:
            art.write_data_to_sim()
        sim.step(render=False)
        for _, art in handles:
            art.update(dt)

    for spec, art in handles:
        rid = spec["robot_id"]
        ee_name = spec["ee_body_name"]
        ee_count = art.body_names.count(ee_name)
        check(f"[{rid}] unique ee_body_name={ee_name!r} in body_names",
              ee_count == 1, f"count={ee_count}, bodies={art.body_names}")

        missing_arm = [j for j in spec["arm_joint_names"] if j not in art.joint_names]
        missing_grip = [j for j in spec["gripper"]["joint_names"] if j not in art.joint_names]
        check(f"[{rid}] all arm & gripper joints present in PhysX",
              not missing_arm and not missing_grip, f"missing_arm={missing_arm}, missing_grip={missing_grip}")

        finite_state = bool(torch.isfinite(art.data.joint_pos).all() and torch.isfinite(art.data.body_pos_w).all())
        check(f"[{rid}] finite joint & body states under gravity", finite_state)

    # Phase 2: command gripper `close_pos` for 50 steps, then `open_pos` for 50 steps.
    closed_q: dict[str, torch.Tensor] = {}
    for spec, art in handles:
        q_cmd = art.data.default_joint_pos.clone()
        for jname, val in spec["gripper"]["close_pos"].items():
            j_idx = art.joint_names.index(jname)
            q_cmd[:, j_idx] = float(val)
        art.set_joint_position_target(q_cmd)

    for _ in range(50):
        for _, art in handles:
            art.write_data_to_sim()
        sim.step(render=False)
        for _, art in handles:
            art.update(dt)

    for spec, art in handles:
        g_idx = [art.joint_names.index(j) for j in spec["gripper"]["joint_names"]]
        closed_q[spec["robot_id"]] = art.data.joint_pos[0, g_idx].clone()

    for spec, art in handles:
        q_cmd = art.data.default_joint_pos.clone()
        for jname, val in spec["gripper"]["open_pos"].items():
            j_idx = art.joint_names.index(jname)
            q_cmd[:, j_idx] = float(val)
        art.set_joint_position_target(q_cmd)

    for _ in range(50):
        for _, art in handles:
            art.write_data_to_sim()
        sim.step(render=False)
        for _, art in handles:
            art.update(dt)

    for spec, art in handles:
        rid = spec["robot_id"]
        g_idx = [art.joint_names.index(j) for j in spec["gripper"]["joint_names"]]
        opened_q = art.data.joint_pos[0, g_idx]
        stroke = float((opened_q - closed_q[rid]).abs().max().item())
        check(f"[{rid}] gripper actuates between close_pos and open_pos",
              stroke > 1e-3 and bool(torch.isfinite(opened_q).all()),
              f"measured joint stroke={stroke:.5f}")

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL PHYSX SPAWN & ACTUATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    rc = 0
    try:
        rc = run_verification()
    except Exception:
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
