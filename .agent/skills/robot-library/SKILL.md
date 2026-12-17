---
name: robot-library
description: Download robot assets (newton-assets), auto-convert URDF/MJCF robots to OpenUSD, classify every skeleton's morphology from its 3D joint graph, auto-attach standalone two-finger grippers onto bare arms, generate on-demand cuRobo URDF + collision-sphere configs, and apply per-env PD gains, action latency, and held-out actuator swaps from a catalogue of RobotSpecs. Use when asked what robots are available, to add or refresh robot assets, to attach a gripper to a bare arm, to generate cuRobo kinematics/MotionGen configs, or to look up a robot's joints, gripper limits, DR setters, or ArticulationCfg.
---

# robot-library

Turns downloaded robot assets into complete, zero-hardcoded `RobotSpec` entries,
cached cuRobo collision/kinematics configs, and per-environment domain
randomization helpers that `common/task_parser.py`,
`asset-library/scripts/preview_scene.py`, `workspace-exploration`,
`env-builder`, and `reward-designer` consume.

```
cfg/sources.yaml --download_robots.py--> assets/newton/<folder>/   (+ .fluxa/manifest-<sha>.json)
                 --convert_robots.py---> assets/newton/<folder>/usd_converted/<stem>/<stem>.usd
                 --build_robots.py-----> outputs/assets.jsonl       every scanned asset + morphology
                                         outputs/composed_usds/     bare arm + 2-finger gripper USDs
                                         outputs/robots.jsonl       ready two-finger manipulation specs
                 --curobo_cfg.py-------> outputs/cache/<robot_id>/curobo/{robot.urdf,robot.yml,meta.json}
                 --robot_probes.py-----> outputs/cache/<robot_id>/probes/{discovered_config.json,voxel_map.npz,safe_configs.npy,meta.json}
```

## Design rules
- **Zero per-robot hardcoding.** Every classification, arm/gripper split, flange
  mount transform, `open_pos`/`close_pos` stop, `max_opening_m` clear gap,
  `approach_axis_ee`, actuator unit conversion (`UsdPhysics.DriveAPI` deg→rad
  and `MjcActuator`/`MjcTendon`), and collision-free raised `default_joint_pos`
  is derived directly from the 3D OpenUSD physics and geometry graph.
- **Full-repository morphology sorting.** Non-arm assets in `newton-assets`
  (`quadruped`, `humanoid_or_biped`, `hand_multi_finger`, `arm_multi_finger`,
  `mechanism`, `static_or_prop`) are automatically identified and recorded in
  `outputs/assets.jsonl` with a clear `skip_reason`.
- **Automatic flange attachment.** Every `arm_bare` asset is automatically
  paired with every `gripper_two_finger` asset into a unified PhysX
  articulation under `outputs/composed_usds/` (nested `ArticulationRootAPI`
  stripped, world-pinning gripper joint disabled, distal flange aligned to the
  gripper's finger approach axis, and a unique `gripper_palm` rigid body welded
  at the seam).

- **On-demand cuRobo URDF & sphere generation (`scripts/curobo_cfg.py`).**
  Exports a kinematic-tree URDF directly from the sanitized OpenUSD stage
  (preserving exact USD body frames, non-zero `localPos1`/`localRot1` joint
  frames, and base-to-root orientation alignment), fits 3D collision spheres to
  every body's USD collision primitives (`Mesh`, `Cube`, `Cylinder`, `Capsule`,
  `Sphere`), locks non-arm gripper joints, prunes `<= 2`-hop seam sphere
  overlaps at `retract_config`, and exposes `ensure_curobo_config`,
  `make_curobo_kinematics`, `make_curobo_world`, and `make_curobo_motion_gen`.
- **Per-env robot DR & held-out actuator swaps (`scripts/robot_dr.py`).**
  Provides `set_per_env_gains` / `sample_per_env_gains` /
  `randomize_robot_gains_event` (routing stiffness/damping cleanly to both
  `ImplicitActuator` PhysX buffers and explicit `IdealPDActuator`/`DCMotor`
  tensors), `PerEnvActionDelayBuffer` + `DelayedJointPositionAction` /
  `DelayedBinaryJointPositionAction` (seeded with reset joint pose so `action_dim`
  never changes across warm-started PPO rounds), and
  `make_heldout_articulation_cfg` for `reward-designer`'s locked test set `H`.

## Commands

Run inside the container from the repo root on the host:

```bash
# 1. Download pinned newton-assets commit into assets/newton/
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/scripts/download_robots.py

# 2. Convert any URDF-only / actuated MJCF-only robot folders to USD
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/scripts/convert_robots.py

# 3. Classify all assets, auto-attach grippers to bare arms, and build specs
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/scripts/build_robots.py

# 4. Inspect catalogued robots (add --all-assets to see skipped walkers/hands/props)
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/scripts/list_robots.py --all-assets

# 5. Generate/verify cached cuRobo URDF + collision-sphere configs
docker compose exec -T fluxa bash -c \
  'PYTHONPATH=/opt/usd-core /isaac-sim/python.sh /isaac-sim/fluxa/.agent/skills/robot-library/scripts/curobo_cfg.py --all'

# 6. Run and cache robot-only probes (workspace voxel map, joint limits, gains, threshold, DR outer fences)
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/scripts/robot_probes.py --robot ur5e
```

## Tests

```bash
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/tests/test_robot_facts.py
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/tests/test_attach_gripper.py
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/tests/test_robot_dr.py
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/tests/verify_physx_spawn.py
docker compose exec -T fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/robot-library/tests/verify_curobo_and_dr.py
```

## Per-robot probe cache (`scripts/robot_probes.py`)
`ensure_robot_probes(spec_or_id)` runs `workspace-exploration`'s 3 probe passes
once per robot and stores `discovered_config.json`, `voxel_map.npz`
(`reachable` + `reachable_from_above`), `safe_configs.npy`, and `meta.json`
under `outputs/cache/<robot_id>/probes/`. Downstream skills (`env-builder`,
`reward-designer`, `workspace-exploration`) read cached facts via
`load_cached_probes(spec_or_id)` / `load_cached_voxel_map(spec_or_id)` without
re-running simulation.
