# Fluxa: Natural Language-Driven Automation of Robot Simulation Pipelines

Despite their promise for scalable robot skill acquisition, sim-to-real approaches remain slow and expert-dependent, requiring manual workspace boundary specification, manipulation task setup, reward function design, and deep familiarity with complex simulation platforms. We present **FLUXA**, an agentic system that takes a natural-language prompt and orchestrates the sim-to-real pipeline in NVIDIA Isaac Lab. FLUXA uses modular Agent Skills encapsulating Isaac Lab API knowledge, robot/object/task catalogues, physics probing, and LLM-guided reward and domain randomization (DR) optimization to generalize across novel tasks and robot embodiments.

## Installation

This repository contains FLUXA's Agent Skills and simulation pipeline built on NVIDIA Isaac Sim 5.1.0, Isaac Lab v2.3.2, and cuRobo v0.7.7. Everything runs inside a single Docker container (tested with NVIDIA driver 580 and CUDA 12.8).

1. Ensure you have an NVIDIA GPU (driver >= 535.129.03), [Docker](https://docs.docker.com/get-docker/), and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

2. Log in to the NVIDIA NGC registry with an [NGC API key](https://ngc.nvidia.com/setup/api-key):
```bash
docker login nvcr.io -u '$oauthtoken' -p <YOUR_NGC_API_KEY>
```

3. Create a `.env` file in the repository root with your [Gemini API key](https://aistudio.google.com/apikey) (and optional `HF_TOKEN` for Hugging Face SimReady downloads and `WANDB_API_KEY` for training logs):
```bash
cat <<EOF > .env
GEMINI_API_KEY=<your-gemini-key>
HF_TOKEN=<your-hf-token>
WANDB_API_KEY=<your-wandb-key>
EOF
```

4. Build, start, and shell into the container:
```bash
docker compose build
docker compose up -d
docker compose exec fluxa bash
```
Inside the container, the repo is mounted at `/isaac-sim/fluxa` and `python` is aliased to `/isaac-sim/python.sh`. Stop the container with `docker compose down`.

## Usage

Unless noted otherwise, run commands inside the container from `/isaac-sim`.

### 1. Build Asset, Robot, and Task Catalogues (One-Time Setup)

Download and index SimReady objects (`asset-library`), Newton robot descriptions + cuRobo configs (`robot-library`), and Isaac Lab tasks/MDP terms (`task-library`):

```bash
# Object assets -> .agent/skills/asset-library/outputs/catalog.jsonl
python /isaac-sim/fluxa/.agent/skills/asset-library/scripts/download_assets.py
python /isaac-sim/fluxa/.agent/skills/asset-library/scripts/build_catalog.py

# Robot assets + auto-attached grippers -> .agent/skills/robot-library/outputs/robots.jsonl
python /isaac-sim/fluxa/.agent/skills/robot-library/scripts/download_robots.py
python /isaac-sim/fluxa/.agent/skills/robot-library/scripts/convert_robots.py
python /isaac-sim/fluxa/.agent/skills/robot-library/scripts/build_robots.py
PYTHONPATH=/opt/usd-core python /isaac-sim/fluxa/.agent/skills/robot-library/scripts/curobo_cfg.py --all

# Isaac Lab tasks and MDP building blocks -> .agent/skills/task-library/outputs/
python /isaac-sim/fluxa/.agent/skills/task-library/scripts/scan_tasks.py
```

You can also search/preview scenes or inspect catalogued robots and tasks:
```bash
python /isaac-sim/fluxa/.agent/skills/asset-library/scripts/preview_scene.py "train the franka to lift a coffee mug next to a hammer"
python /isaac-sim/fluxa/.agent/skills/robot-library/scripts/list_robots.py
python /isaac-sim/fluxa/.agent/skills/task-library/scripts/list_tasks.py
```

### 2. Workspace & Physics Exploration (`workspace-exploration`)

Characterize any catalogued two-finger robot from a natural-language prompt (or `--robot <id>`):
```bash
python /isaac-sim/fluxa/.agent/skills/workspace-exploration/scripts/run_skill.py "train the ur5e to lift a mug on a table"
```
This runs and caches five robot-agnostic probes under `robot-library/outputs/cache/<robot_id>/probes/` (self-collision-free joint limits, 3D voxel reachability map, PD controller gains, settled EE success threshold, and live PhysX DR outer-fence bounds) and writes `.agent/skills/workspace-exploration/outputs/discovered_config.json`.

### 3. Reward & DR Optimization (`reward-designer`)

Run the four-stage DrEureka-style optimization pipeline (Eureka reward generation → RAPP physics bounds → DR generation → DR policy training) from the host:
```bash
cd .agent/skills/reward-designer
python3 scripts/run_pipeline.py
```
To benchmark Eureka across multiple Isaac Lab tasks (`reach`, `lift`, `drawer`, `reach_osc`) and plot evolution curves:
```bash
python3 scripts/sweep_tasks.py --tasks lift drawer
```
Outputs are saved under `.agent/skills/reward-designer/outputs/` (`reward_fn.py`, `eureka_policy.pt`, `rapp_bounds.json`, `dr_candidates/dr_config_*.py`).

### 4. Run Manipulation Tasks (`manipulation-tasks`)

Start the streaming Isaac Sim command server in one container terminal:
```bash
python /isaac-sim/fluxa/start_isaacsim_stream.py
```
In a second container terminal, launch a task (`franka-reach`, `franka-reach-play`, `ur10-reach`, `ur10-reach-play`) using the discovered workspace config and optional reward/DR files:
```bash
python /isaac-sim/fluxa/.agent/skills/manipulation-tasks/scripts/reach_task.py \
  --task franka-reach \
  --config /isaac-sim/fluxa/.agent/skills/workspace-exploration/outputs/discovered_config.json
```
Pass `--reward-file` and `--dr-config-file` to inject artifacts from `reward-designer`.

## Code Structure

FLUXA is organized into six Agent Skills and a shared utilities package under `.agent/skills/`:

- **`.agent/skills/common/`**: Shared contracts and utilities — Pydantic schemas (`schemas.py`), Gemini `v1beta` client factory and role-based model constants (`gemini.py`), NL-to-`TaskSpec` parser (`task_parser.py`), atomic JSONL I/O (`jsonl.py`), and `.env` loader (`env.py`).
- **`.agent/skills/asset-library/`**: Downloads NVIDIA SimReady OpenUSD assets (`download_assets.py`), extracts static physics/geometry facts (`usd_facts.py`, `build_catalog.py`), searches/pools assets (`search_assets.py`), probes rigid-body simulation stability (`asset_probe.py`), and renders headless scene previews (`preview_scene.py`).
- **`.agent/skills/robot-library/`**: Downloads Newton robot assets (`download_robots.py`), converts URDF/MJCF to OpenUSD (`convert_robots.py`), classifies morphology from the 3D USD joint graph (`usd_robot_facts.py`), auto-attaches two-finger grippers to bare arms (`attach_gripper.py`, `build_robots.py`), generates cuRobo URDF + collision-sphere configs (`curobo_cfg.py`), provides per-env PD/latency DR helpers (`robot_dr.py`), and caches per-robot probe artifacts (`robot_probes.py`).
- **`.agent/skills/task-library/`**: Scans registered Isaac Lab environments (`scan_tasks.py`) into JSONL catalogues of manager-based task layouts (`extract.py`), reusable MDP terms (`term_library.py`), and `DirectRLEnv` / `DirectMARLEnv` classes (`direct_tasks.py`).
- **`.agent/skills/workspace-exploration/`**: Entry points `run_skill.py` and `run_probe.py` orchestrate five probes under `probes/` (`joint_limits_probe.py`, `workspace_probe.py`, `controller_gains_probe.py`, `success_threshold_probe.py`, `dr_bounds_probe.py`) with cuRobo cross-validation to produce `outputs/discovered_config.json`.
- **`.agent/skills/reward-designer/`**: Orchestrates iterative LLM reward generation (`1_eureka.py`), RAPP physics sweeps (`2_rapp.py`), DR generation (`3_dr_eureka.py`), and DR policy training (`4_train_with_dr.py`) via `run_pipeline.py` (and multi-task sweeps via `sweep_tasks.py`), using headless `eval_headless.py` subprocesses and task configs in `cfg/`.
- **`.agent/skills/manipulation-tasks/`**: Streaming task runner (`reach_task.py`) that connects over WebSocket (port `8765`) to `start_isaacsim_stream.py` and applies workspace overrides from `discovered_config.json` plus optional reward and DR files.

> **Work in progress:** End-to-end custom environment synthesis (`env-builder`) and wiring `reward-designer` directly to `discovered_config.json` (workspace bounds, success threshold, and DR outer-fence bounds) are under active development.

## Acknowledgements

We build on the following open-source projects and datasets:
- Simulation and RL framework: [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim), [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab), and [RSL-RL](https://github.com/leggedrobotics/rsl_rl).
- Motion generation and kinematics: [cuRobo](https://github.com/NVlabs/curobo).
- Assets: [NVIDIA SimReady Assets](https://huggingface.co/datasets/nvidia/simready-assets) and [Newton Assets](https://github.com/newton-physics/newton-assets).
- LLM-guided reward and DR design: [Eureka](https://github.com/eureka-research/Eureka) and [DrEureka](https://github.com/eureka-research/DrEureka).
