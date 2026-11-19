#!/usr/bin/env python3
"""
eval_headless.py — Headless evaluation with RL training (PPO via RSL-RL).
 
This script trains a policy with PPO for N iterations, then evaluates it.
 
Usage:
    docker exec fluxa-isaacsim /isaac-sim/python.sh eval_headless.py \
        --task Isaac-Lift-Cube-Franka-v0 \
        --reward-file /path/to/reward_fn.py \
        --num-envs 16 \
        --train-iterations 300 \
        --output /path/to/metrics.json

--task is an Isaac Lab gym id from TASK_METRICS below. The env config and the
PPO config both come from that task's registry entry, so every task trains with
Isaac Lab's own reference settings; only the iteration count and env count are
overridden.
"""

import os
import sys
import json
import time
import math
import argparse
import copy
import inspect
import statistics
import traceback
from collections import defaultdict, namedtuple
from dataclasses import MISSING

# -- Asset path setup (must happen before any Isaac imports) ---
# Isaac Sim's asset-server folder for the installed Isaac Sim version, from
# the image's OMNI_SERVER (Dockerfile) -- so an Isaac Sim upgrade changes it
# in one place. Hard-coded to 5.0 until the 5.0 -> 5.1 upgrade (2026-11-18).
ASSET_ROOT = os.environ.get(
    "OMNI_SERVER", "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1")
ISAAC_DIR  = ASSET_ROOT + "/Isaac"
LAB_DIR    = ISAAC_DIR  + "/IsaacLab"

os.environ["NUCLEUS_ASSET_ROOT_DIR"] = ASSET_ROOT
os.environ["ISAAC_NUCLEUS_DIR"]      = ISAAC_DIR
os.environ["ISAACLAB_NUCLEUS_DIR"]   = LAB_DIR
os.environ["NVIDIA_NUCLEUS_DIR"]     = ASSET_ROOT + "/NVIDIA"

# End-effector body used for the env config and the ground-truth task metric.
# TODO: should come from workspace-exploration's task_spec.json (ee_body_name),
# which already discovers it -- see the retrofit notes in SKILL.md.
EE_BODY_NAME = "panda_hand"

# -- Launch Isaac Sim headless ----
from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

# --- Import Isaac modules ---
import torch
import isaaclab.utils.assets as asset_utils

# Force-overwrite asset paths BEFORE importing assets or tasks. Task configs
# bake `f"{ISAAC_NUCLEUS_DIR}/..."` into their USD paths when their module is
# imported, so a patch applied afterwards never reaches them. pin_asset_paths
# below re-pins the scene after construction for anything imported earlier.
asset_utils.NUCLEUS_ASSET_ROOT_DIR = ASSET_ROOT
asset_utils.NVIDIA_NUCLEUS_DIR     = ASSET_ROOT + "/NVIDIA"
asset_utils.ISAAC_NUCLEUS_DIR      = ISAAC_DIR
asset_utils.ISAACLAB_NUCLEUS_DIR   = LAB_DIR

from isaaclab_assets import FRANKA_PANDA_CFG
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.scene import InteractiveScene

# InteractiveScene defines __getitem__ but not __contains__, so a generated
# reward's `if "ee_frame" in env.scene:` makes Python probe scene[0], scene[1],
# ... and the run dies at its first step with "Scene entity with key '0'".
# Gemini writes this test regularly (every lift candidate that used it failed),
# so give it the meaning the code obviously intends.
if "__contains__" not in vars(InteractiveScene):
    InteractiveScene.__contains__ = lambda self, key: key in self.keys()

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

import isaaclab_tasks  # noqa: F401  -- registers the Isaac-* gym ids
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

FRANKA_PANDA_CFG.spawn.usd_path = LAB_DIR + "/Robots/FrankaEmika/panda_instanceable.usd"

# Optimize CUDA performance
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

# --- Domain randomization reset functions ----------------------------------------
def randomize_joint_friction_reset(env, env_ids, low: float, high: float, asset_cfg):
    """Sample a fresh joint friction value per env on reset."""
    asset = env.scene[asset_cfg.name]
    num_joints = asset.num_joints
    values = torch.empty(len(env_ids), num_joints, device=asset.device).uniform_(low, high)
    asset.write_joint_friction_coefficient_to_sim(values, env_ids=env_ids)


def randomize_joint_armature_reset(env, env_ids, low: float, high: float, asset_cfg):
    """Sample a fresh joint armature value per env on reset."""
    asset = env.scene[asset_cfg.name]
    num_joints = asset.num_joints
    values = torch.empty(len(env_ids), num_joints, device=asset.device).uniform_(low, high)
    asset.write_joint_armature_to_sim(values, env_ids=env_ids)


def randomize_joint_stiffness_scale_reset(env, env_ids, low: float, high: float, asset_cfg):
    """Scale default joint stiffness by a random factor on reset."""
    asset = env.scene[asset_cfg.name]
    default = asset.data.default_joint_stiffness[env_ids].clone()
    scale = torch.empty(len(env_ids), 1, device=asset.device).uniform_(low, high)
    asset.write_joint_stiffness_to_sim(default * scale, env_ids=env_ids)


def randomize_joint_damping_scale_reset(env, env_ids, low: float, high: float, asset_cfg):
    """Scale default joint damping by a random factor on reset."""
    asset = env.scene[asset_cfg.name]
    default = asset.data.default_joint_damping[env_ids].clone()
    scale = torch.empty(len(env_ids), 1, device=asset.device).uniform_(low, high)
    asset.write_joint_damping_to_sim(default * scale, env_ids=env_ids)


# Map parameter names to their reset functions
DR_FUNC_MAP = {
    "joint_friction": randomize_joint_friction_reset,
    "joint_armature": randomize_joint_armature_reset,
    "joint_stiffness_scale": randomize_joint_stiffness_scale_reset,
    "joint_damping_scale": randomize_joint_damping_scale_reset,
}


def load_dr_config(dr_file_path):
    """Load a DR config .py file and extract parameter ranges."""
    dr_globals = {}
    with open(dr_file_path, 'r') as f:
        exec(f.read(), dr_globals)

    ranges = {}
    for name, val in dr_globals.items():
        if name.endswith('_range') and isinstance(val, list) and len(val) == 2:
            param_name = name[:-len('_range')]
            ranges[param_name] = [float(val[0]), float(val[1])]
    return ranges

# ---------------------------------------------------------------------------


def load_reward_code(reward_file_path):
    """Exec the generated reward file and return its module namespace."""
    reward_globals = {}
    with open(reward_file_path, 'r') as f:
        reward_code = f.read()
    exec(reward_code, reward_globals)
    return reward_globals


def resolve_reward_dict(reward_globals, env_cfg, ee_body_name=EE_BODY_NAME):
    """Pull the reward term dict out of a generated reward module.

    reward_template.py places the generated reward_dict INSIDE get_reward_cfg(),
    so it is a function local, not a module global. Reading it off the module
    namespace therefore yields nothing, and the run silently falls back to Isaac
    Lab's default rewards -- which makes every Eureka candidate score the same
    and the whole search degenerate. Prefer the template's documented entry
    point, and fall back to a module-level dict for rewards written that way.
    """
    get_reward_cfg = reward_globals.get("get_reward_cfg")
    if callable(get_reward_cfg):
        return get_reward_cfg(env_cfg, ee_body_name)
    return reward_globals.get("reward_dict")


# --- Ground-truth task metric ----------------------------------------------
# The reach command is expressed in the ROBOT BASE frame, so the error has to be
# computed with combine_frame_transforms -- subtracting env_origins is wrong
# whenever the robot root is offset or rotated within its env. Rather than
# reimplement it, call Isaac Lab's own position_command_error, so the score
# Eureka selects on is the same number Isaac Lab reports.

def make_position_error_fn(env, ee_body_name=EE_BODY_NAME, command_name="ee_pose"):
    """Return a zero-arg closure giving per-env EE position error, in meters."""
    import isaaclab_tasks.manager_based.manipulation.reach.mdp as reach_mdp

    asset_cfg = SceneEntityCfg("robot", body_names=[ee_body_name])
    asset_cfg.resolve(env.scene)

    def position_error():
        return reach_mdp.position_command_error(
            env, command_name=command_name, asset_cfg=asset_cfg
        )

    return position_error


def make_object_goal_distance_fn(env, command_name="object_pose"):
    """Per-env distance from the lifted object to its commanded goal, in meters.

    Same computation as Isaac Lab's lift object_reached_goal termination: the
    goal is commanded in the robot base frame, so it is moved to world frame
    before comparing against the object's world position.
    """
    from isaaclab.utils.math import combine_frame_transforms

    robot = env.scene["robot"]
    obj = env.scene["object"]

    def object_goal_distance():
        des_pos_b = env.command_manager.get_command(command_name)[:, :3]
        des_pos_w, _ = combine_frame_transforms(
            robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
        return torch.norm(des_pos_w - obj.data.root_pos_w[:, :3], dim=1)

    return object_goal_distance


def make_drawer_opening_fn(env, joint_name="drawer_top_joint"):
    """Per-env opening of the cabinet's top drawer, in meters (0 = closed)."""
    cabinet = env.scene["cabinet"]
    joint_ids, _ = cabinet.find_joints(joint_name)
    joint_id = joint_ids[0]

    def drawer_opening():
        return cabinet.data.joint_pos[:, joint_id]

    return drawer_opening


# The ground-truth task metric per task. Selection ranks candidates on the
# success rate derived from it, so it is defined here from simulator state and
# never from anything a generated reward can touch.
#   name            : key the per-iteration curve is written under, and the
#                     label the LLM sees in its reward reflection
#   success_below   : success is metric < threshold (an error) or > threshold
#   threshold       : default when --success-threshold is not given
TaskMetric = namedtuple("TaskMetric", "name factory success_below threshold")

TASK_METRICS = {
    "Isaac-Reach-Franka-v0":
        TaskMetric("position_error", make_position_error_fn, True, 0.05),
    "Isaac-Reach-Franka-OSC-v0":
        TaskMetric("position_error", make_position_error_fn, True, 0.05),
    # 5cm to match reach. Isaac Lab's own object_reached_goal uses 2cm, which at
    # a Eureka candidate's short training budget leaves every candidate at ~0
    # and the figure flat.
    "Isaac-Lift-Cube-Franka-v0":
        TaskMetric("object_goal_distance", make_object_goal_distance_fn, True, 0.05),
    # 0.3m is the "open_hard" stage of Isaac Lab's multi_stage_open_drawer.
    "Isaac-Open-Drawer-Franka-v0":
        TaskMetric("drawer_opening", make_drawer_opening_fn, False, 0.3),
}


def pin_asset_paths(scene_cfg):
    """Point every spawned USD in the scene at the pinned 5.0 asset root.

    Generalises the per-asset overrides this script used to hardcode for the
    reach scene (robot, ground, table) to whatever a task spawns -- the lift
    cube, the cabinet. Everything from "/Isaac/" on is kept, so a path built
    from a stale root is rewritten and a correct one is left as it was.
    """
    for entity in vars(scene_cfg).values():
        spawn = getattr(entity, "spawn", None)
        usd_path = getattr(spawn, "usd_path", None)
        if isinstance(usd_path, str) and "/Isaac/" in usd_path:
            spawn.usd_path = ASSET_ROOT + usd_path[usd_path.rfind("/Isaac/"):]


def disable_debug_vis(env_cfg):
    """Turn off command and sensor markers; nothing renders them headless."""
    terms = list(getattr(getattr(env_cfg, "commands", None), "__dict__", {}).values())
    terms += list(vars(env_cfg.scene).values())
    for term in terms:
        if hasattr(term, "debug_vis"):
            term.debug_vis = False


def disable_reward_curriculum(env_cfg):
    """Drop curriculum terms that rewrite reward weights by name.

    Isaac Lab's reach curriculum calls modify_reward_weight on "action_rate" and
    "joint_vel" -- names belonging to the DEFAULT RewardsCfg. Once a generated
    reward dict replaces that config, two things go wrong: a name that no longer
    exists raises at env creation ("Reward term 'joint_vel' not found"), and a
    name that happens to collide gets its weight silently overwritten partway
    through training. Either way the candidate is not evaluated as the LLM wrote
    it, so these terms are dropped -- and dropped for the hand-written reward
    as well, so the human baseline trains under the same rules as candidates.
    Setting a term to None is how Isaac Lab's ManagerBase skips it.
    """
    curriculum = getattr(env_cfg, "curriculum", None)
    if curriculum is None:
        return []

    dropped = []
    for term_name, term_cfg in list(vars(curriculum).items()):
        if term_cfg is None:
            continue
        params = getattr(term_cfg, "params", None) or {}
        if "term_name" in params:
            setattr(curriculum, term_name, None)
            dropped.append(term_name)
    return dropped


def needs_body_names(value):
    """Whether a SceneEntityCfg still has body_names unset.

    Tested by type, not identity. RewardsCfg leaves body_names as
    dataclasses.MISSING for the task config to fill in, but MISSING is a plain
    singleton with no __deepcopy__, so copy.deepcopy produces a NEW
    _MISSING_TYPE instance and `is MISSING` silently becomes False. That turned
    every task term into "object of type '_MISSING_TYPE' has no len()" and left
    the ground-truth reward as nothing but the two penalty terms.
    """
    return isinstance(value, type(MISSING))


def make_ground_truth_reward_fn(env, rewards_cfg, ee_body_name=EE_BODY_NAME):
    """Isaac Lab's hand-written reward for the task, evaluated on the live env.

    The paper's headline evaluation metric is the correlation between the
    generated reward and the human-engineered one -- it is how Eureka argues its
    rewards align with (or beat) expert rewards. Reconstructing the baseline from
    the task's own RewardsCfg, rather than hardcoding its terms, means it tracks
    whatever Isaac Lab ships for whichever task is running. `rewards_cfg` is a
    copy of the task config's rewards taken before a generated reward replaced
    them.

    Returns a zero-arg closure giving per-env ground-truth reward, or None if the
    baseline cannot be built (in which case correlation is simply not reported).
    """
    terms = []
    for name, term_cfg in vars(rewards_cfg).items():
        if term_cfg is None or not hasattr(term_cfg, "func"):
            continue
        if inspect.isclass(term_cfg.func):
            # ManagerTermBase terms need the manager to instantiate them.
            print(f"  (ground-truth term {name!r} skipped: class-based term)")
            continue

        params, usable = {}, True
        for key, value in (term_cfg.params or {}).items():
            if isinstance(value, SceneEntityCfg):
                entity = copy.deepcopy(value)
                # RewardsCfg leaves body_names as MISSING for the task config to
                # fill in; do the same thing here.
                if needs_body_names(entity.body_names):
                    entity.body_names = [ee_body_name]
                try:
                    entity.resolve(env.scene)
                except Exception as exc:
                    print(f"  (ground-truth term {name!r} skipped: {exc})")
                    usable = False
                    break
                params[key] = entity
            else:
                params[key] = value

        if usable:
            terms.append((name, term_cfg.func, float(term_cfg.weight), params))

    if not terms:
        return None

    print(f"  ground-truth reward: {len(terms)} default terms "
          f"({', '.join(name for name, *_ in terms)})")

    def ground_truth_reward():
        total = None
        for _, func, weight, params in terms:
            value = func(env, **params) * weight
            total = value if total is None else total + value
        # RewardManager scales every term by the control dt, so applying it here
        # too puts the ground-truth signal on the same scale as env.reward_buf.
        # Correlation is scale-invariant, but this keeps the two curves directly
        # comparable when plotted together.
        return total * env.step_dt

    return ground_truth_reward


def reward_correlation(ground_truth, generated):
    """Pearson correlation between the two reward series over training.

    Mirrors the original's np.corrcoef(gt_reward, gpt_reward). Returns None when
    it is undefined -- fewer than two samples, or either series constant (a
    reward that never varies has no correlation to report, and numpy would warn
    and hand back nan).
    """
    if len(ground_truth) < 2 or len(ground_truth) != len(generated):
        return None

    gt = [float(v) for v in ground_truth]
    gen = [float(v) for v in generated]
    if not all(math.isfinite(v) for v in gt + gen):
        return None

    n = len(gt)
    mean_gt = sum(gt) / n
    mean_gen = sum(gen) / n
    covariance = sum((a - mean_gt) * (b - mean_gen) for a, b in zip(gt, gen))
    var_gt = sum((a - mean_gt) ** 2 for a in gt)
    var_gen = sum((b - mean_gen) ** 2 for b in gen)

    # A reward that never varies has no correlation to report.
    if var_gt < 1e-24 or var_gen < 1e-24:
        return None

    value = covariance / math.sqrt(var_gt * var_gen)
    return value if math.isfinite(value) else None


def mean_episode_infos(ep_infos):
    """Average each episode-info key across the collected episodes.

    Mirrors OnPolicyRunner.log's own aggregation, so the numbers recorded here
    are the ones that land in tensorboard.
    """
    if not ep_infos:
        return {}
    means = {}
    for key in ep_infos[0]:
        chunks = []
        for ep_info in ep_infos:
            value = ep_info.get(key)
            if value is None:
                continue
            if not isinstance(value, torch.Tensor):
                value = torch.tensor([value], dtype=torch.float)
            chunks.append(value.float().flatten())
        if chunks:
            means[key] = float(torch.cat(chunks).mean().item())
    return means


def evaluate_policy(env_wrapped, policy, metric_fn, eval_steps, success_threshold,
                    metric_name="position_error", success_below=True):
    """Deterministic rollout measuring the ground-truth task metric.

    success_rate is the fraction of (step, env) samples in the success state --
    for reach, end-effector within `success_threshold` of the current target.
    It is computed from simulator state and never from the generated reward, so
    a candidate cannot inflate its own score by reshaping its reward -- this is
    the analogue of Eureka's consecutive_successes, and it is what candidate
    selection ranks on. Being per step, it rewards reaching success early and
    holding it; episode_success_rate is the coarser "reached it at all" view.
    """
    step_mean_value = []
    step_success = []
    ever_succeeded = None

    # The whole rollout -- reset, policy, step -- runs inside inference_mode.
    # RSL-RL collects its training rollouts that way, which permanently marks
    # the env's internal buffers as inference tensors; mutating them afterwards
    # outside inference_mode (env.reset() zeroing joint_acc, for one) raises
    # "Inplace update to inference tensor outside InferenceMode". Isaac Lab's
    # own play.py wraps policy and env.step together for the same reason.
    with torch.inference_mode():
        obs, _ = env_wrapped.reset()

        for _ in range(eval_steps):
            actions = policy(obs)
            obs, _, _, _ = env_wrapped.step(actions)

            value = metric_fn()
            success = value < success_threshold if success_below else value > success_threshold
            step_mean_value.append(value.mean().item())
            step_success.append(success.float().mean().item())
            ever_succeeded = success if ever_succeeded is None else ever_succeeded | success

    n = max(len(step_mean_value), 1)
    return {
        "success_rate": float(sum(step_success) / n),
        "episode_success_rate": (float(ever_succeeded.float().mean().item())
                                 if ever_succeeded is not None else 0.0),
        f"mean_{metric_name}": float(sum(step_mean_value) / n),
        f"final_{metric_name}": float(step_mean_value[-1]) if step_mean_value else None,
        f"min_{metric_name}": float(min(step_mean_value)) if step_mean_value else None,
        f"max_{metric_name}": float(max(step_mean_value)) if step_mean_value else None,
        "eval_steps": eval_steps,
        "success_threshold": success_threshold,
    }


def run_evaluation(args):
    """Train a policy on the candidate reward, then score it and write metrics."""
    task_metric = TASK_METRICS[args.task]
    
    # RSL-RL imports (must happen after Kit is fully initialized)
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    class MetricsRecorder(OnPolicyRunner):
        """OnPolicyRunner that keeps the per-iteration training statistics.

        Eureka's feedback needs each reward term's trajectory across training,
        not one final scalar. The original scraped this out of stdout
        (construct_run_log); overriding log() reads the same numbers straight
        from the locals RSL-RL has already assembled, with no parsing.
        """

        def __init__(self, *args, task_metric_fn=None, gt_reward_fn=None,
                     raw_env=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.task_metric_fn = task_metric_fn
            self.gt_reward_fn = gt_reward_fn
            self.raw_env = raw_env
            self.recorded = {
                "iterations": [],
                "mean_reward": [],
                "mean_episode_length": [],
                "task_metric": [],
                # Paired per-iteration samples of the two reward signals, for the
                # correlation the paper reports. Sampled as instantaneous means so
                # both are measured the same way; mean_reward above is an episode
                # return and is not comparable to the ground-truth signal.
                "gt_reward": [],
                "generated_reward": [],
                "reward_components": defaultdict(list),
            }

        def log(self, locs, width=80, pad=35):
            self._record(locs)
            super().log(locs, width, pad)

        def _record(self, locs):
            self.recorded["iterations"].append(int(locs["it"]))

            rewbuffer = locs.get("rewbuffer") or []
            if len(rewbuffer) > 0:
                self.recorded["mean_reward"].append(float(statistics.mean(rewbuffer)))

            lenbuffer = locs.get("lenbuffer") or []
            if len(lenbuffer) > 0:
                self.recorded["mean_episode_length"].append(float(statistics.mean(lenbuffer)))

            # Isaac Lab's RewardManager reports per-term episodic sums as
            # "Episode_Reward/<term_name>"; the term names are the keys of the
            # LLM's own reward_dict, which is exactly what the feedback needs.
            for key, value in mean_episode_infos(locs.get("ep_infos") or []).items():
                if key.startswith("Episode_Reward/"):
                    term = key[len("Episode_Reward/"):]
                    self.recorded["reward_components"][term].append(value)

            # Snapshot of the ground-truth metric at this point in training.
            # Noisy (the policy is still exploring), but it gives the LLM a
            # trajectory; the authoritative number is the post-training eval.
            if self.task_metric_fn is not None:
                try:
                    # Read-only, but kept in inference_mode for consistency with
                    # the rollout the buffers were produced under.
                    with torch.inference_mode():
                        self.recorded["task_metric"].append(
                            float(self.task_metric_fn().mean().item())
                        )
                except Exception as exc:
                    print(f"  (task metric snapshot failed: {exc})")

            # Paired snapshot of both reward signals at the same instant.
            if self.gt_reward_fn is not None and self.raw_env is not None:
                try:
                    with torch.inference_mode():
                        gt = float(self.gt_reward_fn().mean().item())
                        generated = float(self.raw_env.reward_buf.mean().item())
                    self.recorded["gt_reward"].append(gt)
                    self.recorded["generated_reward"].append(generated)
                except Exception as exc:
                    print(f"  (ground-truth reward snapshot failed: {exc})")

    # --- Load reward function if provided ---
    # Only exec'd here; the terms are resolved after env_cfg exists, because the
    # template's entry point takes env_cfg as an argument.
    reward_globals = None
    if args.reward_file and os.path.exists(args.reward_file):
        try:
            reward_globals = load_reward_code(args.reward_file)
        except Exception as e:
            print(f"Failed to load reward file: {e}")
            # Write error metrics and exit
            write_metrics(args.output, {
                "mean_reward": 0.0,
                "success_rate": 0.0,
                "reward_components": {},
                "position_error": [],
                "error": str(e),
                "traceback": traceback.format_exc(),
                "status": "reward_load_error",
            })
            return

    # --- Build environment config ---
    # Straight from the task's registry entry: for reach this is the same
    # FrankaReachEnvCfg the hand-written EvalFrankaReachEnvCfg used to rebuild.
    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = args.num_envs

    # Seed the ENVIRONMENT, not just the runner. Isaac Lab applies cfg.seed at
    # env init via configure_seed(), which covers torch, numpy, random and the
    # replicator -- and it happens before the policy is built, so the whole
    # evaluation becomes reproducible. rsl_rl's OnPolicyRunner never reads the
    # `seed` in its config dict (grep it: no occurrences), so the seed we were
    # passing there did nothing and every candidate was being trained
    # unseeded: "Environment seed : None" in the logs.
    env_cfg.seed = args.seed

    disable_debug_vis(env_cfg)
    pin_asset_paths(env_cfg.scene)

    # The task's hand-written reward, kept before a generated one replaces it:
    # it is the baseline the reward correlation is measured against.
    default_rewards = copy.deepcopy(env_cfg.rewards)

    # Patch rewards with the generated terms, now that env_cfg exists.
    if reward_globals is not None:
        try:
            reward_dict = resolve_reward_dict(reward_globals, env_cfg)
        except Exception as e:
            print(f"Failed to resolve reward terms: {e}")
            write_metrics(args.output, {
                "mean_reward": 0.0,
                "success_rate": 0.0,
                "reward_components": {},
                "position_error": [],
                "error": str(e),
                "traceback": traceback.format_exc(),
                "status": "reward_resolve_error",
            })
            return

        if not reward_dict:
            # Fail instead of falling back. A --reward-file was given, so the
            # caller wants THAT reward scored; silently training Isaac Lab's
            # hand-written one instead produces a plausible, good-looking
            # success_rate for a candidate that contributed nothing -- which is
            # exactly how a run once reported success while the generated reward
            # was never applied at all.
            message = (f"{args.reward_file} defines no usable reward terms "
                       f"(no reward_dict, or get_reward_cfg returned empty)")
            print(f"ERROR: {message}")
            write_metrics(args.output, {
                "mean_reward": 0.0,
                "success_rate": 0.0,
                "reward_components": {},
                "position_error": [],
                "error": message,
                "status": "no_reward_terms",
            })
            return

        env_cfg.rewards = reward_dict
        print(f"Loaded {len(reward_dict)} reward terms from {args.reward_file}: "
              f"{sorted(reward_dict)}")

    # Dropped for the human reward too, not only for generated ones: the human
    # baseline is the reference line candidates are compared against, so both
    # must train under the same rules. With the curriculum kept, lift's
    # action_rate/joint_vel weights jumped 1000x at iteration 416, before the
    # policy had learned to lift, and the human baseline collapsed to 0.0.
    dropped = disable_reward_curriculum(env_cfg)
    if dropped:
        print(f"  Disabled default reward curriculum terms: {dropped}")

    # --- Apply domain randomization if provided ---
    if args.dr_config and os.path.exists(args.dr_config):
        dr_ranges = load_dr_config(args.dr_config)
        print(f"Loaded {len(dr_ranges)} DR ranges from {args.dr_config}")

        for param_name, (low, high) in dr_ranges.items():
            if param_name not in DR_FUNC_MAP:
                print(f"  Warning: No DR function for '{param_name}', skipping")
                continue

            event_name = f"randomize_{param_name}"
            setattr(env_cfg.events, event_name, EventTerm(
                func=DR_FUNC_MAP[param_name],
                mode="reset",
                params={
                    "low": low,
                    "high": high,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ))
            print(f"  Added DR event: {param_name} ∈ [{low}, {high}]")

    # --- Create environment ---
    env = ManagerBasedRLEnv(cfg=env_cfg)

    # Wrap for RSL-RL
    env_wrapped = RslRlVecEnvWrapper(env)
    

    # Configure PPO runner from the task's own reference config (network sizes,
    # learning rate, rollout length differ per task -- the drawer task collects
    # 96 steps per update where reach collects 24). Only the budget is ours:
    # short enough to differentiate rewards, not meant for full convergence.
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.max_iterations = args.train_iterations
    agent_cfg.seed = args.seed
 
    # Create a temp log dir (runner needs one even if we don't save)
    log_dir = f"/tmp/eureka_eval_{os.getpid()}"
    os.makedirs(log_dir, exist_ok=True)
 
    # Convert configclass to dict for OnPolicyRunner
    runner_dict = {
        "seed": agent_cfg.seed,
        "device": "cuda:0",
        "num_steps_per_env": agent_cfg.num_steps_per_env,
        "max_iterations": agent_cfg.max_iterations,
        # Deprecated upstream (None) in favour of per-network normalization
        # flags, which every Franka task config leaves off.
        "empirical_normalization": bool(getattr(agent_cfg, "empirical_normalization", False)),
        "obs_groups": {},
        "policy": {
            "class_name": agent_cfg.policy.class_name,
            "init_noise_std": agent_cfg.policy.init_noise_std,
            "actor_hidden_dims": agent_cfg.policy.actor_hidden_dims,
            "critic_hidden_dims": agent_cfg.policy.critic_hidden_dims,
            "activation": agent_cfg.policy.activation,
        },
        "algorithm": {
            "class_name": agent_cfg.algorithm.class_name,
            "value_loss_coef": agent_cfg.algorithm.value_loss_coef,
            "use_clipped_value_loss": agent_cfg.algorithm.use_clipped_value_loss,
            "clip_param": agent_cfg.algorithm.clip_param,
            "entropy_coef": agent_cfg.algorithm.entropy_coef,
            "num_learning_epochs": agent_cfg.algorithm.num_learning_epochs,
            "num_mini_batches": agent_cfg.algorithm.num_mini_batches,
            "learning_rate": agent_cfg.algorithm.learning_rate,
            "schedule": agent_cfg.algorithm.schedule,
            "gamma": agent_cfg.algorithm.gamma,
            "lam": agent_cfg.algorithm.lam,
            "desired_kl": agent_cfg.algorithm.desired_kl,
            "max_grad_norm": agent_cfg.algorithm.max_grad_norm,
        },
        "save_interval": 9999,  # effectively never save
        "experiment_name": "eureka_eval",
        "run_name": "",
        "logger": "tensorboard",
    }
 
    # --- Train ---
    print(f"Starting PPO training on {args.task}: {args.train_iterations} iterations, "
          f"{args.num_envs} envs, {agent_cfg.num_steps_per_env} steps/env/update")
 
    train_start = time.time()
 
    task_metric_fn = task_metric.factory(env)
    gt_reward_fn = make_ground_truth_reward_fn(env, default_rewards, ee_body_name=EE_BODY_NAME)

    runner = MetricsRecorder(
        env_wrapped, runner_dict, log_dir=log_dir, device="cuda:0",
        task_metric_fn=task_metric_fn,
        gt_reward_fn=gt_reward_fn,
        raw_env=env,
    )
    runner.learn(num_learning_iterations=args.train_iterations, init_at_random_ep_len=True)

    train_duration = time.time() - train_start
    print(f"Training complete in {train_duration:.1f}s")

    if args.save_policy:
        os.makedirs(os.path.dirname(args.save_policy), exist_ok=True)
        runner.save(args.save_policy)
        print(f"Policy saved to {args.save_policy}")
 
    # --- Ground-truth evaluation of the trained policy ---
    # One full episode by default: 360 steps for reach, 250 lift, 480 drawer.
    eval_steps = args.eval_steps or int(env.max_episode_length)
    success_threshold = (args.success_threshold if args.success_threshold is not None
                         else task_metric.threshold)
    print(f"Evaluating trained policy: {eval_steps} steps, success when "
          f"{task_metric.name} {'<' if task_metric.success_below else '>'} {success_threshold}")
    eval_metrics = evaluate_policy(
        env_wrapped,
        runner.get_inference_policy(device="cuda:0"),
        task_metric_fn,
        eval_steps,
        success_threshold,
        metric_name=task_metric.name,
        success_below=task_metric.success_below,
    )
    print(f"  success_rate={eval_metrics['success_rate']:.4f}  "
          f"episode_success_rate={eval_metrics['episode_success_rate']:.4f}  "
          f"mean_{task_metric.name}={eval_metrics[f'mean_{task_metric.name}']:.4f}")

    # --- Clean up ---
    env.close()
 
    # Clean up temp log dir
    import shutil
    shutil.rmtree(log_dir, ignore_errors=True)
 
    # ── Write metrics ────────────────────────────────────────────────────────
    recorded = runner.recorded
    metrics = {
        # --- the contract 1_eureka.py consumes ---
        # mean_reward   : selection + logging       (1_eureka.py:289, 401)
        # success_rate  : candidate selection       (1_eureka.py:393)
        # reward_components / <task_metric_name>
        #               : build_reward_reflection
        "mean_reward": recorded["mean_reward"][-1] if recorded["mean_reward"] else 0.0,
        "success_rate": eval_metrics["success_rate"],
        "reward_components": dict(recorded["reward_components"]),
        task_metric.name: recorded["task_metric"],
        "task_metric_name": task_metric.name,

        # --- the paper's headline evaluation metric ---
        # How well the generated reward agrees with Isaac Lab's hand-written one.
        # Reported, never fed back: it is an evaluation of the search, not a
        # signal the search is allowed to optimise against.
        "reward_correlation": reward_correlation(
            recorded["gt_reward"], recorded["generated_reward"]),
        "gt_reward_curve": recorded["gt_reward"],
        "generated_reward_curve": recorded["generated_reward"],

        # --- full training curves (W&B / debugging) ---
        "mean_reward_curve": recorded["mean_reward"],
        "mean_episode_length": recorded["mean_episode_length"],
        "iterations": recorded["iterations"],

        # --- post-training evaluation detail ---
        **eval_metrics,

        # --- bookkeeping ---
        "policy_checkpoint": args.save_policy,
        "train_iterations": args.train_iterations,
        "train_duration_seconds": train_duration,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "task": args.task,
        "status": "success",
    }
    write_metrics(args.output, metrics)
    print(f"Metrics written to {args.output}")
 
def sanitize_metrics(metrics):
    """Replace NaN/inf with null and flag the run as failed.

    A generated reward that divides by zero produces NaN rewards. Those must be
    detectable by the host -- both because json.dump would otherwise emit the
    non-standard NaN literal, and because such a candidate has to be discarded
    rather than silently ranked against the others.
    """
    found_nan = False

    def walk(value):
        nonlocal found_nan
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [walk(v) for v in value]
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            found_nan = True
            return None
        return value

    cleaned = walk(metrics)
    if found_nan:
        cleaned["status"] = "nan_reward"
        cleaned["success_rate"] = 0.0
        cleaned["mean_reward"] = 0.0
    return cleaned


def write_metrics(output_path, metrics):
    """Write metrics dict to JSON file, with NaN/inf sanitised out."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(sanitize_metrics(metrics), f, indent=2)
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Headless Isaac Sim PPO evaluation")
    parser.add_argument("--reward-file", type=str, default=None,
                        help="Path to generated reward_fn.py")
    parser.add_argument("--num-envs", type=int, default=16,
                        help="Number of parallel environments (default: 16)")
    parser.add_argument("--train-iterations", type=int, default=300,
                        help="PPO training iterations (default: 300)")
    parser.add_argument("--output", type=str, default="/tmp/fluxa_metrics.json",
                        help="Path to write metrics JSON")
    parser.add_argument("--save-policy", type=str, default=None,
                        help="Path to save trained policy checkpoint")
    parser.add_argument("--dr-config", type=str, default=None,
                        help="Path to DR config .py file (applies randomization at reset time)")
    parser.add_argument("--task", type=str, default="Isaac-Reach-Franka-v0",
                        choices=sorted(TASK_METRICS),
                        help="Isaac Lab gym id (default: Isaac-Reach-Franka-v0)")
    parser.add_argument("--eval-steps", type=int, default=None,
                        help="Inference steps for the post-training evaluation "
                             "(default: one episode of the task, e.g. 360 = one "
                             "12s reach episode at 30Hz)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for the environment and policy (default: 42). "
                             "Applied via env_cfg.seed, which Isaac Lab uses to "
                             "seed torch/numpy/random at env init.")
    parser.add_argument("--success-threshold", type=float, default=None,
                        help="Task-metric value counted as a success (default: "
                             "the task's TASK_METRICS entry, e.g. 0.05m of EE "
                             "position error for reach). For reach it should "
                             "come from workspace-exploration's "
                             "success_threshold probe."),
    args = parser.parse_args()

    try:
        run_evaluation(args)
    except Exception:
        # Write the traceback into the metrics file rather than only dying: the
        # host needs it to build execution-error feedback for the LLM, which is
        # how the original Eureka repairs broken candidates.
        tb = traceback.format_exc()
        print(tb)
        write_metrics(args.output, {
            "mean_reward": 0.0,
            "success_rate": 0.0,
            "reward_components": {},
            "position_error": [],
            "traceback": tb,
            "status": "exception",
        })
        # Hard exit. simulation_app.close() reliably hangs once Kit has taken an
        # exception, which made the host wait out its full timeout for a
        # candidate whose verdict was already written. The metrics file is
        # flushed above and there is nothing left worth cleaning up.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    else:
        # Hard exit on success too. close() also hangs now and then after a
        # clean run -- lift run1/iter0_k7 wrote its metrics, then sat in close()
        # until the host's 2300s timeout. Metrics and any policy checkpoint are
        # already on disk, so skipping Kit's teardown loses nothing.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    finally:
        # Exit cleanly
        simulation_app.close()