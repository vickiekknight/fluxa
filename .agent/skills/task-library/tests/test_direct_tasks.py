"""Direct-task extraction test: direct_tasks.py on stand-in DirectRLEnv classes.
No Isaac Sim, under a second.

Run inside the container, from the repo root on the host:
    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/task-library/tests/test_direct_tasks.py

Covers:
  1. grouping by (family, env_class): multiple task variants collapse with
     variant_differences; separate env classes in one folder stay separate;
     cartpole_showcase flagged showcase=True and sorted after real tasks
  2. entities from cfg, nested cfg.task, and _setup_scene code (with f-string
     USD paths and collider bounds), plus `on` relations and layout
  3. spaces (int, MARL dict, gym Box/Discrete, obs_order), reward_scales,
     events + randomization, and RSL-RL / rl_games budgets
  4. hard-coded part names from cfg fields, actuator groups, find_joints /
     find_bodies, .body_names.index, GetPrimAtPath, subscript targets and loops,
     labeled with what each part is
  5. MRO method source extraction + 1-hop helpers (`compute_rewards`,
     `super()._get_rewards`, `self._helper`)
"""
import dataclasses
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))

import direct_tasks as dt  # noqa: E402
from test_extract import (  # noqa: E402
    ArticulationCfg, GroundPlaneCfg, InitialStateCfg, RigidObjectCfg,
    SceneEntityCfg, SimCfg, Term, UsdFileCfg, make_group, mdp_randomize_material,
)

FAILURES = []
NUCLEUS = "https://example.nvidia.com/Assets"


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          f"{('  -- ' + detail) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(label)


# ------------------------------------------------------ stand-in DirectRLEnv

class DirectRLEnv:
    pass


class DirectMARLEnv:
    pass


@dataclass
class InteractiveSceneCfg:
    num_envs: int = 128
    env_spacing: float = 2.0


@dataclass
class ImplicitActuatorCfg:
    joint_names_expr: list = field(default_factory=list)


@dataclass
class RichArticulationCfg(ArticulationCfg):
    actuators: dict = field(default_factory=dict)


RichArticulationCfg.__name__ = "ArticulationCfg"


@dataclass
class ObsRandCfg:
    fixed_asset_pos: list = field(default_factory=lambda: [0.001, 0.001, 0.001])


@dataclass
class SubTaskCfg:
    name: str = "peg_insert"
    duration_s: float = 10.0
    fixed_asset: object = None
    held_asset: object = None
    num_keypoints: int = 4
    success_threshold: float = 0.04


@dataclass
class FactoryLikeCfg:
    decimation: int = 8
    episode_length_s: float = 20.0
    observation_space: object = 21
    action_space: object = 6
    state_space: int = 72
    obs_order: list = field(default_factory=lambda: ["fingertip_pos_rel_fixed", "fingertip_quat"])
    state_order: list = field(default_factory=lambda: ["fingertip_pos", "held_pos"])
    sim: SimCfg = field(default_factory=SimCfg)
    scene: InteractiveSceneCfg = field(default_factory=InteractiveSceneCfg)
    robot: object = None
    task_name: str = "peg_insert"
    task: object = None
    obs_rand: ObsRandCfg = field(default_factory=ObsRandCfg)
    events: object = None
    fingertip_body_names: list = field(default_factory=lambda: ["panda_leftfinger", "panda_rightfinger"])
    dist_reward_scale: float = 1.5
    action_penalty_scale: float = -0.01
    reset_dof_pos_noise: float = 0.2


FactoryLikeCfg.__module__ = "isaaclab_tasks.direct.factory.factory_env_cfg"


def compute_rewards(dist, scale: float):
    """Module-level JIT-style reward helper."""
    return dist * scale


compute_rewards.__module__ = "isaaclab_tasks.direct.factory.factory_env"


def spawn_ground_plane(prim_path="/World/ground", cfg=None, translation=(0.0, 0.0, -1.05)):
    pass


class BaseFactoryEnv(DirectRLEnv):
    __module__ = "isaaclab_tasks.direct.factory.factory_env"

    def __init__(self, cfg):
        self.left_finger_body_idx = self._robot.body_names.index("panda_leftfinger")
        self.drawer_joint_idx = self._fixed_asset.find_joints("hole_joint")[0]
        self.robot_dof_speed_scales[self._robot.find_joints("panda_finger_joint1")[0]] = 0.1
        hand_pose = stage.GetPrimAtPath("/World/envs/env_0/Robot/panda_link7")  # noqa: F821, F841
        self.tip_ids = []
        for bname in cfg.fingertip_body_names:
            self.tip_ids.append(self._robot.body_names.index(bname))

    def _setup_scene(self):
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(), translation=(0.0, 0.0, -1.05))
        cfg = UsdFileCfg(usd_path=f"{NUCLEUS}/table.usd")
        cfg.func("/World/envs/env_.*/Table", cfg, translation=(0.5, 0.0, 0.0), orientation=(0.707107, 0.0, 0.0, 0.707107))
        self._robot = Articulation(self.cfg.robot)  # noqa: F821

    def _compute_obs_dict(self):
        return {"fingertip": 1}

    def _get_observations(self):
        return self._compute_obs_dict()

    def _get_rewards(self):
        return compute_rewards(0.1, self.cfg.dist_reward_scale)

    def _get_dones(self):
        return False, False

    def _reset_idx(self, env_ids):
        pass


class ChildForgeEnv(BaseFactoryEnv):
    __module__ = "isaaclab_tasks.direct.forge.forge_env"

    def __init__(self, cfg):
        alpha = self.cfg.dist_reward_scale  # float cfg read: must not crash AST name resolver  # noqa: F841
        self.force_sensor_body_idx = self._robot.body_names.index("force_sensor")

    def _get_rewards(self):
        base = super()._get_rewards()
        return base - 0.1


class ShowcaseBox:
    def __init__(self, shape):
        self.shape = shape


ShowcaseBox.__name__ = "Box"


class CartpoleShowcaseEnv(DirectRLEnv):
    __module__ = "isaaclab_tasks.direct.cartpole_showcase.cartpole.cartpole_env"

    def _get_rewards(self):
        return 1.0


def make_factory_cfg(task_name="peg_insert", held_usd="peg.usd", thresh=0.04):
    robot = RichArticulationCfg(
        "{ENV_REGEX_NS}/Robot", UsdFileCfg("panda.usd"),
        InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        actuators={"panda_hand": ImplicitActuatorCfg(["panda_finger_joint.*"])},
    )
    fixed = ArticulationCfg("{ENV_REGEX_NS}/Fixed", UsdFileCfg("hole.usd"), InitialStateCfg(pos=(0.5, 0.0, 0.02)))
    held = RigidObjectCfg("{ENV_REGEX_NS}/Held", UsdFileCfg(held_usd), InitialStateCfg(pos=(0.5, 0.0, 0.06)))
    ev = make_group("EventCfg", mat=Term(mdp_randomize_material, {
        "asset_cfg": SceneEntityCfg("held_asset", body_names="peg_body")}, mode="startup"))
    return FactoryLikeCfg(
        robot=robot,
        task_name=task_name,
        task=SubTaskCfg(name=task_name, fixed_asset=fixed, held_asset=held, success_threshold=thresh),
        events=ev,
    )


def scenario_entities_spaces_scales():
    print("\n--- Scenario 1-3: entities, bounds, spaces, scales, budgets ----------")
    usds = {
        "panda.usd": {"bbox_min_m": [-0.15, -0.13, 0.0], "bbox_max_m": [0.18, 0.13, 1.1], "source": "collision"},
        "hole.usd": {"bbox_min_m": [-0.02, -0.02, 0.0], "bbox_max_m": [0.02, 0.02, 0.03], "source": "collision"},
        "peg.usd": {"bbox_min_m": [-0.01, -0.01, 0.0], "bbox_max_m": [0.01, 0.01, 0.05], "source": "collision"},
        f"{NUCLEUS}/table.usd": {"bbox_min_m": [-0.45, -0.5, -1.0], "bbox_max_m": [0.45, 0.8, 0.0], "source": "collision"},
    }
    cfg_peg = make_factory_cfg("peg_insert", "peg.usd", 0.04)
    cfg_gear = make_factory_cfg("gear_mesh", "gear.usd", 0.02)

    showcase_cfg = FactoryLikeCfg(
        robot=ArticulationCfg("{ENV_REGEX_NS}/Robot", UsdFileCfg("panda.usd"), InitialStateCfg()),
        observation_space=ShowcaseBox((4,)),
        action_space=ShowcaseBox((1,)),
        state_space=0,
    )
    entries = [
        ({"id": "Isaac-Factory-PegInsert-Direct-v0", "family": "direct.factory", "play": False, "agents": ["rl_games"]},
         BaseFactoryEnv, cfg_peg, None,
         {"rl_games": {"params": {"config": {"max_epochs": 200, "horizon_length": 128, "name": "Factory"}}}}),
        ({"id": "Isaac-Factory-GearMesh-Direct-v0", "family": "direct.factory", "play": False, "agents": ["rl_games"]},
         BaseFactoryEnv, cfg_gear, None, {}),
        ({"id": "Isaac-Forge-PegInsert-Direct-v0", "family": "direct.forge", "play": False, "agents": ["rl_games"]},
         ChildForgeEnv, cfg_peg, None, {}),
        ({"id": "Isaac-Cartpole-Showcase-Box-Direct-v0", "family": "direct.cartpole_showcase.cartpole",
          "play": False, "agents": ["skrl"]},
         CartpoleShowcaseEnv, showcase_cfg, None, {}),
    ]
    rows = dt.build_direct_rows(entries, usd_bounds=usds)
    check("grouped by (family, env_class), non-showcase first",
          [r["id"] for r in rows] == [
              "direct.factory:BaseFactoryEnv",
              "direct.forge:ChildForgeEnv",
              "direct.cartpole_showcase.cartpole:CartpoleShowcaseEnv",
          ] and rows[-1]["showcase"] is True and rows[0]["showcase"] is False,
          str([r["id"] for r in rows]))

    fac = rows[0]
    ent_roles = {e["name"]: e["role"] for e in fac["entities"]}
    check("entities from cfg, cfg.task, and _setup_scene code",
          ent_roles == {"robot": "robot", "fixed_asset": "object", "held_asset": "object",
                        "ground": "ground", "table": "fixture"},
          str(ent_roles))
    rels = {r["subject"]: r["target"] for r in fac["relations"]}
    check("table USD resolved from _setup_scene f-string and supports robot + objects",
          rels.get("robot") == "table" and rels.get("fixed_asset") == "table" and rels.get("table") == "ground",
          str(rels))
    check("spaces and obs_order",
          fac["spaces"]["action"] == 6 and fac["spaces"]["observation"] == 21 and fac["spaces"]["state"] == 72
          and fac["spaces"]["obs_order"] == ["fingertip_pos_rel_fixed", "fingertip_quat"],
          str(fac["spaces"]))
    check("gym Box space converted to JSON shape on showcase",
          rows[-1]["spaces"]["observation"] == {"type": "Box", "shape": [4]})
    check("reward scales from cfg and nested cfg.task",
          fac["reward_scales"]["dist_reward_scale"] == 1.5
          and fac["reward_scales"]["success_threshold"] == 0.04
          and fac["reward_scales"]["num_keypoints"] == 4,
          str(fac["reward_scales"]))
    check("events and randomization",
          "mat" in fac["events"] and fac["randomization"]["obs_rand"] == {"fixed_asset_pos": [0.001, 0.001, 0.001]}
          and fac["randomization"]["reset_dof_pos_noise"] == 0.2,
          str((fac["events"], fac["randomization"])))
    check("rl_games fallback budget",
          fac["budget"] == {"library": "rl_games", "max_iterations": 200, "num_steps_per_env": 128,
                            "experiment_name": "Factory"},
          str(fac["budget"]))
    check("variant differences recorded across PegInsert vs GearMesh",
          "Isaac-Factory-PegInsert-Direct-v0" in fac["variant_differences"]
          or "Isaac-Factory-GearMesh-Direct-v0" in fac["variant_differences"],
          str(fac.get("variant_differences")))


def scenario_parts_and_methods():
    print("\n--- Scenario 4-5: labeled part names and MRO/helper method sources ---")
    cfg = make_factory_cfg()
    rows = dt.build_direct_rows([
        ({"id": "Isaac-Forge-Direct-v0", "family": "direct.forge", "play": False, "agents": ["rl_games"]},
         ChildForgeEnv, cfg, None, {}),
    ])
    forge = rows[0]
    parts = {(p["entity"], p["kind"], p["label"]): p["names"] for p in forge["part_names"]}
    check("cfg part list labeled",
          parts.get(("robot", "body", "fingertip_body")) == ["panda_leftfinger", "panda_rightfinger"], str(parts))
    check("actuator group labeled",
          parts.get(("robot", "joint", "actuator.panda_hand")) == ["panda_finger_joint.*"], str(parts))
    check("event SceneEntityCfg body labeled",
          parts.get(("held_asset", "body", "mat")) == ["peg_body"], str(parts))
    check("subclass and parent AST body/joint/prim lookups all found and labeled",
          parts.get(("robot", "body", "force_sensor_body")) == ["force_sensor"]
          and parts.get(("robot", "body", "left_finger_body")) == ["panda_leftfinger"]
          and parts.get(("fixed_asset", "joint", "drawer_joint")) == ["hole_joint"]
          and parts.get(("robot", "joint", "robot_dof_speed_scales")) == ["panda_finger_joint1"]
          and parts.get(("robot", "prim", "hand")) == ["panda_link7"]
          and parts.get(("robot", "body", "tip")) == ["panda_leftfinger", "panda_rightfinger"],
          str(parts))

    methods = forge["methods"]
    check("subclass _get_rewards includes super()._get_rewards helper",
          methods["reward"]["name"] == "ChildForgeEnv._get_rewards"
          and any(h["name"] == "BaseFactoryEnv._get_rewards" for h in methods["reward"].get("helpers", [])),
          str(methods["reward"]))
    # Also check BaseFactoryEnv directly: _get_rewards pulls in module-level compute_rewards,
    # and _get_observations pulls in self._compute_obs_dict.
    base_methods = dt.methods_source(BaseFactoryEnv)
    check("module-level compute_rewards and self._compute_obs_dict helpers attached",
          any(h["name"] == "compute_rewards" for h in base_methods["reward"].get("helpers", []))
          and any(h["name"] == "BaseFactoryEnv._compute_obs_dict" for h in base_methods["observation"].get("helpers", [])),
          str(base_methods))


def main():
    print("=" * 70)
    for name, fn in [("entities_spaces_scales", scenario_entities_spaces_scales),
                     ("parts_and_methods", scenario_parts_and_methods)]:
        try:
            fn()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            check(f"{name} ran without crashing", False, repr(exc))
    print("\n" + "=" * 70)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for label in FAILURES:
            print(f"  - {label}")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
