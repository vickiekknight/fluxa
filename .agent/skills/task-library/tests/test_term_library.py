"""Term-library test: term_library.py on stand-in mdp packages. No Isaac Sim, under a second.

Run inside the container, from the repo root on the host:
    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/task-library/tests/test_term_library.py

The stand-ins are modules named like Isaac Lab's: a generic isaaclab.envs.mdp
and a lift task mdp that re-exports it, as Isaac Lab's task packages do. Their
functions and classes are shaped like real terms (object_is_lifted,
object_goal_distance, a ManagerTermBase event, action and command configs).
The real ones are checked by running scan_tasks.py.

Covers:
  1. what counts as a term: functions (decorated too), ManagerTermBase
     classes, action/command configs -- not helpers, private names, imports
     from torch, or implementation classes
  2. a package's exports, and a re-exported generic term found once
  3. which terms a task config uses, observations and actions included
  4. signatures: manager args dropped, required params, entity params and
     their default entity
  5. action/command config fields: required ones, no class_type or markers
  6. usage from templates, and needs from signature + usage (entity roles,
     joint names, commands, terms named)
  7. rows: one per term, manager from use or module path, generic first,
     recorders left out
"""
import dataclasses
import functools
import sys
import types
from dataclasses import MISSING, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))

import extract  # noqa: E402
import term_library as tl  # noqa: E402
from test_extract import (InitialStateCfg, ObsTerm, RigidObjectCfg, SceneEntityCfg, TaskCfg,  # noqa: E402
                          Term, UsdFileCfg, ArticulationCfg, lift_cfg, make_group)

FAILURES = []

GENERIC = "isaaclab.envs.mdp"
LIFT = "isaaclab_tasks.manager_based.manipulation.lift.mdp"


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          f"{('  -- ' + detail) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(label)


def defined_in(module):
    """Decorator: pretend a stand-in was defined in an Isaac Lab module."""
    def mark(obj):
        obj.__module__ = module
        return obj
    return mark


# ------------------------------------------------------- stand-in Isaac Lab

class ManagerTermBase:
    pass


class ActionTerm(ManagerTermBase):
    """In Isaac Lab, ActionTerm and CommandTerm subclass ManagerTermBase."""


class CommandTerm(ManagerTermBase):
    pass


# kw_only: Isaac Lab's configclass allows MISSING fields after defaulted
# ones; a plain dataclass only does when its fields are keyword-only.
@dataclass(kw_only=True)
class ActionTermCfg:
    class_type: object = None
    asset_name: str = MISSING


@dataclass(kw_only=True)
class CommandTermCfg:
    class_type: object = None
    resampling_time_range: tuple = MISSING


@dataclass
class VisualizationMarkersCfg:
    markers: dict = field(default_factory=dict)


@defined_in(f"{GENERIC}.observations")
def joint_pos_rel(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """The joint positions of the asset w.r.t. the default joint positions.

    Only the joints configured in asset_cfg.joint_ids are included."""


@defined_in(f"{GENERIC}.observations")
def projected_gravity(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Gravity projected on the asset's root frame. No task here uses it."""


def _io_descriptor(func):
    """Shaped like Isaac Lab's observation decorators: a functools.wraps wrapper."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


@_io_descriptor
def last_action(env, action_name: str | None = None):
    """The last input action to the environment."""


last_action.__module__ = f"{GENERIC}.observations"


@defined_in(f"{GENERIC}.rewards")
def action_rate_l2(env):
    """Penalize the rate of change of the actions using L2 squared kernel."""


@defined_in(f"{GENERIC}.terminations")
def time_out(env):
    """Terminate the episode when the episode length exceeds the maximum."""


@defined_in(f"{GENERIC}.curriculums")
def modify_reward_weight(env, env_ids, term_name: str, weight: float, num_steps: int):
    """Curriculum that modifies a reward weight a given number of steps."""


@defined_in(f"{GENERIC}.events")
class randomize_rigid_body_material(ManagerTermBase):
    """Randomize the physics materials on all geometries of the asset."""

    def __call__(self, env, env_ids, static_friction_range: tuple,
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*")):
        ...


@defined_in(f"{GENERIC}.events")
def reset_root_state_uniform(env, env_ids, pose_range: dict, velocity_range: dict,
                             asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Reset the asset root state to a random position and velocity uniformly."""


@defined_in(f"{GENERIC}.recorders.recorders")
class InitialStateRecorder(ManagerTermBase):
    """Records the initial state: for imitation-learning datasets, not an MDP."""

    def __call__(self, env):
        ...


@defined_in(f"{GENERIC}.actions.joint_actions")
class JointPositionAction(ActionTerm):
    """The action term JointPositionActionCfg builds: an implementation, not a config."""


@defined_in(f"{LIFT}.utils")
def sample_object_point_cloud(num_envs: int, prim_path: str):
    """A public helper re-exported by a task's mdp package (no `env` arg)."""


@defined_in(f"{GENERIC}.actions.actions_cfg")
@dataclass(kw_only=True)
class JointPositionActionCfg(ActionTermCfg):
    """Configuration for the joint position action term."""
    class_type: object = JointPositionAction
    joint_names: list = MISSING
    scale: float = 1.0
    use_default_offset: bool = True


@dataclass(kw_only=True)
class Ranges:
    pos_x: tuple = MISSING
    pos_z: tuple = MISSING


@defined_in(f"{GENERIC}.commands.commands_cfg")
@dataclass(kw_only=True)
class UniformPoseCommandCfg(CommandTermCfg):
    """Configuration for uniform pose command generator."""
    asset_name: str = MISSING
    body_name: str = MISSING
    ranges: Ranges = MISSING
    goal_pose_visualizer_cfg: VisualizationMarkersCfg = field(default_factory=VisualizationMarkersCfg)


@defined_in(f"{LIFT}.rewards")
def object_is_lifted(env, minimal_height: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Reward the agent for lifting the object above the minimal height.

    Returns 1 when it is above, 0 otherwise."""


@defined_in(f"{LIFT}.rewards")
def object_goal_distance(env, std: float, minimal_height: float, command_name: str,
                         robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                         object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Reward the agent for tracking the goal pose using tanh-kernel."""


@defined_in(f"{LIFT}.rewards")
def _distance(a, b):
    """A private helper."""


def softmax(x):
    """Something a rewards module imported from torch."""


softmax.__module__ = "torch.nn.functional"


def package(name, *objects, extra=None):
    module = types.ModuleType(name)
    for obj in objects:
        setattr(module, obj.__name__, obj)
    for key, value in (extra or {}).items():
        setattr(module, key, value)
    return module


GENERIC_PKG = package(GENERIC, joint_pos_rel, projected_gravity, last_action, action_rate_l2, time_out,
                      modify_reward_weight, randomize_rigid_body_material, reset_root_state_uniform,
                      InitialStateRecorder, JointPositionAction, JointPositionActionCfg, UniformPoseCommandCfg,
                      extra={"math_utils": types.ModuleType("isaaclab.utils.math"), "MAX_STEPS": 10})
# A task's mdp: `from isaaclab.envs.mdp import *` plus its own terms.
LIFT_PKG = package(LIFT, object_is_lifted, object_goal_distance, sample_object_point_cloud, softmax,
                   extra={**{n: v for n, v in vars(GENERIC_PKG).items() if not n.startswith("__")},
                          "_distance": _distance})


def task_cfg():
    """A lift-shaped config that calls the stand-in terms above."""
    obj = SceneEntityCfg("object")
    cfg = lift_cfg()
    cfg.scene.object = RigidObjectCfg("{ENV_REGEX_NS}/Object", UsdFileCfg("cube.usd"), InitialStateCfg(pos=(0.5, 0, 0.055)))
    cfg.actions = make_group("ActionsCfg", arm_action=JointPositionActionCfg(asset_name="robot",
                                                                            joint_names=["panda_joint.*"], scale=0.5))
    cfg.commands = make_group("CommandsCfg", object_pose=UniformPoseCommandCfg(
        asset_name="robot", body_name="panda_hand", ranges=Ranges(pos_x=(0.4, 0.6), pos_z=(0.25, 0.5)),
        resampling_time_range=(5.0, 5.0)))
    cfg.rewards = make_group(
        "RewardsCfg",
        lifting_object=Term(object_is_lifted, {"minimal_height": 0.04}, weight=15.0),
        object_goal_tracking=Term(object_goal_distance, {"std": 0.3, "minimal_height": 0.04,
                                                         "command_name": "object_pose"}, weight=16.0),
        action_rate=Term(action_rate_l2, weight=-1e-4))
    cfg.events = make_group(
        "EventCfg",
        reset_object_position=Term(reset_root_state_uniform, {"pose_range": {"x": (-0.1, 0.1)}, "velocity_range": {},
                                                              "asset_cfg": SceneEntityCfg("object", body_names="Object")}),
        robot_material=Term(randomize_rigid_body_material, {"static_friction_range": (0.8, 1.25),
                                                            "asset_cfg": SceneEntityCfg("robot", body_names=".*")},
                            mode="startup"))
    cfg.terminations = make_group("TerminationsCfg", time_out=Term(time_out, time_out=True))
    cfg.observations = make_group("ObservationsCfg", policy=make_group(
        "PolicyCfg", joint_pos=ObsTerm(joint_pos_rel, {"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])}),
        actions=ObsTerm(last_action)))
    cfg.curriculum = make_group("CurriculumCfg", action_rate=Term(modify_reward_weight, {
        "term_name": "action_rate", "weight": -1e-1, "num_steps": 10000}))
    return cfg


def templates_of(cfg, name="lift:LiftEnvCfg"):
    entities = extract.scene_entities(cfg)
    return [{"template": name, "entities": entities, "terms": extract.terms(cfg, entities)}]


def all_objects(cfg):
    objects = list(tl.cfg_term_objects(cfg))
    objects += [(None, o) for pkg in (GENERIC_PKG, LIFT_PKG) for o in tl.exported_terms(pkg)]
    return objects


# ------------------------------------------------------------------- tests

def scenario_discovery():
    print("\n--- Scenario 1-3: what counts as a term, and where they're found ------")
    check("function", tl.classify(object_is_lifted) == "function")
    check("decorated function, through its wrapper", tl.classify(last_action) == "function")
    check("ManagerTermBase class", tl.classify(randomize_rigid_body_material) == "class")
    check("action and command configs", tl.classify(JointPositionActionCfg) == "action_cfg"
          and tl.classify(UniformPoseCommandCfg) == "command_cfg")
    check("implementation class, helper without env, and plain values are not terms",
          tl.classify(JointPositionAction) is None and tl.classify(sample_object_point_cloud) is None
          and tl.classify(10) is None and tl.classify(GENERIC_PKG) is None)
    check("mdp package from a module", tl.mdp_package(f"{LIFT}.rewards") == LIFT
          and tl.mdp_package(f"{GENERIC}.actions.actions_cfg") == GENERIC and tl.mdp_package("torch.nn") is None)
    check("manager from a module path", tl.manager_from_module(f"{LIFT}.rewards") == "reward"
          and tl.manager_from_module(f"{GENERIC}.commands.commands_cfg") == "command"
          and tl.manager_from_module("isaaclab_tasks.x.mdp.franka_stack_events") == "event"
          and tl.manager_from_module(f"{LIFT}.utils") is None)

    lift_exports = {o.__name__ for o in tl.exported_terms(LIFT_PKG)}
    check("task package: its terms and the generic ones it re-exports",
          {"object_is_lifted", "object_goal_distance", "joint_pos_rel", "UniformPoseCommandCfg"} <= lift_exports,
          str(sorted(lift_exports)))
    check("not private helpers, non-env utils, torch imports, submodules or constants",
          not lift_exports & {"_distance", "sample_object_point_cloud", "softmax", "math_utils", "MAX_STEPS",
                              "JointPositionAction"},
          str(sorted(lift_exports)))

    used = list(tl.cfg_term_objects(task_cfg()))
    by_manager = {}
    for manager, obj in used:
        by_manager.setdefault(manager, set()).add(obj.__name__)
    check("a config's terms by manager, observations and curriculum included",
          by_manager == {"reward": {"object_is_lifted", "object_goal_distance", "action_rate_l2"},
                         "event": {"reset_root_state_uniform", "randomize_rigid_body_material"},
                         "termination": {"time_out"}, "curriculum": {"modify_reward_weight"},
                         "observation": {"joint_pos_rel", "last_action"},
                         "action": {"JointPositionActionCfg"}, "command": {"UniformPoseCommandCfg"}},
          str(by_manager))


def scenario_signatures():
    print("\n--- Scenario 4-5: signatures and config fields ------------------------")
    params = {p["name"]: p for p in tl.signature(object_goal_distance)}
    check("env left out; params in order",
          list(params) == ["std", "minimal_height", "command_name", "robot_cfg", "object_cfg"], str(list(params)))
    check("no default -> REQUIRED, with its annotation",
          params["std"]["default"] == "REQUIRED" and params["std"]["annotation"] == "float", str(params["std"]))
    check("entity param: flagged, default entity named, no role guessed",
          params["object_cfg"]["entity"] and params["object_cfg"]["default"] == {"entity": "object", "joints": None,
                                                                                  "bodies": None},
          str(params["object_cfg"]))
    check("plain param not an entity", params["std"]["entity"] is False)
    material = {p["name"]: p for p in tl.signature(randomize_rigid_body_material)}
    check("class term: its __call__, without self, env and env_ids",
          list(material) == ["static_friction_range", "asset_cfg"]
          and material["asset_cfg"]["default"]["bodies"] == [".*"], str(material))
    check("decorated function: the wrapped signature", [p["name"] for p in tl.signature(last_action)] == ["action_name"])
    check("annotations as written", tl.signature(last_action)[0]["annotation"] in ("str | None", "Optional[str]")
          and params["object_cfg"]["annotation"] == "SceneEntityCfg", str(tl.signature(last_action)))

    fields = {f["name"]: f for f in tl.cfg_fields(UniformPoseCommandCfg)}
    check("command config: settings, without class_type or debug markers",
          set(fields) == {"asset_name", "body_name", "ranges", "resampling_time_range"}, str(sorted(fields)))
    check("MISSING fields are REQUIRED", fields["body_name"]["default"] == "REQUIRED")
    action = {f["name"]: f for f in tl.cfg_fields(JointPositionActionCfg)}
    check("action config defaults kept", action["scale"]["default"] == 1.0 and action["joint_names"]["default"] == "REQUIRED",
          str(action))


def scenario_usage_needs():
    print("\n--- Scenario 6: usage and needs ---------------------------------------")
    templates = templates_of(task_cfg())
    index = tl.usage_index(templates)
    roles = {t["template"]: {e["name"]: e["role"] for e in t["entities"]} for t in templates}
    lifted = index[extract.func_name(object_is_lifted)]
    check("reward use: template, term, weight, params",
          lifted == [{"template": "lift:LiftEnvCfg", "manager": "reward", "term": "lifting_object",
                      "params": {"minimal_height": 0.04}, "weight": 15.0}], str(lifted))
    obs = index[extract.func_name(joint_pos_rel)][0]
    check("observation use named by group", obs["term"] == "policy.joint_pos" and obs["manager"] == "observation", str(obs))
    check("event use keeps its mode", index[extract.func_name(randomize_rigid_body_material)][0]["mode"] == "startup")
    command = index["UniformPoseCommandCfg"][0]
    check("command use: its settings by type name",
          command["settings"]["body_name"] == "panda_hand" and command["settings"]["ranges"]["pos_z"] == [0.25, 0.5],
          str(command))

    def needs_of(func, roles_by_template=roles):
        return {n["param"]: n for n in tl.needs(tl.signature(func), index.get(extract.func_name(func), []),
                                                roles_by_template)}

    goal = needs_of(object_goal_distance)
    check("needs a command, and which one tasks pass", goal["command_name"] == {
        "param": "command_name", "kind": "command", "seen": ["object_pose"]}, str(goal.get("command_name")))
    check("entity left at its default: its role from that task's scene",
          goal["object_cfg"] == {"param": "object_cfg", "kind": "entity", "default": "object", "roles": ["object"],
                                 "names": []}
          and goal["robot_cfg"]["roles"] == ["robot"], str(goal.get("object_cfg")))
    check("without the scene's roles, none guessed",
          needs_of(object_goal_distance, None)["object_cfg"]["roles"] == [])
    joints = needs_of(joint_pos_rel)["asset_cfg"]
    check("entity a task points it at: its role and the names it picks",
          joints["roles"] == ["robot"] and joints["names"] == ["joints"], str(joints))
    reset = needs_of(reset_root_state_uniform)["asset_cfg"]
    check("the same term pointed at the object", reset["roles"] == ["object"] and reset["names"] == ["bodies"], str(reset))
    check("curriculum needs the term it changes",
          needs_of(modify_reward_weight)["term_name"]["seen"] == ["action_rate"])
    check("no needs for a term with no params", tl.needs(tl.signature(action_rate_l2), []) == [])


def scenario_rows():
    print("\n--- Scenario 7: rows ---------------------------------------------------")
    rows = tl.build_rows(all_objects(task_cfg()), templates_of(task_cfg()))
    by_name = {r["name"]: r for r in rows}
    ids = [r["id"] for r in rows]
    check("one row per term, re-exports collapsed", len(ids) == len(set(ids)), str(ids))
    check("recorders and non-terms left out",
          not {"InitialStateRecorder", "JointPositionAction", "softmax", "_distance"} & set(by_name), str(sorted(by_name)))
    check("generic rows first", [r["generic"] for r in rows] == sorted((r["generic"] for r in rows), reverse=True))
    check("unused generic term still listed, manager from its module",
          by_name["projected_gravity"]["manager"] == "observation" and by_name["projected_gravity"]["used_by"] == [])
    lifted = by_name["object_is_lifted"]
    check("task term: family, not generic, manager from use",
          lifted["generic"] is False and lifted["family"] == "manager_based.manipulation.lift"
          and lifted["manager"] == "reward", str({k: lifted[k] for k in ("generic", "family", "manager")}))
    check("summary is the first paragraph", lifted["summary"] == "Reward the agent for lifting the object above the minimal height.")
    check("source text kept", "def object_is_lifted" in lifted["source"]["text"] and lifted["source"]["line"] > 0)
    command = by_name["UniformPoseCommandCfg"]
    check("command row: fields, required, usage; no params or needs",
          command["manager"] == "command" and set(command["required"]) == {"asset_name", "body_name", "ranges",
                                                                          "resampling_time_range"}
          and len(command["used_by"]) == 1 and "params" not in command, str(command.get("required")))
    check("class term row", by_name["randomize_rigid_body_material"]["kind"] == "class"
          and by_name["randomize_rigid_body_material"]["manager"] == "event")

    class Decorated:
        """What a decorator might return instead of a function: a callable object."""
        __module__ = f"{GENERIC}.observations"
        __name__ = "body_pose_w"

        def __call__(self, env, asset_cfg=SceneEntityCfg("robot")):
            ...

    odd = Decorated()
    rows = tl.build_rows([("observation", odd), (None, Decorated())], [])
    check("a callable object a config uses is kept; an unused one isn't",
          [r["name"] for r in rows] == ["body_pose_w"] and rows[0]["kind"] == "function", str(rows))

    def broken(env):
        """A term whose row can't be built."""
    broken.__module__ = f"{LIFT}.rewards"
    errors = []
    original = tl.signature
    tl.signature = lambda obj: (_ for _ in ()).throw(ValueError("bad signature")) if obj is broken else original(obj)
    try:
        rows = tl.build_rows([("reward", broken), ("reward", object_is_lifted)], [], errors=errors)
    finally:
        tl.signature = original
    check("a term that fails goes to errors; the rest are built",
          [r["name"] for r in rows] == ["object_is_lifted"] and errors and "bad signature" in errors[0]["reason"],
          str(errors))


def main():
    print("=" * 70)
    for name, fn in [("discovery", scenario_discovery), ("signatures", scenario_signatures),
                     ("usage", scenario_usage_needs), ("rows", scenario_rows)]:
        try:
            fn()
        except Exception as exc:  # a crash is a failure, not an abort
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
