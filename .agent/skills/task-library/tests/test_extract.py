"""Task-extraction test: extract.py on small stand-in configs. No Isaac Sim, under a second.

Run inside the container, from the repo root on the host:
    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/task-library/tests/test_extract.py

The stand-ins are dataclasses named like Isaac Lab's config classes, shaped
like its lift task (robot, object, table, goal command) and its open-drawer
task (an articulated cabinet named in many places). The real configs are
checked by running scan_tasks.py.

Covers:
  1. MISSING slots are found anywhere, including a copied sentinel (Isaac Lab
     copies config defaults, so identity checks miss them)
  2. template base, family and variant folder from class and module names
  3. scene entities get the right roles and slot flags
  4. name references: SceneEntityCfg params, action/command terms, and sensor
     frames pointing into another entity -- grouped into what a new asset
     must remap
  5. regions: placements, reset ranges (not startup ones), goal ranges,
     initial joints
  6. terms with their params (entity params resolved to entity, role and
     names; defaults and debug markers left out), settings, budget, and how
     a variant set each MISSING field
  7. which variant a template's structure is read from
"""
import dataclasses
import math
import sys
import tempfile
from dataclasses import MISSING, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE.parent.parent / "asset-library/scripts"))

import extract  # noqa: E402
from scan_tasks import _representative  # noqa: E402

FAILURES = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          f"{('  -- ' + detail) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(label)


# ---------------------------------------------------------- stand-in configs

def mdp_reward(env): ...
def mdp_time_out(env): ...
def mdp_reset_root(env): ...
def mdp_randomize_material(env): ...
def mdp_joint_pos(env): ...


@dataclass
class SceneEntityCfg:
    name: str
    joint_names: object = None
    body_names: object = None


@dataclass
class InitialStateCfg:
    pos: tuple = (0.0, 0.0, 0.0)
    rot: tuple = (1.0, 0.0, 0.0, 0.0)
    joint_pos: dict = field(default_factory=dict)


@dataclass
class UsdFileCfg:
    usd_path: str = ""
    scale: object = None
    variants: object = None
    rigid_props: object = None


@dataclass
class RigidBodyPropertiesCfg:
    kinematic_enabled: object = None


@dataclass
class CuboidCfg:
    size: tuple = (0.1, 0.1, 0.1)
    scale: object = None
    rigid_props: object = None


@dataclass
class CapsuleCfg:
    radius: float = 0.02
    height: float = 0.1
    axis: str = "Z"


@dataclass
class MultiAssetSpawnerCfg:
    assets_cfg: list = field(default_factory=list)


@dataclass
class GroundPlaneCfg:
    color: tuple = (0.0, 0.0, 0.0)


@dataclass
class DomeLightCfg:
    intensity: float = 1000.0


@dataclass
class ArticulationCfg:
    prim_path: str = ""
    spawn: object = None
    init_state: object = None


@dataclass
class RigidObjectCfg(ArticulationCfg):
    pass


@dataclass
class AssetBaseCfg(ArticulationCfg):
    pass


@dataclass
class FrameCfg:
    name: str = ""
    prim_path: str = ""


@dataclass
class FrameTransformerCfg:
    prim_path: str = ""
    target_frames: list = field(default_factory=list)


@dataclass
class JointPositionActionCfg:
    class_type: object = None          # the term class Isaac Lab builds: not a setting
    asset_name: object = "robot"
    joint_names: object = None
    scale: float = 0.5


@dataclass
class BinaryJointPositionActionCfg:
    asset_name: object = "robot"
    joint_names: object = None
    open_command_expr: dict = field(default_factory=dict)
    close_command_expr: dict = field(default_factory=dict)


@dataclass
class Ranges:
    pos_x: tuple = (0.4, 0.6)
    pos_y: tuple = (-0.25, 0.25)
    pos_z: tuple = (0.25, 0.5)


@dataclass
class VisualizationMarkersCfg:
    markers: dict = field(default_factory=lambda: {"frame": "a large nested spawn config"})


@dataclass
class UniformPoseCommandCfg:
    asset_name: str = "robot"
    body_name: object = None
    ranges: Ranges = field(default_factory=Ranges)
    resampling_time_range: tuple = (5.0, 5.0)
    goal_pose_visualizer_cfg: VisualizationMarkersCfg = field(default_factory=VisualizationMarkersCfg)


@dataclass
class Term:
    func: object = None
    params: dict = field(default_factory=dict)
    weight: float = 1.0
    mode: str = "reset"
    time_out: bool = False


@dataclass
class UniformNoiseCfg:
    n_min: float = -0.01
    n_max: float = 0.01


@dataclass
class ObsTerm:
    func: object = None
    params: dict = field(default_factory=dict)
    noise: object = None
    clip: object = None
    scale: object = None
    history_length: int = 0


@dataclass
class SimCfg:
    dt: float = 0.01


@dataclass
class Group:
    pass


def make_group(name, **terms):
    """A dataclass instance whose fields are the given terms, like a manager group."""
    cls = dataclasses.make_dataclass(name, [(k, object, dataclasses.field(default=None)) for k in terms])
    return cls(**terms)


@dataclass
class TaskCfg:
    scene: object
    actions: object
    commands: object
    events: object
    rewards: object
    terminations: object
    observations: object
    curriculum: object = None
    sim: SimCfg = field(default_factory=SimCfg)
    decimation: int = 2
    episode_length_s: float = 5.0


def lift_cfg(filled=True):
    """Lift-shaped. filled=False: the base config, robot/object/actions MISSING
    -- with a copied sentinel for the object, as Isaac Lab's copies produce."""
    copied_missing = type(MISSING)()
    robot = ArticulationCfg("{ENV_REGEX_NS}/Robot", UsdFileCfg("panda.usd"),
                            InitialStateCfg(joint_pos={"panda_joint.*": 0.0})) if filled else MISSING
    obj = RigidObjectCfg("{ENV_REGEX_NS}/Object", UsdFileCfg("cube.usd"),
                         InitialStateCfg(pos=(0.5, 0.0, 0.055))) if filled else copied_missing
    ee_frame = FrameTransformerCfg("{ENV_REGEX_NS}/Robot/panda_link0",
                                   [FrameCfg("end_effector", "{ENV_REGEX_NS}/Robot/panda_hand")]) if filled else MISSING
    scene = make_group("SceneCfg", robot=robot, ee_frame=ee_frame, object=obj,
                       table=AssetBaseCfg("{ENV_REGEX_NS}/Table", UsdFileCfg("table.usd"),
                                          InitialStateCfg(pos=(0.5, 0.0, 0.0))),
                       plane=AssetBaseCfg("/World/GroundPlane", GroundPlaneCfg(), InitialStateCfg()),
                       light=AssetBaseCfg("/World/light", DomeLightCfg(), None))
    scene.num_envs, scene.env_spacing = 4096, 2.5      # scene settings, not entities
    command = UniformPoseCommandCfg(body_name="panda_hand" if filled else MISSING)
    return TaskCfg(
        scene=scene,
        actions=make_group("ActionsCfg",
                           arm_action=JointPositionActionCfg(joint_names=["panda_joint.*"]) if filled else MISSING,
                           gripper_action=BinaryJointPositionActionCfg(
                               joint_names=["panda_finger.*"], open_command_expr={"panda_finger_.*": 0.04},
                               close_command_expr={"panda_finger_.*": 0.0}) if filled else MISSING),
        commands=make_group("CommandsCfg", object_pose=command),
        events=make_group("EventCfg",
                          reset_object_position=Term(mdp_reset_root, {
                              "pose_range": {"x": (-0.1, 0.1), "y": (-0.25, 0.25), "z": (0.0, 0.0)},
                              "velocity_range": {},
                              "asset_cfg": SceneEntityCfg("object", body_names="Object")}),
                          robot_material=Term(mdp_randomize_material, {
                              "static_friction_range": (0.8, 1.25), "asset_cfg": SceneEntityCfg("robot", body_names=".*")},
                              mode="startup")),
        rewards=make_group("RewardsCfg", lifting_object=Term(mdp_reward, {"minimal_height": 0.04}, weight=15.0)),
        terminations=make_group("TerminationsCfg", time_out=Term(mdp_time_out, time_out=True)),
        observations=make_group("ObservationsCfg", policy=make_group(
            "PolicyCfg", joint_pos=ObsTerm(mdp_joint_pos, noise=UniformNoiseCfg()))),
    )


def drawer_cfg():
    """Open-drawer-shaped: a fixed articulated cabinet named in several places."""
    cfg = lift_cfg()
    cabinet = ArticulationCfg("{ENV_REGEX_NS}/Cabinet", UsdFileCfg("cabinet.usd"),
                              InitialStateCfg(pos=(0.8, 0.0, 0.4), joint_pos={"drawer_top_joint": 0.0}))
    cabinet_frame = FrameTransformerCfg("{ENV_REGEX_NS}/Cabinet/sektion",
                                        [FrameCfg("drawer_handle_top", "{ENV_REGEX_NS}/Cabinet/drawer_handle_top")])
    scene = make_group("SceneCfg", robot=cfg.scene.robot, ee_frame=cfg.scene.ee_frame,
                       cabinet=cabinet, cabinet_frame=cabinet_frame, plane=cfg.scene.plane)
    drawer = SceneEntityCfg("cabinet", joint_names=["drawer_top_joint"])
    cfg.scene = scene
    cfg.observations = make_group("ObservationsCfg", policy=make_group(
        "PolicyCfg", cabinet_joint_pos=Term(mdp_joint_pos, {"asset_cfg": drawer})))
    cfg.rewards = make_group("RewardsCfg", open_drawer_bonus=Term(mdp_reward, {"asset_cfg": drawer}, weight=7.5))
    cfg.commands = make_group("CommandsCfg")
    return cfg


# --------------------------------------------------------------------- tests

def scenario_missing():
    print("\n--- Scenario 1: MISSING slots ---------------------------------------")
    missing = extract.missing_paths(lift_cfg(filled=False))
    check("robot, frame, actions and command body found",
          {"scene.robot", "scene.ee_frame", "actions.arm_action", "actions.gripper_action",
           "commands.object_pose.body_name"} <= set(missing), str(missing))
    check("a copied sentinel is still MISSING", "scene.object" in missing, str(missing))
    check("a filled config has none", extract.missing_paths(lift_cfg()) == [])


def scenario_templates():
    print("\n--- Scenario 2: templates --------------------------------------------")
    base = type("LiftEnvCfg", (), {"__module__": "isaaclab_tasks.manager_based.manipulation.lift.lift_env_cfg"})
    franka = type("FrankaCubeLiftEnvCfg", (base,),
                  {"__module__": "isaaclab_tasks.manager_based.manipulation.lift.config.franka.joint_pos_env_cfg"})
    ik = type("FrankaCubeLiftIKEnvCfg", (franka,),
              {"__module__": "isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_abs_env_cfg"})
    check("variants of variants share the base", extract.template_base(ik) is base)
    check("a class outside isaaclab_tasks is its own base",
          extract.template_base(type("X", (), {"__module__": "mine.cfg"})).__name__ == "X")
    check("family", extract.family_of(base.__module__) == "manager_based.manipulation.lift")
    check("variant folder", extract.variant_folder(franka.__module__) == "franka"
          and extract.variant_folder(base.__module__) is None)

    # The first real scan split these off as templates of their own.
    dex = type("DexsuiteLiftEnvCfg", (), {"__module__": "isaaclab_tasks.manager_based.manipulation.dexsuite.dexsuite_env_cfg"})
    dex_play = type("DexsuiteLiftEnvCfg_PLAY", (dex,), {"__module__": dex.__module__})
    dex_robot = type("DexsuiteKukaAllegroLiftEnvCfg_PLAY", (dex_play,), {
        "__module__": "isaaclab_tasks.manager_based.manipulation.dexsuite.config.kuka_allegro.dexsuite_kuka_allegro_env_cfg"})
    check("a Play class beside its base is skipped", extract.template_base(dex_robot) is dex)
    module = "isaaclab_tasks.manager_based.manipulation.lift.config.openarm.joint_pos_env_cfg"
    openarm = type("OpenArmCubeLiftEnvCfg", (), {"__module__": module})
    openarm_play = type("OpenArmCubeLiftEnvCfg_PLAY", (openarm,), {"__module__": module})
    check("a base inside a config package still gathers its Play variant",
          extract.template_base(openarm_play) is openarm and extract.template_base(openarm) is openarm)
    check("its family is the folder before config",
          extract.family_of(module) == "manager_based.manipulation.lift")
    check("such a base is marked with its robot",
          extract.robot_specific(openarm) == "openarm" and extract.robot_specific(base) is None)

    # agibot's mug task subclasses the toy-to-box config but brings its own
    # terminations: a different task, not a variant.
    place = "isaaclab_tasks.manager_based.manipulation.place.config.agibot."
    toy_terms = type("TerminationsCfg", (), {})
    mug_terms = type("TerminationsCfg", (), {})
    toy2box = type("PlaceToy2BoxEnvCfg", (), {"__module__": place + "place_toy2box_rmp_rel_env_cfg",
                                              "terminations": toy_terms()})
    toy_robot = type("RmpFlowAgibotPlaceToy2BoxEnvCfg", (toy2box,), {"__module__": toy2box.__module__})
    mug = type("RmpFlowAgibotPlaceUprightMugEnvCfg", (toy2box,), {
        "__module__": place + "place_upright_mug_rmp_rel_env_cfg", "terminations": mug_terms()})
    check("a subclass with the same task joins its base", extract.template_base(toy_robot) is toy2box)
    check("a subclass with its own terminations is its own task", extract.template_base(mug) is mug)

    # Digit's loco-manipulation lives in its own folder but subclasses
    # velocity locomotion's Digit config.
    velocity = type("LocomotionVelocityRoughEnvCfg", (), {
        "__module__": "isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg"})
    digit = type("DigitRoughEnvCfg", (velocity,), {
        "__module__": "isaaclab_tasks.manager_based.locomotion.velocity.config.digit.rough_env_cfg"})
    loco_module = "isaaclab_tasks.manager_based.locomanipulation.tracking.config.digit.loco_manip_env_cfg"
    loco = type("DigitLocoManipEnvCfg", (digit,), {"__module__": loco_module})
    loco_play = type("DigitLocoManipEnvCfg_PLAY", (loco,), {"__module__": loco_module})
    check("a robot variant in the same folder joins the generic base", extract.template_base(digit) is velocity)
    check("a task in its own folder borrowing another's config is its own template",
          extract.template_base(loco) is loco and extract.template_base(loco_play) is loco)


def scenario_entities_and_references():
    print("\n--- Scenario 3-4: entities and name references -----------------------")
    missing = extract.missing_paths(lift_cfg(filled=False))
    entities = {e["name"]: e for e in extract.scene_entities(lift_cfg(), missing)}
    roles = {n: e["role"] for n, e in entities.items()}
    check("roles", roles == {"robot": "robot", "ee_frame": "sensor", "object": "object", "table": "fixture",
                             "plane": "ground", "light": "light"}, str(roles))
    check("scene settings are not entities", "num_envs" not in entities)
    check("slots flagged from the base", entities["object"]["slot"] and not entities["table"]["slot"])
    check("spawn file and start pose kept", entities["object"]["usd_path"] == "cube.usd"
          and entities["object"]["init_state"]["pos"] == [0.5, 0.0, 0.055])

    cfg = drawer_cfg()
    ents = extract.scene_entities(cfg)
    deps = extract.name_dependencies(extract.entity_references(cfg, ents))
    check("cabinet joint named twice, both found",
          deps["cabinet"]["joints"] == ["drawer_top_joint"] and len(
              [w for w in deps["cabinet"]["where"] if not w.startswith("scene")]) == 2, str(deps.get("cabinet")))
    check("handle frame found through the sensor's prim path",
          "drawer_handle_top" in deps["cabinet"]["prims"] and "sektion" in deps["cabinet"]["prims"],
          str(deps["cabinet"]["prims"]))
    check("robot joints from actions, links from the ee frame",
          "panda_joint.*" in deps["robot"]["joints"] and "panda_hand" in deps["robot"]["prims"], str(deps["robot"]))


def scenario_regions_terms():
    print("\n--- Scenario 5-6: regions, terms, MISSING fields ---------------------")
    cfg = lift_cfg()
    reg = extract.regions(cfg, extract.scene_entities(cfg))
    check("placements include object and table, not light",
          set(reg["placements"]) == {"robot", "object", "table"}, str(set(reg["placements"])))
    check("reset ranges kept, startup randomization left out",
          [s["event"] for s in reg["start"]] == ["reset_object_position"]
          and reg["start"][0]["entity"] == "object" and reg["start"][0]["ranges"]["pose_range"]["x"] == [-0.1, 0.1],
          str(reg["start"]))
    check("goal ranges in the robot's frame",
          reg["goals"][0]["frame"] == "robot" and reg["goals"][0]["ranges"]["pos_z"] == [0.25, 0.5], str(reg["goals"]))
    check("initial joints", reg["initial_joints"] == {"robot": {"panda_joint.*": 0.0}}, str(reg["initial_joints"]))

    t = extract.terms(cfg, extract.scene_entities(cfg))
    lifted = t["rewards"]["lifting_object"]
    check("reward weight, function and params", lifted["weight"] == 15.0 and lifted["func"].endswith("mdp_reward")
          and lifted["params"] == {"minimal_height": 0.04}, str(lifted))
    check("termination marked time_out", t["terminations"]["time_out"]["time_out"] is True)
    reset = t["events"]["reset_object_position"]
    check("event mode and ranges", reset["mode"] == "reset" and t["events"]["robot_material"]["mode"] == "startup"
          and reset["params"]["pose_range"]["x"] == [-0.1, 0.1], str(reset))
    check("entity param: entity, role and names, not every SceneEntityCfg field",
          reset["params"]["asset_cfg"] == {"entity": "object", "role": "object", "joints": None,
                                           "bodies": ["Object"]}, str(reset["params"]["asset_cfg"]))
    obs = t["observations"]
    check("observation terms by group, not group settings", list(obs) == ["policy"] and list(obs["policy"]) == ["joint_pos"],
          str(obs))
    check("observation noise kept; unset clip/scale and default history left out",
          obs["policy"]["joint_pos"] == {"func": obs["policy"]["joint_pos"]["func"], "params": {},
                                         "noise": {"n_min": -0.01, "n_max": 0.01}}, str(obs["policy"]["joint_pos"]))
    arm = t["actions"]["arm_action"]
    check("action settings, without its class",
          arm == {"type": "JointPositionActionCfg", "asset_name": "robot", "joint_names": ["panda_joint.*"], "scale": 0.5},
          str(arm))
    goal = t["commands"]["object_pose"]
    check("command settings, without its debug markers",
          goal["type"] == "UniformPoseCommandCfg" and goal["body_name"] == "panda_hand"
          and goal["ranges"]["pos_z"] == [0.25, 0.5] and "goal_pose_visualizer_cfg" not in goal, str(goal))
    check("no entities given: roles unknown, not guessed",
          extract.terms(cfg)["events"]["reset_object_position"]["params"]["asset_cfg"]["role"] is None)
    drawer = extract.terms(drawer_cfg(), extract.scene_entities(drawer_cfg()))
    check("drawer reward names the cabinet's joint",
          drawer["rewards"]["open_drawer_bonus"]["params"]["asset_cfg"]
          == {"entity": "cabinet", "role": "object", "joints": ["drawer_top_joint"], "bodies": None},
          str(drawer["rewards"]["open_drawer_bonus"]))
    check("sim settings", extract.sim_settings(cfg) == {"dt": 0.01, "decimation": 2, "episode_length_s": 5.0,
                                                        "num_envs": 4096, "env_spacing": 2.5})
    agent = type("Runner", (), {"max_iterations": 1500, "num_steps_per_env": 24, "experiment_name": "lift"})()
    check("budget", extract.budget(agent) == {"max_iterations": 1500, "num_steps_per_env": 24,
                                              "experiment_name": "lift"} and extract.budget(None) is None)

    fills = extract.slot_fillings(extract.missing_paths(lift_cfg(filled=False)), cfg)
    check("robot slot: its file", fills["scene.robot"]["usd_path"] == "panda.usd", str(fills["scene.robot"]))
    check("gripper slot: joints, open and close",
          fills["actions.gripper_action"]["open_command_expr"] == {"panda_finger_.*": 0.04}
          and fills["actions.gripper_action"]["joint_names"] == ["panda_finger.*"], str(fills["actions.gripper_action"]))
    check("command body slot: the link name", fills["commands.object_pose.body_name"] == "panda_hand")
    check("non-finite floats become null", extract.plain(float("inf")) is None)


def scenario_representative():
    print("\n--- Scenario 7: representative variant -------------------------------")
    variants = [{"id": "Isaac-Lift-Cube-Franka-Play-v0", "trainable": False, "play": True},
                {"id": "Isaac-Lift-Cube-Franka-IK-Abs-v0", "trainable": True, "play": False},
                {"id": "Isaac-Lift-Cube-Franka-v0", "trainable": True, "play": False}]
    check("trainable, not Play, joint control over IK",
          _representative(variants)["id"] == "Isaac-Lift-Cube-Franka-v0")


def scenario_bounds_relations_layout():
    print("\n--- Scenario 8: USD/shape bounds, relations, relative layout --------")
    import usd_facts
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # 1. Table USD with a +0.72 m visual arch, a proxy collider top at z=0,
        #    and an authored root transform that Isaac Lab overrides.
        table_usd = tmp / "table.usda"
        stage = Usd.Stage.CreateNew(str(table_usd))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        root = UsdGeom.Xform.Define(stage, "/Table")
        root.AddTranslateOp().Set(Gf.Vec3d(9.0, -4.0, 2.0))
        stage.SetDefaultPrim(root.GetPrim())
        vis = UsdGeom.Cube.Define(stage, "/Table/VisualArch")
        vis.GetSizeAttr().Set(1.0)
        vis.AddScaleOp().Set(Gf.Vec3d(1.6, 1.4, 1.72))
        vis.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.14))   # reaches z = +0.72
        coll = UsdGeom.Cube.Define(stage, "/Table/Collider")
        coll.GetSizeAttr().Set(1.0)
        coll.GetPurposeAttr().Set(UsdGeom.Tokens.proxy)
        coll.AddScaleOp().Set(Gf.Vec3d(0.9, 1.2, 1.0))
        coll.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.5))    # top at z = 0.0
        UsdPhysics.CollisionAPI.Apply(coll.GetPrim())
        stage.GetRootLayer().Save()

        tb = usd_facts.reference_bounds(table_usd)
        check("table USD uses proxy collider, not visual arch, and strips root translate",
              tb["source"] == "collision" and tb["bbox_max_m"] == [0.45, 0.6, 0.0]
              and tb["bbox_min_m"] == [-0.45, -0.6, -1.0], str(tb))

        # 2. DexCube-style USD whose `extent` was pre-multiplied by its scale.
        cube_usd = tmp / "cube.usda"
        cstage = Usd.Stage.CreateNew(str(cube_usd))
        UsdGeom.SetStageMetersPerUnit(cstage, 1.0)
        UsdGeom.SetStageUpAxis(cstage, UsdGeom.Tokens.z)
        croot = UsdGeom.Xform.Define(cstage, "/Cube")
        cstage.SetDefaultPrim(croot.GetPrim())
        ccoll = UsdGeom.Cube.Define(cstage, "/Cube/Coll")
        ccoll.GetSizeAttr().Set(1.0)
        ccoll.AddScaleOp().Set(Gf.Vec3d(0.06, 0.06, 0.06))
        ccoll.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(-0.03, -0.03, -0.03), Gf.Vec3f(0.03, 0.03, 0.03)]))
        UsdPhysics.CollisionAPI.Apply(ccoll.GetPrim())
        cstage.GetRootLayer().Save()

        cb = usd_facts.reference_bounds(cube_usd)
        check("pre-scaled extent hint is not multiplied twice",
              cb["size_m"] == [0.06, 0.06, 0.06] and cb["bbox_min_m"] == [-0.03, -0.03, -0.03], str(cb))

        # 3. Visual-only USD falls back to default/render bounds.
        vis_usd = tmp / "prop.usda"
        vstage = Usd.Stage.CreateNew(str(vis_usd))
        UsdGeom.SetStageMetersPerUnit(vstage, 1.0)
        UsdGeom.SetStageUpAxis(vstage, UsdGeom.Tokens.z)
        vroot = UsdGeom.Xform.Define(vstage, "/Prop")
        vstage.SetDefaultPrim(vroot.GetPrim())
        vcube = UsdGeom.Cube.Define(vstage, "/Prop/Geom")
        vcube.GetSizeAttr().Set(0.2)
        vstage.GetRootLayer().Save()
        vb = usd_facts.reference_bounds(vis_usd)
        check("visual fallback when no collider exists",
              vb["source"] == "visual" and vb["size_m"] == [0.2, 0.2, 0.2], str(vb))

    # 4. Shapes and MultiAssetSpawnerCfg.
    multi = RigidObjectCfg("{ENV_REGEX_NS}/Obj", MultiAssetSpawnerCfg([
        CuboidCfg(size=(0.04, 0.08, 0.10)),
        CapsuleCfg(radius=0.03, height=0.10, axis="X"),
    ]))
    mb = extract.entity_bounds(multi)
    check("multi-shape envelope and size range",
          mb["count"] == 2 and mb["size_m"] == [0.16, 0.08, 0.1]
          and mb["size_range_m"] == [[0.04, 0.06, 0.06], [0.16, 0.08, 0.1]], str(mb))

    # 5. Lift layout: scaled cube on a 90-deg rotated table on ground.
    cfg = lift_cfg()
    cfg.scene.object.spawn = UsdFileCfg("cube.usd", scale=(0.8, 0.8, 0.8))
    cfg.scene.table.init_state = InitialStateCfg(pos=(0.5, 0.0, 0.0), rot=(0.707107, 0.0, 0.0, 0.707107))
    cfg.scene.plane.init_state = InitialStateCfg(pos=(0.0, 0.0, -1.0))
    usds = {
        "panda.usd": {"bbox_min_m": [-0.15, -0.13, 0.0], "bbox_max_m": [0.18, 0.13, 1.1], "source": "collision"},
        "cube.usd": {"bbox_min_m": [-0.03, -0.03, -0.03], "bbox_max_m": [0.03, 0.03, 0.03], "source": "collision"},
        "table.usd": {"bbox_min_m": [-0.45, -0.5, -1.0], "bbox_max_m": [0.45, 0.8, 0.0], "source": "collision"},
    }
    ents = extract.scene_entities(cfg, usd_bounds=usds)
    by_name = {e["name"]: e for e in ents}
    check("spawn scale applied to USD bounds",
          by_name["object"]["bounds"]["size_m"] == [0.048, 0.048, 0.048], str(by_name["object"]["bounds"]))

    reg = extract.regions(cfg, ents)
    rels = {r["subject"]: r for r in extract.relations(cfg, ents, reg)}
    check("object and robot on rotated table; table on ground plane",
          rels["object"]["target"] == "table" and math.isclose(rels["object"]["clearance_m"], 0.031, abs_tol=1e-5)
          and rels["robot"]["target"] == "table" and rels["table"]["target"] == "plane", str(rels))

    lay = extract.relative_layout(cfg, ents, reg, list(rels.values()))
    check("primary support is table, flush with robot base",
          lay["support"] == {"entity": "table", "surface_z_m": 0.0, "surface_from_robot_z_m": 0.0},
          str(lay["support"]))
    check("object placement relative to robot and table",
          lay["entities"]["object"]["from_robot_m"] == [0.5, 0.0, 0.055]
          and lay["entities"]["object"]["support"] == "table"
          and lay["entities"]["object"]["above_support_m"] == 0.055, str(lay["entities"]["object"]))
    check("start region relative to robot and table",
          lay["start"][0]["from_robot_m"] == {"x": [0.4, 0.6], "y": [-0.25, 0.25], "z": [0.055, 0.055]}
          and lay["start"][0]["bottom_above_support_z_m"] == [0.031, 0.031], str(lay["start"]))
    check("goal region height above table surface",
          lay["goals"][0]["support"] == "table" and lay["goals"][0]["above_support_z_m"] == [0.25, 0.5],
          str(lay["goals"]))

    # 6. Floor-standing robot + dynamic __post_init__ entities + absolute reset event (agibot/stack style).
    def randomize_object_pose(env): ...
    floor_cfg = lift_cfg()
    floor_cfg.scene.robot.init_state = InitialStateCfg(pos=(-0.6, 0.0, -1.0))
    floor_cfg.scene.table = RigidObjectCfg(
        "{ENV_REGEX_NS}/Table",
        CuboidCfg(size=(0.8, 1.2, 0.70), rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True)),
        InitialStateCfg(pos=(0.3, 0.0, -0.65)),   # top surface at z = -0.30 (+0.70 above robot base)
    )
    floor_cfg.scene.plane.init_state = InitialStateCfg(pos=(0.0, 0.0, -1.0))
    delattr(floor_cfg.scene, "object")
    # Dynamic attributes assigned outside dataclass fields:
    floor_cfg.scene.cube_1 = RigidObjectCfg("{ENV_REGEX_NS}/C1", CuboidCfg(size=(0.05, 0.05, 0.05)),
                                            InitialStateCfg(pos=(0.0, 0.0, 0.0)))
    floor_cfg.scene.cube_2 = RigidObjectCfg("{ENV_REGEX_NS}/C2", CuboidCfg(size=(0.05, 0.05, 0.05)),
                                            InitialStateCfg(pos=(0.0, 0.0, 0.0)))
    floor_cfg.events = make_group("EventCfg", place_cubes=Term(randomize_object_pose, {
        "pose_range": {"x": (0.2, 0.4), "y": (-0.1, 0.1), "z": (-0.27, -0.27)},
        "asset_cfgs": [SceneEntityCfg("cube_1"), SceneEntityCfg("cube_2")],
    }))
    f_ents = extract.scene_entities(floor_cfg, usd_bounds=usds)
    f_reg = extract.regions(floor_cfg, f_ents)
    f_rels = {r["subject"]: r for r in extract.relations(floor_cfg, f_ents, f_reg)}
    f_lay = extract.relative_layout(floor_cfg, f_ents, f_reg, list(f_rels.values()))
    check("dynamic scene attributes and kinematic table detected",
          {"cube_1", "cube_2"} <= {e["name"] for e in f_ents}
          and f_rels["cube_1"]["target"] == "table" and f_rels["robot"]["target"] == "plane", str(f_rels))
    check("floor robot sees table height +0.70 m above its base and absolute cube start box",
          f_lay["support"] == {"entity": "table", "surface_z_m": -0.3, "surface_from_robot_z_m": 0.7}
          and f_lay["start"][0]["mode"] == "absolute"
          and f_lay["start"][0]["from_robot_m"] == {"x": [0.8, 1.0], "y": [-0.1, 0.1], "z": [0.73, 0.73]}
          and math.isclose(f_lay["start"][0]["bottom_above_support_z_m"][0], 0.005, abs_tol=1e-5),
          str(f_lay))


def main():
    print("=" * 70)
    for name, fn in [("missing", scenario_missing), ("templates", scenario_templates),
                     ("entities", scenario_entities_and_references), ("regions", scenario_regions_terms),
                     ("representative", scenario_representative), ("layout", scenario_bounds_relations_layout)]:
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
