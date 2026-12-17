"""Pull a task family's structure out of a loaded Isaac Lab task config.

    missing = missing_paths(base_cfg)              # what Isaac Lab left to each robot variant
    entities = scene_entities(cfg, missing, usds)  # each scene entity, role and bounds
    refs = entity_references(cfg, entities)        # every use of an entity's names
    reg = regions(cfg, entities)                   # placements, start/goal ranges, joints
    rels = relations(cfg, entities, reg)           # "object on table" support relations
    relative_layout(cfg, entities, reg, rels)      # layout relative to robot and support
    terms(cfg, entities), sim_settings(cfg), budget(agent_cfg)
    slot_fillings(missing, cfg)                    # how one variant set them

Pure Python over config objects: nothing here imports Isaac Lab, and config
types are recognised by class name (ArticulationCfg, SceneEntityCfg, ...), so
the tests can use small dataclasses in place of real configs. scan_tasks.py
runs these inside Isaac Sim on the real ones.

What it records is how Isaac Lab built each task, for fluxa's env builder to
learn from -- it authors its own scenes and never fills these in. Two parts
show how a task depends on its particular assets:
  - its MISSING fields: how Isaac Lab split the task from its robots (lift
    leaves its robot and object open; the open-drawer task its gripper
    settings), and slot_fillings() shows how each robot variant set them
  - its name references: everywhere it names a particular asset's joints,
    bodies or prims. The open-drawer task names its cabinet's
    "drawer_top_joint" in 6 places and "drawer_handle_top" in 2 -- none of
    them MISSING. A term like that needs the joint of whatever is opened.
"""
import dataclasses
import math

_MISSING_TYPE = type(dataclasses.MISSING)
MAX_DEPTH = 12
# InteractiveSceneCfg's own settings, not entities.
SCENE_SETTINGS = {"num_envs", "env_spacing", "lazy_sensor_update", "replicate_physics",
                  "filter_collisions", "clone_in_fabric"}
OBJECT_TYPES = {"ArticulationCfg", "RigidObjectCfg", "RigidObjectCollectionCfg", "DeformableObjectCfg"}
SENSOR_SUFFIXES = ("SensorCfg", "TransformerCfg", "CameraCfg", "RayCasterCfg", "ImuCfg")
# What summarize() keeps of a config object: enough to show how a variant
# filled a slot, without dumping the whole config.
INFORMATIVE = ("asset_name", "joint_names", "body_name", "scale", "use_default_offset",
               "open_command_expr", "close_command_expr", "prim_path", "debug_vis")


def is_missing(value):
    """True for dataclasses.MISSING. Compared by type: Isaac Lab copies config
    defaults when it builds a config, so the object isn't the original sentinel."""
    return isinstance(value, _MISSING_TYPE)


def typename(value):
    return type(value).__name__


def walk(obj, path="", depth=0):
    """Yield (path, value) for obj and everything inside it: dataclass fields
    as `a.b`, dict keys as `a['k']`, sequence items as `a[0]`."""
    yield path, obj
    if depth >= MAX_DEPTH or is_missing(obj):
        return
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            yield from walk(getattr(obj, field.name, None), f"{path}.{field.name}" if path else field.name,
                            depth + 1)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from walk(value, f"{path}[{key!r}]", depth + 1)
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            yield from walk(value, f"{path}[{index}]", depth + 1)


def missing_paths(cfg):
    return [path for path, value in walk(cfg) if is_missing(value)]


def plain(value):
    """A JSON-ready copy: dataclasses become dicts, functions their names,
    non-finite floats None, anything else unknown its type name."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if is_missing(value):
        return "MISSING"
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name, None)) for f in dataclasses.fields(value)}
    if callable(value):
        return func_name(value)
    return typename(value)


def func_name(func):
    return f"{getattr(func, '__module__', '')}.{getattr(func, '__name__', typename(func))}".lstrip(".")


def _terms(group):
    """(name, term) for a manager group's terms: its dataclass-valued fields,
    skipping group settings like enable_corruption and unset terms."""
    if group is None or not dataclasses.is_dataclass(group):
        return []
    return [(f.name, getattr(group, f.name)) for f in dataclasses.fields(group)
            if dataclasses.is_dataclass(getattr(group, f.name, None))]


# ------------------------------------------------------------------ templates

def is_play(cls):
    """Play variants (FrankaCubeLiftEnvCfg_PLAY): the same task set up for
    watching a policy, never a base of their own."""
    return cls.__name__.endswith(("_PLAY", "Play"))   # not "Display"


def template_base(cls):
    """The class a task's variants share: the most-derived class in the
    config's MRO that lives in isaaclab_tasks outside a `config` package and
    isn't a Play variant -- LiftEnvCfg for FrankaCubeLiftEnvCfg, whose module
    is lift.config.franka.joint_pos_env_cfg.

    Some families define their base inside a config package (OpenArm's own
    copy of lift, the ARL drone, Anymal navigation, agibot's place tasks).
    Then the base is the furthest ancestor that still defines the same task --
    the same reward, termination and command configs -- so a Play variant
    joins its trainable one, but agibot's mug task, which subclasses the
    toy-to-box config and swaps in its own terminations, stays a task of its
    own. The first scan (2026-11-18) made a separate template of every such
    variant, Play variants included.

    Outside config packages the class tree alone decides: Isaac Lab's
    authors put a task's base there, and robot configs under it may swap
    whole sections (Spot's own rewards) while staying the same task.

    A task in a folder of its own that borrows another folder's config is a
    task of its own: Digit's loco-manipulation (locomanipulation/tracking)
    subclasses velocity locomotion's Digit config but adds arm-tracking
    commands and rewards. Its base is then found among the classes in its own
    folder, the same way as for a base inside a config package."""
    task_classes = [k for k in cls.__mro__ if k.__module__.startswith("isaaclab_tasks")]
    family = family_of(cls.__module__)
    for klass in task_classes:
        if ".config." not in klass.__module__ and not is_play(klass):
            if family_of(klass.__module__) == family:
                return klass
            break
    own_folder = [k for k in task_classes if family_of(k.__module__) == family]
    chain = [k for k in own_folder if not is_play(k)] or own_folder
    if not chain:
        return cls
    own = task_sections(cls)
    base = chain[0]
    for klass in chain[1:]:
        sections = task_sections(klass)
        if sections is None:          # a mixin that can't be built alone
            continue
        if sections != own:
            break
        base = klass
    return base


TASK_SECTIONS = ("rewards", "terminations", "commands")


def task_sections(cls):
    """The config classes behind what a task is -- its rewards, terminations
    and commands -- or None if the class can't be built on its own."""
    try:
        cfg = cls()
    except Exception:
        return None
    return tuple(type(getattr(cfg, name, None)) for name in TASK_SECTIONS)


def robot_specific(base):
    """The robot a template was written for, when its base lives in a config
    package (OpenArm's own LiftEnvCfg -> "openarm"); None for a generic one."""
    return variant_folder(base.__module__)


def family_of(module):
    """The task folder a module belongs to, config packages included:
    ...manipulation.lift.lift_env_cfg and ...manipulation.lift.config.openarm.joint_pos_env_cfg
    are both manager_based.manipulation.lift."""
    path = module.split(".config.", 1)[0] if ".config." in module else module.rsplit(".", 1)[0]
    parts = path.split(".")
    return ".".join(parts[1:] if parts[0] == "isaaclab_tasks" else parts)


def variant_folder(module):
    """The config package a variant lives in: ...lift.config.franka.joint_pos_env_cfg -> franka."""
    if ".config." not in module:
        return None
    return ".".join(module.split(".config.", 1)[1].split(".")[:-1]) or None


# ------------------------------------------------------------------ structure

def action_assets(cfg):
    """Scene entities the actions drive: the robot(s)."""
    return {getattr(term, "asset_name", None) for _, term in _terms(getattr(cfg, "actions", None))} - {None}


def _role(name, entity, robots):
    kind = typename(entity)
    spawn = typename(getattr(entity, "spawn", None))
    if name in robots:
        return "robot"
    if kind in OBJECT_TYPES:
        return "object"
    if kind.endswith(SENSOR_SUFFIXES):
        return "sensor"
    if "Light" in spawn:
        return "light"
    if spawn == "GroundPlaneCfg":
        return "ground"
    return "fixture"


def _init_state(entity):
    state = getattr(entity, "init_state", None)
    if state is None and isinstance(getattr(entity, "rigid_objects", None), dict) and entity.rigid_objects:
        state = getattr(next(iter(entity.rigid_objects.values())), "init_state", None)
    if state is None:
        return None
    out = {"pos": plain(getattr(state, "pos", None)), "rot": plain(getattr(state, "rot", None))}
    if getattr(state, "joint_pos", None):
        out["joint_pos"] = plain(state.joint_pos)
    return out


def _scene_items(scene):
    """(name, entity_cfg) for every entity on `scene`, including objects added
    dynamically in `__post_init__` (stack's cubes, agibot's mug/toy/box)."""
    if scene is None:
        return []
    names = [f.name for f in dataclasses.fields(scene)] if dataclasses.is_dataclass(scene) else []
    for key in vars(scene):
        if not key.startswith("_") and key not in names:
            names.append(key)
    out = []
    for name in names:
        entity = getattr(scene, name, None)
        if name in SCENE_SETTINGS or entity is None or not dataclasses.is_dataclass(entity):
            continue
        out.append((name, entity))
    return out


def usd_key(usd_path, variants=None):
    """Lookup key for a USD asset under a given variant selection."""
    return (usd_path, tuple(sorted((variants or {}).items())))


def _round6(values):
    return [round(float(v), 6) for v in values]


def _scale3(scale):
    if scale is None or is_missing(scale):
        return None
    if isinstance(scale, (int, float)):
        return [float(scale)] * 3
    return [float(v) for v in scale]


def _apply_scale(lo, hi, scale):
    pairs = [(a * s, b * s) for a, b, s in zip(lo, hi, scale)]
    bmin = _round6([min(p) for p in pairs])
    bmax = _round6([max(p) for p in pairs])
    return {
        "size_m": _round6([b - a for a, b in zip(bmin, bmax)]),
        "bbox_min_m": bmin,
        "bbox_max_m": bmax,
        "scale": _round6(scale),
    }


def _shape_bounds(spawn):
    """Local bounding box of an Isaac Lab procedural shape spawner, or None."""
    kind = typename(spawn)
    scale = _scale3(getattr(spawn, "scale", None)) or [1.0, 1.0, 1.0]
    if kind == "GroundPlaneCfg":
        sz = getattr(spawn, "size", None) or (100.0, 100.0)
        hx, hy = float(sz[0]) / 2.0, float(sz[1]) / 2.0
        out = _apply_scale([-hx, -hy, 0.0], [hx, hy, 0.0], [1.0, 1.0, 1.0])
        out["source"] = "shape"
        return out
    if kind == "CuboidCfg" and not is_missing(getattr(spawn, "size", dataclasses.MISSING)):
        sx, sy, sz = (float(v) for v in spawn.size)
        out = _apply_scale([-sx / 2.0, -sy / 2.0, -sz / 2.0], [sx / 2.0, sy / 2.0, sz / 2.0], scale)
        out["source"] = "shape"
        return out
    if kind == "SphereCfg" and not is_missing(getattr(spawn, "radius", dataclasses.MISSING)):
        r = float(spawn.radius)
        out = _apply_scale([-r, -r, -r], [r, r, r], scale)
        out["source"] = "shape"
        return out
    if kind in ("CylinderCfg", "ConeCfg", "CapsuleCfg"):
        r, h = getattr(spawn, "radius", dataclasses.MISSING), getattr(spawn, "height", dataclasses.MISSING)
        if is_missing(r) or is_missing(h):
            return None
        r, h = float(r), float(h)
        half_len = h / 2.0 + (r if kind == "CapsuleCfg" else 0.0)
        axis = str(getattr(spawn, "axis", "Z") or "Z").upper()
        idx = "XYZ".index(axis) if axis in "XYZ" else 2
        half = [r, r, r]
        half[idx] = half_len
        out = _apply_scale([-v for v in half], half, scale)
        out["source"] = "shape"
        return out
    return None


def _union_bounds(boxes):
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    bmin = _round6([min(b["bbox_min_m"][i] for b in boxes) for i in range(3)])
    bmax = _round6([max(b["bbox_max_m"][i] for b in boxes) for i in range(3)])
    sources = {b["source"] for b in boxes}
    out = {
        "size_m": _round6([b - a for a, b in zip(bmin, bmax)]),
        "bbox_min_m": bmin,
        "bbox_max_m": bmax,
        "scale": boxes[0]["scale"] if len(boxes) == 1 else [1.0, 1.0, 1.0],
        "source": "collision" if "collision" in sources else ("shape" if sources == {"shape"} else "visual"),
    }
    if len(boxes) > 1:
        out["count"] = len(boxes)
        out["size_range_m"] = [
            _round6([min(b["size_m"][i] for b in boxes) for i in range(3)]),
            _round6([max(b["size_m"][i] for b in boxes) for i in range(3)]),
        ]
    return out


def _spawn_bounds(spawn, usd_bounds):
    if spawn is None or is_missing(spawn):
        return None
    shape = _shape_bounds(spawn)
    if shape is not None:
        return shape
    assets_cfg = getattr(spawn, "assets_cfg", None)
    if isinstance(assets_cfg, (list, tuple)) and assets_cfg:
        return _union_bounds([_spawn_bounds(sub, usd_bounds) for sub in assets_cfg])
    usd = getattr(spawn, "usd_path", None)
    if isinstance(usd, str) and usd and usd_bounds:
        variants = getattr(spawn, "variants", None)
        raw = usd_bounds.get(usd_key(usd, variants)) or usd_bounds.get(usd)
        if raw and raw.get("bbox_min_m") is not None and raw.get("bbox_max_m") is not None:
            scale = _scale3(getattr(spawn, "scale", None)) or _scale3(raw.get("root_scale")) or [1.0, 1.0, 1.0]
            out = _apply_scale(raw["bbox_min_m"], raw["bbox_max_m"], scale)
            out["source"] = raw.get("source", "collision")
            return out
    return None


def entity_bounds(entity, usd_bounds=None):
    """Axis-aligned local bounding box of a scene entity config, with its spawn
    scale applied, or None if it has no measurable geometry."""
    if typename(entity) == "TerrainImporterCfg":
        if getattr(entity, "terrain_type", None) == "plane":
            return {"size_m": [100.0, 100.0, 0.0], "bbox_min_m": [-50.0, -50.0, 0.0],
                    "bbox_max_m": [50.0, 50.0, 0.0], "scale": [1.0, 1.0, 1.0], "source": "shape"}
        return None
    if isinstance(getattr(entity, "rigid_objects", None), dict) and entity.rigid_objects:
        return _union_bounds([entity_bounds(sub, usd_bounds) for sub in entity.rigid_objects.values()])
    return _spawn_bounds(getattr(entity, "spawn", None), usd_bounds)


def spawn_usd_targets(cfg):
    """{(usd_path, variants_tuple)} across all non-ground file spawners in `cfg.scene`."""
    targets = set()

    def collect(spawn):
        if spawn is None or is_missing(spawn) or typename(spawn) == "GroundPlaneCfg":
            return
        for sub in getattr(spawn, "assets_cfg", None) or ():
            collect(sub)
        usd = getattr(spawn, "usd_path", None)
        if isinstance(usd, str) and usd:
            variants = getattr(spawn, "variants", None)
            targets.add(usd_key(usd, variants if isinstance(variants, dict) else None))

    for _, entity in _scene_items(getattr(cfg, "scene", None)):
        if isinstance(getattr(entity, "rigid_objects", None), dict):
            for sub in entity.rigid_objects.values():
                collect(getattr(sub, "spawn", None))
        else:
            collect(getattr(entity, "spawn", None))
    return targets


def scene_entities(cfg, missing=(), usd_bounds=None):
    """Each scene entity: its type, role (robot / object / fixture / ground /
    light / sensor), whether it is a slot (MISSING in the base), where and from
    what file the given config spawns it, and its local bounding box."""
    robots = action_assets(cfg)
    entities = []
    for name, entity in _scene_items(getattr(cfg, "scene", None)):
        spawn = getattr(entity, "spawn", None)
        if spawn is None and isinstance(getattr(entity, "rigid_objects", None), dict) and entity.rigid_objects:
            spawn = getattr(next(iter(entity.rigid_objects.values())), "spawn", None)
        kinematic = getattr(getattr(spawn, "rigid_props", None), "kinematic_enabled", None) is True
        row = {
            "name": name,
            "type": typename(entity),
            "role": _role(name, entity, robots),
            "slot": f"scene.{name}" in missing,
            "prim_path": getattr(entity, "prim_path", None),
            "usd_path": getattr(spawn, "usd_path", None),
            "init_state": _init_state(entity),
            "bounds": entity_bounds(entity, usd_bounds),
        }
        if kinematic:
            row["kinematic"] = True
        entities.append(row)
    return entities


def _names(value):
    if value is None or is_missing(value):
        return None
    return [value] if isinstance(value, str) else list(value)


def entity_references(cfg, entities):
    """Every place the config names an entity's joints, bodies or prims:
    SceneEntityCfg params in the managers, action and command terms (their
    asset_name and joint/body names), and sensor frames whose prim paths point
    into another entity (the open-drawer task's handle frame)."""
    refs = []
    for path, value in walk(cfg):
        if path.startswith("scene"):
            continue
        if typename(value) == "SceneEntityCfg":
            refs.append({"where": path, "entity": value.name, "joints": _names(value.joint_names),
                         "bodies": _names(value.body_names), "prims": None})
        elif dataclasses.is_dataclass(value) and isinstance(getattr(value, "asset_name", None), str):
            refs.append({"where": path, "entity": value.asset_name,
                         "joints": _names(getattr(value, "joint_names", None)),
                         "bodies": _names(getattr(value, "body_name", None)), "prims": None})

    prims = {e["name"]: e["prim_path"] for e in entities if e["prim_path"] and e["role"] != "sensor"}
    for sensor in (e for e in entities if e["role"] == "sensor"):
        for path, value in walk(getattr(cfg.scene, sensor["name"]), f"scene.{sensor['name']}"):
            if not (path.endswith("prim_path") and isinstance(value, str)):
                continue
            owner = max((name for name, prefix in prims.items() if value.startswith(prefix + "/")),
                        key=lambda name: len(prims[name]), default=None)
            if owner is not None:
                refs.append({"where": path, "entity": owner, "joints": None, "bodies": None,
                             "prims": [value[len(prims[owner]) + 1:]]})
    return refs


def name_dependencies(refs):
    """refs grouped by entity: the joint, body and prim names the task relies
    on, and where. What has to be remapped when that entity's asset changes."""
    out = {}
    for ref in refs:
        entry = out.setdefault(ref["entity"], {"joints": set(), "bodies": set(), "prims": set(), "where": []})
        for key in ("joints", "bodies", "prims"):
            entry[key].update(ref[key] or [])
        if ref["joints"] or ref["bodies"] or ref["prims"]:
            entry["where"].append(ref["where"])
    return {entity: {k: sorted(v) if isinstance(v, set) else v for k, v in entry.items()}
            for entity, entry in sorted(out.items())}


# Reset events whose `pose_range` is absolute in the env frame (ignoring
# `init_state`), rather than an offset added to `init_state`.
ABSOLUTE_POSE_EVENTS = {"randomize_object_pose", "randomize_rigid_objects_in_focus"}
DEFAULT_ROBOT_POSE_EVENTS = {
    "reset_root_state_uniform",
    "reset_root_state_from_terrain",
    "reset_root_state_with_random_orientation",
}
# Support-surface detection tolerances (metres). Objects in Isaac Lab spawn
# either flush with the tabletop (~-0.003 m) or up to ~11 cm above it to settle.
ON_MIN_CLEARANCE_M = -0.03
ON_MAX_CLEARANCE_M = 0.15
ON_XY_MARGIN_M = 0.05


def _event_entities(func_str, params, entity_names):
    asset = params.get("asset_cfg")
    if typename(asset) == "SceneEntityCfg":
        return [asset.name]
    assets = params.get("asset_cfgs")
    if isinstance(assets, (list, tuple)):
        names = [a.name for a in assets if typename(a) == "SceneEntityCfg"]
        if names:
            return names
    short = func_str.rsplit(".", 1)[-1]
    if short in DEFAULT_ROBOT_POSE_EVENTS and "robot" in entity_names and params.get("pose_range"):
        return ["robot"]
    return []


def regions(cfg, entities):
    """Where things are and may be, as the config gives them:
      placements      each robot, object and fixture's init_state (env frame)
      start           reset events with *_range params: how far each asset's
                      start varies (offset from init_state, or absolute)
      goals           commands with ranges: where targets are sampled, in the
                      frame of the command's asset (the robot's base)
      initial_joints  articulated entities' starting joint positions"""
    entity_names = {e["name"] for e in entities}
    placements = {e["name"]: e["init_state"] for e in entities
                  if e["role"] in ("robot", "object", "fixture") and e["init_state"]}
    start = []
    for name, term in _terms(getattr(cfg, "events", None)):
        params = getattr(term, "params", None) or {}
        ranges = {k: plain(v) for k, v in params.items() if k.endswith("_range") and v}
        if getattr(term, "mode", None) != "reset" or not ranges:
            continue
        fn = func_name(term.func)
        targets = _event_entities(fn, params, entity_names)
        entry = {"event": name, "func": fn, "entity": targets[0] if len(targets) == 1 else None, "ranges": ranges}
        if len(targets) > 1:
            entry["entities"] = targets
        start.append(entry)
    goals = []
    for name, term in _terms(getattr(cfg, "commands", None)):
        if getattr(term, "ranges", None) is None:
            continue
        goals.append({"command": name, "type": typename(term), "frame": getattr(term, "asset_name", None),
                      "body": plain(getattr(term, "body_name", None)), "ranges": plain(term.ranges),
                      "resample_s": plain(getattr(term, "resampling_time_range", None))})
    initial_joints = {e["name"]: e["init_state"]["joint_pos"] for e in entities
                      if e["init_state"] and e["init_state"].get("joint_pos")}
    return {"placements": placements, "start": start, "goals": goals, "initial_joints": initial_joints}


# ---------------------------------------------------- relations & layout

def _norm_quat(quat):
    """Unit quaternion (w, x, y, z); defaults to identity."""
    if not quat or len(quat) != 4 or any(v is None for v in quat):
        return (1.0, 0.0, 0.0, 0.0)
    w, x, y, z = (float(v) for v in quat)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n) if n > 1e-9 else (1.0, 0.0, 0.0, 0.0)


def _quat_conj(quat):
    w, x, y, z = _norm_quat(quat)
    return (w, -x, -y, -z)


def _quat_rotate(quat, vec):
    w, x, y, z = _norm_quat(quat)
    vx, vy, vz = (float(c) for c in vec)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    ]


def _quat_from_euler_xyz(roll, pitch, yaw):
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _pair(rng):
    """(lo, hi) from a [lo, hi] range (tolerating typos like [-1.0, 1, 0])."""
    if not isinstance(rng, (list, tuple)) or len(rng) < 2:
        return (0.0, 0.0)
    a, b = float(rng[0]), float(rng[1])
    return (min(a, b), max(a, b))


def _world_aabb(bounds, pos, rot):
    """Env-frame (min_xyz, max_xyz) of `bounds` placed at `(pos, rot)`."""
    lo, hi = bounds["bbox_min_m"], bounds["bbox_max_m"]
    px, py, pz = (float(c) for c in (pos or (0.0, 0.0, 0.0)))
    corners = [
        _quat_rotate(rot, (x, y, z))
        for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])
    ]
    return (
        [min(c[0] for c in corners) + px, min(c[1] for c in corners) + py, min(c[2] for c in corners) + pz],
        [max(c[0] for c in corners) + px, max(c[1] for c in corners) + py, max(c[2] for c in corners) + pz],
    )


def _pose_resets(reg):
    """{entity_name: (mode, pose_range, event_name)} from `regions()['start']`."""
    out = {}
    for entry in (reg or {}).get("start") or []:
        pose_range = (entry.get("ranges") or {}).get("pose_range")
        if not isinstance(pose_range, dict) or not pose_range:
            continue
        short = (entry.get("func") or "").rsplit(".", 1)[-1]
        mode = "absolute" if short in ABSOLUTE_POSE_EVENTS else "offset"
        names = entry.get("entities") or ([entry["entity"]] if entry.get("entity") else [])
        for name in names:
            out[name] = (mode, pose_range, entry["event"])
    return out


def _nominal_pose(entity, pose_reset):
    """(pos, rot, low_pos_z) at episode start: `init_state`, overridden when an
    absolute reset event places the asset, with `low_pos_z` at the bottom of
    its start z-range."""
    init = entity.get("init_state") or {}
    pos = list(init.get("pos") or [0.0, 0.0, 0.0])
    rot = _norm_quat(init.get("rot"))
    low_z = float(pos[2])
    if pose_reset is not None:
        mode, pr, _ = pose_reset
        rx, ry, rz = _pair(pr.get("x")), _pair(pr.get("y")), _pair(pr.get("z"))
        if mode == "absolute":
            pos = [(rx[0] + rx[1]) * 0.5, (ry[0] + ry[1]) * 0.5, (rz[0] + rz[1]) * 0.5]
            low_z = rz[0]
            rr, rp, ryaw = _pair(pr.get("roll")), _pair(pr.get("pitch")), _pair(pr.get("yaw"))
            rot = _quat_from_euler_xyz((rr[0] + rr[1]) * 0.5, (rp[0] + rp[1]) * 0.5, (ryaw[0] + ryaw[1]) * 0.5)
        else:
            low_z = float(pos[2]) + rz[0]
    return [float(c) for c in pos], rot, low_z


def _is_support(entity):
    return bool(entity.get("bounds")) and (
        entity["role"] in ("fixture", "ground") or entity.get("kinematic") is True
    )


def relations(cfg, entities, reg=None):
    """Support relations (`{"subject", "relation": "on", "target", "clearance_m"}`)
    inferred from asset bounds and episode-start poses."""
    reg = reg if reg is not None else regions(cfg, entities)
    resets = _pose_resets(reg)
    supports = []
    for ent in entities:
        if not _is_support(ent):
            continue
        pos, rot, _ = _nominal_pose(ent, resets.get(ent["name"]))
        wmin, wmax = _world_aabb(ent["bounds"], pos, rot)
        supports.append((ent, wmin, wmax))

    out = []
    for subj in entities:
        if subj["role"] not in ("robot", "object", "fixture") or not subj.get("bounds"):
            continue
        pos, rot, low_z = _nominal_pose(subj, resets.get(subj["name"]))
        smin, smax = _world_aabb(subj["bounds"], [pos[0], pos[1], low_z], rot)
        candidates = []
        for sup, tmin, tmax in supports:
            if sup["name"] == subj["name"]:
                continue
            surface_z = tmax[2]
            if smax[2] <= surface_z:
                continue
            if sup["role"] != "ground":
                if not (tmin[0] - ON_XY_MARGIN_M <= pos[0] <= tmax[0] + ON_XY_MARGIN_M
                        and tmin[1] - ON_XY_MARGIN_M <= pos[1] <= tmax[1] + ON_XY_MARGIN_M):
                    continue
            clearance = round(smin[2] - surface_z, 6)
            if ON_MIN_CLEARANCE_M <= clearance <= ON_MAX_CLEARANCE_M:
                candidates.append((surface_z, sup["role"] != "ground", sup["name"], clearance))
        if candidates:
            _, _, target_name, clearance = max(candidates)
            out.append({
                "subject": subj["name"],
                "relation": "on",
                "target": target_name,
                "clearance_m": clearance,
            })
    return out


def _box_in_robot_frame(box, robot_pos, robot_inv_rot):
    rx, ry, rz = box["x"], box["y"], box["z"]
    corners = [
        _quat_rotate(robot_inv_rot, (x - robot_pos[0], y - robot_pos[1], z - robot_pos[2]))
        for x in rx for y in ry for z in rz
    ]
    return {
        axis: _round6([min(c[i] for c in corners), max(c[i] for c in corners)])
        for i, axis in enumerate(("x", "y", "z"))
    }


def _primary_support(by_name, on_map, support_aabbs):
    """The task's main workspace surface: non-ground surface supporting objects
    first, else a `table` fixture, else a non-ground surface supporting the
    robot, else ground if an object rests on it."""
    obj_non_ground = [t for s, (t, _) in on_map.items()
                      if by_name[s]["role"] == "object" and by_name[t]["role"] != "ground"]
    if obj_non_ground:
        return max(set(obj_non_ground), key=lambda n: (obj_non_ground.count(n), n))
    if "table" in support_aabbs and by_name["table"]["role"] != "ground":
        return "table"
    robot_sup = [t for s, (t, _) in on_map.items()
                 if by_name[s]["role"] == "robot" and by_name[t]["role"] != "ground"]
    if robot_sup:
        return robot_sup[0]
    obj_ground = [t for s, (t, _) in on_map.items() if by_name[s]["role"] == "object"]
    return obj_ground[0] if obj_ground else None


def relative_layout(cfg, entities, reg=None, rels=None):
    """Positions, start regions and goal regions relative to the primary robot
    base and the support surface, so an example carries over to another robot
    or table height."""
    reg = reg if reg is not None else regions(cfg, entities)
    rels = rels if rels is not None else relations(cfg, entities, reg)
    by_name = {e["name"]: e for e in entities}
    resets = _pose_resets(reg)
    on_map = {r["subject"]: (r["target"], r["clearance_m"]) for r in rels if r["relation"] == "on"}

    robot = next((e for e in entities if e["role"] == "robot"), None)
    robot_pos, robot_rot = ([0.0, 0.0, 0.0], (1.0, 0.0, 0.0, 0.0))
    if robot is not None:
        robot_pos, robot_rot, _ = _nominal_pose(robot, resets.get(robot["name"]))
    robot_inv = _quat_conj(robot_rot)

    support_aabbs = {}
    for ent in entities:
        if _is_support(ent):
            spos, srot, _ = _nominal_pose(ent, resets.get(ent["name"]))
            support_aabbs[ent["name"]] = _world_aabb(ent["bounds"], spos, srot)

    primary = _primary_support(by_name, on_map, support_aabbs)
    support_info = None
    if primary is not None:
        surface_z = support_aabbs[primary][1][2]
        support_info = {
            "entity": primary,
            "surface_z_m": round(surface_z, 6),
            "surface_from_robot_z_m": round(surface_z - robot_pos[2], 6) if robot is not None else None,
        }

    placed = {}
    for ent in entities:
        if ent["role"] not in ("robot", "object", "fixture"):
            continue
        if ent["init_state"] is None and ent["name"] not in resets:
            continue
        pos, rot, _ = _nominal_pose(ent, resets.get(ent["name"]))
        entry = {
            "pos_m": _round6(pos),
            "from_robot_m": _round6(_quat_rotate(robot_inv, [pos[i] - robot_pos[i] for i in range(3)]))
            if robot is not None else None,
        }
        if ent["name"] in on_map:
            sup_name, clearance = on_map[ent["name"]]
            smin, smax = support_aabbs[sup_name]
            entry["support"] = sup_name
            entry["above_support_m"] = round(pos[2] - smax[2], 6)
            entry["clearance_m"] = clearance
            if by_name[sup_name]["role"] != "ground":
                entry["xy_on_support_m"] = _round6([
                    pos[0] - (smin[0] + smax[0]) * 0.5,
                    pos[1] - (smin[1] + smax[1]) * 0.5,
                ])
        placed[ent["name"]] = entry

    starts = []
    for name, (mode, pr, event_name) in resets.items():
        ent = by_name.get(name)
        if ent is None:
            continue
        init_pos = (ent.get("init_state") or {}).get("pos") or [0.0, 0.0, 0.0]
        base = [0.0, 0.0, 0.0] if mode == "absolute" else [float(c) for c in init_pos]
        env_box = {
            axis: _round6([base[i] + _pair(pr.get(axis))[0], base[i] + _pair(pr.get(axis))[1]])
            for i, axis in enumerate(("x", "y", "z"))
        }
        s_row = {
            "event": event_name,
            "entity": name,
            "mode": mode,
            "env_m": env_box,
            "from_robot_m": _box_in_robot_frame(env_box, robot_pos, robot_inv) if robot is not None else None,
        }
        sup_name = on_map.get(name, (None,))[0] or (
            primary if ent["role"] == "object" and not ent.get("kinematic") else None
        )
        if sup_name and sup_name != name and sup_name in support_aabbs:
            sup_z = support_aabbs[sup_name][1][2]
            s_row["support"] = sup_name
            s_row["above_support_z_m"] = _round6([env_box["z"][0] - sup_z, env_box["z"][1] - sup_z])
            if ent.get("bounds"):
                _, rot, _ = _nominal_pose(ent, resets.get(name))
                rmin, _ = _world_aabb(ent["bounds"], [0.0, 0.0, 0.0], rot)
                s_row["bottom_above_support_z_m"] = _round6([
                    env_box["z"][0] + rmin[2] - sup_z,
                    env_box["z"][1] + rmin[2] - sup_z,
                ])
        starts.append(s_row)

    goals = []
    for goal in reg.get("goals") or []:
        gr = goal.get("ranges") or {}
        if not all(k in gr and gr[k] is not None for k in ("pos_x", "pos_y", "pos_z")):
            continue
        frame_box = {
            axis: _round6(_pair(gr[f"pos_{axis}"]))
            for axis in ("x", "y", "z")
        }
        g_row = {
            "command": goal["command"],
            "frame": goal.get("frame"),
            "from_robot_m": frame_box if (robot and goal.get("frame") == robot["name"]) else None,
        }
        if support_info is not None and robot is not None and goal.get("frame") == robot["name"]:
            sup_z = support_info["surface_z_m"]
            corners = [
                _quat_rotate(robot_rot, (x, y, z))[2] + robot_pos[2]
                for x in frame_box["x"] for y in frame_box["y"] for z in frame_box["z"]
            ]
            g_row["support"] = support_info["entity"]
            g_row["above_support_z_m"] = _round6([min(corners) - sup_z, max(corners) - sup_z])
        goals.append(g_row)

    return {
        "robot": {"entity": robot["name"], "pos_m": _round6(robot_pos), "rot": _round6(robot_rot)}
        if robot is not None else None,
        "support": support_info,
        "entities": placed,
        "start": starts,
        "goals": goals,
    }


def param_value(value, roles):
    """A term parameter, JSON-ready. A SceneEntityCfg becomes the entity it
    points at and the names it picks -- {entity, role, joints, bodies} --
    rather than all its fields; roles maps entity names to scene_entities()'s
    roles."""
    if typename(value) == "SceneEntityCfg":
        return {"entity": value.name, "role": roles.get(value.name),
                "joints": _names(getattr(value, "joint_names", None)),
                "bodies": _names(getattr(value, "body_names", None))}
    if isinstance(value, dict):
        return {str(k): param_value(v, roles) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [param_value(v, roles) for v in value]
    return plain(value)


# Per manager, the term settings worth keeping beyond func and params (only
# those a term sets). Observation noise, clip and scale are how a task
# corrupts and normalizes what the policy sees.
TERM_EXTRAS = {
    "rewards": ("weight",),
    "terminations": ("time_out",),
    "events": ("mode", "interval_range_s"),
    "observations": ("noise", "clip", "scale", "history_length"),
    "curriculum": (),
}


def _term(term, roles, extras):
    out = {"func": func_name(term.func), "params": param_value(getattr(term, "params", None) or {}, roles)}
    for attr in extras:
        value = getattr(term, attr, None)
        if value is not None and not (attr == "history_length" and value == 0):   # 0: Isaac Lab's default, none
            out[attr] = param_value(value, roles)
    return out


def _settings(cfg, roles):
    """An action or command config's settings: its type and fields, without
    its class and its debug-drawing markers (large nested spawn configs)."""
    out = {"type": typename(cfg)}
    for f in dataclasses.fields(cfg):
        value = getattr(cfg, f.name, None)
        if f.name == "class_type" or "visualizer" in f.name or typename(value) == "VisualizationMarkersCfg":
            continue
        out[f.name] = param_value(value, roles)
    return out


def terms(cfg, entities=()):
    """The task's makeup by manager: what it rewards (and how much), when it
    ends, what the policy observes, what it randomizes and when, what it
    commands, how it acts. Each term keeps its function and the params the
    config passes -- `object_is_lifted` with minimal_height 0.04 -- with
    entity params resolved to {entity, role, joints, bodies}. Params a
    function takes by default aren't in its params, so they aren't here.

    entities: scene_entities(cfg), for the roles. Without it roles are None."""
    roles = {e["name"]: e["role"] for e in entities}
    out = {manager: {n: _term(t, roles, extras) for n, t in _terms(getattr(cfg, manager, None))}
           for manager, extras in TERM_EXTRAS.items() if manager != "observations"}
    out["observations"] = {group: {n: _term(t, roles, TERM_EXTRAS["observations"]) for n, t in _terms(terms_)}
                           for group, terms_ in _terms(getattr(cfg, "observations", None))}
    out["commands"] = {n: _settings(t, roles) for n, t in _terms(getattr(cfg, "commands", None))}
    out["actions"] = {n: _settings(t, roles) for n, t in _terms(getattr(cfg, "actions", None))}
    return out


def sim_settings(cfg):
    sim, scene = getattr(cfg, "sim", None), getattr(cfg, "scene", None)
    return {"dt": plain(getattr(sim, "dt", None)), "decimation": getattr(cfg, "decimation", None),
            "episode_length_s": plain(getattr(cfg, "episode_length_s", None)),
            "num_envs": getattr(scene, "num_envs", None), "env_spacing": plain(getattr(scene, "env_spacing", None))}


def budget(agent_cfg):
    """The training budget a task's RSL-RL config sets, or None without one."""
    if agent_cfg is None:
        return None
    return {k: plain(getattr(agent_cfg, k, None)) for k in ("max_iterations", "num_steps_per_env", "experiment_name")}


def summarize(value):
    """A compact view of how a slot was filled: type, file, and the fields
    that identify it (asset, joints, body, gripper open/close, frames)."""
    if not (dataclasses.is_dataclass(value) and not isinstance(value, type)):
        return plain(value)
    out = {"type": typename(value)}
    usd = getattr(getattr(value, "spawn", None), "usd_path", None)
    if usd:
        out["usd_path"] = usd
    for attr in INFORMATIVE:
        if getattr(value, attr, None) is not None:
            out[attr] = plain(getattr(value, attr))
    frames = getattr(value, "target_frames", None)
    if frames:
        out["target_frames"] = [{"name": getattr(f, "name", None), "prim_path": getattr(f, "prim_path", None)}
                                for f in frames]
    state = _init_state(value)
    if state and state.get("joint_pos"):
        out["joint_pos"] = state["joint_pos"]
    return out


def slot_fillings(missing, cfg):
    """{MISSING path: how this config set it}: how one robot variant completed
    its template's base config -- a record of how Isaac Lab split task from
    robot, not slots for fluxa to fill."""
    values = dict(walk(cfg))
    return {path: summarize(values.get(path)) for path in missing}
