"""Direct Isaac Lab tasks as examples (outputs/direct.jsonl).

    rows = build_direct_rows(entries, usd_bounds)

Direct tasks implement their MDP in Python methods on a `DirectRLEnv` or
`DirectMARLEnv` subclass (`_get_rewards`, `_get_observations`, `_get_dones`,
`_reset_idx`, `_apply_action`, `_setup_scene`) rather than manager configs, and
put scene assets, scalar reward weights and part names directly on the env
config (or a nested sub-task config in Factory, Forge and AutoMate) or inside
`__init__` / `_setup_scene`.

Pure Python over config objects and classes: nothing here imports Isaac Lab or
gymnasium, so `tests/test_direct_tasks.py` runs on small stand-in classes.
"""
import ast
import dataclasses
import inspect
import re
import textwrap

import extract

DIRECT_BASES = {"DirectRLEnv", "DirectMARLEnv", "ManagerBasedEnv"}
SKIP_CFG_ENTITIES = {"InteractiveSceneCfg", "SimulationCfg", "ViewerCfg", "EventCfg",
                     "VisualizationMarkersCfg", "XrCfg"}
REWARD_SCALE_WORDS = ("rew_", "reward", "weight", "bonus", "penalty", "cost",
                      "keypoint", "threshold", "tolerance", "fall_dist", "termination_height")
RANDOMIZATION_WORDS = ("noise", "rand", "initial_", "_range")
HOOK_METHODS = (
    ("reward", "_get_rewards"),
    ("observation", "_get_observations"),
    ("termination", "_get_dones"),
    ("reset", "_reset_idx"),
    ("action", "_apply_action"),
    ("scene", "_setup_scene"),
)
SOURCE_LIMIT = 12000
HELPER_SKIP = {"_log_forge_metrics", "_init_eval_logging", "_set_debug_vis_impl", "_debug_vis_callback"}


def _task_subcfg(cfg):
    """Nested sub-task config used by Factory/Forge (`cfg.task`) and AutoMate
    (`cfg.tasks[cfg.task_name]`), or None."""
    task = getattr(cfg, "task", None)
    if dataclasses.is_dataclass(task) and not isinstance(task, type):
        return task
    tasks = getattr(cfg, "tasks", None)
    name = getattr(cfg, "task_name", None)
    if isinstance(tasks, dict) and name in tasks and dataclasses.is_dataclass(tasks[name]):
        return tasks[name]
    return None


def _cfg_items(obj):
    if obj is None or not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        return []
    names = [f.name for f in dataclasses.fields(obj)]
    for k in vars(obj):
        if not k.startswith("_") and k not in names:
            names.append(k)
    return [(n, getattr(obj, n, None)) for n in names]


def _is_entity_cfg(value):
    if value is None or extract.is_missing(value) or not dataclasses.is_dataclass(value) or isinstance(value, type):
        return False
    kind = extract.typename(value)
    if kind in SKIP_CFG_ENTITIES:
        return False
    if kind in extract.OBJECT_TYPES or kind.endswith(extract.SENSOR_SUFFIXES) or kind == "TerrainImporterCfg":
        return True
    return kind == "AssetBaseCfg" or getattr(value, "prim_path", None) is not None


def _clean_entity_name(field_name):
    return field_name[:-4] if field_name.endswith("_cfg") and field_name != "cfg" else field_name


def _direct_role(name, entity, articulation_names):
    kind = extract.typename(entity)
    spawn = extract.typename(getattr(entity, "spawn", None))
    low = name.lower()
    if "robot" in low or "hand" in low or (kind == "ArticulationCfg" and articulation_names == {name}):
        return "robot"
    if kind in extract.OBJECT_TYPES:
        return "object"
    if kind.endswith(extract.SENSOR_SUFFIXES):
        return "sensor"
    if "Light" in spawn:
        return "light"
    if spawn == "GroundPlaneCfg":
        return "ground"
    return "fixture"


def _eval_str_expr(node, globs):
    """Evaluate a simple string literal or f-string (`f'{ISAAC_NUCLEUS_DIR}/...'`)
    using module globals when available."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            elif isinstance(val, ast.FormattedValue) and isinstance(val.value, ast.Name):
                resolved = globs.get(val.value.id)
                if not isinstance(resolved, str):
                    return None
                parts.append(resolved)
            else:
                return None
        return "".join(parts)
    return None


def _const_tuple(node):
    if isinstance(node, (ast.Tuple, ast.List)):
        vals = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, (int, float)):
                vals.append(float(elt.value))
            elif isinstance(elt, ast.UnaryOp) and isinstance(elt.op, ast.USub) and isinstance(elt.operand, ast.Constant):
                vals.append(-float(elt.operand.value))
            else:
                return None
        return vals
    return None


def _scene_code_spawns(env_cls):
    """Extra static assets (`table`, `ground`) spawned directly inside
    `_setup_scene` rather than declared on `cfg` (Factory, Forge, AutoMate,
    InHandManipulationEnv)."""
    if env_cls is None:
        return []
    method = next(
        (klass.__dict__["_setup_scene"] for klass in env_cls.__mro__
         if "_setup_scene" in klass.__dict__ and klass.__name__ not in DIRECT_BASES),
        None,
    )
    if method is None:
        return []
    try:
        src = textwrap.dedent(inspect.getsource(method))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return []
    globs = getattr(method, "__globals__", {}) or {}
    local_usds = {}
    spawns = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Call) and ast.unparse(node.value.func).endswith("UsdFileCfg"):
                for kw in node.value.keywords:
                    if kw.arg == "usd_path":
                        usd = _eval_str_expr(kw.value, globs)
                        if usd:
                            local_usds[node.targets[0].id] = usd
        elif isinstance(node, ast.Call):
            fn = ast.unparse(node.func)
            if fn.endswith("spawn_ground_plane"):
                prim_path = "/World/ground"
                pos = [0.0, 0.0, 0.0]
                for kw in node.keywords:
                    if kw.arg == "prim_path":
                        prim_path = _eval_str_expr(kw.value, globs) or prim_path
                    elif kw.arg == "translation":
                        pos = _const_tuple(kw.value) or pos
                spawns.append({
                    "name": "ground", "type": "AssetBaseCfg", "role": "ground",
                    "prim_path": prim_path, "usd_path": None,
                    "init_state": {"pos": pos, "rot": [1.0, 0.0, 0.0, 0.0]},
                    "bounds": {"size_m": [100.0, 100.0, 0.0], "bbox_min_m": [-50.0, -50.0, 0.0],
                               "bbox_max_m": [50.0, 50.0, 0.0], "scale": [1.0, 1.0, 1.0], "source": "shape"},
                    "from_code": True,
                })
            elif fn.endswith(".func") and node.args:
                prim_path = _eval_str_expr(node.args[0], globs)
                cfg_var = node.args[1].id if len(node.args) > 1 and isinstance(node.args[1], ast.Name) else None
                usd = local_usds.get(cfg_var)
                if prim_path and usd and "Light" not in prim_path:
                    pos, rot = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
                    for kw in node.keywords:
                        if kw.arg == "translation":
                            pos = _const_tuple(kw.value) or pos
                        elif kw.arg == "orientation":
                            rot = _const_tuple(kw.value) or rot
                    name = prim_path.rsplit("/", 1)[-1].lower()
                    spawns.append({
                        "name": name, "type": "AssetBaseCfg", "role": "fixture",
                        "prim_path": prim_path, "usd_path": usd,
                        "init_state": {"pos": pos, "rot": rot},
                        "bounds": None, "from_code": True,
                    })
    return spawns


def _raw_cfg_entities(cfg):
    found = {}
    for _, val in _cfg_items(getattr(cfg, "scene", None)):
        if _is_entity_cfg(val):
            found[""] = val  # overwritten below with real names
    found.clear()
    for name, val in _cfg_items(getattr(cfg, "scene", None)):
        if name not in extract.SCENE_SETTINGS and _is_entity_cfg(val):
            found[_clean_entity_name(name)] = val
    for name, val in _cfg_items(cfg):
        if name != "scene" and _is_entity_cfg(val):
            found.setdefault(_clean_entity_name(name), val)
    sub = _task_subcfg(cfg)
    for name, val in _cfg_items(sub):
        if _is_entity_cfg(val):
            found.setdefault(_clean_entity_name(name), val)
    return found


def direct_usd_targets(cfg, env_cls=None):
    """{(usd_path, variants_tuple)} across a direct task's config and `_setup_scene`."""
    targets = set()
    for ent in _raw_cfg_entities(cfg).values():
        spawn = getattr(ent, "spawn", None)
        if spawn is not None and extract.typename(spawn) != "GroundPlaneCfg":
            usd = getattr(spawn, "usd_path", None)
            variants = getattr(spawn, "variants", None)
            if isinstance(usd, str) and usd:
                targets.add(extract.usd_key(usd, variants if isinstance(variants, dict) else None))
    for item in _scene_code_spawns(env_cls):
        if item.get("usd_path"):
            targets.add(extract.usd_key(item["usd_path"], None))
    return targets


def direct_entities(cfg, env_cls=None, usd_bounds=None):
    """Scene entities of a direct task, from `cfg`, `cfg.task` / `cfg.tasks`,
    and `_setup_scene` code."""
    raw = _raw_cfg_entities(cfg)
    articulation_names = {n for n, e in raw.items() if extract.typename(e) == "ArticulationCfg"}
    out = []
    seen_roles = set()
    for name, ent in raw.items():
        spawn = getattr(ent, "spawn", None)
        kinematic = getattr(getattr(spawn, "rigid_props", None), "kinematic_enabled", None) is True
        role = _direct_role(name, ent, articulation_names)
        seen_roles.add(role)
        row = {
            "name": name,
            "type": extract.typename(ent),
            "role": role,
            "prim_path": getattr(ent, "prim_path", None),
            "usd_path": getattr(spawn, "usd_path", None),
            "init_state": extract._init_state(ent),
            "bounds": extract.entity_bounds(ent, usd_bounds),
        }
        if kinematic:
            row["kinematic"] = True
        out.append(row)

    existing = {e["name"] for e in out}
    has_ground = any(e["role"] == "ground" or e["type"] == "TerrainImporterCfg" for e in out)
    for extra in _scene_code_spawns(env_cls):
        if extra["role"] == "ground" and has_ground:
            continue
        if extra["name"] in existing:
            continue
        if extra.get("usd_path") and usd_bounds:
            raw_b = usd_bounds.get(extract.usd_key(extra["usd_path"], None)) or usd_bounds.get(extra["usd_path"])
            if raw_b:
                scale = extract._scale3(raw_b.get("root_scale")) or [1.0, 1.0, 1.0]
                b = extract._apply_scale(raw_b["bbox_min_m"], raw_b["bbox_max_m"], scale)
                b["source"] = raw_b.get("source", "collision")
                extra = {**extra, "bounds": b}
        out.append(extra)
        existing.add(extra["name"])
    return out


# ------------------------------------------------------- spaces, sim, scales

def space_spec(value):
    """JSON-ready action / observation / state space descriptor."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return extract.plain(value)
    if isinstance(value, (list, tuple)):
        return [space_spec(v) for v in value]
    if isinstance(value, dict):
        return {str(k): space_spec(v) for k, v in value.items()}
    # gymnasium.spaces.Space duck-typing (Box, Discrete, MultiDiscrete, Dict, Tuple)
    tname = extract.typename(value)
    if hasattr(value, "spaces"):
        sub = value.spaces
        return {"type": tname, "spaces": space_spec(dict(sub) if isinstance(sub, dict) else list(sub))}
    if hasattr(value, "nvec"):
        return {"type": tname, "nvec": [int(x) for x in value.nvec]}
    if hasattr(value, "n") and not hasattr(value, "shape"):
        return {"type": tname, "n": int(value.n)}
    if hasattr(value, "shape") and value.shape is not None:
        return {"type": tname, "shape": [int(x) for x in value.shape]}
    return extract.plain(value)


def spaces(cfg):
    """Action, observation and state space sizes/shapes (and component order
    lists when a task defines `obs_order` / `state_order`)."""
    action = getattr(cfg, "action_space", None)
    if action is None:
        action = getattr(cfg, "action_spaces", None)
    obs = getattr(cfg, "observation_space", None)
    if obs is None:
        obs = getattr(cfg, "observation_spaces", None)
    state = getattr(cfg, "state_space", None)
    out = {
        "action": space_spec(action),
        "observation": space_spec(obs),
        "state": space_spec(state) if state not in (None, 0, -1) else None,
    }
    if getattr(cfg, "obs_order", None):
        out["obs_order"] = extract.plain(cfg.obs_order)
    if getattr(cfg, "state_order", None):
        out["state_order"] = extract.plain(cfg.state_order)
    if getattr(cfg, "possible_agents", None):
        out["agents"] = extract.plain(cfg.possible_agents)
    return out


def _is_scalar_or_num_list(val):
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float)):
        return True
    if isinstance(val, (list, tuple)) and val and len(val) <= 8:
        return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)
    return False


def reward_scales(cfg):
    """Reward weights, bonuses, penalties and success/termination thresholds
    defined on `cfg` or its active sub-task config."""
    scales = {}
    for prefix, source in (("", cfg), ("task.", _task_subcfg(cfg))):
        for name, val in _cfg_items(source):
            low = name.lower()
            if any(w in low for w in REWARD_SCALE_WORDS) and _is_scalar_or_num_list(val):
                scales[f"{prefix}{name}" if prefix and name in scales else name] = extract.plain(val)
    return scales


def events_and_randomization(cfg, entities):
    """Manager-style `EventTermCfg`s on `cfg.events` (AnymalC, Forge) plus
    direct noise/randomization fields on `cfg` (`obs_rand`, `reset_*_noise`)."""
    roles = {e["name"]: e["role"] for e in entities}
    ev_group = getattr(cfg, "events", None)
    events = {
        name: extract._term(term, roles, extract.TERM_EXTRAS["events"])
        for name, term in extract._terms(ev_group)
    }
    rand = {}
    for prefix, source in (("", cfg), ("task.", _task_subcfg(cfg))):
        for name, val in _cfg_items(source):
            if name in ("events", "observation_noise_model", "action_noise_model") or val is None:
                continue
            low = name.lower()
            if name == "obs_rand" and dataclasses.is_dataclass(val):
                rand["obs_rand"] = extract.plain(val)
            elif any(w in low for w in RANDOMIZATION_WORDS) and (
                _is_scalar_or_num_list(val) or isinstance(val, dict)
            ):
                rand[f"{prefix}{name}" if prefix and name in rand else name] = extract.plain(val)
    return events, rand


def sim_info(cfg):
    out = extract.sim_settings(cfg)
    sub = _task_subcfg(cfg)
    if sub is not None and getattr(sub, "duration_s", None) is not None:
        out["task_duration_s"] = extract.plain(sub.duration_s)
    physx = getattr(getattr(cfg, "sim", None), "physx", None)
    if physx is not None:
        pos_it = getattr(physx, "max_position_iteration_count", None)
        if pos_it is not None and pos_it != 4:
            out["max_position_iteration_count"] = int(pos_it)
    return out


def direct_budget(rsl_cfg, other_agent_cfgs=None):
    """RSL-RL budget when available, else rl_games / skrl iteration budget."""
    if rsl_cfg is not None:
        b = extract.budget(rsl_cfg)
        b["library"] = "rsl_rl"
        return b
    for lib, cfg in sorted((other_agent_cfgs or {}).items()):
        if isinstance(cfg, dict):
            params = (cfg.get("params") or {}).get("config") or cfg.get("agent") or {}
            epochs = params.get("max_epochs") or (cfg.get("trainer") or {}).get("timesteps")
            horizon = params.get("horizon_length") or params.get("rollouts")
            if epochs is not None:
                return {"library": lib, "max_iterations": extract.plain(epochs),
                        "num_steps_per_env": extract.plain(horizon), "experiment_name": params.get("name")}
    return None


# --------------------------------------------------------------- part names

def _clean_label(raw):
    label = raw.strip()
    for prefix in ("self._", "self.", "cfg.", "_"):
        if label.startswith(prefix):
            label = label[len(prefix):]
    label = re.sub(r"\[.*\]$", "", label)
    for suffix in ("_indices", "_indexes", "_ids", "_idx", "_id", "_names", "_name", "_pose"):
        if label.endswith(suffix) and len(label) > len(suffix):
            label = label[:-len(suffix)]
            break
    return label or raw


def _attr_entity_map(env_cls, entity_names):
    """Map `self.<attr>` names (`_robot`, `hand`, `_cabinet`, `_contact_sensor`)
    to scene entity names."""
    mapping = {
        "robot": "robot", "_robot": "robot", "hand": "robot", "_hand": "robot",
        "cartpole": "robot", "_cartpole": "robot",
        "cabinet": "cabinet", "_cabinet": "cabinet",
        "object": "object", "_object": "object",
        "fixed_asset": "fixed_asset", "_fixed_asset": "fixed_asset",
        "held_asset": "held_asset", "_held_asset": "held_asset",
        "contact_sensor": "robot", "_contact_sensor": "robot",
    }
    if env_cls is None:
        return mapping
    for klass in env_cls.__mro__:
        if klass.__name__ in DIRECT_BASES or not klass.__module__.startswith("isaaclab_tasks"):
            continue
        for method_name in ("_setup_scene", "__init__"):
            fn = klass.__dict__.get(method_name)
            if fn is None:
                continue
            try:
                tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            except (OSError, TypeError, SyntaxError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and len(node.targets) == 1:
                    tgt = ast.unparse(node.targets[0])
                    val = ast.unparse(node.value)
                    if tgt.startswith("self.") and ("Articulation(" in val or "RigidObject(" in val):
                        attr = tgt[len("self."):]
                        for ename in entity_names:
                            if ename in val:
                                mapping[attr] = ename
    return {k: (v if v in entity_names or not entity_names else v) for k, v in mapping.items()}


def _string_list(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and value and all(isinstance(x, str) for x in value):
        return list(value)
    return None


def _resolve_names_arg(arg_node, cfg, local_vars):
    if isinstance(arg_node, ast.Constant) and isinstance(arg_node.value, str):
        return [arg_node.value]
    if isinstance(arg_node, (ast.List, ast.Tuple)):
        vals = [e.value for e in arg_node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        return vals or None
    expr = ast.unparse(arg_node)
    for prefix in ("self.cfg.", "cfg."):
        if expr.startswith(prefix):
            return _string_list(getattr(cfg, expr[len(prefix):], None))
    if expr in local_vars:
        return local_vars[expr]
    return None


def _scan_call_node(call, target_label, cfg, local_vars, attr_map, where, sink):
    if not isinstance(call, ast.Call):
        return
    fn_str = ast.unparse(call.func)
    kind, owner = None, None
    if fn_str.endswith((".find_joints", ".joint_names.index")):
        kind = "joint"
        owner = fn_str.rsplit(".find_joints", 1)[0].rsplit(".joint_names.index", 1)[0]
    elif fn_str.endswith((".find_bodies", ".body_names.index")):
        kind = "body"
        owner = fn_str.rsplit(".find_bodies", 1)[0].rsplit(".body_names.index", 1)[0]
    elif fn_str.endswith("GetPrimAtPath") and call.args:
        path_val = call.args[0].value if isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str) else None
        if path_val and "/envs/" in path_val:
            after = path_val.split("/envs/", 1)[1].split("/", 2)
            if len(after) == 3:
                _, prim_entity, prim_leaf = after
                sink.append({
                    "entity": prim_entity.lower(),
                    "kind": "prim",
                    "names": [prim_leaf],
                    "label": _clean_label(target_label or prim_leaf),
                    "where": where,
                })
        return
    if kind is None or not call.args:
        return
    owner = owner.replace(".data", "")
    attr = owner[len("self."):] if owner.startswith("self.") else owner
    entity = attr_map.get(attr, attr)
    names = _resolve_names_arg(call.args[0], cfg, local_vars)
    if names:
        sink.append({
            "entity": entity,
            "kind": kind,
            "names": list(names),
            "label": _clean_label(target_label or kind),
            "where": where,
        })


def part_names(cfg, env_cls, entities):
    """Every robot or object part name a direct task hard-codes in `cfg` or in
    its Python code, labeled with the role that part plays in the task."""
    entity_names = {e["name"] for e in entities}
    found = []

    # 1. Config fields naming joints or bodies (`actuated_joint_names`, `fingertip_body_names`, `cart_dof_name`, ...).
    for fname, val in _cfg_items(cfg):
        low = fname.lower()
        kind = None
        if low.endswith(("_joint_names", "_joint_name", "_dof_name", "_dof_names")):
            kind = "joint"
        elif low.endswith(("_body_names", "_body_name")) or low == "reference_body":
            kind = "body"
        if kind and val is not None and not extract.is_missing(val):
            names = extract._names(val)
            if names:
                found.append({
                    "entity": "robot" if "robot" in entity_names else next(iter(entity_names), "robot"),
                    "kind": kind, "names": names, "label": _clean_label(fname), "where": f"cfg.{fname}",
                })

    # 2. Actuator joint expressions on ArticulationCfgs (`panda_hand`, `drawers`, `doors`, ...).
    for ename, ent in _raw_cfg_entities(cfg).items():
        actuators = getattr(ent, "actuators", None)
        if isinstance(actuators, dict):
            for group_name, act_cfg in actuators.items():
                expr = extract._names(getattr(act_cfg, "joint_names_expr", None))
                if expr:
                    found.append({
                        "entity": ename, "kind": "joint", "names": expr,
                        "label": f"actuator.{group_name}", "where": f"cfg.{ename}.actuators.{group_name}",
                    })

    # 3. SceneEntityCfg references inside `cfg.events`.
    for path, val in extract.walk(getattr(cfg, "events", None), "cfg.events"):
        if extract.typename(val) == "SceneEntityCfg":
            for kind, raw in (("joint", getattr(val, "joint_names", None)), ("body", getattr(val, "body_names", None))):
                names = extract._names(raw)
                if names:
                    found.append({
                        "entity": val.name, "kind": kind, "names": names,
                        "label": _clean_label(path.split(".")[2] if path.count(".") >= 2 else kind),
                        "where": path,
                    })

    # 4. AST scan of `isaaclab_tasks` methods on `env_cls`.
    if env_cls is not None:
        attr_map = _attr_entity_map(env_cls, entity_names)
        for klass in env_cls.__mro__:
            if klass.__name__ in DIRECT_BASES or not klass.__module__.startswith("isaaclab_tasks"):
                continue
            for mname, member in klass.__dict__.items():
                if not inspect.isfunction(member):
                    continue
                try:
                    lines, start_line = inspect.getsourcelines(member)
                    tree = ast.parse(textwrap.dedent("".join(lines)))
                except (OSError, TypeError, SyntaxError):
                    continue
                local_vars = {}
                for stmt in ast.walk(tree):
                    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        vals = _resolve_names_arg(stmt.value, cfg, local_vars)
                        if vals:
                            local_vars[stmt.targets[0].id] = vals
                for stmt in ast.walk(tree):
                    if isinstance(stmt, ast.Assign):
                        t_names = [
                            ast.unparse(e)
                            for t in stmt.targets
                            for e in (t.elts if isinstance(t, ast.Tuple) else [t])
                            if not (isinstance(e, ast.Name) and e.id == "_")
                        ]
                        label = t_names[0] if t_names else None
                        where = f"{klass.__name__}.{mname}:{start_line + stmt.lineno - 1}"
                        if isinstance(stmt.value, ast.ListComp) and stmt.value.generators:
                            gen = stmt.value.generators[0]
                            iter_vals = _resolve_names_arg(gen.iter, cfg, local_vars)
                            if iter_vals and isinstance(gen.target, ast.Name):
                                local_vars = {**local_vars, gen.target.id: iter_vals}
                        for sub in ast.walk(stmt.value):
                            _scan_call_node(sub, label, cfg, local_vars, attr_map, where, found)
                        for tgt in stmt.targets:
                            if isinstance(tgt, ast.Subscript):
                                sub_label = ast.unparse(tgt.value)
                                for sub in ast.walk(tgt.slice):
                                    _scan_call_node(sub, sub_label, cfg, local_vars, attr_map, where, found)
                    elif isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                        iter_vals = _resolve_names_arg(stmt.iter, cfg, local_vars)
                        if iter_vals:
                            loop_vars = {**local_vars, stmt.target.id: iter_vals}
                            for sub in ast.walk(stmt):
                                if isinstance(sub, ast.Call) and ast.unparse(sub.func).endswith(".append") and sub.args:
                                    arr_label = ast.unparse(sub.func)[:-len(".append")]
                                    where = f"{klass.__name__}.{mname}:{start_line + sub.lineno - 1}"
                                    for inner in ast.walk(sub.args[0]):
                                        _scan_call_node(inner, arr_label, cfg, loop_vars, attr_map, where, found)

    # Deduplicate identical (entity, kind, tuple(names), label) while preserving order.
    deduped, seen = [], set()
    for item in found:
        key = (item["entity"], item["kind"], tuple(item["names"]), item["label"])
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


# ----------------------------------------------------------- method sources

def _source_file(cls):
    try:
        return inspect.getsourcefile(cls)
    except TypeError:
        for member in cls.__dict__.values():
            if inspect.isfunction(member):
                try:
                    return inspect.getsourcefile(member)
                except TypeError:
                    pass
        return None


def _func_source(func, qualname=None):
    target = inspect.unwrap(func)
    # torch.jit.script returns a ScriptFunction whose original Python source is
    # exposed via ` inspect.getsourcelines` or `.code` / `_torchdynamo_inline`.
    if not (inspect.isfunction(target) or inspect.ismethod(target)):
        orig = getattr(func, "_torchdynamo_orig_callable", None) or getattr(func, "__wrapped__", None)
        if orig is not None:
            target = orig
    try:
        lines, line = inspect.getsourcelines(target)
        path = inspect.getsourcefile(target)
    except (OSError, TypeError):
        code = getattr(func, "code", None)
        if isinstance(code, str):
            return {"name": qualname or getattr(func, "qualified_name", None) or extract.typename(func),
                    "file": None, "line": None, "text": code[:SOURCE_LIMIT]}
        return None
    text = "".join(lines)
    out = {
        "name": qualname or getattr(target, "__qualname__", getattr(target, "__name__", "")),
        "file": path,
        "line": line,
        "text": text[:SOURCE_LIMIT],
    }
    if len(text) > SOURCE_LIMIT:
        out["truncated"] = True
    return out


def _resolve_method(env_cls, method_name):
    for klass in env_cls.__mro__:
        if klass.__name__ in DIRECT_BASES:
            break
        if method_name in klass.__dict__:
            return klass, klass.__dict__[method_name]
    return None, None


def _called_helpers(env_cls, defining_cls, func):
    """1-hop helpers called by `func` (`super().<m>()`, `self.<helper>()`, or
    module-level functions like `@torch.jit.script def compute_rewards(...)` in
    `isaaclab_tasks.direct`)."""
    src_info = _func_source(func)
    if not src_info or not src_info.get("text"):
        return []
    try:
        tree = ast.parse(textwrap.dedent(src_info["text"]))
    except SyntaxError:
        return []
    globs = getattr(inspect.unwrap(func), "__globals__", {}) or {}
    helpers, seen = [], set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        expr = ast.unparse(node.func)
        target, qual = None, None
        if expr.startswith("super()."):
            mname = expr[len("super()."):]
            idx = env_cls.__mro__.index(defining_cls) if defining_cls in env_cls.__mro__ else -1
            for parent in env_cls.__mro__[idx + 1:] if idx >= 0 else ():
                if parent.__name__ in DIRECT_BASES:
                    break
                if mname in parent.__dict__:
                    target = parent.__dict__[mname]
                    qual = f"{parent.__name__}.{mname}"
                    break
        elif expr.startswith("self.") and "." not in expr[len("self."):]:
            mname = expr[len("self."):]
            if mname in HELPER_SKIP or mname in {h for _, h in HOOK_METHODS}:
                continue
            owner, cand = _resolve_method(env_cls, mname)
            if cand is not None and owner.__module__.startswith("isaaclab_tasks.direct"):
                target, qual = cand, f"{owner.__name__}.{mname}"
        elif "." not in expr and expr in globs:
            cand = globs[expr]
            mod = getattr(cand, "__module__", "") or ""
            if mod.startswith("isaaclab_tasks.direct") or type(cand).__name__ == "ScriptFunction":
                target, qual = cand, expr

        if target is not None and qual not in seen:
            seen.add(qual)
            h_src = _func_source(target, qualname=qual)
            if h_src is not None:
                helpers.append(h_src)
    return helpers


def methods_source(env_cls):
    """Source text of the direct env's reward, observation, termination, reset,
    action and scene-setup hooks, plus direct helpers they delegate to."""
    out = {}
    for key, method_name in HOOK_METHODS:
        defining_cls, func = _resolve_method(env_cls, method_name)
        if func is None:
            continue
        entry = _func_source(func, qualname=f"{defining_cls.__name__}.{method_name}")
        if entry is None:
            continue
        helpers = _called_helpers(env_cls, defining_cls, func)
        if helpers:
            entry["helpers"] = helpers
        out[key] = entry
    return out


# ------------------------------------------------------------ variant diffs

def _variant_summary(cfg):
    sub = _task_subcfg(cfg)
    snap = {
        "env_cfg": f"{type(cfg).__module__}:{type(cfg).__name__}",
        "spaces": spaces(cfg),
        "reward_scales": reward_scales(cfg),
    }
    if getattr(cfg, "task_name", None):
        snap["task_name"] = cfg.task_name
    if getattr(cfg, "motion_file", None):
        snap["motion_file"] = str(cfg.motion_file).rsplit("/", 1)[-1]
    if getattr(cfg, "obs_type", None):
        snap["obs_type"] = cfg.obs_type
    if sub is not None:
        snap["task_assets"] = {
            k: getattr(getattr(v, "spawn", None), "usd_path", None) or getattr(v, "usd_path", None)
            for k, v in _cfg_items(sub)
            if getattr(getattr(v, "spawn", None), "usd_path", None) or getattr(v, "usd_path", None)
        }
    return snap


def variant_differences(rep_cfg, variant_cfgs):
    """Compact diff of non-Play variants against the representative config
    (e.g. PegInsert vs GearMesh vs NutThread in Factory/Forge)."""
    if len(variant_cfgs) <= 1:
        return {}
    base = _variant_summary(rep_cfg)
    diffs = {}
    for vid, vcfg in sorted(variant_cfgs.items()):
        cur = _variant_summary(vcfg)
        delta = {k: v for k, v in cur.items() if v != base.get(k)}
        if delta:
            diffs[vid] = delta
    return diffs


# --------------------------------------------------------------------- rows

def _pick_representative(variants):
    def rank(v):
        return (not v["trainable"], not bool(v.get("other_cfgs")), v["play"], v["id"])
    return min(variants, key=rank)


def build_direct_rows(entries, usd_bounds=None, errors=None):
    """Build `outputs/direct.jsonl` rows from `(task_row, env_cls, cfg,
    rsl_cfg, other_agent_cfgs)` tuples, grouped by `(family, env_class)`."""
    groups = {}
    for task_row, env_cls, cfg, rsl_cfg, other_cfgs in entries:
        family = task_row["family"]
        env_key = f"{env_cls.__module__}:{env_cls.__name__}"
        group = groups.setdefault((family, env_key), {"env_cls": env_cls, "items": []})
        group["items"].append({
            "id": task_row["id"],
            "play": task_row["play"],
            "trainable": "rsl_rl" in task_row["agents"] and not task_row["play"],
            "agents": task_row["agents"],
            "cfg": cfg,
            "rsl_cfg": rsl_cfg,
            "other_cfgs": other_cfgs,
        })

    rows = []
    for (family, env_key), group in sorted(groups.items()):
        env_cls = group["env_cls"]
        items = sorted(group["items"], key=lambda x: x["id"])
        row_id = f"{family}:{env_cls.__name__}"
        try:
            rep = _pick_representative(items)
            cfg = rep["cfg"]
            showcase = "showcase" in family
            entities = direct_entities(cfg, env_cls, usd_bounds)
            reg = {"placements": {e["name"]: e["init_state"] for e in entities
                                  if e["role"] in ("robot", "object", "fixture") and e["init_state"]},
                   "start": [], "goals": [],
                   "initial_joints": {e["name"]: e["init_state"]["joint_pos"] for e in entities
                                      if e["init_state"] and e["init_state"].get("joint_pos")}}
            rels = extract.relations(cfg, entities, reg)
            events, rand = events_and_randomization(cfg, entities)
            all_agents = sorted({a for it in items for a in it["agents"]})
            non_play_cfgs = {it["id"]: it["cfg"] for it in items if not it["play"]}

            row = {
                "id": row_id,
                "family": family,
                "env_class": env_key,
                "source_file": _source_file(env_cls),
                "showcase": showcase,
                "marl": "DirectMARLEnv" in {c.__name__ for c in env_cls.__mro__},
                "variants": [it["id"] for it in items],
                "trainable": [it["id"] for it in items if it["trainable"]],
                "agents": all_agents,
                "representative": rep["id"],
                "entities": entities,
                "relations": rels,
                "layout": extract.relative_layout(cfg, entities, reg, rels),
                "spaces": spaces(cfg),
                "reward_scales": reward_scales(cfg),
                "events": events,
                "randomization": rand,
                "part_names": part_names(cfg, env_cls, entities),
                "methods": methods_source(env_cls),
                "sim": sim_info(cfg),
                "budget": direct_budget(rep["rsl_cfg"], rep["other_cfgs"]),
            }
            if not showcase:
                diffs = variant_differences(cfg, non_play_cfgs)
                if diffs:
                    row["variant_differences"] = diffs
            rows.append(row)
        except Exception as err:
            if errors is None:
                raise
            errors.append({"direct": row_id, "reason": f"{type(err).__name__}: {err}"[:500]})

    return sorted(rows, key=lambda r: (r["showcase"], r["id"]))
