"""The task catalogue scan_tasks.py writes, and how to read it.

Each template is a family of Isaac Lab tasks sharing a base config, recorded
as an example of how such a task is built. Fluxa's env builder reads these;
it never fills one in.

    templates = load_templates()       # one per shared base config, e.g. lift
    direct = load_direct()             # one per direct (family, env_class)
    tasks = load_tasks()               # one per registered gym id
    terms = load_terms()               # one per MDP building block

outputs/tasks.jsonl -- one row per registered Isaac-* gym id:
    id, kind ("manager" | "direct"), entry_point, env_cfg, family, template,
    variant (its config folder, e.g. "franka"), play, agents (which RL
    libraries have configs), budget (from its RSL-RL config, if any)

outputs/templates.jsonl -- one row per manager-based base config:
    template ("module:Class"), family, robot_specific (the config folder of a
    base written for one robot, e.g. "openarm"; None if generic), source_file, variants (gym ids),
    trainable (ids with an RSL-RL config, not Play), representative (the id
    the structure below was read from),
    entities       scene entities with role, whether MISSING in the base, and
                   local bounding box (`bounds`: size_m, bbox_min_m, bbox_max_m,
                   scale, source)
    missing        the base config's MISSING fields: what Isaac Lab left to each robot variant
    references     every use of an entity's joint/body/prim names
    name_dependencies  those grouped by entity: which names the task relies on
    regions        placements, start regions, goal regions, initial joints
    relations      inferred support relations (`{subject, relation: "on", target, clearance_m}`)
    layout         positions, start boxes and goal boxes relative to the primary
                   robot base (`from_robot_m`) and support surface (`above_support_*`)
    terms          per manager, each term's func and params (+ weight, mode,
                   noise...); actions and commands their settings
    sim, budget
    examples       {variant id: {MISSING field: how that variant set it}}

outputs/terms.jsonl -- one row per term: an MDP building block (term_library.py)
    id             where it's defined, "module.name", as configs' terms record it
    name, module, family (None for generic), generic (from isaaclab.envs.mdp)
    kind           "function", "class" (a ManagerTermBase: keeps state),
                   "action_cfg" or "command_cfg"
    manager        reward, observation, event, termination, curriculum,
                   action or command
    summary        the docstring's first paragraph
    params         functions and classes: [{name, default, annotation, entity}];
                   default "REQUIRED" when there is none, entity when it points
                   at a scene entity (SceneEntityCfg)
    needs          functions and classes: what it needs from the task --
                   {param, kind: "entity", default, roles, names} for a scene
                   entity (names: "joints"/"bodies" when tasks pick some),
                   {param, kind: "command" | "term", seen} for a command or
                   another term it refers to by name
    fields, required   action/command configs: their settings, and which
                   have no default
    used_by        each template term using it: template, manager, term name,
                   params (or an action/command's settings), weight, mode...
    source         {file, line, text}: its code, an example of how terms are written

outputs/direct.jsonl -- one row per direct (family, env_class) (direct_tasks.py)
    id             "family:EnvClass" (e.g. "direct.factory:FactoryEnv")
    family, env_class, source_file, showcase (True on cartpole_showcase demos),
    marl, variants, trainable, agents, representative
    entities       scene entities from cfg, cfg.task / cfg.tasks, and _setup_scene,
                   with role and local bounds
    relations, layout  support relations (`on`) and robot-/support-relative layout
    spaces         action, observation and state sizes/shapes (+ obs_order/state_order)
    reward_scales  reward weights, bonuses, penalties and thresholds from cfg / task
    events, randomization  EventTermCfgs on cfg.events + obs/reset noise settings
    part_names     hard-coded joint, body and prim names in cfg or Python code,
                   each labeled with what that part is (`{entity, kind, names, label, where}`)
    methods        source text of reward, observation, termination, reset, action
                   and scene hooks (+ 1-hop direct helpers such as compute_rewards)
    sim, budget, variant_differences

outputs/scan_info.json -- Isaac Lab commit and Isaac Sim version scanned,
date, counts. outputs/rejects.jsonl -- ids whose config failed to load.

Stdlib only (plus common/), so anything can read it.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # .agent/skills, for common/
from common.jsonl import read_jsonl  # noqa: E402

SKILL_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = SKILL_ROOT / "outputs"
TASKS = OUT_DIR / "tasks.jsonl"
TEMPLATES = OUT_DIR / "templates.jsonl"
TERMS = OUT_DIR / "terms.jsonl"
DIRECT = OUT_DIR / "direct.jsonl"
REJECTS = OUT_DIR / "rejects.jsonl"
SCAN_INFO = OUT_DIR / "scan_info.json"

# Bump when scan_tasks.py or extract.py change what an entry contains; a
# catalogue from another version must be rescanned before it's used.
# 2: Play variants and config-package bases grouped with their family
# 3: a task in its own folder that borrows another's config is its own template
# 4: terms keep their params (entity params as {entity, role, joints, bodies});
#    actions and commands their settings
# 5: terms.jsonl, the term library
# 6: asset bounds, support relations (`on`), and robot-/support-relative layout
# 7: direct.jsonl, direct tasks as examples
SCAN_VERSION = 7


def _check(rows, path):
    if not rows:
        raise SystemExit(f"no catalogue at {path}; run scan_tasks.py")
    stale = sum(row.get("scan_version") != SCAN_VERSION for row in rows)
    if stale:
        raise SystemExit(f"{stale} rows in {path} are from another scan version; run scan_tasks.py")
    return rows


def load_tasks(path=TASKS):
    return _check(read_jsonl(path), path)


def load_templates(path=TEMPLATES):
    return _check(read_jsonl(path), path)


def load_terms(path=TERMS):
    return _check(read_jsonl(path), path)


def load_direct(path=DIRECT):
    return _check(read_jsonl(path), path)


def scan_info(path=SCAN_INFO):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None
