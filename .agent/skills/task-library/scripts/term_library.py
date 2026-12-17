"""The term library: every MDP building block Isaac Lab provides, one row each.

    objects = list(cfg_term_objects(cfg))           # the terms a task config uses
    objects += [(None, o) for o in exported_terms(package)]   # all an mdp package offers
    rows = build_rows(objects, templates)           # outputs/terms.jsonl

A term is one piece of a manager-based task: a reward, observation, event,
termination or curriculum function (or a ManagerTermBase class, which keeps
state between steps), or an action or command config class. Fluxa's env
builder composes a new task's MDP from these -- choosing terms and setting
their params -- and writes a new term only when none fits. Each row says what
the term is, how it is called, what it needs from the scene, how Isaac Lab's
tasks use it, and its source, as an example of how terms are written.

Found two ways, since neither alone is complete: every term the scanned
configs use, and everything the mdp packages they come from export
(isaaclab.envs.mdp, and each task's own mdp, which re-exports the generic
ones -- rows are keyed by where a term is defined, so those collapse).

Pure Python over objects: nothing here imports Isaac Lab, and Isaac Lab's
classes are recognised by name (SceneEntityCfg, ManagerTermBase,
ActionTermCfg...), so the tests can use stand-ins. scan_tasks.py runs it on
the real ones inside Isaac Sim.
"""
import dataclasses
import inspect

import extract

# Term managers as a task config names them -> the manager a row reports.
MANAGERS = {"rewards": "reward", "terminations": "termination", "events": "event",
            "curriculum": "curriculum", "observations": "observation"}
# Read off a module's path below `mdp` when a term isn't used anywhere:
# lift.mdp.rewards -> reward, stack.mdp.franka_stack_events -> event.
# Order matters only for overlapping words; none of these overlap.
MODULE_WORDS = (("reward", "reward"), ("observation", "observation"), ("event", "event"),
                ("termination", "termination"), ("curriculum", "curriculum"),
                ("command", "command"), ("action", "action"), ("recorder", "recorder"))
# Recorders log episodes for imitation learning; they aren't part of an MDP.
SKIP_MANAGERS = {"recorder"}
# Arguments a manager passes itself, never set in a config.
MANAGER_ARGS = {"self", "env", "env_ids"}
# A config class's fields that aren't settings: the class it builds, and the
# markers it draws for debugging (large nested spawn configs).
CFG_SKIP_FIELDS = {"class_type"}
SOURCE_LIMIT = 8000


# ------------------------------------------------------------------ discovery

def _bases(obj):
    return {k.__name__ for k in getattr(obj, "__mro__", ())[1:]}


# Runtime term implementations (built from ActionTermCfg / CommandTermCfg /
# RecorderTermCfg) also subclass ManagerTermBase; they aren't config building blocks.
NON_TERM_BASES = {"ActionTerm", "CommandTerm", "RecorderTerm", "RecorderTermCfg"}


def _takes_env(func):
    """Every callable MDP term takes `env` first; module helpers don't."""
    try:
        params = [p for p in inspect.signature(func).parameters.values() if p.name != "self"]
    except (TypeError, ValueError):
        return False
    return bool(params) and params[0].name == "env"


def classify(obj):
    """What kind of term obj is: "function", "class" (a ManagerTermBase
    subclass), "action_cfg" or "command_cfg" -- or None if it isn't a term
    (a helper, an implementation class, something imported from torch)."""
    if inspect.isclass(obj):
        bases = _bases(obj)
        if "ActionTermCfg" in bases:
            return "action_cfg"
        if "CommandTermCfg" in bases:
            return "command_cfg"
        if bases & NON_TERM_BASES:
            return None
        if "ManagerTermBase" in bases and "__call__" in {k for b in obj.__mro__[:-1] for k in vars(b)}:
            return "class"
        return None
    unwrapped = inspect.unwrap(obj)
    if inspect.isfunction(unwrapped) and _takes_env(unwrapped):
        return "function"
    return None


def mdp_package(module):
    """The mdp package a module belongs to -- isaaclab_tasks...lift.mdp for
    ...lift.mdp.rewards -- or None outside one."""
    parts = module.split(".")
    return ".".join(parts[:parts.index("mdp") + 1]) if "mdp" in parts else None


def manager_from_module(module):
    """The manager a module's path suggests (".mdp.rewards" -> "reward"), or None."""
    parts = module.split(".")
    below = parts[parts.index("mdp") + 1:] if "mdp" in parts else parts[-1:]
    for part in below:
        for word, manager in MODULE_WORDS:
            if word in part:
                return manager
    return None


def exported_terms(package):
    """The terms an mdp package exports: public names, defined in some mdp
    package (so not torch or math helpers it imports), that are terms."""
    for name, obj in sorted(vars(package).items()):
        module = getattr(obj, "__module__", None) or ""
        if not name.startswith("_") and mdp_package(module) and classify(obj):
            yield obj


def cfg_term_objects(cfg):
    """(manager, term object) for every term a task config uses: the func of
    each reward, termination, event, curriculum and observation term, and the
    config class of each action and command."""
    for section, manager in MANAGERS.items():
        groups = extract._terms(getattr(cfg, section, None))
        if section == "observations":
            groups = [term for _, group in groups for term in extract._terms(group)]
        for _, term in groups:
            func = getattr(term, "func", None)
            if func is not None:
                yield manager, func
    for section, manager in (("actions", "action"), ("commands", "command")):
        for _, term in extract._terms(getattr(cfg, section, None)):
            yield manager, type(term)


# ---------------------------------------------------------------- one term

def term_id(obj):
    """Where a term is defined, as configs record it (extract.func_name)."""
    return extract.func_name(obj)


def _annotation(annotation):
    """As written: "float", "list[str]", "SceneEntityCfg"."""
    if annotation is inspect.Parameter.empty or annotation is dataclasses.MISSING:
        return None
    if isinstance(annotation, str):
        return annotation
    return annotation.__name__ if isinstance(annotation, type) else str(annotation)


def _default(value):
    """A default, JSON-ready. A SceneEntityCfg is the entity it names by
    default (object_cfg=SceneEntityCfg("object") -> {"entity": "object"})."""
    if value is inspect.Parameter.empty or extract.is_missing(value):
        return "REQUIRED"
    out = extract.param_value(value, {})
    if isinstance(out, dict) and "role" in out:
        out = {k: v for k, v in out.items() if k != "role"}
    return out


def _is_entity(default, annotation):
    return extract.typename(default) == "SceneEntityCfg" or "SceneEntityCfg" in (annotation or "")


def signature(obj):
    """A term function's (or class's __call__'s) params, without the ones the
    manager passes: [{name, default ("REQUIRED" if none), annotation, entity}].
    entity marks a SceneEntityCfg param: one that points at a scene entity."""
    target = obj.__call__ if inspect.isclass(obj) else obj
    try:
        params = inspect.signature(target).parameters.values()
    except (TypeError, ValueError):
        return None
    out = []
    for p in params:
        if p.name in MANAGER_ARGS or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        annotation = _annotation(p.annotation)
        out.append({"name": p.name, "default": _default(p.default), "annotation": annotation,
                    "entity": _is_entity(p.default, annotation)})
    return out


def cfg_fields(cls):
    """An action or command config class's settings: [{name, default
    ("REQUIRED" if MISSING), annotation}], without class_type or markers."""
    if not dataclasses.is_dataclass(cls):
        return []
    out = []
    for f in dataclasses.fields(cls):
        if f.name in CFG_SKIP_FIELDS or "visualizer" in f.name:
            continue
        if f.default is not dataclasses.MISSING:
            value = f.default
        elif f.default_factory is not dataclasses.MISSING:
            try:
                value = f.default_factory()
            except Exception:
                value = None
        else:
            value = dataclasses.MISSING
        if extract.typename(value) == "VisualizationMarkersCfg":
            continue
        out.append({"name": f.name, "default": _default(value), "annotation": _annotation(f.type)})
    return out


def doc_summary(obj):
    """The docstring's first paragraph, on one line."""
    doc = inspect.getdoc(obj) or ""
    return " ".join(doc.split("\n\n", 1)[0].split()) or None


def source(obj):
    """{file, line, text} of a term's definition, text capped at SOURCE_LIMIT
    characters; None for anything without Python source."""
    try:
        lines, line = inspect.getsourcelines(obj)
        path = inspect.getsourcefile(obj)
    except (OSError, TypeError):
        return None
    text = "".join(lines)
    out = {"file": path, "line": line, "text": text[:SOURCE_LIMIT]}
    if len(text) > SOURCE_LIMIT:
        out["truncated"] = True
    return out


# ------------------------------------------------------------------ usage

def usage_index(templates):
    """{term id or config class name: [how a template uses it]} from the
    templates' terms (extract.terms). Functions and term classes are keyed by
    id; actions and commands record only their type name, so by that."""
    index = {}

    def add(key, use):
        index.setdefault(key, []).append(use)

    for t in templates:
        terms = t.get("terms") or {}
        for section, manager in MANAGERS.items():
            entries = terms.get(section) or {}
            if section == "observations":
                entries = {f"{group}.{name}": term for group, group_terms in entries.items()
                           for name, term in group_terms.items()}
            for name, term in entries.items():
                use = {"template": t["template"], "manager": manager, "term": name, "params": term.get("params")}
                use.update({k: v for k, v in term.items() if k not in ("func", "params")})
                add(term["func"], use)
        for section, manager in (("actions", "action"), ("commands", "command")):
            for name, settings in (terms.get(section) or {}).items():
                add(settings["type"], {"template": t["template"], "manager": manager, "term": name,
                                       "settings": {k: v for k, v in settings.items() if k != "type"}})
    return index


def needs(params, uses, roles_by_template=None):
    """What a term needs from the task around it, from its signature and how
    Isaac Lab's tasks call it:
      entity   a scene entity: its param, the entity it names by default, the
               roles of the entities tasks point it at -- passed explicitly, or
               left at the default, which names an entity in that task's scene
               (roles_by_template: {template: {entity: role}}) -- and which
               names they pick in them ("joints" for the drawer joint,
               "bodies" for a link)
      command  a command whose name it takes (command_name): the goal it tracks
      term     another term it changes by name (a curriculum's term_name)"""
    roles_by_template = roles_by_template or {}
    out = []
    for p in params or []:
        passed = [u["params"][p["name"]] for u in uses if p["name"] in (u.get("params") or {})]
        if p["entity"]:
            refs = [v for v in passed if isinstance(v, dict) and "entity" in v]
            default = p["default"].get("entity") if isinstance(p["default"], dict) else None
            roles = {r["role"] for r in refs if r.get("role")}
            if default:
                roles |= {roles_by_template.get(u["template"], {}).get(default) for u in uses
                          if p["name"] not in (u.get("params") or {})}
            out.append({"param": p["name"], "kind": "entity", "default": default,
                        "roles": sorted(roles - {None}),
                        "names": sorted({k for r in refs for k in ("joints", "bodies") if r.get(k)})})
        elif p["name"] == "command_name":
            out.append({"param": p["name"], "kind": "command",
                        "seen": sorted({v for v in passed if isinstance(v, str)})})
        elif p["name"] == "term_name":
            out.append({"param": p["name"], "kind": "term",
                        "seen": sorted({v for v in passed if isinstance(v, str)})})
    return out


# -------------------------------------------------------------------- rows

def term_row(obj, kind, manager, uses, roles_by_template=None):
    """One terms.jsonl row. Fields are documented in task_catalog.py."""
    module = getattr(obj, "__module__", "") or ""
    row = {"id": term_id(obj), "name": getattr(obj, "__name__", extract.typename(obj)), "module": module,
           "kind": kind, "manager": manager,
           "generic": module.startswith("isaaclab.envs.mdp"),
           "family": None if module.startswith("isaaclab.envs.mdp") else extract.family_of(mdp_package(module) or module),
           "summary": doc_summary(obj)}
    if kind in ("action_cfg", "command_cfg"):
        row["fields"] = cfg_fields(obj)
        row["required"] = [f["name"] for f in row["fields"] if f["default"] == "REQUIRED"]
    else:
        row["params"] = signature(obj)
        row["needs"] = needs(row["params"], uses, roles_by_template)
    row["used_by"] = uses
    row["source"] = source(obj)
    return row


def build_rows(objects, templates, errors=None):
    """terms.jsonl rows from (manager or None, object) pairs -- the manager
    when known from a config that uses it. One row per term, by where it's
    defined; a term no config uses gets its manager from its module's path.
    Recorders and non-terms are left out. Sorted generic first, then by id.

    A config's term is kept even when classify() doesn't recognise it -- a
    callable object some decorator returned -- since a config calls it.
    errors: a list to append {term, reason} to when a row can't be built;
    without one, the error is raised."""
    index = usage_index(templates)
    roles_by_template = {t["template"]: {e["name"]: e["role"] for e in t.get("entities") or []} for t in templates}
    seen = {}
    for manager, obj in objects:
        kind = classify(obj)
        if kind is None and manager and callable(obj):
            kind = "function"
        if kind is None:
            continue
        key = term_id(obj)
        entry = seen.setdefault(key, {"obj": obj, "kind": kind, "managers": set()})
        if manager:
            entry["managers"].add(manager)
    rows = []
    for key, entry in seen.items():
        obj, kind = entry["obj"], entry["kind"]
        uses = index.get(getattr(obj, "__name__", None) if kind in ("action_cfg", "command_cfg") else key, [])
        used_as = entry["managers"] | {u["manager"] for u in uses}
        manager = (sorted(used_as)[0] if len(used_as) == 1 else
                   manager_from_module(obj.__module__) or (sorted(used_as)[0] if used_as else None))
        if kind == "action_cfg":
            manager = "action"
        elif kind == "command_cfg":
            manager = "command"
        if manager in SKIP_MANAGERS:
            continue
        try:
            rows.append(term_row(obj, kind, manager, uses, roles_by_template))
        except Exception as err:
            if errors is None:
                raise
            errors.append({"term": key, "reason": f"{type(err).__name__}: {err}"[:500]})
    return sorted(rows, key=lambda r: (not r["generic"], r["id"]))
