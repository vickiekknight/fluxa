"""Scan Isaac Lab's registered tasks into the task catalogue (task_catalog.py).

Run inside the container, from the repo root on the host (about a minute;
headless, no rendering, nothing trains):

    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/task-library/scripts/scan_tasks.py

Loads every registered Isaac-* gym id's config inside Isaac Sim -- configs
are built through inheritance and __post_init__ code, which only running them
resolves -- and:
  1. records each id: manager-based or direct, its config class, which RL
     libraries have configs for it, whether it's a Play variant
  2. groups manager-based ids by the base config they share into templates
     (Isaac-Lift-Cube-Franka-v0, its OpenArm and IK versions, and their Play
     variants are one template: LiftEnvCfg)
  3. reads each template's structure with extract.py, from one trainable
     variant: scene entities, MISSING fields, name references, regions, terms,
     sim settings, budget, and how every variant set the MISSING fields
  4. builds the term library with term_library.py: every term those configs
     use and every term their mdp packages export, with signature, needs,
     usage and source
  5. extracts direct tasks as examples with direct_tasks.py (outputs/direct.jsonl):
     entities, bounds and layout, spaces, reward scales, events, labeled
     hard-coded part names, and reward/observation/reset method source

A config or term that fails to load goes to rejects.jsonl with the reason; the
scan carries on.
"""
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
_SKILLS = _SCRIPTS.parent.parent
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SKILLS))                           # .agent/skills, for common/
sys.path.insert(0, str(_SKILLS / "asset-library/scripts"))  # for usd_facts (imported inside scan)

import direct_tasks  # noqa: E402
import extract  # noqa: E402
import term_library  # noqa: E402
from common.jsonl import write_jsonl  # noqa: E402
from task_catalog import DIRECT, OUT_DIR, REJECTS, SCAN_INFO, SCAN_VERSION, TASKS, TEMPLATES, TERMS  # noqa: E402

ISAAC_SIM_VERSION_FILE = Path("/isaac-sim/VERSION")


def _isaaclab_commit(package_dir):
    try:
        return subprocess.run(["git", "-C", str(package_dir), "describe", "--tags", "--always"],
                              capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:
        return None


def _isaac_sim_version():
    try:
        return ISAAC_SIM_VERSION_FILE.read_text().strip().split("+")[0] or None
    except OSError:
        return None


def _representative(variants):
    """The variant to read a template's structure from: trainable (RSL-RL
    config) and not Play if possible, preferring plain joint-position control
    over IK and other remappings; ties by id."""
    def rank(v):
        return (not v["trainable"], v["play"], "-IK-" in v["id"], v["id"])
    return min(variants, key=rank)


def scan():
    import gymnasium as gym
    import isaaclab_tasks
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    started = time.time()
    ids = sorted(name for name in gym.registry if name.startswith("Isaac-"))
    tasks, rejects, by_template, cfgs, direct_entries = [], [], {}, {}, []

    for task_id in ids:
        spec = gym.registry[task_id]
        entry = spec.entry_point if isinstance(spec.entry_point, str) else extract.func_name(spec.entry_point)
        agents = sorted(k[:-len("_cfg_entry_point")] for k in spec.kwargs
                        if k.endswith("_cfg_entry_point") and k != "env_cfg_entry_point")
        try:
            module_name, _, class_name = entry.partition(":")
            env_class = getattr(__import__(module_name, fromlist=[class_name]), class_name)
            cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
            agent_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point") if "rsl_rl" in agents else None
            other_cfgs = {}
            if agent_cfg is None:
                for fallback in ("rl_games", "skrl"):
                    if fallback in agents:
                        other_cfgs[fallback] = load_cfg_from_registry(task_id, f"{fallback}_cfg_entry_point")
                        break
        except Exception as err:
            rejects.append({"id": task_id, "reason": f"{type(err).__name__}: {err}"[:500]})
            continue

        kind = "manager" if issubclass(env_class, ManagerBasedEnv) else "direct"
        cls = type(cfg)
        row = {"id": task_id, "scan_version": SCAN_VERSION, "kind": kind, "entry_point": entry,
               "env_cfg": f"{cls.__module__}:{cls.__name__}", "family": extract.family_of(cls.__module__),
               "template": None, "variant": extract.variant_folder(cls.__module__),
               "play": "-Play" in task_id, "agents": agents, "budget": extract.budget(agent_cfg)}
        if kind == "manager":
            base = extract.template_base(cls)
            row["template"] = f"{base.__module__}:{base.__name__}"
            row["family"] = extract.family_of(base.__module__)
            by_template.setdefault(row["template"], {"base": base, "variants": []})["variants"].append(
                {"id": task_id, "trainable": "rsl_rl" in agents and not row["play"], "play": row["play"]})
            cfgs[task_id] = (cfg, agent_cfg)
        else:
            direct_entries.append((row, env_class, cfg, agent_cfg, other_cfgs))
        tasks.append(row)

    usd_targets = {
        target for group in by_template.values()
        for target in extract.spawn_usd_targets(cfgs[_representative(group["variants"])["id"]][0])
    }
    usd_targets |= {
        target for row, env_cls, cfg, _, _ in direct_entries
        if "showcase" not in row["family"]
        for target in direct_tasks.direct_usd_targets(cfg, env_cls)
    }
    usd_bounds = _measure_usd_bounds(usd_targets, rejects)

    templates = []
    for key, group in sorted(by_template.items()):
        base = group["base"]
        try:
            missing = extract.missing_paths(base())
            rep = _representative(group["variants"])
            cfg, agent_cfg = cfgs[rep["id"]]
            entities = extract.scene_entities(cfg, missing, usd_bounds)
            refs = extract.entity_references(cfg, entities)
            reg = extract.regions(cfg, entities)
            rels = extract.relations(cfg, entities, reg)
            templates.append({
                "template": key, "scan_version": SCAN_VERSION, "family": extract.family_of(base.__module__),
                "robot_specific": extract.robot_specific(base),
                "source_file": sys.modules[base.__module__].__file__,
                "variants": [v["id"] for v in group["variants"]],
                "trainable": [v["id"] for v in group["variants"] if v["trainable"]],
                "representative": rep["id"],
                "entities": entities,
                "missing": missing,
                "references": refs,
                "name_dependencies": extract.name_dependencies(refs),
                "regions": reg,
                "relations": rels,
                "layout": extract.relative_layout(cfg, entities, reg, rels),
                "terms": extract.terms(cfg, entities),
                "sim": extract.sim_settings(cfg),
                "budget": extract.budget(agent_cfg),
                "examples": {v["id"]: extract.slot_fillings(missing, cfgs[v["id"]][0])
                             for v in group["variants"] if not v["play"]},
            })
        except Exception as err:
            traceback.print_exc()
            rejects.append({"template": key, "reason": f"{type(err).__name__}: {err}"[:500]})

    terms = scan_terms([cfg for cfg, _ in cfgs.values()], templates, rejects)
    direct = direct_tasks.build_direct_rows(direct_entries, usd_bounds, errors=rejects)
    for d_row in direct:
        d_row["scan_version"] = SCAN_VERSION

    write_jsonl(TASKS, tasks)
    write_jsonl(TEMPLATES, templates)
    write_jsonl(TERMS, terms)
    write_jsonl(DIRECT, direct)
    write_jsonl(REJECTS, rejects)
    info = {
        "scan_version": SCAN_VERSION, "date": time.strftime("%Y-%m-%d %H:%M"),
        "isaaclab": _isaaclab_commit(Path(isaaclab_tasks.__file__).parent),
        "isaac_sim": _isaac_sim_version(),
        "ids": len(ids), "manager": sum(t["kind"] == "manager" for t in tasks),
        "direct": sum(t["kind"] == "direct" for t in tasks),
        "direct_examples": len(direct), "direct_showcase": sum(d["showcase"] for d in direct),
        "templates": len(templates),
        "trainable_templates": sum(bool(t["trainable"]) for t in templates),
        "terms": len(terms), "generic_terms": sum(t["generic"] for t in terms), "rejects": len(rejects),
        "seconds": round(time.time() - started, 1),
    }
    SCAN_INFO.write_text(json.dumps(info, indent=2))
    return info, templates, direct, rejects


def _measure_usd_bounds(targets, rejects):
    """Open each unique (usd_path, variants) once via asset-library's
    `usd_facts.reference_bounds`. Imported here so Kit's `pxr` is already active."""
    import usd_facts
    out = {}
    for usd_path, variants in sorted(targets):
        try:
            bounds = usd_facts.reference_bounds(usd_path, dict(variants) if variants else None)
            if bounds is not None:
                out[(usd_path, variants)] = bounds
        except Exception as err:
            rejects.append({"usd_path": usd_path, "reason": f"{type(err).__name__}: {err}"[:500]})
    return out


def scan_terms(cfgs, templates, rejects):
    """terms.jsonl rows: every term the manager-based configs use, plus
    everything the mdp packages they come from export (and Isaac Lab's
    generic isaaclab.envs.mdp). A package that fails to import, or a term
    that can't be described, goes to rejects; the scan carries on."""
    objects = [pair for cfg in cfgs for pair in term_library.cfg_term_objects(cfg)]
    packages = {"isaaclab.envs.mdp"} | {term_library.mdp_package(getattr(obj, "__module__", "") or "")
                                        for _, obj in objects}
    for name in sorted(packages - {None}):
        try:
            package = importlib.import_module(name)
        except Exception as err:
            rejects.append({"mdp_package": name, "reason": f"{type(err).__name__}: {err}"[:500]})
            continue
        objects += [(None, obj) for obj in term_library.exported_terms(package)]
    rows = term_library.build_rows(objects, templates, errors=rejects)
    for row in rows:
        row["scan_version"] = SCAN_VERSION
    return rows


def _report(info, templates, direct, rejects):
    print(f"\nIsaac Lab {info['isaaclab']} on Isaac Sim {info['isaac_sim']}: {info['ids']} ids -- "
          f"{info['manager']} manager-based, {info['direct']} direct, {info['rejects']} rejected "
          f"({info['seconds']} s)")
    print(f"{info['terms']} terms ({info['generic_terms']} generic, from isaaclab.envs.mdp)")
    print(f"{info['direct_examples']} direct task groups ({info['direct_showcase']} showcase)")
    print(f"{info['templates']} templates, {info['trainable_templates']} with an RSL-RL training config:\n")
    print(f"{'family':38s} {'template':46s} {'variants':>8s} {'trainable':>9s}  MISSING  name deps")
    for t in sorted(templates, key=lambda t: (not t["trainable"], t["family"], t["template"])):
        deps = {e: d for e, d in t["name_dependencies"].items() if d["where"]}
        dep_text = ", ".join(f"{e}({len(d['where'])})" for e, d in deps.items())
        family = t["family"].replace("manager_based.", "")
        name = t["template"].split(":")[-1] + (f" [{t['robot_specific']}]" if t["robot_specific"] else "")
        print(f"{family:38s} {name:46s} {len(t['variants']):8d} "
              f"{len(t['trainable']):9d}  {len(t['missing']):7d}  {dep_text}")
    for r in rejects:
        label = (r.get("id") or r.get("template") or r.get("direct")
                 or r.get("mdp_package") or r.get("term") or r.get("usd_path"))
        print(f"REJECTED {label}: {r['reason'][:160]}")
    print(f"\nwritten: {OUT_DIR}")


def main():
    from isaaclab.app import AppLauncher
    AppLauncher(headless=True)
    try:
        info, templates, direct, rejects = scan()
        _report(info, templates, direct, rejects)
        code = 0
    except Exception:
        traceback.print_exc()
        code = 1
    # Hard exit: simulation_app.close() hangs now and then (see eval_headless.py).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
