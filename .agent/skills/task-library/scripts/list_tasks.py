"""Write the list of Isaac Lab tasks fluxa can use.

    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/task-library/scripts/list_tasks.py

Reads the catalogue scan_tasks.py wrote (stdlib only, no Isaac Sim) and
writes outputs/usable_tasks.txt, grouped by template. A task is usable as a
training example when it is:
  - manager-based: built from config, so its scene, regions and terms can be
    read (direct tasks are code)
  - trained with RSL-RL: it has an RSL-RL config, fluxa's trainer, so it has a
    training budget and can be trained as a baseline
  - a training setup: not a Play variant (the same task set up for watching
    a trained policy) and not a ROS deploy variant (for running one on a
    real robot)
Rerun it after every scan.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_catalog import OUT_DIR, load_tasks, load_templates, scan_info  # noqa: E402

OUT = OUT_DIR / "usable_tasks.txt"


def is_deploy(task):
    return "-ROS-" in task["id"]


def is_usable(task):
    return (task["kind"] == "manager" and "rsl_rl" in task["agents"]
            and not task["play"] and not is_deploy(task))


def render(tasks, templates, info):
    usable = [t for t in tasks if is_usable(t)]
    by_template = defaultdict(list)
    for t in usable:
        by_template[t["template"]].append(t)
    names = {tpl["template"]: tpl for tpl in templates}

    rsl = [t for t in tasks if "rsl_rl" in t["agents"]]
    lines = []
    if info:
        lines.append(f"Isaac Lab {info['isaaclab']} on Isaac Sim {info['isaac_sim']}, scanned {info['date']}")
    lines += [
        f"{len(usable)} usable tasks in {len(by_template)} templates",
        "",
        f"Left out, of {len(tasks)} registered ids: "
        f"{sum(t['kind'] == 'direct' for t in tasks)} direct (code, not config), "
        f"{sum(t['kind'] == 'manager' and 'rsl_rl' not in t['agents'] for t in tasks)} manager-based "
        f"without an RSL-RL config, and of those with one, "
        f"{sum(t['kind'] == 'manager' and t['play'] for t in rsl)} Play and "
        f"{sum(t['kind'] == 'manager' and is_deploy(t) for t in rsl)} ROS deploy variants.",
        "[robot] after a template: its base was written for that robot (a copy, not",
        "the generic template).",
    ]
    for key in sorted(by_template, key=lambda k: (names.get(k, {}).get("family", ""), k)):
        tpl = names.get(key, {})
        robot = f" [{tpl['robot_specific']}]" if tpl.get("robot_specific") else ""
        group = sorted(by_template[key], key=lambda t: t["id"])
        lines.append(f"\n{tpl.get('family', '?').replace('manager_based.', '')} -- "
                     f"{key.split(':')[-1]}{robot}  ({len(group)})")
        lines += [f"    {t['id']}" for t in group]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    text = render(load_tasks(), load_templates(), scan_info())
    args.out.write_text(text)
    print(text)
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
