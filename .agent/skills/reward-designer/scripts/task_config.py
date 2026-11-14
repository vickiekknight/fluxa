"""Load a stage config, resolving `extends:` overlays.

    cfg = load_config("cfg/tasks/lift.yaml")

A task config names a base with `extends: ../reach.yaml` (relative to its own
file) and lists only what differs. Mappings merge recursively; scalars and
lists replace, so a task's `env_context.scene_entities` is its own list rather
than reach's with lift's appended. One base means the Eureka settings (K,
iterations, retry policy, docker paths) cannot drift between tasks -- the
failure make_smoke_config.py exists to prevent for reach_smoke.yaml.

Pure stdlib + pyyaml, so it loads host-side as well as in the container.
"""
from pathlib import Path

import yaml


def deep_merge(base, override):
    """Return base updated by override; nested mappings merge, the rest replaces."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path, _seen=None):
    path = Path(path).resolve()
    seen = _seen or set()
    if path in seen:
        raise ValueError(f"config extends cycle through {path}")
    seen.add(path)

    with open(path) as handle:
        cfg = yaml.safe_load(handle) or {}

    base = cfg.pop("extends", None)
    if base is None:
        return cfg
    return deep_merge(load_config(path.parent / base, seen), cfg)
