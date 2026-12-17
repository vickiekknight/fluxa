---
name: task-library
description: Catalogue the tasks Isaac Lab implements, as examples for fluxa's env builder -- for each manager-based task family and each direct task class, its scene entities, roles, bounds, support relations (`on`) and robot-/support-relative layout, where objects start and goals appear, which reward, observation, event and termination terms (or direct Python methods and reward scales) it uses, every place it names a particular asset's joints or parts, and its training budget -- plus a term library of every MDP building block (reward, observation, event, termination, curriculum function, action and command config) with its params, what it needs from the scene, how tasks use it and its source. Fluxa never builds an env by filling one of these in; it reads them to learn how tasks are laid out and scored. Use when asked which tasks Isaac Lab ships, which terms exist for something (a reward for lifting, an observation of an object's pose), how a kind of task (lift, push, open a drawer, peg insertion...) is usually set up or rewarded, or to rescan after Isaac Lab changes.
---

# task-library

Reads what Isaac Lab ships instead of keeping a hand-written list, so fluxa's
env builder has worked examples to learn from. The env builder authors each
scene and MDP itself; nothing here is a form for it to fill in.

Isaac Lab's manager-based tasks are configs: a base config defines a task
family (rewards, resets, goals) and per-robot configs complete it. This skill
loads those configs and records, per family ("template"), how the task was
built: what is in the scene and what role each thing plays, where things
start and where goals are sampled, which terms score it and with what
parameters, and which particular joint or body names those terms rely on.

```
scan_tasks.py (inside Isaac Sim) --> outputs/tasks.jsonl       one row per gym id
                                     outputs/templates.jsonl   one row per manager-based family (base config)
                                     outputs/direct.jsonl      one row per direct (family, env_class)
                                     outputs/terms.jsonl       one row per term: the building blocks
                                     outputs/scan_info.json    Isaac Lab / Isaac Sim versions, counts
                                     outputs/rejects.jsonl     configs that failed to load
list_tasks.py                    --> outputs/usable_tasks.txt  the RSL-RL training tasks, by family
```

## Scan
```bash
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/task-library/scripts/scan_tasks.py
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/task-library/scripts/list_tasks.py
```
About a minute, headless; nothing trains. Rerun after any Isaac Lab or Isaac
Sim change (`scan_info.json` records which versions were scanned) and after
`SCAN_VERSION` in `scripts/task_catalog.py` changes.

## What a template holds
Field meanings are in `scripts/task_catalog.py`. The main ones:

| Field | Meaning |
|---|---|
| `entities` | scene entities with a role (robot, object, fixture, ground, light, sensor) and local `bounds` (`size_m`, `bbox_min_m`, `bbox_max_m`, `scale`, `source`: collider first, visual fallback, or procedural shape) |
| `regions` | placements, start regions (reset ranges), goal regions (command ranges, in the robot's frame), initial joint states |
| `relations` | inferred support relations (`{subject, relation: "on", target, clearance_m}`) |
| `layout` | positions, start boxes and goal boxes relative to the primary robot base (`from_robot_m`) and support surface (`above_support_*`), so an example carries over to another robot or table height |
| `terms` | every reward, termination, observation, event and curriculum term: its function and the params the config passes (lift's `lifting_object`: `object_is_lifted`, `minimal_height` 0.04, weight 15), plus event mode and observation noise. Entity params are written `{entity, role, joints, bodies}`. Actions and commands record their settings (joint names, scale, goal ranges). Params a function takes by default aren't listed |
| `name_dependencies` | per scene entity, the joint/body/prim names the task relies on, and where. The open-drawer task names its cabinet's `drawer_top_joint` in several places: a term like that needs the joint of whatever is being opened |
| `sim`, `budget` | dt, decimation, episode length; RSL-RL iterations |
| `trainable` | variants with an RSL-RL training config: the ones with a training budget and a baseline to compare against |
| `missing`, `examples` | how Isaac Lab itself split a task from its robots: the base config's MISSING fields and how each robot variant set them. A record of Isaac Lab's practice, not slots for fluxa to fill |

Direct tasks (one Python class, logic in code rather than manager configs) are
recorded separately in `outputs/direct.jsonl` (see below).

## The term library
A term is one piece of a manager-based task's MDP: a reward, observation,
event, termination or curriculum function (or a `ManagerTermBase` class, which
keeps state), or an action or command config. The env builder composes a new
task's MDP from these, and writes a new term only when none fits. `terms.jsonl`
holds every term the scanned configs use plus everything their `mdp` packages
export, one row each, keyed by where it's defined (task packages re-export the
generic ones; those are one row). Fields are in `scripts/task_catalog.py`:

| Field | Meaning |
|---|---|
| `kind`, `manager`, `generic` | function, class, action_cfg or command_cfg; which manager it belongs to; whether it's from `isaaclab.envs.mdp` or a task's own |
| `params` | its signature without what the manager passes (`env`, `env_ids`): name, default (`REQUIRED` if none), annotation, and whether it points at a scene entity |
| `needs` | what it needs from the task: scene entities (the entity it names by default, the roles of what tasks point it at, whether they pick joints or bodies), a command it tracks, another term it changes |
| `fields`, `required` | action and command configs: their settings, and which have no default |
| `used_by` | every template term using it, with params and weight (or settings) |
| `summary`, `source` | docstring's first paragraph; its code, as an example of how terms are written |

## Direct tasks as examples
Isaac Lab's contact-rich assembly and dexterous tasks (Factory, Forge, AutoMate,
Shadow / Allegro in-hand manipulation, and the direct version of Franka-Cabinet)
are `DirectRLEnv` / `DirectMARLEnv` classes rather than manager configs.
`outputs/direct.jsonl` holds one row per `(family, env_class)` (`showcase: true`
flags the `cartpole_showcase` space demos):

| Field | Meaning |
|---|---|
| `entities`, `relations`, `layout` | scene entities from `cfg`, nested `cfg.task` / `cfg.tasks`, and `_setup_scene` code, with collider/shape `bounds`, `on` relations and robot-/support-relative layout |
| `spaces`, `sim`, `budget` | action, observation and state sizes/shapes (`obs_order` / `state_order` when named), dt/decimation/episode length, and RSL-RL or rl_games iteration budget |
| `reward_scales`, `events`, `randomization` | scalar reward weights, bonuses, penalties and thresholds from `cfg` / `task`; `EventTermCfg`s on `cfg.events` plus observation/reset noise settings |
| `part_names` | hard-coded joint, body and prim names in `cfg` or Python AST (`find_joints`, `find_bodies`, `.body_names.index`, `GetPrimAtPath`), labeled with what each part is (`left_finger_body`, `fingertip_body`, `drawer_joint`, ...) |
| `methods` | source text of `reward` (`_get_rewards`), `observation` (`_get_observations`), `termination` (`_get_dones`), `reset` (`_reset_idx`), `action` and `scene`, plus 1-hop direct helpers (`compute_rewards`, `super()._get_rewards`, `_update_rew_buf`, ...) |
| `variant_differences` | what changes across non-Play variants sharing the same env class (PegInsert vs GearMesh vs NutThread) |

## Deferred to env-builder
- retrieving the closest examples for a request, and success predicates tied to
  workspace/asset probes

## Tests
```bash
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/task-library/tests/test_extract.py
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/task-library/tests/test_term_library.py
docker compose exec fluxa /isaac-sim/python.sh \
  /isaac-sim/fluxa/.agent/skills/task-library/tests/test_direct_tasks.py
```
