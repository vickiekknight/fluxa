"""The robot catalogue written by build_robots.py, and helpers to spawn from it.

    assets = load_assets()             # every scanned folder/USD with morphology
    robots = load_robots()             # usable fixed-base two-finger manipulation arms
    spec = get_robot_spec("ur5e")      # exact id or unambiguous token match
    cfg = make_articulation_cfg(spec)  # Isaac Lab ArticulationCfg (inside Isaac Sim)

Two JSONL files live under `outputs/`:
  - `outputs/assets.jsonl`: every asset discovered across `cfg/sources.yaml`
    (arms, grippers, dexterous hands, quadrupeds, humanoids, mechanisms, props),
    classified purely from its 3D joint/body topology with `usable_for_fluxa`
    and `skip_reason`.
  - `outputs/robots.jsonl`: every manipulation arm with a two-finger gripper
    (native USD, converted URDF, auto-attached arm+gripper, plus Isaac Lab's
    built-in `franka` entry), with complete joint, gripper, actuator, gain, and
    default-pose specifications.

Stdlib + `common/jsonl.py` at import time; `isaaclab` is imported lazily inside
`make_articulation_cfg()` so pure-Python callers (`task_parser.py`, tests) need
no simulator.
"""
import importlib
import json
import re
import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = SKILL_ROOT.parent.parent.parent
sys.path.insert(0, str(SKILL_ROOT.parent))   # .agent/skills, for common/

from common.jsonl import read_jsonl, write_jsonl  # noqa: E402

OUT_DIR = SKILL_ROOT / "outputs"
CACHE_DIR = OUT_DIR / "cache"
COMPOSED_DIR = OUT_DIR / "composed_usds"
ASSETS_PATH = OUT_DIR / "assets.jsonl"
ROBOTS_PATH = OUT_DIR / "robots.jsonl"
REJECTS_PATH = OUT_DIR / "rejects.jsonl"
SCAN_INFO_PATH = OUT_DIR / "scan_info.json"

# Bump whenever usd_robot_facts.py, attach_gripper.py, or build_robots.py
# changes the schema or derivation of a RobotSpec.
CRAWLER_VERSION = 1

DEFAULT_ROBOT_ID = "franka"

_WORD_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens_for(*names: str) -> list[str]:
    """Search/matching tokens derived automatically from folder and file stems."""
    out: list[str] = []
    for raw in names:
        if not raw:
            continue
        lowered = raw.lower()
        for chunk in re.split(r"[^a-zA-Z0-9]+", raw):
            if not chunk:
                continue
            out.append(chunk.lower())
            for sub in _WORD_RE.findall(chunk):
                out.append(sub.lower())
        # Also keep compact alphanumeric forms like "ur5e", "so101", "fr3", "2f85".
        for tok in _ALNUM_TOKEN_RE.findall(lowered):
            out.append(tok)
    return list(dict.fromkeys(t for t in out if len(t) >= 2))


def builtin_franka_spec() -> dict:
    """Fallback spec for Isaac Lab's built-in FRANKA_PANDA_CFG so `franka` works
    even before `build_robots.py` has been run, and stays compatible with
    existing prompts and tests."""
    return {
        "robot_id": "franka",
        "source": "isaaclab_assets",
        "revision": "isaaclab",
        "crawler_version": CRAWLER_VERSION,
        "composition": "isaaclab_builtin",
        "arm_asset_id": "franka_panda",
        "gripper_asset_id": None,
        "usd_path": None,
        "urdf_path": None,
        "isaaclab_cfg": "isaaclab_assets:FRANKA_PANDA_CFG",
        "fix_root_link": True,
        "base_body_name": "panda_link0",
        "ee_body_name": "panda_hand",
        "tcp_offset_pos": [0.0, 0.0, 0.1034],
        "approach_axis_ee": [0.0, 0.0, 1.0],
        "arm_joint_names": [f"panda_joint{i}" for i in range(1, 8)],
        "arm_joint_limits": {
            "panda_joint1": [-2.8973, 2.8973],
            "panda_joint2": [-1.7628, 1.7628],
            "panda_joint3": [-2.8973, 2.8973],
            "panda_joint4": [-3.0718, -0.0698],
            "panda_joint5": [-2.8973, 2.8973],
            "panda_joint6": [-0.0175, 3.7525],
            "panda_joint7": [-2.8973, 2.8973],
        },
        "gripper": {
            "joint_names": ["panda_finger_joint1", "panda_finger_joint2"],
            "passive_joint_names": [],
            "mimic_joints": [],
            "open_pos": {"panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04},
            "close_pos": {"panda_finger_joint1": 0.0, "panda_finger_joint2": 0.0},
            "max_opening_m": 0.08,
            "closed_gap_m": 0.0,
        },
        "actuators": {
            "panda_shoulder": {
                "joint_names": ["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4"],
                "stiffness": 80.0,
                "damping": 4.0,
                "effort_limit_sim": 87.0,
                "velocity_limit_sim": 2.175,
            },
            "panda_forearm": {
                "joint_names": ["panda_joint5", "panda_joint6", "panda_joint7"],
                "stiffness": 80.0,
                "damping": 4.0,
                "effort_limit_sim": 12.0,
                "velocity_limit_sim": 2.61,
            },
            "gripper": {
                "joint_names": ["panda_finger_joint1", "panda_finger_joint2"],
                "stiffness": 2000.0,
                "damping": 100.0,
                "effort_limit_sim": 200.0,
                "velocity_limit_sim": 0.2,
            },
        },
        "default_joint_pos": {
            "panda_joint1": 0.0,
            "panda_joint2": -0.569,
            "panda_joint3": 0.0,
            "panda_joint4": -2.810,
            "panda_joint5": 0.0,
            "panda_joint6": 3.037,
            "panda_joint7": 0.741,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        },
        "mass_kg": 18.0,
        "reach_est_m": 0.855,
        "tokens": ["franka", "panda"],
        "cache_dir": " .agent/skills/robot-library/outputs/cache/franka".strip(),
    }


def _check_version(rows: list[dict], path: Path) -> list[dict]:
    stale = sum(r.get("crawler_version") != CRAWLER_VERSION for r in rows)
    if stale:
        raise ValueError(
            f"{stale} row(s) in {path} were written by an older crawler_version "
            f"(expected {CRAWLER_VERSION}); re-run build_robots.py"
        )
    return rows


def load_assets(path: Path = ASSETS_PATH) -> list[dict]:
    rows = read_jsonl(path)
    if not rows:
        return []
    return _check_version(rows, path)


def load_robots(path: Path = ROBOTS_PATH) -> list[dict]:
    rows = read_jsonl(path)
    if not rows:
        return [builtin_franka_spec()]
    checked = _check_version(rows, path)
    if not any(r["robot_id"] == DEFAULT_ROBOT_ID for r in checked):
        checked = [builtin_franka_spec(), *checked]
    return checked


def load_registry_dict(path: Path = ROBOTS_PATH) -> dict[str, dict]:
    """Return `{robot_id: spec_dict}` compatible with legacy `ROBOT_REGISTRY`."""
    reg: dict[str, dict] = {}
    for row in load_robots(path):
        entry = dict(row)
        # Keep backward-compatible top-level `urdf_path` / `ee_body_name` / `isaaclab_cfg`
        # keys expected by legacy callers (`task_parser.py`, `preview_scene.py`).
        entry.setdefault("urdf_path", row.get("urdf_path"))
        entry.setdefault("ee_body_name", row["ee_body_name"])
        entry.setdefault("isaaclab_cfg", row.get("isaaclab_cfg"))
        reg[row["robot_id"]] = entry
    return reg


def resolve_robot_id(query: str | None, registry: dict[str, dict] | None = None) -> str | None:
    """Match a natural-language robot name (e.g. 'ur5e', 'seeed devarm', 'so101',
    'panda') to a `robot_id` in `registry` using automatic token overlap.

    Returns `None` if `query` does not match any registered two-finger robot.
    """
    reg = registry if registry is not None else load_registry_dict()
    if not query:
        return None
    norm = query.strip().lower()
    if norm in reg:
        return norm

    q_tokens = set(tokens_for(norm))
    if not q_tokens:
        return None

    best_id = None
    best_score = (0, 0, 0)
    for rid, spec in reg.items():
        r_tokens = set(spec.get("tokens") or tokens_for(rid))
        overlap = q_tokens & r_tokens
        if not overlap:
            continue
        # Prefer more matched tokens, longer specific tokens (e.g. "ur5e" > "ur"),
        # and native/builtin over composed when tied on arm tokens alone.
        max_tok_len = max(len(t) for t in overlap)
        is_exact_arm = int(norm == (spec.get("arm_asset_id") or "").lower())
        score = (len(overlap), max_tok_len, is_exact_arm)
        if score > best_score:
            best_score = score
            best_id = rid
    return best_id


def explain_unavailable_robot(query: str, assets_path: Path = ASSETS_PATH) -> str | None:
    """If `query` matches a catalogued non-arm / non-two-finger asset (e.g. a
    quadruped or humanoid), return its topological skip reason for diagnostics."""
    q_tokens = set(tokens_for(query))
    if not q_tokens:
        return None
    best = None
    best_n = 0
    for row in load_assets(assets_path):
        if row.get("usable_for_fluxa"):
            continue
        r_tokens = set(row.get("tokens") or tokens_for(row.get("asset_id", "")))
        n = len(q_tokens & r_tokens)
        if n > best_n:
            best_n = n
            best = row
    if best and best_n > 0:
        return (
            f"{best['asset_id']} was classified as morphology={best['morphology']!r} "
            f"({best.get('skip_reason') or 'outside fixed-base two-finger arm scope'})"
        )
    return None


def get_robot_spec(robot_name_or_id: str, path: Path = ROBOTS_PATH) -> dict:
    reg = load_registry_dict(path)
    rid = resolve_robot_id(robot_name_or_id, reg)
    if rid is None:
        why = explain_unavailable_robot(robot_name_or_id)
        detail = f" ({why})" if why else ""
        raise KeyError(
            f"Robot {robot_name_or_id!r} is not in robot-library{detail}. "
            f"Available robots: {sorted(reg)}"
        )
    return reg[rid]


def resolve_usd_path(spec: dict) -> str | None:
    """Resolve `spec['usd_path']` against `REPO_ROOT`."""
    usd_rel = spec.get("usd_path")
    if not usd_rel:
        return None
    p = Path(usd_rel)
    return str(p if p.is_absolute() else (REPO_ROOT / p).resolve())


def _build_single_actuator_cfg(
    *,
    actuator_model: str,
    joint_names_expr: list[str],
    stiffness: float,
    damping: float,
    effort_limit: float | None,
    velocity_limit: float | None,
):
    """Instantiate an `ImplicitActuatorCfg`, `IdealPDActuatorCfg`, or `DCMotorCfg`."""
    from isaaclab.actuators import DCMotorCfg, IdealPDActuatorCfg, ImplicitActuatorCfg

    model = (actuator_model or "implicit").strip().lower()
    if model == "implicit":
        kw: dict = {
            "joint_names_expr": joint_names_expr,
            "stiffness": float(stiffness),
            "damping": float(damping),
        }
        if effort_limit is not None:
            kw["effort_limit_sim"] = float(effort_limit)
        if velocity_limit is not None:
            kw["velocity_limit_sim"] = float(velocity_limit)
        return ImplicitActuatorCfg(**kw)

    eff = float(effort_limit) if effort_limit is not None else 87.0
    vel = float(velocity_limit) if velocity_limit is not None else 2.5
    if model == "ideal_pd":
        return IdealPDActuatorCfg(
            joint_names_expr=joint_names_expr,
            stiffness=float(stiffness),
            damping=float(damping),
            effort_limit=eff,
            velocity_limit=vel,
        )
    if model == "dc_motor":
        return DCMotorCfg(
            joint_names_expr=joint_names_expr,
            stiffness=float(stiffness),
            damping=float(damping),
            effort_limit=eff,
            saturation_effort=1.5 * eff,
            velocity_limit=vel,
        )
    raise ValueError(
        f"Unsupported actuator_model={actuator_model!r}. "
        f"Expected one of ('implicit', 'ideal_pd', 'dc_motor')."
    )


def make_articulation_cfg(
    spec_or_id: dict | str,
    *,
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    enable_self_collisions: bool = True,
    activate_contact_sensors: bool = False,
    actuator_model: str = "implicit",
    solver_position_iteration_count: int = 8,
    solver_velocity_iteration_count: int = 0,
):
    """Construct an Isaac Lab `ArticulationCfg` from any `RobotSpec`.

    Supports swapping `actuator_model` (`'implicit'`, `'ideal_pd'`, `'dc_motor'`)
    and PhysX solver iteration counts for `reward-designer`'s held-out test set `H`.

    Must be called after `AppLauncher` has initialized Isaac Sim.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets.articulation import ArticulationCfg

    spec = get_robot_spec(spec_or_id) if isinstance(spec_or_id, str) else spec_or_id
    model = (actuator_model or "implicit").strip().lower()

    if spec.get("isaaclab_cfg"):
        mod_name, attr_name = spec["isaaclab_cfg"].split(":", 1)
        base_cfg = getattr(importlib.import_module(mod_name), attr_name)
        cfg = base_cfg.replace(prim_path=prim_path)
        if cfg.spawn.articulation_props is None:
            cfg.spawn.articulation_props = sim_utils.ArticulationRootPropertiesCfg()
        cfg.spawn.articulation_props.enabled_self_collisions = enable_self_collisions
        cfg.spawn.articulation_props.solver_position_iteration_count = int(solver_position_iteration_count)
        cfg.spawn.articulation_props.solver_velocity_iteration_count = int(solver_velocity_iteration_count)
        cfg.spawn.activate_contact_sensors = activate_contact_sensors
        if model != "implicit":
            swapped = {}
            for gname, act_cfg in cfg.actuators.items():
                eff = getattr(act_cfg, "effort_limit_sim", None) or getattr(act_cfg, "effort_limit", None)
                vel = getattr(act_cfg, "velocity_limit_sim", None) or getattr(act_cfg, "velocity_limit", None)
                kp_raw = act_cfg.stiffness if isinstance(act_cfg.stiffness, (int, float)) else 80.0
                kd_raw = act_cfg.damping if isinstance(act_cfg.damping, (int, float)) else 4.0
                swapped[gname] = _build_single_actuator_cfg(
                    actuator_model=model,
                    joint_names_expr=list(act_cfg.joint_names_expr),
                    stiffness=float(kp_raw),
                    damping=float(kd_raw),
                    effort_limit=float(eff) if isinstance(eff, (int, float)) else None,
                    velocity_limit=float(vel) if isinstance(vel, (int, float)) else None,
                )
            cfg = cfg.replace(actuators=swapped)
        return cfg

    usd_abs = resolve_usd_path(spec)
    if not usd_abs or not Path(usd_abs).is_file():
        raise FileNotFoundError(f"USD file for robot {spec.get('robot_id')!r} not found: {usd_abs}")

    actuators = {}
    for group_name, act in (spec.get("actuators") or {}).items():
        jnames = list(act.get("joint_names") or [])
        if not jnames:
            continue
        actuators[group_name] = _build_single_actuator_cfg(
            actuator_model=model,
            joint_names_expr=[f"^{re.escape(n)}$" for n in jnames],
            stiffness=float(act.get("stiffness", 0.0)),
            damping=float(act.get("damping", 0.0)),
            effort_limit=act.get("effort_limit_sim"),
            velocity_limit=act.get("velocity_limit_sim"),
        )

    init_joint_pos = {
        f"^{re.escape(k)}$": float(v)
        for k, v in (spec.get("default_joint_pos") or {}).items()
    }

    art_props_kwargs = {
        "enabled_self_collisions": enable_self_collisions,
        "solver_position_iteration_count": int(solver_position_iteration_count),
        "solver_velocity_iteration_count": int(solver_velocity_iteration_count),
    }
    # Do NOT pass `fix_root_link=True` for local USD robots: their stages already
    # author a clonable fixed root joint (`body0 = /Robot`, `body1 = /Robot/base`).
    # Setting `fix_root_link=True` causes Isaac Lab's `modify_articulation_root_properties`
    # to overwrite that joint with a `from_prim=None` world-origin joint that PhysX's
    # `Cloner` cannot translate across parallel envs in `InteractiveScene`.

    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_abs,
            activate_contact_sensors=activate_contact_sensors,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(**art_props_kwargs),
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=init_joint_pos),
        actuators=actuators,
        soft_joint_pos_limit_factor=1.0,
    )


def scan_info(path: Path = SCAN_INFO_PATH) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if Path(path).is_file() else None
