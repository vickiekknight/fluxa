"""asset_spec.json: what Isaac Sim measured about one asset (asset_probe.py).

    spec = load_spec("dishware_mug_a01")
    if spec and spec["usable"]: ...spec["collision"]["shape"], spec["mass"]["physx_kg"]...

The catalogue says what an asset's files claim; a spec says what happened
when it was simulated, for the assets a task actually uses. Specs live in
outputs/asset_specs/<asset_id>.json. Stdlib only, so the env builder can read
them anywhere.

assess() turns raw measurements into problems, each {code, message} like the
catalogue's warnings, and decides `usable`. Blocking problems make an asset
unusable for anything; the rest are facts a task may or may not care about
(a mug that tips over is fine to lift, not to pour from).
"""
import json
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
SPEC_DIR = SKILL_ROOT / "outputs" / "asset_specs"

# Bump when asset_probe.py changes what it measures or how; older specs are
# measured again on the next probe.
# 2: "at rest" judged from pose, not PhysX's noisy velocities
# 3: rest height measured both ways (rests_high), not only sinking
PROBE_VERSION = 3

PROBLEM_CODES = {
    "spawn_failed": "the asset could not be spawned and simulated",
    "falls_through": "it fell through the ground in at least one env",
    "sinks": "at rest, it sits partly inside the ground",
    "rests_high": "at rest, its visual bottom floats above the ground: the collision "
                  "shape reaches below the visual mesh",
    "does_not_settle": "it kept moving (more than 1 mm or 0.5 deg in its last 0.5 s): jitter, rolling, rocking",
    "drifts": "it slid or rolled away from where it was dropped",
    "tips_over": "it doesn't stay upright when dropped upright",
    "mass_mismatch": "PhysX's mass disagrees with the catalogue's",
    "convexity_estimated": "the mesh isn't watertight, so its solidity is a voxel estimate",
    "not_probed": "the probe doesn't handle this kind of asset yet",
}
BLOCKING = {"spawn_failed", "falls_through", "sinks", "does_not_settle", "not_probed"}

# At rest, lower than this into the ground counts as sinking: collision too
# coarse, or contact offsets wrong.
SINK_M = 0.005
# At rest, higher than this above where the visual bottom would touch the
# ground counts as resting high. Not blocking -- physics is still consistent
# -- but the visible gap misleads anything judging rollouts by eye (a VLM),
# and the shape a gripper touches isn't the one rendered.
RESTS_HIGH_M = 0.005
# Less than this fraction of envs at rest by the end is "does not settle".
SETTLED_MIN = 0.9
# Further than this from the drop point is drifting. A 2 cm drop onto flat
# ground moves an upright object a few millimetres at most.
DRIFT_M = 0.02
# More than this fraction of envs tilted past TIP_DEG is "tips over".
TIPPED_MAX = 0.1
TIP_DEG = 30.0
MASS_TOLERANCE = 0.05


def spec_path(asset_id, spec_dir=SPEC_DIR):
    return Path(spec_dir) / f"{asset_id}.json"


def load_spec(asset_id, spec_dir=SPEC_DIR):
    path = spec_path(asset_id, spec_dir)
    return json.loads(path.read_text()) if path.is_file() else None


def save_spec(spec, spec_dir=SPEC_DIR):
    path = spec_path(spec["asset_id"], spec_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(spec, indent=2))
    tmp.replace(path)
    return path


ISAAC_SIM_VERSION_FILE = Path("/isaac-sim/VERSION")


def isaac_sim_version():
    """The installed Isaac Sim version, e.g. "5.1.0-rc.19", or None outside
    the container. A spec measured on another version may not hold: physics
    changes between releases, and on 2026-11-18 specs measured on 5.0 were
    being reused on 5.1."""
    try:
        return ISAAC_SIM_VERSION_FILE.read_text().strip().split("+")[0] or None
    except OSError:
        return None


def is_current(spec, row, collision, sim_version=None):
    """Whether a saved spec still describes this asset, probed this way, on
    this Isaac Sim (sim_version defaults to the installed one)."""
    sim_version = sim_version or isaac_sim_version()
    return bool(spec) and spec.get("probe_version") == PROBE_VERSION \
        and spec.get("package_hash") == row.get("package_hash") \
        and spec.get("revision") == row.get("revision") \
        and spec.get("isaac_sim") == sim_version \
        and spec.get("collision", {}).get("shape") == collision


def assess(measured, row, convexity=None):
    """(problems, usable) from a probe worker's measurements of `row`."""
    problems = []

    def add(code, message):
        problems.append({"code": code, "message": message})

    if convexity and convexity.get("method") == "voxel":
        add("convexity_estimated", f"solidity {convexity.get('solidity')} is a voxel estimate")
    if not measured or measured.get("status") != "ok":
        add("spawn_failed", (measured or {}).get("error") or "the probe worker reported nothing")
        return problems, False

    settle = measured["settle"]
    if settle["fell_through_fraction"] > 0:
        add("falls_through", f"{settle['fell_through_fraction']:.0%} of envs fell through the ground")
    if settle["sink_max_m"] is not None and settle["sink_max_m"] > SINK_M:
        add("sinks", f"rests up to {settle['sink_max_m'] * 1000:.1f} mm inside the ground")
    rest_error = settle.get("rest_height_error_m")
    if rest_error is not None and rest_error > RESTS_HIGH_M:
        add("rests_high", f"rests {rest_error * 1000:.1f} mm above where its visual bottom "
                          f"would touch the ground")
    if settle["settled_fraction"] < SETTLED_MIN:
        add("does_not_settle", f"only {settle['settled_fraction']:.0%} of envs came to rest "
                               f"within {measured['seconds']} s")
    if settle["drift_max_m"] > DRIFT_M:
        add("drifts", f"moved up to {settle['drift_max_m'] * 100:.1f} cm from where it was dropped")
    if settle["tipped_fraction"] > TIPPED_MAX:
        add("tips_over", f"{settle['tipped_fraction']:.0%} of envs ended tilted past {TIP_DEG:.0f} deg")

    physx_kg, catalogue_kg = measured["mass"]["physx_kg"], row.get("mass_kg")
    if physx_kg and catalogue_kg and abs(physx_kg / catalogue_kg - 1) > MASS_TOLERANCE:
        add("mass_mismatch", f"PhysX {physx_kg:.4g} kg, catalogue {catalogue_kg:.4g} kg")

    return problems, not any(p["code"] in BLOCKING for p in problems)
