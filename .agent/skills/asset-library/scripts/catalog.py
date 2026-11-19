"""The asset catalogue: one JSON line per asset, written by build_catalog.py.

    entries = load_catalog()
    small = [e for e in entries if e.kind == "rigid" and (e.mass_kg or 1e9) < 3.0]

Stdlib only, so anything can read it: the host-side crawler, a container-side
env builder, the tests.

Two kinds of facts, kept apart on purpose:
  - the catalogue: what an asset's files say, read with OpenUSD without
    simulating. Cheap enough to do for every asset.
  - the asset probe's asset_spec.json (not built yet): what Isaac Sim
    measures for the few assets a task actually uses.
A catalogue entry is enough to shortlist an asset, never to promise it
simulates well.
"""
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

DEFAULT_CATALOG = Path(__file__).resolve().parent.parent / "outputs" / "catalog.jsonl"

# Bump when build_catalog.py changes what an entry contains or how a field is
# derived: entries written by an older version are read again on the next
# build, so the catalogue never mixes the two.
CRAWLER_VERSION = 5

# Every catalogue warning is {"code": one of these, "message": the detail}.
# Codes are what search and the env builder filter on; messages are for people.
WARNING_CODES = {
    "joint_maybe_radians": "a revolute limit so narrow it was probably written in radians",
    "joint_no_bodies": "a joint connects no bodies, so it does nothing in sim",
    "joint_to_world": "a joint attaches a body to the world (fixed: it can't move)",
    "mass_unknown": "some rigid bodies have only a density, so the mass isn't known",
    "impossible_density": "mass is too high for the object's size: mass or scale is wrong",
    "metadata_mass_mismatch": "scene mass and SimReady metadata disagree",
    "metadata_size_mismatch": "measured size and SimReady metadata disagree",
    "metadata_body_count_mismatch": "rigid-body count and SimReady metadata disagree",
    "no_geometry": "nothing to measure a bounding box from",
    "root_transform": "the default prim has its own transform; size is measured without it",
    "not_z_up": "the stage is not Z-up; Isaac Lab is",
}

# What an asset is, by how Isaac Lab would have to spawn it -- which decides
# the task templates that can use it:
#   rigid        one rigid body, no joints            -> RigidObjectCfg
#   articulated  at least one joint that moves        -> ArticulationCfg
#   static       no rigid bodies                      -> scenery; never moves
#   compound     several bodies, no moving joints     -> no template takes it yet
KINDS = ("rigid", "articulated", "static", "compound")

# Name parts like a01 or b15 say which variant of a design an asset is, not
# what it is, so they are not search words.
_VARIANT_CODE = re.compile(r"^[a-z]\d{2}$")
# camelCase and acronym splitting: rubberMallet -> rubber, Mallet; IV -> IV.
_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
# Words in a label: "IV poles & carts" -> iv, poles, carts; "x-ray" stays whole.
_LABEL_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass
class CatalogEntry:
    asset_id: str                 # folder name, unique within a source
    source: str                   # Hugging Face repo id
    revision: str
    package_hash: str | None      # com.nvidia.simready.packaging.json sha256
    crawler_version: int
    root_usd: str                 # relative to the repo root (absolute if outside it)
    # Variant selections the facts were read under. The env builder must pass
    # the same to UsdFileCfg.variants, or it spawns a different asset.
    variants: dict
    kind: str                     # one of KINDS
    tokens: list                  # search words: name parts + Wikidata class
    labels: dict                  # semantics labels by type: wikidata_class, wikidata_qcode, material
    rigid_bodies: int
    kinematic_bodies: int
    articulation_root: bool
    joints: list                  # {name, type, body0, body1, axis, lower, upper, units, drive}
    mass_kg: float | None
    mass_source: str | None       # "scene" (authored masses) | "metadata" | None
    size_m: list | None           # bounding box [x, y, z]
    bbox_min_m: list | None       # where the origin sits: z min 0 means it rests on its origin
    bbox_max_m: list | None
    meters_per_unit: float
    up_axis: str
    colliders: dict               # collision approximation (or shape type) -> count
    physics_materials: list       # {name, density, static_friction, dynamic_friction, restitution}
    license: str | None
    profile: str | None           # SimReady validation profile, e.g. Robotics-Prop
    has_textures: bool
    thumbnail: str | None         # relative to the repo root
    warnings: list                # {code, message}: where the files disagree with themselves or look wrong


def tokens_for(asset_id, labels=None):
    """Search words for an asset, lowercase, in order, without repeats.

    handTool_hammer_rubberMallet_a01 -> hand, tool, hammer, rubber, mallet;
    the Wikidata class label (e.g. "waste container") is added after them.
    """
    words = []
    for part in asset_id.split("_"):
        if _VARIANT_CODE.match(part):
            continue
        words += [word.lower() for word in _WORD.findall(part)]
    for label in (labels or {}).get("wikidata_class", []):
        words += _LABEL_WORD.findall(label.lower())
    return list(dict.fromkeys(words))


def classify(rigid_bodies, joints):
    """One of KINDS from the rigid-body count and the joints (dicts with "type")."""
    if rigid_bodies == 0:
        return "static"
    if any(joint["type"] != "fixed" for joint in joints):
        return "articulated"
    if rigid_bodies == 1 and not joints:
        return "rigid"
    return "compound"


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    """Write dicts one per line, atomically, so a crash never leaves half a catalogue."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    tmp.replace(path)


def load_catalog(path=DEFAULT_CATALOG):
    """The catalogue as CatalogEntry objects.

    Raises if an entry is from a different CRAWLER_VERSION: its fields may not
    match, and build_catalog.py would re-read it anyway.
    """
    entries = []
    names = {f.name for f in fields(CatalogEntry)}
    for row in read_jsonl(path):
        if row.get("crawler_version") != CRAWLER_VERSION:
            raise ValueError(
                f"{row.get('asset_id')} was catalogued by crawler version "
                f"{row.get('crawler_version')}, this is {CRAWLER_VERSION}: run build_catalog.py")
        entries.append(CatalogEntry(**{k: v for k, v in row.items() if k in names}))
    return entries


def to_row(entry):
    return asdict(entry)
