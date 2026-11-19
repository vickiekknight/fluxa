"""Find catalogue assets for a natural-language object description.

    result = search(rows, "coffee mug", Requirements(kinds=("rigid",), max_mass_kg=3.0))
    result.chosen, result.ranked[:5], result.pool["train"], result.pool["holdout"]

Run inside the container, from the repo root on the host:

    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/scripts/search_assets.py "coffee mug"

    ... "hammer" --kind rigid --max-mass 3 --max-min-side 0.08
    ... --request "train the franka to lift a coffee mug"   # parse, then search each object
    ... "mug" --no-llm                                       # words only, reproducible

Four stages. Like task_parser, the LLM is optional and never decides facts:
  1. Filter by code with Requirements: kind, mass, size, and warning codes
     that make an asset unusable (catalog.WARNING_CODES). Who sets the
     requirements is the caller's business -- the task library will, from
     the task's open slots; for now the CLI flags do.
  2. Rank by words: the query's words against each asset's name and
     Wikidata-class words (catalogue `tokens`) and its material labels; the
     head noun counts double. Gemini can first add other names for the same
     kind of object ("cup" for "mug"), because an asset's name only has the
     words its author picked. An added word only stands in for the head noun
     of an asset that lacks it, and never adds up with others.
  3. Pick: Gemini reorders the near-best matches (those scoring at least
     POOL_FRACTION of the best), told which object it is choosing for and
     the whole request. It can only return asset_ids it was shown, so it
     can't invent an asset or reach far down the ranking; without it, the
     best-scoring asset is chosen.
  4. Pool, for domain randomization over objects: those same near-best
     matches, split into train and holdout by a hash of each asset_id. The
     split depends on nothing else, so it never changes between runs or
     between searches; the chosen asset is always in train.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))
# .agent/skills, for common/ (task parser, Gemini settings, .env loading).
sys.path.insert(0, str(_SCRIPTS.parent.parent))

from catalog import CRAWLER_VERSION, DEFAULT_CATALOG, WARNING_CODES, read_jsonl  # noqa: E402

# Warning codes that make an asset unusable for a task that moves it: wrong
# physics (impossible_density), parts that come apart (joint_no_bodies), or a
# body pinned in place (joint_to_world). The rest are informational unless a
# task says otherwise -- joint_maybe_radians only matters if the task moves
# that joint, so an articulated task would add it.
DEFAULT_BLOCKING = ("impossible_density", "joint_no_bodies", "joint_to_world")

# Weight of a match by where the word was found, and by where it came from.
NAME_WEIGHT = 1.0            # asset name or Wikidata class (catalogue tokens)
MATERIAL_WEIGHT = 0.5        # material label: "steel mug" should prefer steel
# A word Gemini added can stand in for the head noun of an asset that doesn't
# match it ("cup" for "mug"), at this fraction of the head's weight. Only the
# best one counts and only in names: on 2026-11-15, letting added words add up
# let "kitchen", "beverage", "ceramic" and "handle" lift bottles and trays
# into a mug search, and a cup above every mug.
EXPANSION_WEIGHT = 0.6
HEAD_WEIGHT = 2.0            # the query's head noun (see query_weights)

# Pool members score at least this fraction of the best score.
POOL_FRACTION = 0.75
DEFAULT_HOLDOUT = 0.2
# How many of the top-ranked assets Gemini may reorder.
PICK_SHORTLIST = 20

_STOPWORDS = {
    "a", "an", "the", "of", "with", "and", "or", "to", "for", "on", "in", "at", "from",
    "that", "this", "these", "those", "some", "any", "i", "me", "my", "it", "its",
    "can", "could", "be", "is", "are", "one", "object", "thing",
}
_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def singular(word):
    """Crude English singular, applied to both sides so "mugs" meets "mug"."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes", "zes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def words_of(text):
    """Lowercase search words of a phrase, without stopwords, singular."""
    return list(dict.fromkeys(
        singular(w) for w in _WORD.findall(text.lower()) if w not in _STOPWORDS))


def query_weights(text):
    """{word: weight} for a query. The head noun -- what the object *is* --
    counts double, so "coffee mug" prefers mugs to coffee: it is the last word,
    or the word before "of" ("mug of coffee")."""
    raw = _WORD.findall(text.lower())
    head = raw[raw.index("of", 1) - 1] if "of" in raw[1:] else None
    words = words_of(text)
    if head is None or head in _STOPWORDS:
        head = words[-1] if words else None
    else:
        head = singular(head)
    return {word: HEAD_WEIGHT if word == head else 1.0 for word in words}


@dataclass
class Requirements:
    """What an asset must be for the slot it's searched for. None = no limit."""
    kinds: tuple = ()                      # catalog.KINDS; empty = any kind
    min_mass_kg: float | None = None
    max_mass_kg: float | None = None
    max_side_m: float | None = None        # largest bounding-box side
    max_min_side_m: float | None = None    # smallest side, e.g. what a gripper closes around
    blocking_warnings: tuple = DEFAULT_BLOCKING

    def __post_init__(self):
        unknown = set(self.blocking_warnings) - set(WARNING_CODES)
        if unknown:
            raise ValueError(f"unknown warning codes {sorted(unknown)}; see catalog.WARNING_CODES")

    def reasons_to_reject(self, row):
        """Why `row` fails these requirements; empty if it passes."""
        reasons = []
        if self.kinds and row["kind"] not in self.kinds:
            reasons.append(f"kind is {row['kind']}")
        mass, size = row.get("mass_kg"), row.get("size_m")
        if (self.min_mass_kg is not None or self.max_mass_kg is not None) and mass is None:
            reasons.append("mass unknown")
        elif self.min_mass_kg is not None and mass < self.min_mass_kg:
            reasons.append("too light")
        elif self.max_mass_kg is not None and mass > self.max_mass_kg:
            reasons.append("too heavy")
        if (self.max_side_m is not None or self.max_min_side_m is not None) and not size:
            reasons.append("size unknown")
        else:
            if self.max_side_m is not None and max(size) > self.max_side_m:
                reasons.append("too long")
            if self.max_min_side_m is not None and min(size) > self.max_min_side_m:
                reasons.append("too thick")
        blocked = {w["code"] for w in row.get("warnings", [])} & set(self.blocking_warnings)
        reasons += [f"warning {code}" for code in sorted(blocked)]
        return reasons


@dataclass
class SearchResult:
    query: str
    request: str | None
    words: list                    # the query's own words
    expanded_words: list           # related words Gemini added (empty without it)
    requirements: dict
    candidates: int                # assets that passed the requirements
    filtered_out: dict             # rejection reason -> count
    ranked: list                   # [{asset_id, score, matched}], best first
    chosen: str | None
    picked_by: str                 # "gemini" | "words" | "none"
    pick_reason: str | None
    pool: dict = field(default_factory=lambda: {"train": [], "holdout": []})

    def to_dict(self):
        return asdict(self)


def is_holdout(asset_id, fraction):
    """Deterministic train/holdout assignment from the asset_id alone."""
    digest = hashlib.sha1(asset_id.encode()).hexdigest()
    return int(digest[:8], 16) / 0x100000000 < fraction


def score(row, weights, expanded_words=()):
    """(score, matched words) of one asset for query weights (query_weights).
    Normalised by the query's own weights, so 1.0 means every word of the
    query matched a name word."""
    names = {singular(t) for t in row.get("tokens", [])}
    materials = {singular(w) for label in row.get("labels", {}).get("material", [])
                 for w in _WORD.findall(label.lower().replace("_", " "))}
    total, matched = 0.0, []
    for word, weight in weights.items():
        if word in names:
            total += weight * NAME_WEIGHT
            matched.append(word)
        elif word in materials:
            total += weight * MATERIAL_WEIGHT
            matched.append(word)
    head = next((word for word, weight in weights.items() if weight == HEAD_WEIGHT), None)
    if head is not None and head not in matched:
        synonym = next((word for word in expanded_words if word in names), None)
        if synonym is not None:
            total += weights[head] * EXPANSION_WEIGHT * NAME_WEIGHT
            matched.append(synonym)
    norm = sum(weights.values())
    return (total / norm if norm else 0.0), matched


def search(rows, query, requirements=None, *, request=None, expander=None, picker=None,
           top=10, holdout_fraction=DEFAULT_HOLDOUT):
    """Search catalogue rows (dicts) for `query`.

    expander(query, request) -> extra words, and picker(query, request, shortlist)
    -> (ordered asset_ids, reason), are optional; gemini_expander and
    gemini_picker are the real ones, and tests pass stubs.
    """
    requirements = requirements or Requirements()
    weights = query_weights(query)
    query_words = list(weights)
    expanded = []
    if expander is not None and query_words:
        expanded = [w for w in dict.fromkeys(singular(w) for w in expander(query, request))
                    if w not in query_words and w not in _STOPWORDS]

    passing, rejected = [], Counter()
    for row in rows:
        reasons = requirements.reasons_to_reject(row)
        if reasons:
            rejected.update(reasons)
        else:
            passing.append(row)

    scored = []
    for row in passing:
        value, matched = score(row, weights, expanded)
        if value > 0:
            scored.append((value, len(row.get("warnings", [])), row["asset_id"], matched, row))
    # Best score first; then fewer warnings; then a stable order by id.
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    ranked = [{"asset_id": aid, "score": round(value, 3), "matched": matched}
              for value, _, aid, matched, _ in scored]

    # The near-best matches: the pool, and all Gemini may choose from. On
    # 2026-11-17, picking from anything ranked let "plate" become a mug that
    # only matched the stand-in word "dishware", while real plates scored higher.
    near = [item for item in scored if item[0] >= POOL_FRACTION * scored[0][0]] if scored else []

    chosen, picked_by, reason = (ranked[0]["asset_id"], "words", None) if ranked else (None, "none", None)
    if picker is not None and near:
        shortlist = [row for *_, row in near[:PICK_SHORTLIST]]
        allowed = {row["asset_id"] for row in shortlist}
        order, reason = picker(query, request, shortlist)
        order = [aid for aid in order if aid in allowed]     # it can't invent an asset
        if order:
            chosen, picked_by = order[0], "gemini"
        else:
            reason = None

    pool = {"train": [], "holdout": []}
    for _, _, aid, _, _ in near:
        side = "holdout" if aid != chosen and is_holdout(aid, holdout_fraction) else "train"
        pool[side].append(aid)

    return SearchResult(
        query=query, request=request, words=query_words, expanded_words=expanded,
        requirements=asdict(requirements), candidates=len(passing),
        filtered_out=dict(rejected.most_common()), ranked=ranked[:top], chosen=chosen,
        picked_by=picked_by, pick_reason=reason, pool=pool)


# ------------------------------------------------------------------------ Gemini

def _gemini(prompt, schema):
    """One structured-output call, retried like task_parser's. Raises if every
    attempt fails; callers fall back to words only."""
    from common.gemini import make_client
    from common.task_parser import DEFAULT_LLM_MODEL, LLM_MAX_ATTEMPTS, LLM_RETRY_DELAY_S

    client = make_client()
    for attempt in range(1, LLM_MAX_ATTEMPTS + 1):
        try:
            response = client.models.generate_content(
                model=DEFAULT_LLM_MODEL, contents=prompt,
                config={"response_mime_type": "application/json", "response_schema": schema})
            if response.parsed is None:
                raise ValueError(f"no parseable output: {response.text!r}")
            return response.parsed
        except Exception:
            if attempt == LLM_MAX_ATTEMPTS:
                raise
            time.sleep(LLM_RETRY_DELAY_S)


def gemini_expander(query, request):
    from pydantic import BaseModel, Field

    class _Expansion(BaseModel):
        words: list[str] = Field(description="Related single lowercase English words.")

    prompt = (
        "A 3D asset library names its assets with a few English words, like "
        "'kitchenware_cup', 'handTool_hammer_rubberMallet' or 'food_produce_onion'. "
        f"Give up to 6 other single words that name the same kind of object as {query!r}"
        + (f" (from the request {request!r})" if request else "") + ": synonyms and "
        "close variants that such a name could use instead. Not materials, parts, "
        "contents, places, uses or broader categories. For 'hammer', give words like "
        "mallet or sledgehammer -- not steel, handle, nail, workshop or tool.")
    try:
        return _gemini(prompt, _Expansion).words
    except Exception as err:
        print(f"[search] Gemini expansion failed ({type(err).__name__}: {err}); words only")
        return []


def gemini_picker(query, request, shortlist):
    """Order the shortlist for one object of the request. It must be told
    which object: given only the request, it picked a mug for "plate" in
    "push the mug towards the plate" (2026-11-17)."""
    from pydantic import BaseModel, Field

    class _Pick(BaseModel):
        ranked_ids: list[str] = Field(description="asset_ids that fit, best first.")
        reason: str = Field(description="One sentence on why the first one fits best.")

    lines = [json.dumps({
        "asset_id": row["asset_id"], "kind": row["kind"], "mass_kg": row.get("mass_kg"),
        "size_m": row.get("size_m"), "class": row.get("labels", {}).get("wikidata_class", []),
        "material": row.get("labels", {}).get("material", []),
    }) for row in shortlist]
    prompt = (
        f"Choose the 3D asset to be the {query!r}"
        + (f" in this request: {request!r}" if request else "") + ".\n\n"
        "Candidate 3D assets, one per line:\n" + "\n".join(lines) +
        f"\n\nOrder the candidates by how well each one is a {query!r} that suits the "
        f"request, best first. Leave out any that aren't a {query!r}, even if they are "
        "another object the request mentions. Use only asset_ids from the list.")
    try:
        parsed = _gemini(prompt, _Pick)
        return parsed.ranked_ids, parsed.reason
    except Exception as err:
        print(f"[search] Gemini pick failed ({type(err).__name__}: {err}); best word match chosen")
        return [], None


# --------------------------------------------------------------------------- CLI

def load_rows(path=DEFAULT_CATALOG):
    rows = read_jsonl(path)
    if not rows:
        raise SystemExit(f"no catalogue at {path}; run build_catalog.py")
    stale = sum(row.get("crawler_version") != CRAWLER_VERSION for row in rows)
    if stale:
        raise SystemExit(f"{stale} entries are from an older crawler; run build_catalog.py")
    return rows


def _print_result(result, rows_by_id):
    print(f"\n== {result.query!r}" + (f"  (request: {result.request!r})" if result.request else ""))
    print(f"words: {result.words}" + (f" + related: {result.expanded_words}" if result.expanded_words else ""))
    print(f"{result.candidates} assets pass the requirements"
          + (f"; filtered out: {result.filtered_out}" if result.filtered_out else ""))
    if not result.ranked:
        print("no asset matches these words")
        return
    for i, item in enumerate(result.ranked, 1):
        row = rows_by_id[item["asset_id"]]
        mark = "*" if item["asset_id"] == result.chosen else " "
        size = "x".join(f"{s:.2f}" for s in row["size_m"]) if row.get("size_m") else "?"
        print(f"{mark}{i:2d}. {item['asset_id']:42s} {item['score']:.2f}  {row['kind']:11s} "
              f"{row.get('mass_kg') or 0:7.3f} kg  {size} m  {row.get('labels', {}).get('wikidata_class', [])}")
    print(f"chosen: {result.chosen} (by {result.picked_by})"
          + (f" -- {result.pick_reason}" if result.pick_reason else ""))
    print(f"pool: {len(result.pool['train'])} train, {len(result.pool['holdout'])} holdout"
          + (f"; holdout: {result.pool['holdout'][:6]}" if result.pool["holdout"] else ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("query", nargs="?", help="object description, e.g. 'coffee mug'")
    parser.add_argument("--request", help="a full request; without QUERY, its objects are searched")
    parser.add_argument("--kind", nargs="+", default=[], help="allowed kinds, e.g. rigid")
    parser.add_argument("--min-mass", type=float)
    parser.add_argument("--max-mass", type=float)
    parser.add_argument("--max-side", type=float, help="largest side, metres")
    parser.add_argument("--max-min-side", type=float, help="smallest side, metres (gripper opening)")
    parser.add_argument("--allow-warnings", action="store_true", help="block no warning codes")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--holdout", type=float, default=DEFAULT_HOLDOUT)
    parser.add_argument("--no-llm", action="store_true", help="words only; no Gemini")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--json", help="also write the results here")
    args = parser.parse_args(argv)
    if not args.query and not args.request:
        parser.error("give a QUERY, a --request, or both")

    from common.env import load_env_file
    load_env_file(verbose=False)
    use_llm = not args.no_llm and bool(os.environ.get("GEMINI_API_KEY"))
    if not args.no_llm and not use_llm:
        print("[search] GEMINI_API_KEY not set; words only")

    if args.query:
        queries = [args.query]
    else:
        from common.task_parser import parse_task_description
        spec = parse_task_description(args.request, use_llm=use_llm)
        # The keyword parser finds no objects, so fall back to the request's words.
        queries = spec.objects or [args.request]
        print(f"parsed: task={spec.task_type} robot={spec.robot_name} objects={spec.objects} "
              f"(by {spec.parsed_by})")

    requirements = Requirements(
        kinds=tuple(args.kind), min_mass_kg=args.min_mass, max_mass_kg=args.max_mass,
        max_side_m=args.max_side, max_min_side_m=args.max_min_side,
        blocking_warnings=() if args.allow_warnings else DEFAULT_BLOCKING)
    rows = load_rows(args.catalog)
    rows_by_id = {row["asset_id"]: row for row in rows}
    results = []
    for query in queries:
        result = search(rows, query, requirements, request=args.request,
                        expander=gemini_expander if use_llm else None,
                        picker=gemini_picker if use_llm else None,
                        top=args.top, holdout_fraction=args.holdout)
        _print_result(result, rows_by_id)
        results.append(result.to_dict())
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"\nwritten: {args.json}")
    return 0 if all(r["chosen"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
