"""Asset-search test. No catalogue, no Gemini, no network, under a second.

Run inside the container, from the repo root on the host:
    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/tests/test_search.py

Searches small synthetic catalogue rows, with stubs in place of Gemini.

Covers:
  1. query words: stopwords, plurals, and the head noun ("coffee mug" is a
     mug; "mug of coffee" too)
  2. requirements: kind, mass, size and blocking warning codes each reject
     with a reason; an unknown warning code is an error
  3. ranking: the head noun outranks a modifier; a material label counts;
     a blocked asset never appears
  4. Gemini stubs: added words rank below the user's own, stand in only for
     a missing head noun and never add up; a picked asset_id that wasn't
     shown is ignored; no pick falls back to the best match
  5. pool: near-best scores only; the holdout split is repeatable, follows the
     fraction, and never takes the chosen asset; Gemini picks only from the
     near-best and is told which object it is choosing for
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from search_assets import (  # noqa: E402
    Requirements, is_holdout, query_weights, search, singular, words_of,
)

FAILURES = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          f"{('  -- ' + detail) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(label)


def row(asset_id, tokens, kind="rigid", mass=0.1, size=(0.1, 0.1, 0.1), material=(), warnings=()):
    return {
        "asset_id": asset_id, "kind": kind, "mass_kg": mass,
        "size_m": list(size) if size else None, "tokens": list(tokens),
        "labels": {"material": list(material)},
        "warnings": [{"code": code, "message": code} for code in warnings],
    }


ROWS = [
    row("dishware_mug_a01", ["dishware", "mug"]),
    row("dishware_mug_b01", ["dishware", "mug"], material=["ceramic"]),
    row("kitchenware_mug_steel_a01", ["kitchenware", "mug", "steel"]),
    row("dishware_mug_c01", ["dishware", "mug"], material=["stainless_steel"]),
    row("food_coffee_beans_a01", ["food", "coffee", "bean"]),
    row("kitchenware_cup_a01", ["kitchenware", "cup"]),
    row("dishware_mug_broken_a01", ["dishware", "mug"], warnings=["impossible_density"]),
    row("appliance_fridge_a01", ["appliance", "fridge"], kind="articulated", mass=80.0,
        size=(0.7, 0.9, 1.7)),
]


def ids(result):
    return [item["asset_id"] for item in result.ranked]


def scenario_words():
    print("\n--- Scenario 1: query words -----------------------------------------")
    check("stopwords dropped, plurals singular", words_of("The Coffee Mugs") == ["coffee", "mug"],
          str(words_of("The Coffee Mugs")))
    check("plural forms", [singular(w) for w in ("boxes", "batteries", "glass", "bus")]
          == ["box", "battery", "glass", "bus"])
    check("head noun is the last word", query_weights("coffee mug") == {"coffee": 1.0, "mug": 2.0},
          str(query_weights("coffee mug")))
    check("... or the word before 'of'", query_weights("a mug of coffee") == {"mug": 2.0, "coffee": 1.0},
          str(query_weights("a mug of coffee")))


def scenario_requirements():
    print("\n--- Scenario 2: requirements ----------------------------------------")
    lift = Requirements(kinds=("rigid",), max_mass_kg=3.0, max_min_side_m=0.08)
    fridge = next(r for r in ROWS if r["asset_id"] == "appliance_fridge_a01")
    reasons = lift.reasons_to_reject(fridge)
    check("kind, mass and size each give a reason",
          {"kind is articulated", "too heavy", "too thick"} <= set(reasons), str(reasons))
    check("unknown mass rejected when mass is limited",
          lift.reasons_to_reject(row("x", ["x"], mass=None, size=(0.05, 0.05, 0.05))) == ["mass unknown"])
    broken = next(r for r in ROWS if r["asset_id"] == "dishware_mug_broken_a01")
    check("blocking warning code rejects",
          Requirements().reasons_to_reject(broken) == ["warning impossible_density"])
    check("no blocking codes lets it through",
          Requirements(blocking_warnings=()).reasons_to_reject(broken) == [])
    try:
        Requirements(blocking_warnings=("impossible_densty",))
        check("unknown warning code is an error", False, "no error raised")
    except ValueError:
        check("unknown warning code is an error", True)


def scenario_ranking():
    print("\n--- Scenario 3: ranking ---------------------------------------------")
    result = search(ROWS, "coffee mug")
    ranked = ids(result)
    check("mugs outrank coffee beans",
          ranked.index("food_coffee_beans_a01") > max(ranked.index(a) for a in ranked if "mug" in a),
          str(ranked))
    check("blocked asset never appears", "dishware_mug_broken_a01" not in ranked, str(ranked))
    check("filtered-out reasons are counted",
          result.filtered_out == {"warning impossible_density": 1}, str(result.filtered_out))
    result = search(ROWS, "steel mug")
    check("name word beats material label",
          ids(result)[:2] == ["kitchenware_mug_steel_a01", "dishware_mug_c01"], str(ids(result)))
    check("chosen by words without Gemini", result.chosen == "kitchenware_mug_steel_a01"
          and result.picked_by == "words")
    result = search(ROWS, "spaceship")
    check("no match: nothing chosen", result.chosen is None and result.picked_by == "none")


def scenario_gemini_stubs():
    print("\n--- Scenario 4: Gemini stubs -----------------------------------------")
    result = search(ROWS, "mug", expander=lambda q, r: ["cup", "mug", "the"])
    ranked = ids(result)
    check("added word finds the cup, below every mug",
          ranked[-1] == "kitchenware_cup_a01" and result.expanded_words == ["cup"], str(ranked))
    # The 2026-11-15 failure: extra words ("kitchenware", "ceramic") added up,
    # lifting a cup above mugs. They may only stand in for a missing head noun.
    result = search(ROWS, "mug", expander=lambda q, r: ["cup", "kitchenware", "ceramic"])
    scores = {item["asset_id"]: item["score"] for item in result.ranked}
    check("added words stand in for the head only, never add up",
          scores.get("kitchenware_cup_a01") == 0.6 and scores.get("dishware_mug_b01") == 1.0
          and scores.get("kitchenware_mug_steel_a01") == 1.0, str(scores))
    result = search(ROWS, "mug", request="lift a steel mug",
                    picker=lambda q, r, shortlist: (["made_up_asset", "dishware_mug_c01"], "steel"))
    check("invented id ignored, valid pick chosen",
          result.chosen == "dishware_mug_c01" and result.picked_by == "gemini", result.chosen)
    result = search(ROWS, "mug", picker=lambda q, r, shortlist: ([], None))
    check("empty pick falls back to the best match", result.picked_by == "words"
          and result.chosen == ids(result)[0])


def scenario_pool():
    print("\n--- Scenario 5: pool --------------------------------------------------")
    result = search(ROWS, "coffee mug")
    members = result.pool["train"] + result.pool["holdout"]
    check("near-best only: mugs in, coffee beans out",
          "food_coffee_beans_a01" not in members and "dishware_mug_a01" in members, str(members))
    check("the split is repeatable", search(ROWS, "coffee mug").pool == result.pool)
    everything = search(ROWS, "mug", holdout_fraction=1.0)
    check("fraction 1.0: everything but the chosen asset held out",
          everything.pool["train"] == [everything.chosen] and len(everything.pool["holdout"]) == 3,
          str(everything.pool))
    check("fraction 0.0: nothing held out", search(ROWS, "mug", holdout_fraction=0.0).pool["holdout"] == [])
    check("assignment depends only on the id",
          is_holdout("dishware_mug_a01", 0.5) == is_holdout("dishware_mug_a01", 0.5))
    # The 2026-11-17 failure: the cup (0.6, a stand-in match) is below the
    # near-best cutoff (0.75 x 1.0), so Gemini is never shown it and can't pick it.
    seen = []
    picked = search(ROWS, "mug", expander=lambda q, r: ["cup"],
                    picker=lambda q, r, s: (seen.extend(row["asset_id"] for row in s)
                                            or ["kitchenware_cup_a01"], None))
    check("Gemini sees only near-best matches; a pick below them is ignored",
          "kitchenware_cup_a01" not in seen and picked.chosen != "kitchenware_cup_a01"
          and picked.picked_by == "words", f"{seen} -> {picked.chosen}")
    told = []
    search(ROWS, "mug", request="push the mug towards the plate",
           picker=lambda q, r, s: (told.append(q) or [], None))
    check("Gemini is told which object it is choosing for", told == ["mug"], str(told))


def main():
    print("=" * 70)
    for name, fn in [("words", scenario_words), ("requirements", scenario_requirements),
                     ("ranking", scenario_ranking), ("gemini stubs", scenario_gemini_stubs),
                     ("pool", scenario_pool)]:
        try:
            fn()
        except Exception as exc:  # a crash is a failure, not an abort
            import traceback
            traceback.print_exc()
            check(f"{name} ran without crashing", False, repr(exc))

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for label in FAILURES:
            print(f"  - {label}")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
