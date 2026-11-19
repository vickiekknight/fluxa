"""Scene-preview test: layout and report, without Isaac Sim or Gemini. Under a second.

Run inside the container, from the repo root on the host:
    docker compose exec fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/asset-library/tests/test_preview_scene.py

The render itself is checked by running preview_scene.py on a real request.

Covers:
  1. layout: objects in a row in front of the robot don't overlap, each rests
     on the ground (its bounding box's bottom at z = 0, plus a small drop for
     simulated ones), an off-centre origin is corrected, and a deep object
     keeps clear of the robot's base
  2. framing: every corner of what's framed is inside the camera's narrower
     field of view (the first previews were cropped), and bigger scenes put
     the camera further away
  3. report: shows the request, each pick and its verdict, links stills and
     thumbnails relative to the report, and says when nothing matched
"""
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from preview_scene import DROP_HEIGHT_M, OBJECTS_X, ROBOT_CLEARANCE_M, build_report, layout  # noqa: E402
from scene_render import field_of_view, frame  # noqa: E402

FAILURES = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}"
          f"{('  -- ' + detail) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(label)


def row(asset_id, lo, hi, kind="rigid"):
    return {"asset_id": asset_id, "kind": kind, "mass_kg": 0.1, "bbox_min_m": list(lo),
            "bbox_max_m": list(hi), "size_m": [h - l for l, h in zip(lo, hi)], "thumbnail": None}


MUG = row("mug", (-0.05, -0.04, 0.002), (0.07, 0.04, 0.08))       # origin off-centre in x
HAMMER = row("hammer", (-0.15, -0.05, 0.0), (0.15, 0.05, 0.03))
FRIDGE = row("fridge", (-0.37, -0.45, 0.0), (0.37, 0.45, 1.7), kind="articulated")


def scenario_layout():
    print("\n--- Scenario 1: layout -----------------------------------------------")
    rows = [MUG, HAMMER, FRIDGE]
    positions = layout(rows, [True, True, False])
    spans = [(p[1] + r["bbox_min_m"][1], p[1] + r["bbox_max_m"][1]) for r, p in zip(rows, positions)]
    check("no two objects overlap along the row",
          all(a[1] < b[0] for a, b in zip(spans, spans[1:])), str(spans))
    check("simulated ones start just above the ground",
          abs(positions[0][2] - (-MUG["bbox_min_m"][2] + DROP_HEIGHT_M)) < 1e-9
          and abs(positions[1][2] - DROP_HEIGHT_M) < 1e-9, str(positions))
    check("a static one rests exactly on it", positions[2][2] == 0.0, str(positions[2]))
    mug_centre_x = positions[0][0] + (MUG["bbox_min_m"][0] + MUG["bbox_max_m"][0]) / 2
    check("small object centred at OBJECTS_X in front of the robot, off-centre origin corrected",
          abs(mug_centre_x - OBJECTS_X) < 1e-9, str(mug_centre_x))
    fridge_near_edge = positions[2][0] + FRIDGE["bbox_min_m"][0]
    check("a deep object is pushed out, keeping clear of the robot's base",
          fridge_near_edge >= ROBOT_CLEARANCE_M - 1e-9, str(fridge_near_edge))


def scenario_framing():
    print("\n--- Scenario 2: framing ----------------------------------------------")
    width, height = 1280, 720
    half_fov = min(field_of_view(width, height)) / 2
    for label, lo, hi, direction in [
        ("two mugs, from three-quarters", (0.44, -0.15, 0.0), (0.56, 0.15, 0.08), (0.7, -1.0, 0.6)),
        ("robot and objects, from above", (-0.2, -0.3, 0.0), (0.7, 0.3, 1.0), (0.05, 0.0, 1.0)),
        ("a long row, from the front", (0.4, -0.9, 0.0), (0.6, 0.9, 0.1), (1.0, -0.45, 0.7)),
    ]:
        eye, target = frame(lo, hi, direction, width, height)
        axis = [t - e for t, e in zip(target, eye)]
        worst = 0.0
        for corner in [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]:
            ray = [c - e for c, e in zip(corner, eye)]
            cos = sum(a * b for a, b in zip(axis, ray)) / (math.dist(target, eye) * math.dist(corner, eye))
            worst = max(worst, math.acos(min(1.0, cos)))
        check(f"{label}: every corner inside the narrower field of view",
              worst <= half_fov, f"{math.degrees(worst):.1f} deg > {math.degrees(half_fov):.1f}")
    near, _ = frame((0, 0, 0), (0.1, 0.1, 0.1), (1, 0, 0), width, height)
    far, _ = frame((0, 0, 0), (1.0, 1.0, 1.0), (1, 0, 0), width, height)
    check("a bigger scene puts the camera further away", far[0] > near[0], f"{near} {far}")


def scenario_report(tmp):
    print("\n--- Scenario 3: report -----------------------------------------------")
    still = tmp / "three_quarter.png"
    still.write_bytes(b"")
    search_hit = {"words": ["coffee", "mug"], "expanded_words": ["cup"], "picked_by": "gemini",
                  "pick_reason": "a mug", "pool": {"train": ["mug"], "holdout": ["mug_b"]}}
    search_miss = {"words": ["spaceship"], "expanded_words": [], "picked_by": "none",
                   "pick_reason": None, "pool": {"train": [], "holdout": []}}
    objects = [
        {"query": "coffee mug", "search": search_hit, "row": MUG, "hold_still": False,
         "collision": "convex_decomposition", "thumbs": {},
         "spec": {"usable": True, "problems": [], "mass": {"physx_kg": 0.1}}},
        {"query": "spaceship", "search": search_miss, "row": None, "thumbs": {}},
    ]
    task = {"task_type": "lift", "robot_name": "franka", "objects": ["coffee mug", "spaceship"],
            "parsed_by": "gemini"}
    path = build_report("lift a coffee mug & a spaceship", task, objects,
                        {"three_quarter": str(still)}, tmp)
    page = path.read_text()
    check("request shown, escaped", "lift a coffee mug &amp; a spaceship" in page)
    check("pick, collision and verdict shown",
          "<code>mug</code>" in page and "convex_decomposition" in page and "usable" in page)
    check("still linked relative to the report", 'src="three_quarter.png"' in page)
    check("a miss says nothing matched", "No asset matched" in page and "spaceship" in page)
    check("held-out pool members listed", "1 held out" in page)


def main():
    print("=" * 70)
    with tempfile.TemporaryDirectory(prefix="fluxa_preview_test_") as tmp:
        for name, fn in [("layout", scenario_layout), ("framing", scenario_framing),
                         ("report", lambda: scenario_report(Path(tmp)))]:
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
