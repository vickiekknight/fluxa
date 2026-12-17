"""Print a concise summary of the catalogued assets and usable two-finger robots.

    docker compose exec -T fluxa /isaac-sim/python.sh \
      /isaac-sim/fluxa/.agent/skills/robot-library/scripts/list_robots.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot_catalog import load_assets, load_robots, scan_info  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all-assets", action="store_true", help="Also list skipped non-arm / non-2-finger assets")
    args = parser.parse_args(argv)

    info = scan_info()
    if info:
        print(
            f"robot-library v{info['crawler_version']} ({info['date']}): "
            f"{info['assets_scanned']} assets scanned, {info['usable_robots']} usable 2-finger robots, "
            f"{info['rejects']} rejects"
        )

    robots = load_robots()
    print(f"\nUsable Two-Finger Manipulation Robots ({len(robots)}):")
    print(f"  {'robot_id':48s} {'composition':17s} {'arm':>4s} {'ee_body':15s} {'opening':>8s} {'kp/kd':>13s}")
    for r in robots:
        arm_act = next(iter(r["actuators"].values()))
        kp_kd = f"{arm_act['stiffness']:.0f}/{arm_act['damping']:.0f}"
        print(
            f"  {r['robot_id']:48s} {r['composition']:17s} "
            f"{len(r['arm_joint_names']):3d}D {r['ee_body_name']:15s} "
            f"{r['gripper']['max_opening_m']*100:6.1f}cm {kp_kd:>13s}"
        )

    if args.all_assets:
        assets = load_assets()
        print(f"\nAll Scanned Source Assets ({len(assets)}):")
        for a in assets:
            status = "USABLE" if a["usable_for_fluxa"] else f"skip: {a['skip_reason']}"
            print(f"  {a['asset_id']:38s} {a['morphology']:19s} bodies={a['rigid_bodies']:2d} dof={a['movable_joints']:2d}  {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
