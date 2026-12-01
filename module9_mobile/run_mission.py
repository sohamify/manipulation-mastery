#!/usr/bin/env python3
"""
Module 9 lab — run fetch missions on the simulated mobile picker (complete).

    python3 run_mission.py --capacity 1
    python3 run_mission.py --capacity 5
    python3 run_mission.py --capacity 5 --faults realistic --nav-fail 0.05 --dock-fail 0.05 --runs 50
"""
import argparse
from collections import Counter

import numpy as np

from bt_core import Status, Tree
from cap_cell_sim import PRESETS
from mission_sim import MissionCell
from mission_tree import build_mission_tree, new_mission_blackboard

CONTENTS = {"red_box": 4, "blue_cylinder": 2}
ORDER = {"red_box": 3, "blue_cylinder": 2}


def run(args, seed, trace=False):
    cell = MissionCell(CONTENTS, PRESETS[args.faults], "fast", seed, speed=args.speed,
                       nav_fail=args.nav_fail, dock_fail=args.dock_fail,
                       stations={"tote": (0.0, 0.0), "drop": (args.distance, 0.0)})
    bb = new_mission_blackboard(ORDER, args.capacity)
    tree = Tree(build_mission_tree(bb, cell), cell.clock)
    seen = 0
    while cell.t < 3600:
        s = tree.tick()
        if trace:
            for t, name, st in tree.log[seen:]:
                if st != "RUNNING" and (name.startswith(("NavigateTo", "Dock", "Stow", "Look", "Unload", "PlanTrip"))
                                        or name in ("MarkPicked", "Holding?")):
                    print(f"  t={t:7.1f} s  {name:<18} {st}")
            seen = len(tree.log)
        if s != Status.RUNNING:
            break
        cell.advance(0.1)
    n = sum(bb["delivered"].values())
    ok = Counter(cell.dropped) == Counter({c: v for c, v in bb["delivered"].items() if v})
    return dict(status=s.value, t=cell.t, n=n, trips=cell.stats["unload"], honest=ok,
                short=sorted(bb["short"]), dist=cell.stats["distance"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity", type=int, default=5)
    ap.add_argument("--distance", type=float, default=10.0)
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--faults", default="none")
    ap.add_argument("--nav-fail", type=float, default=0.0)
    ap.add_argument("--dock-fail", type=float, default=0.0)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.runs == 1:
        r = run(args, args.seed, trace=True)
        print(f"\nmission {r['status']}: {r['n']} items delivered in {r['t']:.1f} s over {r['trips']} trips "
              f"({r['dist']:.0f} m) -> {r['t'] / max(r['n'], 1):.1f} s per item; shortages {r['short'] or 'none'}; "
              f"delivered == drop station: {r['honest']}")
        return
    rows = [run(args, args.seed + k) for k in range(args.runs)]
    t = np.array([r["t"] / max(r["n"], 1) for r in rows])
    print(f"capacity {args.capacity}, {args.distance:.0f} m at {args.speed} m/s, faults '{args.faults}', "
          f"nav_fail {args.nav_fail}, dock_fail {args.dock_fail}: {args.runs} missions")
    print(f"  outcomes : {dict(Counter(r['status'] for r in rows))}, delivered == drop station in "
          f"{sum(r['honest'] for r in rows)}/{args.runs}")
    print(f"  per item : mean {t.mean():.1f} s, trips per mission {np.mean([r['trips'] for r in rows]):.1f}")


if __name__ == "__main__":
    main()
