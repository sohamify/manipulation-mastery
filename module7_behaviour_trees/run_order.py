#!/usr/bin/env python3
"""
Module 7 lab — run the order tree on the simulated cell (complete, no ROS).

Usage:
    python3 run_order.py                              # one order, no faults, full trace
    python3 run_order.py --faults realistic           # one order with faults injected
    python3 run_order.py --faults realistic --runs 200          # statistics
    python3 run_order.py --faults realistic --runs 200 --script # the Module 3-6 way, for comparison
    python3 run_order.py --faults realistic --runs 200 --suction-first
    python3 run_order.py --faults realistic --runs 200 --no-reactive
    python3 run_order.py --faults missing             # the tote has fewer cylinders than ordered
    python3 run_order.py --timing laptop              # 16 s grasp planning (your Module 6 numbers)
"""
import argparse
from collections import Counter

import numpy as np

from bt_core import Tree
from cell_sim import PRESETS, SimCell
from leaves import new_blackboard, order_resolved
from order_tree import build_script, build_tree

CONTENTS = {"red_box": 3, "blue_cylinder": 2}
ORDER = {"red_box": 2, "blue_cylinder": 2}
DT = 0.1                 # tick period: 10 Hz (maths §7)
T_MAX = 900.0


def run_once(args, seed, trace=False):
    cell = SimCell(CONTENTS, PRESETS[args.faults], args.timing, seed)
    bb = new_blackboard(ORDER)
    if args.script:
        root = build_script(bb, cell)
    else:
        root = build_tree(bb, cell, retries=args.retries, suction_first=args.suction_first,
                          reactive_transport=not args.no_reactive)
    tree = Tree(root, cell.clock)
    if trace:
        print(tree.render())
        print()
    status = None
    while cell.t < T_MAX:
        status = tree.tick()
        if status.value != "RUNNING":
            break
        cell.advance(DT)
    available = Counter(it["cls"] for it in cell.items.values()) + Counter(cell.binned)
    if cell.held:
        available[cell.held[1]] += 1
    expected = {c: min(n, available[c]) for c, n in ORDER.items()}
    binned = Counter(cell.binned)
    correct = status.value == "SUCCESS" and all(binned[c] == expected[c] for c in ORDER)
    believed = Counter(bb["picked"])
    if trace:
        chosen = iter(bb.get("chosen", []))
        for t, name, s in tree.log:
            if name in ("Perceive", "Verify", "ChooseTarget", "PlanGrasps", "NextGrasp", "GraspJaw",
                        "GraspSuction", "Holding?", "PlaceInBin", "TargetGone?", "MarkPicked",
                        "Recover", "NoteFailure", "MarkUnavailable", "JawTimeout") and s != "RUNNING":
                extra = ""
                if name == "ChooseTarget" and s == "SUCCESS":
                    i, c, m = next(chosen)
                    extra = f"  item {i} ({c}{', MERGED' if m else ''})"
                print(f"  t={t:6.1f} s  {name:<15} {s}{extra}")
        print(f"\ntree: {status.value} at t = {cell.t:.1f} s")
        print(f"believed picked: {dict(believed)}   actually in bin: {dict(binned)}   "
              f"unavailable: {sorted(bb['unavailable'])}")
        print(f"faults that happened: slips {cell.stats['slips']}, drops {cell.stats['drops']}; "
              f"jobs: {cell.stats['grasp']} grasps, {cell.stats['plan']} plans, {cell.stats['recover']} recovers")
        print("ORDER " + ("CORRECTLY FULFILLED" if correct else "NOT FULFILLED CORRECTLY"))
    return dict(status=status.value, t=cell.t, correct=correct, lied=believed != binned,
                grasps=cell.stats["grasp"], slips=cell.stats["slips"], drops=cell.stats["drops"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faults", default="none", choices=sorted(PRESETS))
    ap.add_argument("--timing", default="fast", choices=["fast", "laptop"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--script", action="store_true")
    ap.add_argument("--suction-first", action="store_true")
    ap.add_argument("--no-reactive", action="store_true")
    args = ap.parse_args()
    if args.runs == 1:
        run_once(args, args.seed, trace=True)
        return
    rows = [run_once(args, args.seed + k) for k in range(args.runs)]
    ok = [r for r in rows if r["correct"]]
    t = np.array([r["t"] for r in ok]) if ok else np.array([np.nan])
    print(f"{'script' if args.script else 'tree'}: {args.runs} orders, faults '{args.faults}', timing '{args.timing}'"
          + (", suction first" if args.suction_first else "") + (", NON-reactive transport" if args.no_reactive else ""))
    print(f"  correctly fulfilled : {len(ok)}/{args.runs} ({100 * len(ok) / args.runs:.1f}%)")
    print(f"  believed != reality : {sum(r['lied'] for r in rows)} orders "
          f"(the robot's count of picks disagrees with the bin)")
    print(f"  time per good order : mean {np.mean(t):.1f} s, 95th percentile {np.percentile(t, 95):.1f} s")
    print(f"  grasp attempts      : {np.mean([r['grasps'] for r in rows]):.1f} per order "
          f"(slips {sum(r['slips'] for r in rows)}, drops {sum(r['drops'] for r in rows)} in total)")
    print(f"  ended with          : {dict(Counter(r['status'] for r in rows))}")


if __name__ == "__main__":
    main()
