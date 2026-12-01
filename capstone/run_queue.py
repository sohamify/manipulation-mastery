#!/usr/bin/env python3
"""
Capstone — run an order queue through the tree, on the simulated cell or the real sim (complete).

    for each order in orders.json:  new blackboard (bin, items) -> tick the tree to the end
                                    -> outcome FULFILLED / PARTIAL / FAILED
    every status change goes to a JSON-lines log; report.py turns the log into numbers.

Usage (no ROS):
    python3 run_queue.py                                   # tuned tree, no faults, traced summary
    python3 run_queue.py --tree m7                         # the Module 7 tree, for comparison
    python3 run_queue.py --faults realistic --runs 100     # statistics
Usage (ROS: sim + MoveIt + fake_camera_m8.py running, cell_scene.py add done):
    python3 run_queue.py --cell ros --log run.jsonl
    python3 run_queue.py --cell ros --slip 0.2 --jaw-fail 0.2 --drop 0.1 --log faults.jsonl
"""
import argparse
import json
from collections import Counter

import numpy as np

from bt_core import Status, Tree
from capstone_tree import build_order_tree, new_order_blackboard, outcome
from order_tree import build_tree as build_m7_tree

CONTENTS = {"red_box": 4, "blue_cylinder": 2}


def make_tree(args, bb, cell):
    if args.tree == "m7":
        cell.current_bin = bb["bin"]
        return build_m7_tree(bb, cell, retries=3, grasp_timeout=args.timeout)
    return build_order_tree(bb, cell, retries=args.retries, suction_first=not args.jaw_first,
                            grasp_timeout=args.timeout)


def run_queue(args, cell, orders, log=None, verbose=True):
    results, t_start = [], cell.clock()
    for order in orders:
        bb = new_order_blackboard(order)
        tree = Tree(make_tree(args, bb, cell), cell.clock)
        t0, seen = cell.clock(), 0
        while True:
            status = tree.tick()
            if log is not None:
                for t, name, s in tree.log[seen:]:
                    log.write(json.dumps(dict(t=round(t, 3), order=order["id"], node=name, status=s)) + "\n")
                seen = len(tree.log)
            if status != Status.RUNNING or cell.clock() - t0 > args.t_max:
                break
            cell.advance(0.1)
        label = outcome(bb, status) if status != Status.RUNNING else "FAILED"
        r = dict(order=order["id"], bin=order["bin"], outcome=label, t=cell.clock() - t0,
                 picked=dict(Counter(bb["picked"])), short={c: n for c, n in bb["order"].items() if n > 0})
        results.append(r)
        if verbose:
            print(f"  {r['order']:<9} -> bin {r['bin']}  {label:<9} {r['t']:6.1f} s  picked {r['picked']}"
                  + (f"  short {r['short']}" if r["short"] else ""), flush=True)
    return results, cell.clock() - t_start


def check_truth(cell, orders, results):
    """SimCell only: does each bin hold exactly what the robot says it put there?"""
    said = {b: Counter() for b in cell.bins}
    for o, r in zip(orders, results):
        said[o["bin"]] += Counter(r["picked"])
    return all(Counter(cell.bins[b]) == said[b] for b in cell.bins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=["sim", "ros"], default="sim")
    ap.add_argument("--tree", choices=["capstone", "m7"], default="capstone")
    ap.add_argument("--orders", default="orders.json")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--jaw-first", action="store_true")
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--t-max", type=float, default=900.0)
    ap.add_argument("--log", default=None)
    # simulated cell
    ap.add_argument("--faults", default="none")
    ap.add_argument("--timing", default="fast", choices=["fast", "laptop"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    # ROS cell
    ap.add_argument("--slip", type=float, default=0.0)
    ap.add_argument("--jaw-fail", type=float, default=0.0)
    ap.add_argument("--drop", type=float, default=0.0)
    args = ap.parse_args()
    with open(args.orders) as f:
        orders = json.load(f)
    log = open(args.log, "w") if args.log else None

    if args.cell == "ros":
        import rclpy
        from cap_ros_cell import CapRosCell
        args.timeout = max(args.timeout, 60.0)
        rclpy.init()
        cell = CapRosCell(jaw_fail=args.jaw_fail, slip=args.slip, drop=args.drop, seed=args.seed)
        try:
            results, total = run_queue(args, cell, orders, log)
        finally:
            cell.shutdown()
            rclpy.shutdown()
        n = sum(sum(r["picked"].values()) for r in results)
        print(f"\n{len(orders)} orders, {n} items picked in {total:.1f} s "
              f"-> {total / max(n, 1):.1f} s per item, {3600 * n / total:.0f} picks/hour")
        print("outcomes:", dict(Counter(r["outcome"] for r in results)))
        if log:
            log.close()
            print(f"log: {args.log}  ->  python3 report.py {args.log}")
        return

    from cap_cell_sim import PRESETS, CapSimCell
    rows = []
    for k in range(args.runs):
        cell = CapSimCell(CONTENTS, PRESETS[args.faults], args.timing, args.seed + k)
        verbose = args.runs == 1
        results, total = run_queue(args, cell, orders, log if k == 0 else None, verbose)
        n = sum(sum(r["picked"].values()) for r in results)
        rows.append(dict(total=total, n=n, truthful=check_truth(cell, orders, results),
                         labels=tuple(r["outcome"] for r in results)))
        if verbose:
            print(f"\n{n} items in {total:.1f} s -> {total / max(n, 1):.1f} s per item, "
                  f"{3600 * n / total:.0f} picks/hour; bins {dict((b, dict(Counter(v))) for b, v in cell.bins.items())}")
            print("robot's account matches the bins:", rows[-1]["truthful"])
    if args.runs > 1:
        tot = np.array([r["total"] for r in rows])
        n = np.array([r["n"] for r in rows])
        print(f"{args.tree} tree, {args.runs} queues of {len(orders)} orders, faults '{args.faults}', timing '{args.timing}'")
        print(f"  outcome patterns   : {dict(Counter(r['labels'] for r in rows).most_common(3))}")
        print(f"  account == bins    : {sum(r['truthful'] for r in rows)}/{args.runs}")
        print(f"  time per item      : mean {np.mean(tot / np.maximum(n, 1)):.1f} s  ->  {3600 * n.sum() / tot.sum():.0f} picks/hour")
    if log:
        log.close()


if __name__ == "__main__":
    main()
