#!/usr/bin/env python3
"""
Module 7 lab — the SAME order tree, on the simulated UR5e (complete, ROS).

Usage (sim + MoveIt + fake_camera_m7.py running, `python3 cell_scene.py add` done):
    python3 run_order_ros.py                                 # 2 red boxes + 1 cylinder
    python3 run_order_ros.py --slip 0.3 --jaw-fail 0.3       # watch it recover on the real arm
    python3 run_order_ros.py --order red_box:3               # more than scene 7 has
"""
import argparse
import sys
import time

import rclpy

from bt_core import Status, Tree
from leaves import new_blackboard
from order_tree import build_tree
from ros_cell import RosCell

SHOW = {"Perceive", "Verify", "ChooseTarget", "PlanGrasps", "NextGrasp", "GraspJaw", "GraspSuction",
        "Holding?", "PlaceInBin", "TargetGone?", "MarkPicked", "Recover", "NoteFailure", "MarkUnavailable"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="red_box:2,blue_cylinder:1")
    ap.add_argument("--slip", type=float, default=0.0)
    ap.add_argument("--jaw-fail", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--suction-first", action="store_true")
    args = ap.parse_args()
    order = {k: int(v) for k, v in (p.split(":") for p in args.order.split(","))}

    rclpy.init()
    cell = RosCell(jaw_fail=args.jaw_fail, slip=args.slip, seed=args.seed)
    bb = new_blackboard(order)
    tree = Tree(build_tree(bb, cell, retries=args.retries, suction_first=args.suction_first,
                           grasp_timeout=60.0), cell.clock)
    print(tree.render(), "\n")
    seen = 0
    try:
        while True:
            status = tree.tick()
            for t, name, s in tree.log[seen:]:
                if name in SHOW and s != "RUNNING":
                    extra = (f"  item {bb['target']} ({bb['target_cls']})"
                             if name == "ChooseTarget" and s == "SUCCESS" else "")
                    print(f"  t={t:6.1f} s  {name:<15} {s}{extra}", flush=True)
            seen = len(tree.log)
            if status != Status.RUNNING:
                break
            cell.advance(0.1)
        print(f"\ntree: {status.value} after {cell.clock():.1f} s")
        print(f"picked: {bb['picked']}   still needed: {bb['order']}   unavailable: {sorted(bb['unavailable'])}")
        print(f"jobs: {cell.stats}")
        return 0 if status == Status.SUCCESS else 1
    finally:
        cell.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
