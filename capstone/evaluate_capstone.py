#!/usr/bin/env python3
"""
Capstone — Module 6's evaluator, for the Module 6 planner vs the capstone planner (complete).

Every detected item's best grasp is checked against the TRUE scene (evaluate_grasps.check_grasp),
and missing items count as failures: an item perception never reported can't be picked.

Usage:
    python3 evaluate_capstone.py --planner m6 --touching
    python3 evaluate_capstone.py --planner fast --touching
"""
import argparse
import time

import numpy as np

from evaluate_grasps import check_grasp, check_suction
from fast_planner import plan_scene_fast
from grasp_planner import plan_scene
from grasping import Gripper
from scene_sim import make_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["m6", "fast"], default="fast")
    ap.add_argument("--touching", action="store_true")
    ap.add_argument("--scenes", type=int, default=20)
    args = ap.parse_args()
    gripper = Gripper()
    planner = plan_scene_fast if args.planner == "fast" else plan_scene
    n_items = n_good = n_suction = n_either = 0
    times = []
    for s in range(args.scenes):
        sc = make_scene(s, touching=args.touching)
        truth = [(str(c), tuple(p)) for c, p in zip(sc["gt_cls"], sc["gt_pose"])]
        t = time.perf_counter()
        plans, _ = planner(sc["depth"], sc["rgb"], sc["K"], sc["T_base_cam"], gripper)
        times.append((time.perf_counter() - t) / max(len(plans), 1))
        served = set()
        for p in plans:
            jaw = check_grasp(p.grasps[0], truth, gripper) if p.grasps else dict(good=False, why="no grasp")
            suc = p.suction is not None and check_suction(p.suction, truth)
            if jaw["good"] and jaw["obj"] in served:
                jaw = dict(good=False, why="same item twice")
            if jaw["good"]:
                served.add(jaw["obj"])
            n_good += jaw["good"]
            n_suction += suc
            n_either += jaw["good"] or suc
            if not jaw["good"]:
                print(f"  scene {s:3d} {p.det.cls:<14}{p.det.flag:<9} jaw: {jaw['why']}")
        n_items += len(truth)
        if len(plans) < len(truth):
            print(f"  scene {s:3d} {len(truth) - len(plans)} item(s) never detected")
    print(f"\n{args.planner} planner, {args.scenes} {'touching' if args.touching else 'separated'} scenes, {n_items} TRUE items")
    print(f"  jaw grasp GOOD : {n_good}/{n_items} ({100 * n_good / n_items:.1f}%)")
    print(f"  suction GOOD   : {n_suction}/{n_items}")
    print(f"  either         : {n_either}/{n_items} ({100 * n_either / n_items:.1f}%)")
    print(f"  planning time  : {np.mean(times):.2f} s per item (this machine)")


if __name__ == "__main__":
    main()
