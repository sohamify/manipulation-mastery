#!/usr/bin/env python3
"""
Module 3 lab — planning benchmark (complete).

Samples N random collision-free joint goals (checked with /check_state_validity),
plans to each from the robot's CURRENT state (plan only, the arm doesn't move),
and records success, planning time, joint-space path length and trajectory duration.

Usage (simulation + MoveIt running, cell scene added):
    python3 plan_benchmark.py --list                       # which pipelines / planners exist
    python3 plan_benchmark.py -n 50                        # default OMPL planner
    python3 plan_benchmark.py -n 50 --planner RRTstarkConfigDefault --time 2.0
    python3 plan_benchmark.py -n 50 --pipeline pilz_industrial_motion_planner --planner PTP
Writes plan_<pipeline>_<planner>.csv.
"""
import argparse
import csv
import time

import numpy as np
import rclpy

from moveit_client import MoveItClient, trajectory_duration, trajectory_positions
from planning_maths import path_length

# Sampling box for goals: keep the shoulder lifting the arm UP (avoid table-scraping poses).
LOW = np.array([-np.pi, -np.pi, -np.pi, -np.pi, -np.pi, -np.pi])
HIGH = np.array([np.pi, 0.0, np.pi, np.pi, np.pi, np.pi])


def sample_goals(client, n, rng, max_tries=5000):
    goals, tries = [], 0
    while len(goals) < n and tries < max_tries:
        tries += 1
        q = rng.uniform(LOW, HIGH)
        if client.is_valid(q):
            goals.append(q)
    print(f"sampled {len(goals)} valid goals from {tries} tries "
          f"({100 * len(goals) / tries:.0f}% of random configurations are collision-free)")
    return goals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=50)
    ap.add_argument("--pipeline", default="ompl")
    ap.add_argument("--planner", default="", help="planner_id; empty = pipeline default")
    ap.add_argument("--time", type=float, default=5.0, help="allowed planning time per goal (s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    rclpy.init()
    c = MoveItClient("plan_benchmark")
    try:
        c.wait_ready()
        if args.list:
            for pipe, ids in c.planners().items():
                print(f"{pipe}: {ids}")
            return
        rng = np.random.default_rng(args.seed)
        goals = sample_goals(c, args.n, rng)
        q0 = c.current_q()
        rows = []
        for i, g in enumerate(goals):
            t0 = time.perf_counter()
            ok, traj, t_plan, code = c.plan_to_joints(
                g, pipeline_id=args.pipeline, planner_id=args.planner, time_limit=args.time)
            wall = time.perf_counter() - t0
            length = path_length(trajectory_positions(traj)) if ok else float("nan")
            straight = float(np.linalg.norm(g - q0))
            rows.append(dict(i=i, success=int(ok), code=code, planning_time=t_plan, wall_time=wall,
                             path_length=length, straight_line=straight,
                             duration=trajectory_duration(traj) if ok else float("nan")))
            print(f"[{i + 1:>3}/{len(goals)}] {code:<20} plan {t_plan:6.3f} s  "
                  f"length {length:6.2f} rad (straight {straight:5.2f})")
        name = f"plan_{args.pipeline}_{args.planner or 'default'}.csv"
        with open(name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        ok = [r for r in rows if r["success"]]
        print(f"\n== {args.pipeline} / {args.planner or 'default'} ==")
        print(f"success      : {len(ok)}/{len(rows)} = {100 * len(ok) / len(rows):.0f}%")
        if ok:
            pt = np.array([r["planning_time"] for r in ok])
            ratio = np.array([r["path_length"] / r["straight_line"] for r in ok])
            print(f"planning time: median {np.median(pt):.3f} s, p95 {np.percentile(pt, 95):.3f} s")
            print(f"path length  : median {np.median([r['path_length'] for r in ok]):.2f} rad, "
                  f"median {np.median(ratio):.2f} x the straight joint-space line")
            print(f"duration     : median {np.median([r['duration'] for r in ok]):.2f} s at 30% speed")
        fails = {}
        for r in rows:
            if not r["success"]:
                fails[r["code"]] = fails.get(r["code"], 0) + 1
        if fails:
            print("failures     :", fails)
        print("wrote", name)
    finally:
        c.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
