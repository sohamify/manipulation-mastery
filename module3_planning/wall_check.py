#!/usr/bin/env python3
"""
Module 3 lab — does a plan pass THROUGH a 5 mm wall between collision checks? (complete)

Plans from above bin A to above bin B with the thin wall standing in between,
then re-checks every returned trajectory much more finely than the planner did:
between consecutive points it inserts enough checks that NO point of the arm
moves more than --delta metres (your checks_needed from Step 2, section 4).

Usage (cell scene + thin wall added):
    python3 wall_check.py --runs 20
    python3 wall_check.py --runs 20 --delta 0.002
"""
import argparse

import numpy as np
import rclpy

from moveit_client import READY, MoveItClient, make_pose, trajectory_positions
from planning_maths import checks_needed

# Worst-case distance (m) from each joint axis to any point of the arm + a held 6 cm box.
LEVER = [1.0, 0.95, 0.55, 0.30, 0.25, 0.20]


def dense_check(client, Q, delta):
    """Return (n_checks, n_invalid, first_invalid_q)."""
    n_checks, n_bad, first = 0, 0, None
    for a, b in zip(Q[:-1], Q[1:]):
        n = max(1, checks_needed(b - a, LEVER, delta))
        for t in np.linspace(0, 1, n, endpoint=False)[1:]:
            q = a + (b - a) * t
            n_checks += 1
            if not client.is_valid(q):
                n_bad += 1
                first = q if first is None else first
    return n_checks, n_bad, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--delta", type=float, default=0.002, help="max arm motion between re-checks (m)")
    ap.add_argument("--planner", default="")
    args = ap.parse_args()

    rclpy.init()
    c = MoveItClient("wall_check")
    try:
        c.wait_ready()
        qa, ca = c.ik(make_pose(0.0, 0.55, 0.35), seed=READY)
        qb, cb = c.ik(make_pose(0.0, -0.55, 0.35), seed=READY)
        if qa is None or qb is None:
            print("IK failed for the bin poses:", ca, cb)
            return
        through = 0
        for r in range(args.runs):
            ok, traj, t_plan, code = c.plan_to_joints(qb, start_q=qa, planner_id=args.planner)
            if not ok:
                print(f"run {r + 1:>2}: planning {code}")
                continue
            Q = trajectory_positions(traj)
            n, bad, first = dense_check(c, Q, args.delta)
            through += bad > 0
            print(f"run {r + 1:>2}: {len(Q):>3} points, {n:>5} extra checks, "
                  f"{bad:>3} in collision{'  <-- passed THROUGH something' if bad else ''}")
            if first is not None and bad:
                print(f"          first colliding configuration: {np.round(first, 3)}")
        print(f"\nplans that pass through an obstacle between checks: {through}/{args.runs}")
    finally:
        c.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
