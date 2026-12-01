#!/usr/bin/env python3
"""
Module 9 lab — collect eye-in-hand calibration samples by moving the simulated arm (complete).

As Module 5's collect_samples.py: real motion through MoveIt, B_i from TF, and a VIRTUAL marker
detector (the true wrist mount + noise) because the Gazebo world has no marker.
    python3 collect_wrist.py                 # 16 poses -> wrist_samples.npz
    python3 calibrate_wrist.py --samples wrist_samples.npz
"""
import argparse
import time

import numpy as np
import rclpy

from collect_helpers import lookup_tool
from moveit_client import READY, MoveItClient
from wrist import calibration_poses, marker_pose, measure, true_mount


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    X_true, Y = true_mount(args.seed), marker_pose()
    cand = calibration_poses(3 * args.n, X_true, Y, rng)
    rclpy.init()
    c = MoveItClient("wrist_collector")
    from tf2_ros import Buffer, TransformListener
    buf = Buffer()
    TransformListener(buf, c)
    Bs, Cs = [], []
    try:
        c.wait_ready()
        for q in cand:
            if len(Bs) == args.n:
                break
            ok, traj, _, err = c.plan_to_joints(q, vel_scale=0.5, acc_scale=0.5)
            if not ok or not c.execute(traj)[0]:
                print(f"  skip ({err})")
                continue
            time.sleep(1.0)
            B = lookup_tool(c, buf)
            _, (C,) = measure([c.current_q()], X_true, Y, rng)
            Bs.append(B)
            Cs.append(C)
            print(f"  sample {len(Bs):2d}: tool at {np.round(B[:3, 3], 3)}")
        ok, traj, _, _ = c.plan_to_joints(READY)
        if ok:
            c.execute(traj)
    finally:
        c.destroy_node()
        rclpy.shutdown()
    np.savez("wrist_samples.npz", B=np.array(Bs), C=np.array(Cs), seed=args.seed)
    print(f"saved {len(Bs)} samples to wrist_samples.npz")


if __name__ == "__main__":
    main()
