#!/usr/bin/env python3
"""
Module 5 lab — collect calibration samples by MOVING THE SIMULATED UR5e (complete).

The real calibration workflow, with only the marker detector simulated:
    for each calibration pose:
        plan + execute with MoveIt (Module 3 client)
        wait for the arm to settle (Module 2: the tracking lag is ~18 ms x velocity)
        B_i = TF base_link -> tool0           (what robot_state_publisher says)
        C_i = marker pose seen by the camera  (a VIRTUAL detector: true camera + noise,
              because the Gazebo world has no camera and no marker)
Saves samples.npz for:   python3 run_calibration.py --samples samples.npz

Usage (simulation + MoveIt running, as in Module 3):
    python3 collect_samples.py                 # 16 wide poses
    python3 collect_samples.py --mode wrist    # the degenerate set, for comparison
    python3 collect_samples.py --no-settle     # capture immediately after execution (try it)
"""
import argparse
import time

import numpy as np
import rclpy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from calib_sim import measure, sample_poses, true_camera, true_marker
from moveit_client import READY, MoveItClient
from perceive import quat_to_matrix
from ur5e_fk import fk


def lookup(node, buf, parent, child, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
        if buf.can_transform(parent, child, Time()):
            tf = buf.lookup_transform(parent, child, Time()).transform
            T = np.eye(4)
            T[:3, :3] = quat_to_matrix(tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w)
            T[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]
            return T
    raise RuntimeError(f"no TF {parent} -> {child}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=16)
    ap.add_argument("--mode", choices=["wide", "small", "wrist"], default="wide")
    ap.add_argument("--seed", type=int, default=0, help="camera seed: must match run_calibration / fake camera")
    ap.add_argument("--no-settle", action="store_true")
    ap.add_argument("--out", default="samples.npz")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    X_true, Y_true = true_camera(args.seed), true_marker(0.0, args.seed)
    # extra candidates: keep the tool above the tote walls, some plans may still fail
    cand = [q for q in sample_poses(4 * args.n, X_true, Y_true, rng, args.mode) if fk(q)[2, 3] > 0.25]

    rclpy.init()
    node = MoveItClient("calib_collector")
    buf = Buffer()
    TransformListener(buf, node)
    Bs, Cs, qs = [], [], []
    try:
        node.wait_ready()
        ok, traj, _, err = node.plan_to_joints(READY)
        if ok:
            node.execute(traj)
        for q in cand:
            if len(Bs) == args.n:
                break
            ok, traj, _, err = node.plan_to_joints(q, vel_scale=0.5, acc_scale=0.5)
            if not ok:
                print(f"  skip: plan failed ({err})")
                continue
            ok, err = node.execute(traj)
            if not ok:
                print(f"  skip: execution failed ({err})")
                continue
            if not args.no_settle:
                time.sleep(1.0)
            B = lookup(node, buf, "base_link", "tool0")
            # the camera frame is exposed ~0.1 s after the TF we just read (frame latency):
            # if the arm is still moving, B and C describe two different poses
            t_end = time.time() + 0.1
            while time.time() < t_end:
                rclpy.spin_once(node, timeout_sec=0.01)
            q_now = node.q_now.copy()
            _, (C,) = measure([q_now], X_true, Y_true, rng)
            drift = 1000 * np.linalg.norm(B[:3, 3] - fk(q)[:3, 3])
            Bs.append(B)
            Cs.append(C)
            qs.append(q_now)
            print(f"  sample {len(Bs):2d}: tool at {np.round(B[:3, 3], 3)}, "
                  f"{drift:.2f} mm from the commanded pose, moved during capture {1000 * np.linalg.norm(B[:3, 3] - fk(q_now)[:3, 3]):.2f} mm")
        ok, traj, _, _ = node.plan_to_joints(READY)
        if ok:
            node.execute(traj)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    np.savez(args.out, B=np.array(Bs), C=np.array(Cs), q=np.array(qs), seed=args.seed)
    print(f"saved {len(Bs)} samples to {args.out}")


if __name__ == "__main__":
    main()
