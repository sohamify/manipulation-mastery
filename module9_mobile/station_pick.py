#!/usr/bin/env python3
"""
Module 9 lab — park (simulated), look with the wrist camera, correct the tote, pick (complete, ROS).

The UR5e in Gazebo stays where it is; instead the STATION moves: each park draws a parking error
E ~ N(0, sigma) and tells fake_camera_m9.py, which renders the tote where it now really is.
The robot does not know E. It must find out by looking:

    1. publish the park (error + tote seed) on /station/park
    2. arm to look_pose() above where the tote SHOULD be
    3. one wrist frame; camera pose = TF(tool0) @ X_cal (YOUR wrist calibration)
    4. YOUR estimate_tote() -> the tote frame; MoveIt tote collision boxes go THERE
    5. Module 8's fast planner in the corrected frame; grasps back to base_link
    6. pick the first reachable grasp; the camera node scores it against the TRUE scene (GOOD/BAD)

    python3 fake_camera_m9.py --d 0.68              # terminal 2 (sim + MoveIt up, as in Module 8)
    python3 station_pick.py --parks 5 --sigma-xy 0.015 --sigma-deg 1
    python3 station_pick.py --parks 5 --no-correct  # perception without the tote correction
"""
import argparse
import json
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from cell_scene import TABLE_TOP, container
from collect_helpers import lookup_tool
from fast_planner import plan_scene_fast
from grasping import Gripper, tool0_targets
from mobile import estimate_tote, se2
from moveit_client import READY, MoveItClient, box_object
from perceive import image_to_numpy
from perception import backproject, transform_points
from plan_grasp import LIFT_Z, MAX_JUMP, TOP_K, gripper_object, pose_of
from scene_sim import TOTE_C, TOTE_IN
from wrist import look_pose

TOTE_IDS = [f"tote_{s}" for s in ("floor", "wall_xp", "wall_xn", "wall_yp", "wall_yn")]


class WristGrabber(Node):
    def __init__(self):
        super().__init__("station_pick_io")
        self.latest = {}
        for k, topic, typ in (("rgb", "/wrist/color/image_raw", Image), ("depth", "/wrist/depth/image_raw", Image),
                              ("info", "/wrist/color/camera_info", CameraInfo)):
            self.create_subscription(typ, topic, lambda m, k=k: self.latest.__setitem__(k, m), 2)
        self.park_pub = self.create_publisher(String, "/station/park", 10)
        self.grasp_pub = self.create_publisher(String, "/station/grasp", 10)
        self.verdict = None
        self.create_subscription(String, "/station/verdict", lambda m: setattr(self, "verdict", m.data), 10)
        self.buf = Buffer()
        TransformListener(self.buf, self)

    def grab(self, timeout=30.0):
        """The first rgb/depth/info triple rendered from an arm pose sampled AFTER this call.
        fake_camera_m9.py stamps each frame with the time it read the arm pose (both nodes use the
        system clock), so an older frame - rendered while the arm was still moving - is rejected."""
        t0 = time.time()
        self.latest, stale = {}, 0
        while time.time() < t0 + timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            stamps = {(m.header.stamp.sec, m.header.stamp.nanosec) for m in self.latest.values()}
            if len(self.latest) == 3 and len(stamps) == 1:
                sec, nsec = stamps.pop()
                if sec + 1e-9 * nsec >= t0:
                    return self.latest["rgb"], self.latest["depth"], self.latest["info"]
                self.latest, stale = {}, stale + 1                   # rendered before we asked: wait for the next
        raise RuntimeError(f"no fresh wrist frame in {timeout:.0f} s ({stale} stale ones): "
                           "is fake_camera_m9.py running, and is the machine overloaded?")


def tote_boxes(x, y):
    """The tote's collision boxes, centred where we SAW it (axis-aligned; 5 mm extra margin covers a few deg)."""
    return container("tote", x, y, TOTE_IN[0] + 0.01, TOTE_IN[1] + 0.01, 0.15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parks", type=int, default=5)
    ap.add_argument("--d", type=float, default=0.68)
    ap.add_argument("--sigma-xy", type=float, default=0.015)
    ap.add_argument("--sigma-deg", type=float, default=1.0)
    ap.add_argument("--calib", default="wrist_calibration.json")
    ap.add_argument("--no-correct", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with open(args.calib) as f:
        X_cal = np.array(json.load(f)["matrix"])
    rng = np.random.default_rng(args.seed)
    gripper = Gripper()
    sigma = np.array([args.sigma_xy, args.sigma_xy, np.radians(args.sigma_deg)])

    rclpy.init()
    io, c = WristGrabber(), MoveItClient("station_pick")
    tally = []
    try:
        c.wait_ready()
        c.apply(world_objects=[box_object("table", (1.6, 1.6, 0.05), (0.0, 0.0, TABLE_TOP - 0.025))])
        T_look = look_pose((args.d, 0.0))
        q_look, code = c.ik(pose_of(T_look))
        if q_look is None:
            raise SystemExit(f"look pose unreachable ({code})")
        for k in range(args.parks):
            E = rng.normal(0, 1, 3) * sigma
            c.remove(*TOTE_IDS, "picked")
            io.park_pub.publish(String(data=json.dumps(dict(dx=E[0], dy=E[1], dth=E[2], seed=args.seed + k))))
            print(f"\npark {k + 1}: error ({100 * E[0]:+.1f}, {100 * E[1]:+.1f} cm, {np.degrees(E[2]):+.1f} deg) "
                  "- the robot does not know this")
            ok, traj, _, err = c.plan_to_joints(q_look)
            if not ok or not c.execute(traj)[0]:
                print(f"  look move failed ({err})")
                continue
            time.sleep(0.5)
            rgb_m, dep_m, info = io.grab()
            T_tool = lookup_tool(io, io.buf)
            T_cam = T_tool @ X_cal                                  # base_link -> camera, as WE believe it
            depth, K = image_to_numpy(dep_m), np.array(info.k).reshape(3, 3)
            os.makedirs("station_debug", exist_ok=True)            # every frame, for offline checks
            np.savez_compressed(f"station_debug/park_{k + 1:02d}.npz", depth=depth, K=K, T_tool=T_tool,
                                X_cal=X_cal, E=E, d=args.d, seed=args.seed + k)
            P = transform_points(T_cam, backproject(depth, K, 0.001)[0])
            est = estimate_tote(P)
            if est is None:
                print("  tote not found in the wrist view")
                continue
            print(f"  tote seen at ({est[0]:.3f}, {est[1]:.3f}, {np.degrees(est[2]):+.1f} deg); "
                  f"expected ({args.d:.3f}, 0.000, +0.0)")
            ex, ey = (args.d, 0.0) if args.no_correct else est[:2]
            c.apply(world_objects=tote_boxes(ex, ey))
            # T_frame: base_link -> the planner's frame, in which the tote sits at TOTE_C
            T_frame = (se2(TOTE_C[0] - args.d, 0.0, 0.0) if args.no_correct          # assume a perfect park
                       else se2(TOTE_C[0], TOTE_C[1], 0.0) @ np.linalg.inv(se2(*est)))  # move the SEEN tote there
            t0 = time.perf_counter()
            try:
                plans, _ = plan_scene_fast(depth, image_to_numpy(rgb_m), K, T_frame @ T_cam, gripper)
            except ValueError as e:                                 # e.g. nothing left inside the tote crop
                print(f"  perception failed ({e}); frame saved in station_debug/park_{k + 1:02d}.npz")
                tally.append(False)
                continue
            back = np.linalg.inv(T_frame)
            print(f"  {len(plans)} items, planned in {time.perf_counter() - t0:.2f} s")
            chosen = None
            for p in plans:
                for g in p.grasps[:TOP_K]:
                    G = back @ g.G
                    T_grasp, T_pre = tool0_targets(G, gripper.d_tcp)
                    c.apply(attached=[gripper_object(gripper, g.width + 2 * gripper.margin)])
                    q_pre, _ = c.ik(pose_of(T_pre))
                    q_g = c.ik(pose_of(T_grasp), seed=q_pre, attempts=0)[0] if q_pre is not None else None
                    if q_g is not None and np.abs(q_g - q_pre).max() < MAX_JUMP:
                        chosen = (p.det.cls, g, G, q_pre, T_grasp)
                        break
                if chosen:
                    break
            if chosen is None:
                print("  no reachable grasp")
                tally.append(False)
                continue
            cls, g, G, q_pre, T_grasp = chosen
            io.verdict = None
            io.grasp_pub.publish(String(data=json.dumps(dict(G=G.tolist(), width=g.width, phi=g.phi))))
            ok, traj, _, _ = c.plan_to_joints(q_pre)
            ok = ok and c.execute(traj)[0]
            frac, traj = c.cartesian([pose_of(T_grasp)])
            ok = ok and frac > 0.999 and c.execute(traj)[0]
            T_up = T_grasp.copy()
            T_up[2, 3] = LIFT_Z
            frac, traj = c.cartesian([pose_of(T_up)])
            ok = ok and frac > 0.999 and c.execute(traj)[0]
            end = time.time() + 3
            while io.verdict is None and time.time() < end:
                rclpy.spin_once(io, timeout_sec=0.05)
            print(f"  {cls}: approach+lift {'OK' if ok else 'FAILED'}; true-scene check: {io.verdict}")
            tally.append(ok and bool(io.verdict) and io.verdict.startswith("GOOD"))
        ok, traj, _, _ = c.plan_to_joints(READY)
        if ok:
            c.execute(traj)
    finally:
        print(f"\n{sum(tally)}/{len(tally)} parks ended in a GOOD grasp "
              f"({'NO tote correction' if args.no_correct else 'tote-corrected'})")
        io.destroy_node()
        c.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
