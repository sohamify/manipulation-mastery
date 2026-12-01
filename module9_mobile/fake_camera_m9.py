#!/usr/bin/env python3
"""
Module 9 lab — a WRIST camera for the simulated arm, at a station the robot parked next to (complete).

Each frame is rendered from where the camera REALLY is:
    T_station_cam = T_station_arm(true: nominal park @ parking error E) @ TF(base_link -> tool0) @ X_true
The parking error E is set on /station/park (std_msgs/String JSON {"dx","dy","dth","seed"}): a new
park also lays out a new tote (random_items(seed)). Frames are published in the camera's own frame
`wrist_camera_optical_frame`; NO TF is published for it - the robot must use its own calibration.

Usage:  python3 fake_camera_m9.py --d 0.68
"""
import argparse
import json
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from evaluate_grasps import check_grasp
from grasping import Grasp, Gripper
from mobile import se2
from perceive import quat_to_matrix
from scene_sim import H, K, TOTE_C, W, random_items, render
from wrist import true_mount

FRAME = "wrist_camera_optical_frame"


class WristCamera(Node):
    def __init__(self, d, mount_seed):
        super().__init__("wrist_camera")
        self.T_nom = se2(TOTE_C[0] - d, 0.0, 0.0)
        self.E, self.items, self.seed = np.eye(4), random_items(np.random.default_rng(0)), 0
        self.X_true = true_mount(mount_seed)
        self.buf = Buffer()
        # TF on its OWN thread: a render can block this node's executor for seconds, and /tf queued
        # behind it would make the next render use a stale arm pose (a frame that lies about where it is).
        self.tf_listener = TransformListener(self.buf, self, spin_thread=True)
        self.pub_rgb = self.create_publisher(Image, "/wrist/color/image_raw", 2)
        self.pub_depth = self.create_publisher(Image, "/wrist/depth/image_raw", 2)
        self.pub_info = self.create_publisher(CameraInfo, "/wrist/color/camera_info", 2)
        self.create_subscription(String, "/station/park", self.on_park, 10)
        self.create_subscription(String, "/station/grasp", self.on_grasp, 10)
        self.pub_verdict = self.create_publisher(String, "/station/verdict", 10)
        self.create_timer(0.5, self.tick)
        self.last_tool, self.frame = None, None

    def on_park(self, msg):
        p = json.loads(msg.data)
        self.E = se2(p["dx"], p["dy"], p["dth"])
        self.seed = int(p.get("seed", 0))
        self.items = random_items(np.random.default_rng(self.seed))
        self.last_tool = None                                        # force a re-render
        self.get_logger().info(f"parked with error ({p['dx']:.3f}, {p['dy']:.3f}, {np.degrees(p['dth']):.2f} deg), tote {self.seed}")

    def on_grasp(self, msg):
        """Score the robot's chosen grasp (base_link) against the TRUE scene (station frame)."""
        p = json.loads(msg.data)
        g = Grasp(G=self.T_nom @ self.E @ np.array(p["G"]), width=p["width"], phi=p["phi"])
        truth = [(i.cls, (i.x, i.y, i.z, i.yaw)) for i in self.items]
        r = check_grasp(g, truth, Gripper())
        verdict = ("GOOD" if r["good"] else "BAD") + f" ({r['why']}" + (f", {r['off_mm']:.1f} mm off-centre)" if "off_mm" in r else ")")
        self.get_logger().info(f"grasp verdict: {verdict}")
        self.pub_verdict.publish(String(data=verdict))

    def tool_pose(self):
        if not self.buf.can_transform("base_link", "tool0", Time()):
            return None
        tf = self.buf.lookup_transform("base_link", "tool0", Time()).transform
        T = np.eye(4)
        T[:3, :3] = quat_to_matrix(tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w)
        T[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]
        return T

    def tick(self):
        # Stamp = the moment the arm pose is SAMPLED, not when publishing: a render can take seconds on a
        # loaded machine, and station_pick.py rejects any frame whose pose predates its request.
        stamp = self.get_clock().now().to_msg()
        T_tool = self.tool_pose()
        if T_tool is None:
            return
        moved = self.last_tool is None or np.abs(T_tool - self.last_tool).max() > 1e-3
        if moved:                                                    # render only when something changed
            rgb, depth, _ = render(self.items, np.random.default_rng(self.seed),
                                   T_cam=self.T_nom @ self.E @ T_tool @ self.X_true)
            self.frame, self.last_tool = (rgb, depth), T_tool
        rgb, depth = self.frame
        img = Image(height=H, width=W, encoding="rgb8", is_bigendian=0, step=W * 3, data=rgb.tobytes())
        dep = Image(height=H, width=W, encoding="16UC1", is_bigendian=0, step=W * 2, data=depth.astype("<u2").tobytes())
        info = CameraInfo(height=H, width=W, distortion_model="plumb_bob")
        info.d = [0.0] * 5
        info.k = [float(v) for v in K.flatten()]
        for m in (img, dep, info):
            m.header.stamp, m.header.frame_id = stamp, FRAME
        self.pub_rgb.publish(img)
        self.pub_depth.publish(dep)
        self.pub_info.publish(info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=float, default=0.68, help="park distance: tote centre this far ahead of the arm")
    ap.add_argument("--mount-seed", type=int, default=0)
    args = ap.parse_args()
    rclpy.init()
    node = WristCamera(args.d, args.mount_seed)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
