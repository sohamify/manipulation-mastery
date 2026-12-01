#!/usr/bin/env python3
"""
Module 4 lab — one camera frame -> objects in MoveIt's planning scene (complete).

Waits for a matching colour + depth + camera_info triple, looks up the camera pose
with tf2, runs YOUR pipeline (detect.py), then replaces the hand-placed Module 3 box
with what the camera actually saw: one collision object per detection.
Prints the pick command for the first red box and writes detections.json.

Usage (fake_camera.py and MoveIt running, `python3 cell_scene.py add` done):
    python3 perceive.py
"""
import json
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from detect import detect
from moveit_client import MoveItClient, box_object, cylinder_object
from scene_sim import CATALOG

TOPICS = dict(rgb="/camera/color/image_raw", depth="/camera/depth/image_raw",
              info="/camera/color/camera_info")


def quat_to_matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def image_to_numpy(msg):
    if msg.encoding == "rgb8":
        return np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
    if msg.encoding == "16UC1":                      # millimetres
        return np.frombuffer(msg.data, "<u2").reshape(msg.height, msg.width)
    if msg.encoding == "32FC1":                      # metres -> millimetres, NaN -> hole
        d = np.frombuffer(msg.data, "<f4").reshape(msg.height, msg.width)
        return np.nan_to_num(d * 1000.0, nan=0.0).clip(0, 65535).astype(np.uint16)
    raise ValueError(f"unsupported encoding {msg.encoding}")


class FrameGrabber(Node):
    def __init__(self):
        super().__init__("perceive")
        self.latest = {}
        for key, topic in TOPICS.items():
            typ = CameraInfo if key == "info" else Image
            self.create_subscription(typ, topic, lambda m, k=key: self.latest.__setitem__(k, m), 2)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def grab(self, timeout=10.0):
        """Spin until colour, depth and camera_info with the SAME stamp have arrived."""
        end = self.get_clock().now().nanoseconds + timeout * 1e9
        while self.get_clock().now().nanoseconds < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if len(self.latest) == 3:
                stamps = {(m.header.stamp.sec, m.header.stamp.nanosec) for m in self.latest.values()}
                if len(stamps) == 1:
                    return self.latest["rgb"], self.latest["depth"], self.latest["info"]
        raise RuntimeError("no matching colour/depth/camera_info triple: is the camera running?")

    def camera_pose(self, frame, timeout=5.0):
        end = self.get_clock().now().nanoseconds + timeout * 1e9
        while self.get_clock().now().nanoseconds < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.tf_buffer.can_transform("base_link", frame, Time()):
                tf = self.tf_buffer.lookup_transform("base_link", frame, Time()).transform
                T = np.eye(4)
                T[:3, :3] = quat_to_matrix(tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w)
                T[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]
                return T
        raise RuntimeError(f"no TF base_link -> {frame}")


def main():
    rclpy.init()
    grabber = FrameGrabber()
    client = MoveItClient("perceive_scene")
    try:
        rgb_msg, depth_msg, info = grabber.grab()
        T = grabber.camera_pose(rgb_msg.header.frame_id)
        K = np.array(info.k).reshape(3, 3)
        dets = detect(image_to_numpy(depth_msg), image_to_numpy(rgb_msg), K, T)
        print(f"{len(dets)} objects detected (camera at {np.round(T[:3, 3], 3)}):")
        out, objects = [], []
        for i, d in enumerate(dets):
            print(f"  [{i}] {d.cls:<14} x {d.x:.4f}  y {d.y:.4f}  z {d.z:.4f}  "
                  f"yaw {np.degrees(d.yaw):6.1f} deg  {d.n_points} pts {d.flag}")
            if d.cls == "unknown":
                continue
            spec = CATALOG[d.cls]
            oid = f"det_{d.cls}_{i}"
            if spec["shape"] == "box":
                objects.append(box_object(oid, spec["size"], (d.x, d.y, d.z), yaw=d.yaw))
                top = d.z + spec["size"][2] / 2
            else:
                objects.append(cylinder_object(oid, spec["radius"], spec["height"], (d.x, d.y, d.z)))
                top = d.z + spec["height"] / 2
            out.append(dict(id=oid, cls=d.cls, x=d.x, y=d.y, z=d.z, yaw=d.yaw, top=top, flag=d.flag))
        client.wait_ready()
        # Remove only what we know exists: the hand-placed Module 3 box and our previous detections.
        old = ["box"]
        try:
            with open("detections.json") as f:
                old += [o["id"] for o in json.load(f)]
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        client.remove(*old)          # a missing id only produces a MoveIt warning
        print("objects added to MoveIt:", client.apply(world_objects=objects))
        with open("detections.json", "w") as f:
            json.dump(out, f, indent=2)
        boxes = [o for o in out if o["cls"] == "red_box" and not o["flag"]]
        if boxes:
            b = boxes[0]
            print("\nPick the first red box with:\n"
                  f"  python3 pick_sequence.py --id {b['id']} --x {b['x']:.4f} --y {b['y']:.4f} --top {b['top']:.4f}")
        return 0
    finally:
        grabber.destroy_node()
        client.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
