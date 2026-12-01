#!/usr/bin/env python3
"""
Module 4 lab — publish a synthetic RGB-D scene as a REAL ROS camera (complete).

Topics, exactly as a RealSense-style driver would publish them:
    /camera/color/image_raw        sensor_msgs/Image   rgb8
    /camera/depth/image_raw        sensor_msgs/Image   16UC1 (millimetres), aligned to colour
    /camera/color/camera_info      sensor_msgs/CameraInfo
    TF  base_link -> camera_color_optical_frame   (static: the camera 1 m above the tote)
All three messages share one timestamp, so a subscriber can match them exactly.

Usage:
    python3 fake_camera.py --seed 7              # one scene, republished at 2 Hz
    python3 fake_camera.py --seed 7 --touching
"""
import argparse

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

from scene_sim import CAM_POS, H, K, W, make_scene

FRAME = "camera_color_optical_frame"
# R_BASE_OPT as a quaternion (x, y, z, w): 180 deg about the axis (1, -1, 0)/sqrt(2). Checked numerically.
CAM_QUAT = (0.70710678, -0.70710678, 0.0, 0.0)


class FakeCamera(Node):
    def __init__(self, scene):
        super().__init__("fake_camera")
        self.scene = scene
        self.pub_rgb = self.create_publisher(Image, "/camera/color/image_raw", 2)
        self.pub_depth = self.create_publisher(Image, "/camera/depth/image_raw", 2)
        self.pub_info = self.create_publisher(CameraInfo, "/camera/color/camera_info", 2)
        self.tf = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "base_link", FRAME
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, CAM_POS)
        (t.transform.rotation.x, t.transform.rotation.y,
         t.transform.rotation.z, t.transform.rotation.w) = CAM_QUAT
        self.tf.sendTransform(t)
        self.create_timer(0.5, self.publish)

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        rgb, depth = self.scene["rgb"], self.scene["depth"]
        img = Image(height=H, width=W, encoding="rgb8", is_bigendian=0, step=W * 3, data=rgb.tobytes())
        dep = Image(height=H, width=W, encoding="16UC1", is_bigendian=0, step=W * 2,
                    data=depth.astype("<u2").tobytes())
        info = CameraInfo(height=H, width=W, distortion_model="plumb_bob")
        info.d = [0.0] * 5
        info.k = [float(v) for v in K.flatten()]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [K[0, 0], 0.0, K[0, 2], 0.0, 0.0, K[1, 1], K[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0]
        for m in (img, dep, info):
            m.header.stamp, m.header.frame_id = stamp, FRAME
        self.pub_rgb.publish(img)
        self.pub_depth.publish(dep)
        self.pub_info.publish(info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--touching", action="store_true")
    args = ap.parse_args()
    scene = make_scene(args.seed, touching=args.touching)
    print("ground truth (keep this to check your detections):")
    for c, p in zip(scene["gt_cls"], scene["gt_pose"]):
        print(f"  {c:<14} x {p[0]:.4f}  y {p[1]:.4f}  z {p[2]:.4f}  yaw {np.degrees(p[3]):.1f} deg")
    rclpy.init()
    node = FakeCamera(scene)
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
