#!/usr/bin/env python3
"""
Module 5 lab — a BADLY MOUNTED fake camera (complete).

Same topics as Module 4's fake_camera.py, but the images are rendered from the camera's
TRUE pose (nominal + the hidden mounting error for --seed), while the TF it publishes is
whatever you believe the camera pose is:
    (default)               the nominal CAD pose  -> what a URDF would say before calibration
    --calib calibration.json your calibration result
Exactly the situation on a real cell: the images come from where the camera IS,
the TF says where you THINK it is, and perception is only as good as that TF.

Usage:
    python3 fake_camera_m5.py --scene 7                           # before calibration
    python3 fake_camera_m5.py --scene 7 --calib calibration.json  # after
"""
import argparse
import json

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

from calib_sim import X_NOMINAL, true_camera
from scene_sim import H, K, W, make_scene

FRAME = "camera_color_optical_frame"


def matrix_to_quat(R):
    """Rotation matrix -> (x, y, z, w), robust for any angle (largest-component branch)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


class FakeCamera(Node):
    def __init__(self, scene, T_tf):
        super().__init__("fake_camera")
        self.scene = scene
        self.pub_rgb = self.create_publisher(Image, "/camera/color/image_raw", 2)
        self.pub_depth = self.create_publisher(Image, "/camera/depth/image_raw", 2)
        self.pub_info = self.create_publisher(CameraInfo, "/camera/color/camera_info", 2)
        self.tf = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "base_link", FRAME
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, T_tf[:3, 3])
        (t.transform.rotation.x, t.transform.rotation.y,
         t.transform.rotation.z, t.transform.rotation.w) = map(float, matrix_to_quat(T_tf[:3, :3]))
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
    ap.add_argument("--scene", type=int, default=7, help="which tote scene (Module 4 seeds)")
    ap.add_argument("--seed", type=int, default=0, help="which hidden mounting error")
    ap.add_argument("--calib", default=None, help="calibration.json -> publish this TF instead of the nominal")
    args = ap.parse_args()
    T_tf = X_NOMINAL
    if args.calib:
        with open(args.calib) as f:
            T_tf = np.array(json.load(f)["matrix"])
    scene = make_scene(args.scene, T_cam=true_camera(args.seed))
    print(f"publishing TF: {'CALIBRATED (' + args.calib + ')' if args.calib else 'NOMINAL (uncalibrated)'}")
    print("ground truth (keep this to check your detections):")
    for c, p in zip(scene["gt_cls"], scene["gt_pose"]):
        print(f"  {c:<14} x {p[0]:.4f}  y {p[1]:.4f}  z {p[2]:.4f}  yaw {np.degrees(p[3]):.1f} deg")
    rclpy.init()
    node = FakeCamera(scene, T_tf)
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
