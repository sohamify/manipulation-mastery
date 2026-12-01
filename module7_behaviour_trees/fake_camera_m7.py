#!/usr/bin/env python3
"""
Module 7 lab — the Module 5 camera, but items can LEAVE the tote (complete, ROS).

Publishing a geometry_msgs/Point on /cell/remove_near removes the true item nearest to that
(x, y), within 4 cm, and re-renders: the next frame no longer shows it. ros_cell.py publishes
this when the gripper really lifts an item, so the tree's Verify step sees the truth.

Usage (from the module7 folder, Module 5's calibration copied here):
    python3 fake_camera_m7.py --scene 7 --calib calibration.json
"""
import argparse
import json

import numpy as np
import rclpy
from geometry_msgs.msg import Point

from calib_sim import X_NOMINAL, true_camera
from fake_camera_m5 import FakeCamera
from scene_sim import random_items, render


class RemovableCamera(FakeCamera):
    def __init__(self, items, seed, T_true, T_tf):
        self.items, self.seed, self.T_true = list(items), seed, T_true
        super().__init__(self._scene(), T_tf)
        self.create_subscription(Point, "/cell/remove_near", self.on_remove, 10)

    def _scene(self):
        rgb, depth, _ = render(self.items, np.random.default_rng(self.seed), T_cam=self.T_true)
        return dict(rgb=rgb, depth=depth)

    def on_remove(self, p):
        if not self.items:
            return
        d = [np.hypot(it.x - p.x, it.y - p.y) for it in self.items]
        k = int(np.argmin(d))
        if d[k] > 0.04:
            self.get_logger().warn(f"nothing within 4 cm of ({p.x:.3f}, {p.y:.3f})")
            return
        gone = self.items.pop(k)
        self.scene = self._scene()
        self.get_logger().info(f"{gone.cls} left the tote; {len(self.items)} items remain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0, help="hidden mounting error (Module 5)")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--touching", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.scene)            # the same ITEMS as scene_sim.make_scene
    items = random_items(rng, touching=args.touching)
    T_tf = X_NOMINAL
    if args.calib:
        with open(args.calib) as f:
            T_tf = np.array(json.load(f)["matrix"])
    print("ground truth:")
    for it in items:
        print(f"  {it.cls:<14} x {it.x:.4f}  y {it.y:.4f}  yaw {np.degrees(it.yaw):.1f} deg")
    rclpy.init()
    node = RemovableCamera(items, args.scene, true_camera(args.seed), T_tf)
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
