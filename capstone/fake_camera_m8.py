#!/usr/bin/env python3
"""
Capstone — the Module 7 camera with a fuller tote, and dropped items that land back in it (complete).

    /cell/remove_near (geometry_msgs/Point): an item was lifted out     (Module 7)
    /cell/drop        (std_msgs/String JSON {cls, x, y, yaw}): an item fell back into the tote

Usage:
    python3 fake_camera_m8.py --seed-tote 0 --boxes 4 --cyls 2 --touching --calib calibration.json
"""
import argparse
import json

import numpy as np
import rclpy
from std_msgs.msg import String

from calib_sim import X_NOMINAL, true_camera
from fake_camera_m7 import RemovableCamera
from scene_sim import CATALOG, Item, random_items


class ToteCamera(RemovableCamera):
    def __init__(self, items, seed, T_true, T_tf):
        super().__init__(items, seed, T_true, T_tf)
        self.create_subscription(String, "/cell/drop", self.on_drop, 10)

    def on_drop(self, msg):
        d = json.loads(msg.data)
        spec = CATALOG[d["cls"]]
        z = spec["size"][2] / 2 if spec["shape"] == "box" else spec["height"] / 2
        self.items.append(Item(d["cls"], d["x"], d["y"], z, d["yaw"] if spec["shape"] == "box" else 0.0))
        self.scene = self._scene()
        self.get_logger().info(f"{d['cls']} fell back into the tote at ({d['x']:.3f}, {d['y']:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-tote", type=int, default=0)
    ap.add_argument("--boxes", type=int, default=4)
    ap.add_argument("--cyls", type=int, default=2)
    ap.add_argument("--touching", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="hidden camera mounting error (Module 5)")
    ap.add_argument("--calib", default=None)
    args = ap.parse_args()
    items = random_items(np.random.default_rng(args.seed_tote), n_box=args.boxes, n_cyl=args.cyls,
                         touching=args.touching)
    T_tf = X_NOMINAL
    if args.calib:
        with open(args.calib) as f:
            T_tf = np.array(json.load(f)["matrix"])
    print(f"tote: {len(items)} items")
    for it in items:
        print(f"  {it.cls:<14} x {it.x:.4f}  y {it.y:.4f}  yaw {np.degrees(it.yaw):.1f} deg")
    rclpy.init()
    node = ToteCamera(items, args.seed_tote, true_camera(args.seed), T_tf)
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
