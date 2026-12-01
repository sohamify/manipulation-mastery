"""Module 9 lab — small ROS helpers shared by the arm-side scripts (complete)."""
import time

import numpy as np
import rclpy
from rclpy.time import Time

from perceive import quat_to_matrix


def lookup_tool(node, buf, parent="base_link", child="tool0", timeout=2.0):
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
