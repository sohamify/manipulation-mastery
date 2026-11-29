#!/usr/bin/env python3
"""
Module 1 · Step 3 — Live check: YOUR forward kinematics vs tf2 (complete).

Run, in three terminals (with ROS sourced):
  1) ros2 launch ur_description view_ur.launch.py ur_type:=ur5e
  2) python3 check_fk_vs_tf.py
  3) move the sliders in joint_state_publisher_gui, then Ctrl-C the checker

How it works:
  * gets the URDF from the /robot_description topic (so it's exactly what
    robot_state_publisher is using),
  * for each /joint_states message, computes FK with YOUR KinematicChain,
  * asks tf2 for base_link -> tool0 AT THE SAME TIMESTAMP (robot_state_publisher
    stamps TF with the joint_state stamp, so the comparison is exact even
    while you're dragging sliders),
  * prints the position error (mm) and rotation error (rad); summary on Ctrl-C.
Pass mark: max position error < 1 mm, max rotation error < 1e-3 rad.
"""
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from kinematics import KinematicChain, orientation_error

BASE, TIP = "base_link", "tool0"


def quat_to_matrix(x, y, z, w):
    """Step 2, §6. Note ROS order: x, y, z, w."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class FkChecker(Node):
    def __init__(self):
        super().__init__("fk_checker")
        self.chain = None
        self.pending = []          # joint_states waiting for their TF to arrive
        self.pos_errs, self.rot_errs = [], []
        self.last_q = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, "/robot_description", self.on_description, latched)
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        self.create_timer(0.1, self.process)

    def on_description(self, msg: String):
        self.chain = KinematicChain.from_urdf(msg.data, BASE, TIP)
        self.get_logger().info(f"chain loaded: {self.chain.joint_names}")

    def on_joints(self, msg: JointState):
        if self.chain is None:
            return
        name_to_pos = dict(zip(msg.name, msg.position))
        try:
            q = np.array([name_to_pos[n] for n in self.chain.joint_names])
        except KeyError:
            return
        # joint_state_publisher republishes constantly; only check when q changes
        # (plus the very first message), otherwise the stats are dominated by one pose.
        if self.last_q is not None and np.allclose(q, self.last_q, atol=1e-6):
            return
        self.last_q = q
        self.pending.append((Time.from_msg(msg.header.stamp), q))

    def process(self):
        still_pending = []
        for stamp, q in self.pending:
            try:
                tf = self.tf_buffer.lookup_transform(BASE, TIP, stamp)
            except TransformException:
                if (self.get_clock().now() - stamp) < Duration(seconds=2.0):
                    still_pending.append((stamp, q))     # TF not here yet, retry
                continue
            t, r = tf.transform.translation, tf.transform.rotation
            T_mine = self.chain.fk(q)
            pos_err = np.linalg.norm(T_mine[:3, 3] - [t.x, t.y, t.z])
            rot_err = np.linalg.norm(orientation_error(quat_to_matrix(r.x, r.y, r.z, r.w),
                                                       T_mine[:3, :3]))
            self.pos_errs.append(pos_err)
            self.rot_errs.append(rot_err)
            self.get_logger().info(
                f"q={np.round(q, 3)}  pos err {pos_err * 1e3:.4f} mm  rot err {rot_err:.2e} rad")
        self.pending = still_pending

    def summary(self):
        if not self.pos_errs:
            print("\nNo samples compared. Did you move the sliders?")
            return
        p, r = np.array(self.pos_errs) * 1e3, np.array(self.rot_errs)
        ok = p.max() < 1.0 and r.max() < 1e-3
        print(f"\n===== FK vs tf2 over {len(p)} poses =====")
        print(f"position error : mean {p.mean():.4f} mm   max {p.max():.4f} mm")
        print(f"rotation error : mean {r.mean():.2e} rad  max {r.max():.2e} rad")
        print("RESULT:", "PASS ✅" if ok else "FAIL ❌")


def main():
    rclpy.init()
    node = FkChecker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.summary()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
