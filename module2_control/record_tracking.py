#!/usr/bin/env python3
"""
Module 2 lab — record the JTC's reference / feedback / error to CSV (complete).

The JTC publishes control_msgs/JointTrajectoryControllerState on
/<controller>/controller_state (100 Hz with the UR sim config: state_publish_rate).

Usage:
    python3 record_tracking.py run_quintic.csv          # Ctrl-C to stop
    python3 record_tracking.py run.csv --seconds 8      # stop automatically
"""
import argparse
import csv
import time

import rclpy
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.node import Node


class Recorder(Node):
    def __init__(self, path, controller):
        super().__init__("tracking_recorder")
        self.file = open(path, "w", newline="")
        self.writer = None
        self.rows = 0
        self.create_subscription(JointTrajectoryControllerState,
                                 f"/{controller}/controller_state", self.on_state, 50)

    def on_state(self, msg):
        names = list(msg.joint_names)
        if self.writer is None:
            header = ["t"]
            for j in names:
                header += [f"{j}_ref", f"{j}_act", f"{j}_err"]
            self.writer = csv.writer(self.file)
            self.writer.writerow(header)
        if not msg.reference.positions or not msg.feedback.positions:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        row = [f"{t:.6f}"]
        for i in range(len(names)):
            ref, act = msg.reference.positions[i], msg.feedback.positions[i]
            row += [f"{ref:.6f}", f"{act:.6f}", f"{ref - act:.6f}"]
        self.writer.writerow(row)
        self.rows += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--controller", default="scaled_joint_trajectory_controller",
                    help="JTC node name; UR sim uses scaled_joint_trajectory_controller")
    args = ap.parse_args()
    rclpy.init()
    node = Recorder(args.csv, args.controller)
    end = time.monotonic() + args.seconds if args.seconds else None
    print(f"recording /{args.controller}/controller_state -> {args.csv} (Ctrl-C to stop)")
    try:
        while rclpy.ok() and (end is None or time.monotonic() < end):
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.file.close()
        print(f"wrote {node.rows} rows to {args.csv}")
        if node.rows == 0:
            print("No messages received. Check the topic exists and the name is right:")
            print(f"  ros2 topic list | grep controller_state")
            print(f"  ros2 topic hz /{args.controller}/controller_state")
            print("  (controller_state only publishes while a trajectory is active)")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()