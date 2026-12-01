#!/usr/bin/env python3
"""
Module 2 lab — send a quintic trajectory to the joint_trajectory_controller (complete).

Builds a synchronised rest-to-rest quintic from the robot's CURRENT joints to a
target, samples it every --dt seconds, and sends it as a FollowJointTrajectory goal.
--fields decides what each waypoint carries, which decides how the JTC interpolates:
    pos        -> positions only                 -> JTC uses LINEAR segments
    posvel     -> + velocities                   -> JTC uses CUBIC segments
    posvelacc  -> + velocities + accelerations   -> JTC uses QUINTIC segments

Usage (simulation running, ROS sourced, inside module2_control/):
    python3 send_trajectory.py                              # default pose, auto duration
    python3 send_trajectory.py --fields pos --dt 0.5
    python3 send_trajectory.py --duration 1.0               # may violate limits -> watch it fail
    python3 send_trajectory.py --target 0 -1.57 0 -1.57 0 0 # back to the start pose
"""
import argparse
import sys

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

from trajectory import quintic_rest_to_rest, sync_duration

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
# A "reach over the tote" pose: arm bent, tool pointing down.
DEFAULT_TARGET = [0.5, -1.2, 1.4, -1.77, -1.57, 0.0]


def to_duration(t: float) -> Duration:
    sec = int(t)
    return Duration(sec=sec, nanosec=int(round((t - sec) * 1e9)))


class Sender(Node):
    def __init__(self, controller: str):
        super().__init__("trajectory_sender")
        self.q_now = None
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        self.client = ActionClient(
            self, FollowJointTrajectory, f"/{controller}/follow_joint_trajectory")

    def on_joints(self, msg: JointState):
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos for j in JOINTS):
            self.q_now = np.array([pos[j] for j in JOINTS])

    def wait_for_joints(self, timeout=5.0):
        end = self.get_clock().now().nanoseconds + timeout * 1e9
        while self.q_now is None and self.get_clock().now().nanoseconds < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        return self.q_now is not None


def build_goal(q0, qf, T, dt, fields):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = JOINTS
    times = np.append(np.arange(dt, T - dt / 2, dt), T)  # end exactly at T, no near-duplicate
    # Defensive: if T is tiny relative to dt, arange may produce nothing before T.
    if times.size == 0 or times[-1] <= 0:
        times = np.array([max(T, 1e-3)])
    for t in times:
        q, v, a = zip(*(quintic_rest_to_rest(q0[i], qf[i], T, t) for i in range(len(JOINTS))))
        pt = JointTrajectoryPoint(positions=[float(x) for x in q],
                                  time_from_start=to_duration(float(t)))
        if fields in ("posvel", "posvelacc"):
            pt.velocities = [float(x) for x in v]
        if fields == "posvelacc":
            pt.accelerations = [float(x) for x in a]
        goal.trajectory.points.append(pt)
    return goal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, nargs=6, default=DEFAULT_TARGET)
    ap.add_argument("--duration", type=float, default=None, help="seconds; default = fastest within limits")
    ap.add_argument("--v-max", type=float, default=np.pi / 2, help="rad/s, kept below UR's pi for safety")
    ap.add_argument("--a-max", type=float, default=1.5, help="rad/s^2")
    ap.add_argument("--dt", type=float, default=0.1, help="spacing between waypoints, s")
    ap.add_argument("--fields", choices=["pos", "posvel", "posvelacc"], default="posvelacc")
    ap.add_argument("--controller", default="scaled_joint_trajectory_controller",
                    help="JTC node name; UR sim uses scaled_joint_trajectory_controller")
    args = ap.parse_args()

    rclpy.init()
    node = Sender(args.controller)
    try:
        if not node.wait_for_joints():
            print("No /joint_states received. Is the simulation running?")
            return 1
        q0, qf = node.q_now, np.array(args.target)
        T_min = sync_duration(qf - q0, args.v_max, args.a_max)
        T = args.duration if args.duration else T_min
        print(f"start  {np.round(q0, 3)}\ntarget {np.round(qf, 3)}")
        print(f"T_min within limits = {T_min:.3f} s, using T = {T:.3f} s, "
              f"{args.fields}, waypoints every {args.dt} s")

        # Nothing to do: target equals current pose.
        if T < 1e-6:
            print("Target equals start pose; no motion needed.")
            return 0

        if T < T_min:
            print("WARNING: T is shorter than the limits allow.")

        if not node.client.wait_for_server(timeout_sec=5.0):
            print(f"Action server /{args.controller}/follow_joint_trajectory not found.")
            print("Check: ros2 action list | grep follow_joint_trajectory")
            print("Common names: scaled_joint_trajectory_controller, joint_trajectory_controller")
            return 1
        goal = build_goal(q0, qf, T, args.dt, args.fields)
        send_future = node.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, send_future)
        handle = send_future.result()
        if not handle.accepted:
            print("Goal REJECTED by the controller.")
            return 1
        print(f"Goal accepted ({len(goal.trajectory.points)} waypoints). Moving...")
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result_future)
        res = result_future.result().result
        print(f"Result: error_code={res.error_code} "
              f"({'SUCCESSFUL' if res.error_code == 0 else 'FAILED'}) {res.error_string}")
        return 0 if res.error_code == 0 else 2
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())