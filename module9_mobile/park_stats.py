#!/usr/bin/env python3
"""
Module 9 lab — how well does YOUR my_bot park? (complete, ROS 2 + Nav2 + Gazebo)

Drives my_bot back and forth between a HOME pose and a STATION pose with Nav2, and after every
arrival at the station records where the robot REALLY stopped, relative to the station goal.

    "really" = Gazebo ground truth, read from /world/<world>/dynamic_pose/info with `gz topic`
               (default; no bridge needed), or
               --source amcl: AMCL's belief (cheaper, but it hides localisation error)

    --dock    after Nav2 says "arrived", finish with YOUR dock_control() (mobile.py TODO 4), closing the
              loop on AMCL's pose, for up to 15 s

Before you run it: your usual bringup (Gazebo + my_bot + map + AMCL + Nav2), e.g.
    ros2 launch my_bot_navigation nav.launch.py

    python3 park_stats.py --world obstacles --station 2.0 0.0 0 --home 0.0 0.0 0 -n 20 \
        --ros-args -p use_sim_time:=true
    python3 park_stats.py ... --dock -n 20 --out park_dock.json

Writes park_stats.json: every parking error (dx, dy in the GOAL frame, dth) + mean and std.
station_sim.py / reach.py park take those std values with --sigma-xy / --sigma-deg.
"""
import argparse
import json
import math
import subprocess
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

from mobile import dock_control


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def goal_error(pose, goal):
    """Robot pose (x, y, th) expressed in the goal's frame: (dx forward, dy left, dth)."""
    dx, dy = pose[0] - goal[0], pose[1] - goal[1]
    c, s = math.cos(goal[2]), math.sin(goal[2])
    dth = math.atan2(math.sin(pose[2] - goal[2]), math.cos(pose[2] - goal[2]))
    return c * dx + s * dy, -s * dx + c * dy, dth


def make_goal(nav, x, y, th):
    g = PoseStamped()
    g.header.frame_id = "map"
    g.header.stamp = nav.get_clock().now().to_msg()
    g.pose.position.x, g.pose.position.y = x, y
    g.pose.orientation.z, g.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
    return g


class Poses:
    """Latest ground-truth and AMCL poses.

    Ground truth is read straight from Gazebo (`gz topic --json-output`), not through ros_gz_bridge:
    the bridge's Pose_V -> TFMessage conversion leaves every child_frame_id empty for
    dynamic_pose/info, so the model could never be found by name on the ROS side."""
    def __init__(self, node, world, model):
        self.truth = self.amcl = None
        self.model = model
        self.gz = None
        if world:
            topic = f"/world/{world}/dynamic_pose/info"
            self.gz = subprocess.Popen(["gz", "topic", "-e", "-t", topic, "--json-output"],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            threading.Thread(target=self._read_gz, daemon=True).start()
        node.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self.on_amcl, 10)

    def _read_gz(self):
        for line in self.gz.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            for p in msg.get("pose", []):
                if p.get("name") == self.model:
                    pos, q = p.get("position", {}), p.get("orientation", {})   # zero fields are omitted
                    qx, qy, qz, qw = (q.get(k, 0.0) for k in "xyzw")
                    self.truth = (pos.get("x", 0.0), pos.get("y", 0.0),
                                  math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))

    def close(self):
        if self.gz:
            self.gz.terminate()

    def on_amcl(self, msg):
        p = msg.pose.pose
        self.amcl = (p.position.x, p.position.y, yaw_of(p.orientation))


def spin_for(node, seconds):
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)


def dock(nav, poses, cmd, goal, timeout=15.0):
    """Final approach with YOUR polar law on AMCL's pose. Stops inside 1 cm / 1 deg."""
    end = time.time() + timeout
    while time.time() < end:
        rclpy.spin_once(nav, timeout_sec=0.05)
        if poses.amcl is None:
            continue
        ex, ey, eth = goal_error(poses.amcl, goal)
        if math.hypot(ex, ey) < 0.01 and abs(eth) < math.radians(1):
            break
        v, w = dock_control(poses.amcl, goal)
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        cmd.publish(t)
    cmd.publish(Twist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="", help="Gazebo world name (for ground truth); empty = AMCL only")
    ap.add_argument("--model", default="my_bot")
    ap.add_argument("--station", type=float, nargs=3, default=(2.0, 0.0, 0.0), metavar=("X", "Y", "TH"))
    ap.add_argument("--home", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "TH"))
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--source", choices=["gz", "amcl"], default="gz")
    ap.add_argument("--dock", action="store_true")
    ap.add_argument("--out", default="park_stats.json")
    args, _ = ap.parse_known_args()              # leave --ros-args ... (e.g. use_sim_time) to rclpy.init()
    if args.source == "gz" and not args.world:
        ap.error("--source gz needs --world (or use --source amcl)")

    rclpy.init()
    nav = BasicNavigator()
    poses = Poses(nav, args.world, args.model)
    cmd = nav.create_publisher(Twist, "/cmd_vel", 10)
    nav.waitUntilNav2Active()
    errs, fails = [], 0
    try:
        for k in range(args.n):
            for name, goal in (("home", args.home), ("station", args.station)):
                nav.goToPose(make_goal(nav, *goal))
                while not nav.isTaskComplete():
                    rclpy.spin_once(nav, timeout_sec=0.1)
                if nav.getResult() != TaskResult.SUCCEEDED:
                    print(f"  run {k}: navigation to {name} {nav.getResult()}")
                    fails += name == "station"
                    break
            else:
                if args.dock:
                    dock(nav, poses, cmd, args.station)
                spin_for(nav, 1.0)                                   # let it settle, take fresh poses
                pose = poses.truth if args.source == "gz" else poses.amcl
                if pose is None:
                    raise SystemExit(f"no {args.source} pose: is Gazebo running with world '{args.world}' "
                                     f"and model '{args.model}' (gz source), or AMCL (amcl source)?")
                e = goal_error(pose, args.station)
                errs.append(e)
                belief = goal_error(poses.amcl, args.station) if poses.amcl else (np.nan,) * 3
                print(f"  park {len(errs):2d}: dx {100 * e[0]:+6.1f} cm  dy {100 * e[1]:+6.1f} cm  "
                      f"dth {math.degrees(e[2]):+5.1f} deg   (AMCL thinks {100 * belief[0]:+5.1f}, "
                      f"{100 * belief[1]:+5.1f} cm, {math.degrees(belief[2]):+4.1f} deg)")
    finally:
        cmd.publish(Twist())
        if errs:
            E = np.array(errs)
            mean, std = E.mean(0), E.std(0, ddof=1) if len(E) > 1 else np.zeros(3)
            print(f"\n{len(E)} parks ({fails} failed), source {args.source}, dock {args.dock}")
            print(f"  mean  dx {100 * mean[0]:+.1f} cm  dy {100 * mean[1]:+.1f} cm  dth {math.degrees(mean[2]):+.2f} deg")
            print(f"  std   dx {100 * std[0]:.1f} cm  dy {100 * std[1]:.1f} cm  dth {math.degrees(std[2]):.2f} deg")
            print(f"  -> station_sim.py --sigma-xy {max(std[0], std[1]):.3f} --sigma-deg {math.degrees(std[2]):.1f}")
            with open(args.out, "w") as f:
                json.dump(dict(errors=E.tolist(), mean=mean.tolist(), std=std.tolist(), source=args.source,
                               dock=args.dock, failed=fails), f, indent=1)
        poses.close()
        nav.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
