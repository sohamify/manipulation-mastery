#!/usr/bin/env python3
"""
Module 3 lab — one complete pick-and-place, stage by stage (complete).

    0. ready      (OMPL)        current -> READY, a healthy elbow-up pose (home/up are singular)
    1. transport  (OMPL)        READY -> pre-grasp, 18 cm above the box
    2. approach   (Cartesian)   straight down to the grasp pose
    3. grasp      (scene)       attach the box to tool0  (no gripper yet: Module 6)
    4. retreat    (Cartesian)   straight up, box attached, clears the tote walls
    5. transport  (OMPL)        -> above bin A, box attached
    6. lower      (Cartesian)   straight down into the bin
    7. release    (scene)       detach the box: it stays in the bin
    8. retreat    (Cartesian)   straight up

Without a gripper, tool0 stops GRIPPER_LEN above the box top, as if a gripper
were there. Prints the time of every stage: the sum is your first cycle time.

Usage (simulation + MoveIt running, `python3 cell_scene.py add` done):
    python3 pick_sequence.py
    python3 pick_sequence.py --dry-run      # plan every stage, move nothing
"""
import argparse
import sys
import time

import rclpy

from cell_scene import BOX
from moveit_client import READY, MoveItClient, make_pose, trajectory_positions

GRIPPER_LEN = 0.11                  # pretend gripper: tool0 -> fingertips (m)
BOX_TOP = BOX["size"] + 0.001
GRASP_Z = BOX_TOP + GRIPPER_LEN     # tool0 height when "grasping"
ABOVE_Z = 0.35                      # safe travel height for tool0
BIN_A = (0.0, 0.55)
PLACE_Z = 0.25                      # tool0 height when releasing in the bin


class Stage:
    def __init__(self):
        self.log = []

    def run(self, name, fn):
        t0 = time.perf_counter()
        ok, info = fn()
        dt = time.perf_counter() - t0
        self.log.append((name, ok, dt, info))
        print(f"{'OK ' if ok else 'FAIL'} {name:<34} {dt:6.2f} s  {info}")
        if not ok:
            raise SystemExit(f"stopped at: {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--id", default=BOX["id"], help="planning-scene id of the object to pick")
    ap.add_argument("--x", type=float, default=BOX["x"])
    ap.add_argument("--y", type=float, default=BOX["y"])
    ap.add_argument("--top", type=float, default=BOX_TOP, help="height of the object's top face (m)")
    args = ap.parse_args()
    grasp_z = args.top + GRIPPER_LEN

    rclpy.init()
    c = MoveItClient("pick_sequence")
    st = Stage()
    q_last = None     # in a dry run, chain stages from the planned end state

    def move_free(x, y, z):
        def fn():
            q_goal, code = c.ik(make_pose(x, y, z), seed=q_last)
            if q_goal is None:
                return False, f"IK {code}"
            ok, traj, t_plan, code = c.plan_to_joints(q_goal, start_q=q_last)
            if not ok:
                return False, f"plan {code}"
            return finish(traj, f"planned in {t_plan:.2f} s")
        return fn

    def move_joints(q_goal):
        def fn():
            ok, traj, t_plan, code = c.plan_to_joints(q_goal, start_q=q_last)
            if not ok:
                return False, f"plan {code}"
            return finish(traj, f"planned in {t_plan:.2f} s")
        return fn

    def move_line(x, y, z):
        def fn():
            frac, traj = c.cartesian([make_pose(x, y, z)], start_q=q_last)
            if frac < 0.999:
                return False, f"only {100 * frac:.1f}% of the line is possible"
            return finish(traj, "fraction 100%")
        return fn

    def finish(traj, info):
        nonlocal q_last
        if args.dry_run:
            q_last = trajectory_positions(traj)[-1]
            return True, info + " (dry run)"
        ok, code = c.execute(traj)
        return ok, f"{info}, execute {code}"

    try:
        c.wait_ready()
        bx, by, obj = args.x, args.y, args.id
        st.run("0 move to READY (non-singular)", move_joints(READY))
        st.run("1 transport -> pre-grasp", move_free(bx, by, ABOVE_Z))
        st.run("2 approach (Cartesian down)", move_line(bx, by, grasp_z))
        st.run("3 grasp: attach box", lambda: (True, "skipped (dry run)") if args.dry_run
               else (c.attach(obj), f"{obj} now part of the robot"))
        st.run("4 retreat (Cartesian up)", move_line(bx, by, ABOVE_Z))
        st.run("5 transport -> above bin A", move_free(*BIN_A, ABOVE_Z))
        st.run("6 lower into bin (Cartesian)", move_line(*BIN_A, PLACE_Z))
        st.run("7 release: detach box", lambda: (True, "skipped (dry run)") if args.dry_run
               else (c.detach(obj), f"{obj} left in the bin"))
        st.run("8 retreat (Cartesian up)", move_line(*BIN_A, ABOVE_Z))
        total = sum(s[2] for s in st.log)
        print(f"\nCYCLE TIME {total:.2f} s  (planning + execution, 30% speed)")
    except SystemExit as e:
        print(e)
        if args.dry_run is False:
            c.detach(args.id)
        return 1
    finally:
        c.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
