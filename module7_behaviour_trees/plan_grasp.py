#!/usr/bin/env python3
"""
Module 6 lab — perceive -> plan grasps -> pick with a gripper model (complete, ROS).

    1. one camera frame + TF (as perceive.py)            -> detections + scene cloud
    2. grasp_planner.plan_scene (YOUR grasping.py)        -> ranked grasps per object
    3. MoveIt scene: detected objects + the GRIPPER as boxes attached to tool0
    4. for the top grasps: IK at pre-grasp, then at grasp seeded from it (same arm branch)
    5. pick: READY -> pre-grasp -> straight down -> attach -> straight up -> bin A -> release

Usage (sim + MoveIt + a camera running, `python3 cell_scene.py add` done):
    python3 plan_grasp.py                    # first red box with a reachable grasp
    python3 plan_grasp.py --cls blue_cylinder
    python3 plan_grasp.py --dry-run          # plan everything, move nothing
"""
import argparse
import json
import sys
import time

import numpy as np
import rclpy
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from shape_msgs.msg import SolidPrimitive

from grasp_planner import plan_scene
from grasping import Gripper, tool0_targets
from moveit_client import READY, MoveItClient, box_object, cylinder_object, make_pose, trajectory_positions
from perceive import FrameGrabber, image_to_numpy
from scene_sim import CATALOG

TOP_K = 5             # grasps tried per object, best first
LIFT_Z = 0.40         # tool0 height after the lift: the item clears the tote walls
BIN_A = (0.0, 0.55)
PLACE_Z = 0.32        # tool0 height at release
MAX_JUMP = 0.6        # rad: pre-grasp -> grasp IK must stay on the same arm branch


def matrix_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[i], q[j], q[k] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q = np.array(q)
    return tuple(q / np.linalg.norm(q))


def pose_of(T):
    return make_pose(*T[:3, 3], quat=matrix_to_quat(T[:3, :3]))


def gripper_object(gripper, w_open, obj_id="gripper"):
    """The gripper's boxes, in tool0's frame (grasp frame shifted by d_tcp along z)."""
    aco = AttachedCollisionObject()
    aco.link_name = "tool0"
    aco.object.id = obj_id
    aco.object.header.frame_id = "tool0"
    aco.object.operation = CollisionObject.ADD
    for lo, hi in gripper.boxes(w_open):
        c = (lo + hi) / 2 + np.array([0, 0, gripper.d_tcp])
        aco.object.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX,
                                                    dimensions=[float(v) for v in hi - lo]))
        aco.object.primitive_poses.append(make_pose(*c, quat=(0.0, 0.0, 0.0, 1.0)))
    aco.touch_links = ["tool0", "flange", "wrist_3_link"]
    return aco


def scene_objects(plans):
    objs, ids = [], {}
    for i, p in enumerate(plans):
        d = p.det
        if d.cls == "unknown" or d.flag == "merged?":
            continue
        spec, oid = CATALOG[d.cls], f"det_{d.cls}_{i}"
        if spec["shape"] == "box":
            objs.append(box_object(oid, spec["size"], (d.x, d.y, d.z), yaw=d.yaw))
        else:
            objs.append(cylinder_object(oid, spec["radius"], spec["height"], (d.x, d.y, d.z)))
        ids[i] = oid
    return objs, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", default="red_box")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-sampled", action="store_true")
    args = ap.parse_args()
    gripper = Gripper()

    rclpy.init()
    grabber = FrameGrabber()
    c = MoveItClient("plan_grasp")
    try:
        rgb_msg, depth_msg, info = grabber.grab()
        T_cam = grabber.camera_pose(rgb_msg.header.frame_id)
        K = np.array(info.k).reshape(3, 3)
        t0 = time.perf_counter()
        plans, _ = plan_scene(image_to_numpy(depth_msg), image_to_numpy(rgb_msg), K, T_cam, gripper,
                              sampled=not args.no_sampled)
        print(f"grasp planning: {time.perf_counter() - t0:.2f} s for {len(plans)} objects")
        for i, p in enumerate(plans):
            b = p.grasps[0] if p.grasps else None
            print(f"  [{i}] {p.det.cls:<14}{p.det.flag:<9} {p.n_free:3d}/{p.n_candidates:3d} collision-free"
                  + (f", best {b.source:<8} phi {np.degrees(b.phi):7.1f} deg  w {1000 * b.width:5.1f} mm  "
                     f"score {b.score:.3f}" if b else ", NO jaw grasp")
                  + (f" | suction at {np.round(p.suction['xy'], 3)}" if p.suction else " | no suction spot"))

        c.wait_ready()
        objs, ids = scene_objects(plans)
        old = ["box"]
        try:
            with open("detections.json") as f:
                old += [o["id"] for o in json.load(f)]
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        c.remove(*old, *ids.values())
        c.apply(world_objects=objs)
        with open("detections.json", "w") as f:
            json.dump([dict(id=v) for v in ids.values()], f)

        # pick the first object of the requested class that has a reachable grasp
        chosen = None
        for i, p in enumerate(plans):
            if p.det.cls != args.cls or i not in ids:
                continue
            for rank, g in enumerate(p.grasps[:TOP_K]):
                c.apply(attached=[gripper_object(gripper, g.width + 2 * gripper.margin)])
                T_grasp, T_pre = tool0_targets(g.G, gripper.d_tcp)
                q_pre, code = c.ik(pose_of(T_pre))
                if q_pre is None:
                    print(f"  object [{i}] grasp #{rank + 1}: pre-grasp IK {code}")
                    continue
                q_g, code = c.ik(pose_of(T_grasp), seed=q_pre, attempts=0)
                if q_g is None:
                    print(f"  object [{i}] grasp #{rank + 1}: grasp IK {code} (gripper would collide?)")
                    continue
                jump = float(np.abs(q_g - q_pre).max())
                if jump > MAX_JUMP:
                    print(f"  object [{i}] grasp #{rank + 1}: IK jumped {jump:.2f} rad between pre and grasp")
                    continue
                print(f"  object [{i}] grasp #{rank + 1} ({g.source}, phi {np.degrees(g.phi):.1f} deg): "
                      f"reachable, wrist_3 {np.degrees(q_g[5]):.1f} deg")
                chosen = (i, g, q_pre, T_grasp)
                break
            if chosen:
                break
        if chosen is None:
            print(f"no reachable grasp for any {args.cls}")
            return 1

        i, g, q_pre, T_grasp = chosen
        oid = ids[i]
        q_last = None

        def stage(name, fn):
            t = time.perf_counter()
            ok, info = fn()
            print(f"{'OK ' if ok else 'FAIL'} {name:<30} {time.perf_counter() - t:6.2f} s  {info}")
            if not ok:
                raise SystemExit(f"stopped at: {name}")

        def run(traj, info):
            nonlocal q_last
            if args.dry_run:
                q_last = trajectory_positions(traj)[-1]
                return True, info + " (dry run)"
            ok, code = c.execute(traj)
            return ok, f"{info}, execute {code}"

        def joints(q):
            def fn():
                ok, traj, tp, code = c.plan_to_joints(q, start_q=q_last)
                return run(traj, f"planned {tp:.2f} s") if ok else (False, f"plan {code}")
            return fn

        def line(T):
            def fn():
                frac, traj = c.cartesian([pose_of(T)], start_q=q_last)
                return run(traj, "100%") if frac > 0.999 else (False, f"only {100 * frac:.0f}% possible")
            return fn

        def free(x, y, z):
            def fn():
                q, code = c.ik(make_pose(x, y, z), seed=q_last)
                if q is None:
                    return False, f"IK {code}"
                ok, traj, tp, code = c.plan_to_joints(q, start_q=q_last)
                return run(traj, f"planned {tp:.2f} s") if ok else (False, f"plan {code}")
            return fn

        T_lift = T_grasp.copy()
        T_lift[2, 3] = LIFT_Z
        t_total = time.perf_counter()
        stage("0 READY", joints(READY))
        stage("1 transport -> pre-grasp", joints(q_pre))
        stage("2 approach (straight down)", line(T_grasp))
        stage("3 close: attach " + oid, lambda: (True, "dry run") if args.dry_run
              else (c.attach(oid, touch_links=("tool0", "flange", "wrist_3_link")), "attached"))
        stage("4 lift (straight up)", line(T_lift))
        stage("5 transport -> above bin A", free(*BIN_A, LIFT_Z))
        stage("6 lower into bin", line(np.array([[1, 0, 0, BIN_A[0]], [0, -1, 0, BIN_A[1]],
                                                  [0, 0, -1, PLACE_Z], [0, 0, 0, 1.0]])))
        stage("7 open: detach " + oid, lambda: (True, "dry run") if args.dry_run
              else (c.detach(oid), "released"))
        stage("8 back to READY", joints(READY))
        print(f"\nCYCLE TIME {time.perf_counter() - t_total:.2f} s (grasp {g.source}, score {g.score:.3f})")
        return 0
    except SystemExit as e:
        print(e)
        return 1
    finally:
        grabber.destroy_node()
        c.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
