#!/usr/bin/env python3
"""
Module 9 lab — pick from a station after parking with error: map vs re-perceive (complete, no ROS).

Frames: the STATION frame is scene_sim's world (tote centre at TOTE_C). The arm's base sits at
T_station_arm = se2(TOTE_C.x - d, 0, 0) @ E, where E is the parking error the robot does NOT know.

    map     : items known in the station frame (a perfect station camera), grasps planned there, then
              executed assuming the base parked EXACTLY (E = identity)   -> parking error goes straight in
    look    : arm to the look pose, wrist camera frame, YOUR estimate_tote() corrects the frame,
              detect_split + fast planner in the corrected frame, grasps sent back to the arm frame
    look-raw: as look, but without the tote correction (perception assumes the nominal tote position)

Every best grasp is checked against the TRUE scene (Module 6's check_grasp / check_suction).

    python3 station_sim.py --mode map  --trials 30
    python3 station_sim.py --mode look --trials 30
    python3 station_sim.py --mode look --sigma-xy 0.03 --sigma-deg 2
"""
import argparse
import json

import numpy as np

from evaluate_grasps import check_grasp, inside
from fast_planner import plan_scene_fast
from grasping import Gripper
from mobile import estimate_tote, se2
from perception import backproject, transform_points
from scene_sim import K, T_BASE_CAM, TOTE_C, random_items, render
from wrist import look_pose, true_mount

D_PARK = 0.68


def xy_to(T, xy):
    return (T @ np.array([xy[0], xy[1], 0.0, 1.0]))[:2]


def trial(mode, rng, X_true, X_cal, sigma, d, gripper, n_box=2, n_cyl=1):
    items = random_items(rng, n_box=n_box, n_cyl=n_cyl)
    truth = [(i.cls, (i.x, i.y, i.z, i.yaw)) for i in items]
    E = se2(*(rng.normal(0, 1, 3) * np.asarray(sigma)))
    T_nom = se2(TOTE_C[0] - d, 0.0, 0.0)           # where the robot THINKS its arm base is
    T_true = T_nom @ E                              # where it really is
    if mode == "map":
        rgb, depth, _ = render(items, rng)          # the station's own overhead camera
        plans, _ = plan_scene_fast(depth, rgb, K, T_BASE_CAM, gripper)
        to_station = T_true @ np.linalg.inv(T_nom)  # planned in the station frame, executed via T_nom
    else:
        T_arm_look = look_pose(xy_to(np.linalg.inv(T_nom), TOTE_C))    # aim at where the tote should be
        rgb, depth, _ = render(items, rng, T_cam=T_true @ T_arm_look @ X_true)
        T_belief_cam = T_nom @ T_arm_look @ X_cal
        T_frame = np.eye(4)
        if mode == "look":
            P = transform_points(T_belief_cam, backproject(depth, K, 0.001)[0])
            est = estimate_tote(P)
            if est is None:
                return len(items), 0, 0, 0
            T_frame = se2(TOTE_C[0], TOTE_C[1], 0.0) @ np.linalg.inv(se2(*est))   # move the seen tote to TOTE_C
        plans, _ = plan_scene_fast(depth, rgb, K, T_frame @ T_belief_cam, gripper)
        to_station = T_true @ np.linalg.inv(T_frame @ T_nom)
    jaw_ok, any_ok = set(), set()
    ring = np.stack([np.cos(np.linspace(0, 2 * np.pi, 24, endpoint=False)),
                     np.sin(np.linspace(0, 2 * np.pi, 24, endpoint=False))], axis=1) * 0.015
    for p in plans:
        if p.grasps:
            p.grasps[0].G = to_station @ p.grasps[0].G
            r = check_grasp(p.grasps[0], truth, gripper)
            if r["good"]:
                jaw_ok.add(r["obj"])
                any_ok.add(r["obj"])
        if p.suction:
            c = xy_to(to_station, p.suction["xy"])
            on = [k for k, t in enumerate(truth) if inside(t, c + ring).all()]
            if len(on) == 1:
                any_ok.add(on[0])
    return len(items), len(jaw_ok), len(any_ok), len(plans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["map", "look", "look-raw"], default="look")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--sigma-xy", type=float, default=0.015)
    ap.add_argument("--sigma-deg", type=float, default=1.0)
    ap.add_argument("--d", type=float, default=D_PARK)
    ap.add_argument("--calib", default="wrist_calibration.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with open(args.calib) as f:
        cal = json.load(f)
    X_cal, X_true = np.array(cal["matrix"]), true_mount(cal.get("seed", 0))
    sigma = (args.sigma_xy, args.sigma_xy, np.radians(args.sigma_deg))
    gripper = Gripper()
    tot = np.zeros(4, int)
    for k in range(args.trials):
        tot += trial(args.mode, np.random.default_rng(args.seed + k), X_true, X_cal, sigma, args.d, gripper)
    n, jaw, either, dets = tot
    print(f"mode {args.mode}: {args.trials} parks, sigma {100 * args.sigma_xy:.1f} cm / {args.sigma_deg:.1f} deg, "
          f"tote {args.d:.2f} m ahead, {n} items, {dets} detections")
    print(f"  items with a GOOD jaw grasp  : {jaw}/{n} ({100 * jaw / n:.0f}%)")
    print(f"  items with jaw OR suction    : {either}/{n} ({100 * either / n:.0f}%)")


if __name__ == "__main__":
    main()
