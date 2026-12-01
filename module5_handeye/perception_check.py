#!/usr/bin/env python3
"""
Module 5 lab — does the calibration fix perception? (complete, no ROS needed)

Renders Module 4 tote scenes from the camera's TRUE (badly mounted) pose, then runs
YOUR Module 4 detect() twice on the same images:
    nominal    : with the CAD camera pose (what the URDF says)  -> what Module 4 would do
    calibrated : with the pose in calibration.json             -> after this module
and compares every detection with the ground truth.

Usage:
    python3 run_calibration.py            # writes calibration.json (camera seed 0)
    python3 perception_check.py           # 20 scenes
"""
import argparse
import json

import numpy as np

from calib_sim import X_NOMINAL, true_camera
from detect import detect
from scene_sim import K, make_scene


def errors(dets, scene):
    out = []
    for cls, (x, y, z, _) in zip(scene["gt_cls"], scene["gt_pose"]):
        cand = [d for d in dets if d.cls == cls]
        if not cand:
            out.append((np.nan, np.nan))
            continue
        d = min(cand, key=lambda d: np.hypot(d.x - x, d.y - y))
        out.append((1000 * np.hypot(d.x - x, d.y - y), 1000 * (d.z - z)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="calibration.json")
    ap.add_argument("--scenes", type=int, default=20)
    args = ap.parse_args()
    with open(args.calib) as f:
        cal = json.load(f)
    X_cal = np.array(cal["matrix"])
    X_true = true_camera(cal.get("seed", 0))

    res = {"nominal": [], "calibrated": []}
    for s in range(args.scenes):
        scene = make_scene(100 + s, T_cam=X_true)
        for name, T in (("nominal", X_NOMINAL), ("calibrated", X_cal)):
            res[name] += errors(detect(scene["depth"], scene["rgb"], K, T), scene)

    print(f"{args.scenes} scenes rendered from the TRUE camera pose ({cal['method']} calibration)")
    for name, e in res.items():
        e = np.array(e)
        found = ~np.isnan(e[:, 0])
        print(f"{name:<11} items found {found.sum()}/{len(e)}   "
              f"xy error median {np.nanmedian(e[:, 0]):5.1f} mm (max {np.nanmax(e[:, 0]):5.1f})   "
              f"z error median {np.nanmedian(e[:, 1]):+5.1f} mm")


if __name__ == "__main__":
    main()
