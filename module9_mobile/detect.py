#!/usr/bin/env python3
"""
Module 4 lab — the perception pipeline, one RGB-D frame -> object poses (complete).

    depth + K  -> back-project -> base frame -> crop to tote -> RANSAC floor
    -> remove floor -> cluster -> colour class -> top face -> pose (+ size check)

Every step uses YOUR functions from perception.py. `detect()` is imported by the
evaluator (Step 5) and the ROS node (Step 6), so they all run the same code.

Usage:
    python3 detect.py scene_000.npz              # prints detections, writes scene_000_det.png
    python3 detect.py scene_000.npz --yaw pca    # orientation from PCA instead of min-area rect
"""
import argparse
from dataclasses import dataclass

import numpy as np
from matplotlib.colors import rgb_to_hsv

from perception import (backproject, cluster, crop_box, fit_circle, min_area_rect, pca,
                        ransac_iterations, ransac_plane, transform_points)
from scene_sim import CATALOG, TOTE_C, TOTE_IN

# Region of interest: inside the tote walls (5 mm margin), from just below the floor to 30 cm up.
ROI_LO = (TOTE_C[0] - TOTE_IN[0] / 2 + 0.005, TOTE_C[1] - TOTE_IN[1] / 2 + 0.005, -0.03)
ROI_HI = (TOTE_C[0] + TOTE_IN[0] / 2 - 0.005, TOTE_C[1] + TOTE_IN[1] / 2 - 0.005, 0.30)
FLOOR_TOL = 0.006          # RANSAC inlier distance (m): about 2 sigma of depth noise at 1 m
MIN_HEIGHT = 0.010         # points must be this far above the floor to count as objects
CLUSTER_R = 0.008          # neighbours closer than this are the same object
MIN_POINTS = 150           # real items give ~900-1900 points at 1 m; flying-pixel slivers give ~30-60
TOP_BAND = 0.012           # "top face" = points within this of the 95th-percentile height


@dataclass
class Detection:
    cls: str
    x: float
    y: float
    z: float
    yaw: float
    n_points: int
    footprint: tuple       # measured (long, short) size of the top face, m
    flag: str = ""         # "", "merged?", "partial?", "unknown"


def classify(rgb_pts):
    hsv = rgb_to_hsv(rgb_pts.astype(float) / 255.0)
    h, s = np.median(hsv[:, 0]), np.median(hsv[:, 1])
    if s < 0.35:
        return "unknown"
    if h < 0.05 or h > 0.95:
        return "red_box"
    if 0.55 < h < 0.72:
        return "blue_cylinder"
    return "unknown"


def detect(depth, rgb, K, T_base_cam, yaw_method="rect", rng=None, debug=None):
    rng = rng or np.random.default_rng(0)
    P_cam, pix = backproject(depth, K, 0.001)
    P = transform_points(T_base_cam, P_cam)
    colours = rgb[pix[:, 0], pix[:, 1]]

    roi = crop_box(P, ROI_LO, ROI_HI)
    P, colours = P[roi], colours[roi]

    # floor: plenty of floor visible, so w ~ 0.6 -> a handful of iterations; use a margin of 3x
    n, d, floor = ransac_plane(P, FLOOR_TOL, 3 * ransac_iterations(0.5), rng)
    if n[2] < 0:
        n, d = -n, -d
    height = P @ n + d
    keep = height > MIN_HEIGHT
    P, colours, height = P[keep], colours[keep], height[keep]

    labels = cluster(P, CLUSTER_R, min_points=MIN_POINTS)
    dets = []
    for k in range(labels.max() + 1):
        idx = labels == k
        Pk, Ck, hk = P[idx], colours[idx], height[idx]
        cls = classify(Ck)
        # Top face: NOT "near the max" (the max is a noise outlier -> +5 mm bias).
        # Use a band below the 95th percentile, then the median: unbiased to ~0.1 mm.
        in_top = hk > np.percentile(hk, 95) - TOP_BAND
        top = Pk[in_top]
        top_z = float(np.median(hk[in_top]))          # height above the FITTED floor
        if cls == "red_box":
            if yaw_method == "pca":
                c, _, V = pca(top[:, :2])
                centre, yaw = c, float(np.arctan2(V[1, 0], V[0, 0]))
                _, size, _ = min_area_rect(top[:, :2])
            else:
                centre, size, yaw = min_area_rect(top[:, :2])
            h = CATALOG[cls]["size"][2]
            exp = CATALOG[cls]["size"][:2]
            area_ratio = (size[0] * size[1]) / (exp[0] * exp[1])
            flag = "merged?" if area_ratio > 1.4 else ("partial?" if area_ratio < 0.6 else "")
        elif cls == "blue_cylinder":
            centre, r = fit_circle(top[:, :2])
            yaw, h, size = 0.0, CATALOG[cls]["height"], (2 * r, 2 * r)
            exp_r = CATALOG[cls]["radius"]
            flag = "merged?" if r > 1.4 * exp_r else ("partial?" if r < 0.6 * exp_r else "")
        else:
            c = Pk.mean(axis=0)
            dets.append(Detection(cls, *c, 0.0, int(idx.sum()), (0, 0), "unknown"))
            continue
        dets.append(Detection(cls, float(centre[0]), float(centre[1]), top_z - h / 2, yaw,
                              int(idx.sum()), tuple(float(s) for s in size), flag))
    if debug is not None:
        debug.update(P=P, labels=labels, colours=colours, floor_normal=n, floor_d=d)
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--yaw", choices=["rect", "pca"], default="rect")
    args = ap.parse_args()
    s = np.load(args.scene)
    dbg = {}
    dets = detect(s["depth"], s["rgb"], s["K"], s["T_base_cam"], args.yaw, debug=dbg)
    print(f"floor normal {np.round(dbg['floor_normal'], 4)}, offset {dbg['floor_d'] * 1000:.1f} mm")
    for dt in dets:
        print(f"{dt.cls:<14} ({dt.x:.4f}, {dt.y:.4f}, {dt.z:.4f})  yaw {np.degrees(dt.yaw):7.1f} deg  "
              f"top {dt.footprint[0] * 100:.1f} x {dt.footprint[1] * 100:.1f} cm  {dt.n_points} pts {dt.flag}")
    print("ground truth:")
    for c, p in zip(s["gt_cls"], s["gt_pose"]):
        print(f"{c:<14} ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})  yaw {np.degrees(p[3]):7.1f} deg")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 7))
    P, lab = dbg["P"], dbg["labels"]
    ax.scatter(-P[:, 1], P[:, 0], c=np.where(lab >= 0, lab, -1), s=1, cmap="tab10")
    for dt in dets:
        ax.plot(-dt.y, dt.x, "k+", ms=14, mew=2)
        ax.arrow(-dt.y, dt.x, -0.04 * np.sin(dt.yaw), 0.04 * np.cos(dt.yaw), color="k", width=0.002)
    for c, p in zip(s["gt_cls"], s["gt_pose"]):
        ax.plot(-p[1], p[0], "o", mfc="none", mec="tab:red", ms=12)
    ax.set_aspect("equal"); ax.set_xlabel("-y (m)"); ax.set_ylabel("x (m)")
    ax.set_title("clusters (colour), detections (+, arrow = yaw), truth (red circles)")
    out = args.scene.replace(".npz", "_det.png")
    fig.tight_layout(); fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
