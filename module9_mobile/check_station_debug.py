#!/usr/bin/env python3
"""
Offline check of the frames station_pick.py saved in station_debug/ (no ROS).

For every park: re-render what the wrist camera SHOULD have seen from the arm pose the robot used
(same scene, park error and true mount as fake_camera_m9.py) and compare it with the frame it got.
    frame match  -> the image belongs to that arm pose (no stale frame)
    tote error   -> estimate_tote() on the received frame vs the true tote pose

    python3 check_station_debug.py
"""
import glob

import numpy as np

from mobile import estimate_tote, se2
from perception import backproject, transform_points
from scene_sim import TOTE_C, random_items, render
from wrist import true_mount


def main():
    files = sorted(glob.glob("station_debug/park_*.npz"))
    if not files:
        raise SystemExit("no station_debug/park_*.npz - run station_pick.py first")
    X_true = true_mount(0)
    for f in files:
        s = np.load(f)
        depth, K, T_tool, X_cal, E, d, seed = (s[k] for k in ("depth", "K", "T_tool", "X_cal", "E", "d", "seed"))
        T_station = se2(TOTE_C[0] - float(d), 0.0, 0.0) @ se2(*E)
        seed = int(seed)
        _, expect, _ = render(random_items(np.random.default_rng(seed)), np.random.default_rng(seed),
                              T_cam=T_station @ T_tool @ X_true)
        # A sideways shift barely changes the (flat) floor depth, but it moves the tote walls and the
        # items in the image: count pixels whose depth differs by more than 1 cm (or that appear/vanish).
        changed = (np.abs(depth.astype(float) - expect.astype(float)) > 10) | ((depth > 0) != (expect > 0))
        match = 100 * changed.mean()
        truth = np.linalg.inv(T_station) @ np.array([TOTE_C[0], TOTE_C[1], 0.0, 1.0])
        est = estimate_tote(transform_points(T_tool @ X_cal, backproject(depth, K, 0.001)[0]))
        est_s = "not found" if est is None else (
            f"({est[0]:.3f}, {est[1]:.3f}, {np.degrees(est[2]):+.1f})  error "
            f"{1000 * np.hypot(est[0] - truth[0], est[1] - truth[1]):.1f} mm, "
            f"{np.degrees(est[2] + E[2]):+.1f} deg")
        verdict = "OK" if match < 2 else "STALE / WRONG FRAME"
        print(f"{f}: frame vs arm pose: {match:.1f} % of pixels differ [{verdict}]\n"
              f"    true tote ({truth[0]:.3f}, {truth[1]:.3f}, {np.degrees(-E[2]):+.1f})  seen {est_s}")


if __name__ == "__main__":
    main()
