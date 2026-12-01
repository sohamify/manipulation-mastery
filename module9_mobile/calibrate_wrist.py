#!/usr/bin/env python3
"""
Module 9 lab — eye-in-hand calibration of the wrist camera (complete; uses YOUR mobile.py and your
Module 5 handeye.py).

    python3 calibrate_wrist.py                    # simulated data -> wrist_calibration.json
    python3 calibrate_wrist.py --samples s.npz    # data collected on the arm (collect_wrist.py)
    python3 calibrate_wrist.py --wrong-order      # Module 5's eye-to-hand pairs: watch it fail
"""
import argparse
import json

import numpy as np

from handeye import angle_consistent, axxb_conditioning, calibrate_axxb, inv, motion_pairs, pose_error
from mobile import eye_in_hand_pairs
from wrist import X_NOMINAL, calibration_poses, marker_pose, measure, true_mount


def residuals_mm(X, Bs, Cs):
    """Marker position predicted from every pose: B_i X C_i should be the SAME point Y."""
    P = np.array([(B @ X @ C)[:3, 3] for B, C in zip(Bs, Cs)])
    return 1000 * np.linalg.norm(P - P.mean(axis=0), axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", default=None)
    ap.add_argument("--wrong-order", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    X_true = true_mount(args.seed)
    if args.samples:
        d = np.load(args.samples)
        Bs, Cs = list(d["B"]), list(d["C"])
    else:
        Y = marker_pose()
        qs = calibration_poses(args.n, X_true, Y, rng)
        Bs, Cs = measure(qs, X_true, Y, rng)
    test = np.arange(len(Bs)) % 4 == 3
    Btr = [b for b, t in zip(Bs, test) if not t]
    Ctr = [c for c, t in zip(Cs, test) if not t]
    pairs = motion_pairs(Btr, Ctr) if args.wrong_order else eye_in_hand_pairs(Btr, Ctr)
    ok = angle_consistent(pairs, tol_deg=1.0)
    X = calibrate_axxb(pairs)
    sv = axxb_conditioning(pairs).min()
    res = residuals_mm(X, Bs, Cs)
    print(f"{len(Bs)} poses ({int(test.sum())} held out); pairs angle-consistent: {ok.sum()}/{len(ok)}; "
          f"conditioning {sv:.2f}")
    print(f"marker scatter over ALL poses (should be ~ noise): median {np.median(res):.2f} mm, max {res.max():.2f} mm")
    print(f"\n--- the truth (simulation only) ---\nmount error hidden: {pose_error(X_NOMINAL, X_true)[0]:.1f} mm, "
          f"{pose_error(X_NOMINAL, X_true)[1]:.2f} deg")
    e = pose_error(X_true, X)
    print(f"calibration error : {e[0]:.2f} mm, {e[1]:.3f} deg")
    if not args.wrong_order:
        with open("wrist_calibration.json", "w") as f:
            json.dump(dict(parent="tool0", child="wrist_camera_optical_frame", matrix=X.tolist(),
                           seed=args.seed), f, indent=2)
        print("wrote wrist_calibration.json")


if __name__ == "__main__":
    main()
