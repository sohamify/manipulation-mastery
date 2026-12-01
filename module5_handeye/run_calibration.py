#!/usr/bin/env python3
"""
Module 5 lab — calibrate the simulated camera and measure how well it worked (complete).

1. collect N robot poses whose marker the camera sees (calib_sim), with noisy measurements
2. hold out 25% of the poses for validation (maths §9)
3. reject bad captures with the angle-consistency check (maths §2)
4. solve twice: Kabsch shortcut with the NOMINAL marker offset (§6), and AX = XB (§3-4)
5. check conditioning: smallest singular value of the stacked (R_A - I) (§5)
6. report held-out residuals, then reveal the hidden mounting error and the recovery error
7. write calibration.json (the better-conditioned answer) for the ROS step

Usage:
    python3 run_calibration.py                         # 16 wide poses, realistic noise
    python3 run_calibration.py --mode small            # small motions
    python3 run_calibration.py --mode wrist            # degenerate: wrist_3 only
    python3 run_calibration.py --bracket-mm 3          # marker offset differs from CAD by 3 mm
    python3 run_calibration.py --outlier 5             # pose 5 captured while still moving
    python3 run_calibration.py --trials 20             # 20 different hidden errors
    python3 run_calibration.py --samples samples.npz   # data collected by moving the sim robot
"""
import argparse
import json

import numpy as np

from calib_sim import X_NOMINAL, Y_NOMINAL, measure, sample_poses, true_camera, true_marker
from handeye import (angle_consistent, axxb_conditioning, calibrate_axxb, calibrate_points,
                     motion_pairs, pose_error, residuals_mm, solve_marker)

COND_MIN = 1.0      # smallest singular value below this -> AX = XB is ill-conditioned


def run(seed, args, verbose=True):
    rng = np.random.default_rng(seed)
    X_true = true_camera(seed, args.trans_mm, args.rot_deg)
    if args.samples:                                    # collected from the simulated robot
        data = np.load(args.samples)
        Bs, Cs = list(data["B"]), list(data["C"])
    else:
        Y_true = true_marker(args.bracket_mm, seed)
        qs = sample_poses(args.n, X_true, Y_true, rng, args.mode)
        Bs, Cs = measure(qs, X_true, Y_true, rng, args.noise_mm, args.noise_deg, args.outlier)

    # hold out every 4th pose for validation
    test = np.arange(len(Bs)) % 4 == 3
    Btr, Ctr = [b for b, t in zip(Bs, test) if not t], [c for c, t in zip(Cs, test) if not t]
    Bte, Cte = [b for b, t in zip(Bs, test) if t], [c for c, t in zip(Cs, test) if t]

    # reject poses whose motions disagree in angle with most others (a capture while moving)
    n = len(Btr)
    ok = angle_consistent(motion_pairs(Btr, Ctr), tol_deg=args.angle_tol)
    bad_votes, k = np.zeros(n), 0
    for i in range(n):
        for j in range(i + 1, n):
            if not ok[k]:
                bad_votes[i] += 1
                bad_votes[j] += 1
            k += 1
    keep = bad_votes < 0.5 * (n - 1)
    Btr = [b for b, kp in zip(Btr, keep) if kp]
    Ctr = [c for c, kp in zip(Ctr, keep) if kp]

    X_pts = calibrate_points(Btr, Ctr, Y_NOMINAL)
    pairs = motion_pairs(Btr, Ctr)
    X_ax = calibrate_axxb(pairs)
    sv = axxb_conditioning(pairs)
    Y_ax = solve_marker(X_ax, Btr, Ctr)

    res = dict(
        poses=len(Bs), rejected=int((~keep).sum()), sv_min=float(sv.min()),
        pts_holdout=residuals_mm(X_pts, Y_NOMINAL, Bte, Cte),
        ax_holdout=residuals_mm(X_ax, Y_ax, Bte, Cte),
        hidden=pose_error(X_NOMINAL, X_true),
        pts_err=pose_error(X_true, X_pts), ax_err=pose_error(X_true, X_ax),
        X_pts=X_pts, X_ax=X_ax)
    if verbose:
        print(f"poses: {len(Bs)} collected, {int(test.sum())} held out, "
              f"{res['rejected']} rejected by the angle check")
        print(f"AX = XB conditioning: smallest singular value {res['sv_min']:.3f} "
              f"({'OK' if res['sv_min'] > COND_MIN else 'ILL-CONDITIONED: do not trust AX = XB'})")
        for name, h in (("Kabsch shortcut", res["pts_holdout"]), ("AX = XB", res["ax_holdout"])):
            print(f"{name:<16} held-out residual: median {np.median(h):6.2f} mm, max {h.max():6.2f} mm")
        print("\n--- now revealing the truth (impossible on a real robot) ---")
        print(f"hidden mounting error: {res['hidden'][0]:.1f} mm, {res['hidden'][1]:.2f} deg")
        print(f"Kabsch shortcut recovered camera within: {res['pts_err'][0]:7.2f} mm, {res['pts_err'][1]:6.3f} deg")
        print(f"AX = XB         recovered camera within: {res['ax_err'][0]:7.2f} mm, {res['ax_err'][1]:6.3f} deg")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=16)
    ap.add_argument("--mode", choices=["wide", "small", "wrist"], default="wide")
    ap.add_argument("--noise-mm", type=float, default=1.0)
    ap.add_argument("--noise-deg", type=float, default=0.2)
    ap.add_argument("--bracket-mm", type=float, default=0.0)
    ap.add_argument("--outlier", type=int, default=None)
    ap.add_argument("--angle-tol", type=float, default=1.0)
    ap.add_argument("--trans-mm", type=float, default=20.0)
    ap.add_argument("--rot-deg", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--samples", default=None, help="samples.npz from collect_samples.py")
    args = ap.parse_args()
    if args.samples:
        args.seed = int(np.load(args.samples)["seed"])

    if args.trials == 1:
        res = run(args.seed, args)
        # AX = XB does not trust the CAD marker offset, so prefer it whenever it is well conditioned
        use_ax = res["sv_min"] > COND_MIN
        X = res["X_ax"] if use_ax else res["X_pts"]
        with open("calibration.json", "w") as f:
            json.dump(dict(parent="base_link", child="camera_color_optical_frame",
                           method="AX=XB" if use_ax else "Kabsch shortcut",
                           seed=args.seed, matrix=X.tolist()), f, indent=2)
        print(f"\nwrote calibration.json ({'AX = XB' if use_ax else 'Kabsch shortcut'}, chosen by "
              f"conditioning, never by the truth)")
        return

    rows = [run(args.seed + k, args, verbose=False) for k in range(args.trials)]
    print(f"{args.trials} trials, each with a different hidden error of {args.trans_mm:.0f} mm / {args.rot_deg:.1f} deg, "
          f"{args.n} {args.mode} poses, noise {args.noise_mm} mm / {args.noise_deg} deg")
    for key, name in (("pts_err", "Kabsch shortcut"), ("ax_err", "AX = XB")):
        e = np.array([r[key] for r in rows])
        print(f"{name:<16} recovery error: translation median {np.median(e[:, 0]):6.2f} mm (max {e[:, 0].max():6.2f}), "
              f"rotation median {np.median(e[:, 1]):.3f} deg (max {e[:, 1].max():.3f})")
    print(f"conditioning: smallest singular value median {np.median([r['sv_min'] for r in rows]):.2f}")


if __name__ == "__main__":
    main()
