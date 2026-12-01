#!/usr/bin/env python3
"""
Module 2 lab — tracking-error metrics and plot from a record_tracking.py CSV (complete).

For every joint that actually moved (> 0.05 rad): RMS, max and final error,
plus the time lag that best lines the actual curve up with the reference.

Usage:
    python3 analyze_tracking.py run_quintic.csv                 # prints table, writes run_quintic.png
    python3 analyze_tracking.py run_pos.csv run_quintic.csv     # several runs, one table
"""
import sys
from pathlib import Path

import numpy as np


def load(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    t = data["t"] - data["t"][0]
    joints = [n[:-4] for n in data.dtype.names if n.endswith("_ref")]
    return t, joints, data


def estimate_lag(t, ref, act, max_lag_s=0.3):
    """Shift (s) of `act` that best matches `ref`.
    Compares VELOCITIES (np.gradient), so a constant position offset can't bias the result:
    argmin over k of RMS(v_ref[:-k] - v_act[k:])."""
    dt = float(np.median(np.diff(t)))
    ref, act = np.gradient(ref, t), np.gradient(act, t)
    best_k, best = 0, np.inf
    for k in range(0, int(max_lag_s / dt) + 1):
        r = ref[: len(ref) - k] if k else ref
        a = act[k:]
        rms = np.sqrt(np.mean((r - a) ** 2))
        if rms < best:
            best_k, best = k, rms
    return best_k * dt


def metrics(path, min_motion=0.05):
    t, joints, d = load(path)
    out = []
    for j in joints:
        ref, act, err = d[f"{j}_ref"], d[f"{j}_act"], d[f"{j}_err"]
        if np.ptp(ref) < min_motion:
            continue
        out.append(dict(
            joint=j, motion=float(np.ptp(ref)),
            rms=float(np.sqrt(np.mean(err ** 2))), max=float(np.max(np.abs(err))),
            final=float(abs(err[-1])), lag=estimate_lag(t, ref, act)))
    return t, d, out


def plot(path, t, d, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for r in rows:
        j = r["joint"]
        line, = axes[0].plot(t, d[f"{j}_ref"], "--", lw=1)
        axes[0].plot(t, d[f"{j}_act"], color=line.get_color(), lw=1.5, label=j)
        axes[1].plot(t, d[f"{j}_err"] * 1e3, color=line.get_color(), lw=1.2)
    axes[0].set_ylabel("angle (rad)\n-- reference, — actual")
    axes[0].legend(fontsize=8, loc="best")
    axes[1].set_ylabel("error (mrad)")
    axes[1].set_xlabel("time (s)")
    axes[1].axhline(0, color="grey", lw=0.5)
    fig.suptitle(Path(path).name)
    fig.tight_layout()
    out = Path(path).with_suffix(".png")
    fig.savefig(out, dpi=130)
    return out


def main(paths):
    print(f"{'run':<22}{'joint':<22}{'moved':>7}{'RMS':>9}{'max':>9}{'final':>9}{'lag':>8}")
    print(f"{'':<22}{'':<22}{'(rad)':>7}{'(mrad)':>9}{'(mrad)':>9}{'(mrad)':>9}{'(ms)':>8}")
    for p in paths:
        t, d, rows = metrics(p)
        for r in rows:
            print(f"{Path(p).stem:<22}{r['joint']:<22}{r['motion']:>7.2f}{r['rms']*1e3:>9.2f}"
                  f"{r['max']*1e3:>9.2f}{r['final']*1e3:>9.2f}{r['lag']*1e3:>8.0f}")
        try:
            print(f"   plot -> {plot(p, t, d, rows)}")
        except ImportError:
            print("   (install python3-matplotlib for plots)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
