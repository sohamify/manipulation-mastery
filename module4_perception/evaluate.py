#!/usr/bin/env python3
"""
Module 4 lab — measure perception against ground truth over many scenes (complete).

For each scene: render (scene_sim), detect (detect.py), match every true item to the
nearest detection of the same class (within 5 cm), and record position error (mm),
height error (mm), symmetry-aware yaw error (deg; boxes have 180 deg symmetry), plus
missed / extra / flagged detections.

Usage:
    python3 evaluate.py --n 50                       # 50 noisy scenes
    python3 evaluate.py --n 50 --clean               # perfect depth: what's left is method error
    python3 evaluate.py --n 50 --yaw pca             # compare orientation methods
    python3 evaluate.py --n 50 --touching            # the hard case: items against each other
Writes eval_<options>.csv (one row per ground-truth item).
"""
import argparse
import csv
import time

import numpy as np

from detect import detect
from perception import yaw_error
from scene_sim import make_scene

MATCH_DIST = 0.05


def evaluate_scene(seed, args):
    s = make_scene(seed, touching=args.touching, clean=args.clean)
    t0 = time.perf_counter()
    dets = detect(s["depth"], s["rgb"], s["K"], s["T_base_cam"], args.yaw,
                  rng=np.random.default_rng(seed))
    dt = time.perf_counter() - t0
    used, rows = set(), []
    for cls, (x, y, z, yaw) in zip(s["gt_cls"], s["gt_pose"]):
        cands = [(np.hypot(d.x - x, d.y - y), i) for i, d in enumerate(dets)
                 if d.cls == cls and i not in used]
        cands = [c for c in cands if c[0] < MATCH_DIST]
        if not cands:
            rows.append(dict(seed=seed, cls=cls, found=0, pos_mm=np.nan, z_mm=np.nan,
                             yaw_deg=np.nan, flag="missed", time_s=dt))
            continue
        dist, i = min(cands)
        used.add(i)
        d = dets[i]
        yerr = np.degrees(yaw_error(yaw, d.yaw, np.pi)) if cls == "red_box" else np.nan
        rows.append(dict(seed=seed, cls=cls, found=1, pos_mm=1000 * dist, z_mm=1000 * (d.z - z),
                         yaw_deg=yerr, flag=d.flag, time_s=dt))
    extra = len(dets) - len(used)
    return rows, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--touching", action="store_true")
    ap.add_argument("--yaw", choices=["rect", "pca"], default="rect")
    args = ap.parse_args()

    rows, extras = [], 0
    for k in range(args.n):
        r, e = evaluate_scene(args.seed + k, args)
        rows += r
        extras += e
    tag = "_".join(["eval", args.yaw] + (["clean"] if args.clean else []) + (["touching"] if args.touching else []))
    with open(tag + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"== {tag}: {args.n} scenes, {len(rows)} items ==")
    for cls in ("red_box", "blue_cylinder"):
        R = [r for r in rows if r["cls"] == cls]
        found = [r for r in R if r["found"]]
        print(f"{cls:<14} found {len(found)}/{len(R)}", end="")
        if found:
            pos = np.array([r["pos_mm"] for r in found])
            z = np.array([r["z_mm"] for r in found])
            print(f" | xy err median {np.median(pos):.1f} mm, p95 {np.percentile(pos, 95):.1f} mm"
                  f" | z err median {np.median(z):+.1f} mm", end="")
            if cls == "red_box":
                yv = np.array([r["yaw_deg"] for r in found])
                print(f" | yaw err median {np.median(yv):.1f} deg, p95 {np.percentile(yv, 95):.1f} deg", end="")
        print()
    flags = {}
    for r in rows:
        if r["flag"]:
            flags[r["flag"]] = flags.get(r["flag"], 0) + 1
    print(f"extra detections: {extras} | flags: {flags or 'none'}")
    print(f"time per frame: median {np.median([r['time_s'] for r in rows]) * 1000:.0f} ms")
    print("wrote", tag + ".csv")


if __name__ == "__main__":
    main()
