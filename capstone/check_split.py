#!/usr/bin/env python3
"""
Capstone C3 — does splitting find every item? Module 4's detect() vs split.detect_split() (complete).

An item counts as FOUND if a detection of its class, NOT flagged merged?, lies within 1 cm of it.
A WRONG detection is an unflagged one that matches no item: worse than a flag, because the
planner trusts it.

Usage:
    python3 check_split.py                      # 40 Module 4 touching scenes (3 items each)
    python3 check_split.py --tote               # 20 fuller touching totes (5-6 items)
"""
import argparse

import numpy as np

from detect import detect
from scene_sim import make_scene
from split import detect_split
from tote import make_tote


def score(dets, truth):
    found = sum(any(d.cls == c and d.flag != "merged?" and np.hypot(d.x - p[0], d.y - p[1]) < 0.01 for d in dets)
                for c, p in truth)
    wrong = sum(d.flag != "merged?" and not any(d.cls == c and np.hypot(d.x - p[0], d.y - p[1]) < 0.01
                                               for c, p in truth) for d in dets)
    flagged = sum(d.flag == "merged?" for d in dets)
    return found, wrong, flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tote", action="store_true")
    ap.add_argument("--scenes", type=int, default=None)
    args = ap.parse_args()
    n = args.scenes or (20 if args.tote else 40)
    tot = np.zeros((2, 3), int)
    items = 0
    for s in range(n):
        sc = make_tote(s) if args.tote else make_scene(s, touching=True)
        truth = [(str(c), p) for c, p in zip(sc["gt_cls"], sc["gt_pose"])]
        items += len(truth)
        a = score(detect(sc["depth"], sc["rgb"], sc["K"], sc["T_base_cam"]), truth)
        b = score([d for d, _ in detect_split(sc["depth"], sc["rgb"], sc["K"], sc["T_base_cam"])], truth)
        tot += np.array([a, b])
        if b[0] < len(truth) or b[1]:
            print(f"  scene {s:3d}: {len(truth)} items, found {a[0]} -> {b[0]}, wrong {a[1]} -> {b[1]}, flagged {a[2]} -> {b[2]}")
    print(f"\n{n} {'totes' if args.tote else 'touching scenes'}, {items} items")
    for name, row in (("Module 4 detect", tot[0]), ("detect_split   ", tot[1])):
        print(f"  {name}: found {row[0]}/{items} ({100 * row[0] / items:.1f}%), wrong {row[1]}, flagged {row[2]}")


if __name__ == "__main__":
    main()
