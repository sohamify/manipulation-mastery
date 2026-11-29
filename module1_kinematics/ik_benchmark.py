#!/usr/bin/env python3
"""
Module 1 · Step 3 — IK benchmark (complete; run once your kinematics.py passes).

Generates N reachable random targets (FK of random joint vectors), solves IK
for each, and reports success rate / iterations / time / residual error.
Runs two configurations so you SEE what random restarts buy you.

Usage:
    python3 ik_benchmark.py                          # kinematics-only UR5e
    python3 ik_benchmark.py --urdf ur5e.urdf -n 100  # your xacro-generated URDF
    python3 ik_benchmark.py --lam 0.01               # try other damping values
Writes ik_benchmark.csv (one row per attempt).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from kinematics import KinematicChain

HOME = np.array([0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0])


def run(chain, targets, restarts, lam, rng):
    return [chain.ik(T, HOME, rng=rng, restarts=restarts, lam=lam) for T in targets]


def summarise(label, results):
    ok = [r for r in results if r.success]
    t = np.array([r.time_s for r in results]) * 1e3
    print(f"\n== {label} ==")
    print(f"  success rate     : {len(ok)}/{len(results)} = {len(ok) / len(results):.1%}")
    if ok:
        print(f"  iterations (ok)  : mean {np.mean([r.iterations for r in ok]):.1f}, "
              f"max {max(r.iterations for r in ok)}")
        print(f"  restarts used    : mean {np.mean([r.restarts for r in ok]):.2f}")
        print(f"  pos error (ok)   : max {max(r.pos_err for r in ok) * 1e3:.3f} mm")
        print(f"  rot error (ok)   : max {max(r.rot_err for r in ok):.2e} rad")
    print(f"  time per solve   : median {np.median(t):.1f} ms, p95 {np.percentile(t, 95):.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", default=str(Path(__file__).parent / "ur5e_kinematic.urdf"))
    ap.add_argument("--base", default="base_link")
    ap.add_argument("--tip", default="tool0")
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    chain = KinematicChain.from_urdf(args.urdf, args.base, args.tip)
    rng = np.random.default_rng(args.seed)
    q_true = [chain.random_q(rng) for _ in range(args.n)]
    targets = [chain.fk(q) for q in q_true]

    single = run(chain, targets, restarts=0, lam=args.lam, rng=rng)
    multi = run(chain, targets, restarts=10, lam=args.lam, rng=rng)
    summarise("single seed (HOME), no restarts", single)
    summarise("HOME + up to 10 random restarts", multi)

    # How often did IK find a DIFFERENT joint solution for the same pose?
    diff = sum(np.linalg.norm(r.q - qt) > 1e-2 for r, qt in zip(multi, q_true) if r.success)
    print(f"\n  solutions differing from the q that generated the target: {diff} "
          f"(same pose, different arm configuration — Step 1 §6)")

    with open("ik_benchmark.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "i", "success", "iterations", "restarts", "pos_err_m", "rot_err_rad", "time_s"])
        for mode, res in (("single", single), ("restarts", multi)):
            for i, r in enumerate(res):
                w.writerow([mode, i, int(r.success), r.iterations, r.restarts,
                            r.pos_err, r.rot_err, r.time_s])
    print("\nwrote ik_benchmark.csv")


if __name__ == "__main__":
    main()
