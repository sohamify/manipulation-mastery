#!/usr/bin/env python3
"""
Module 3 lab — RRT-Connect + shortcutting on a 2-link planar arm (complete).

A 2-joint arm has a 2-D configuration space you can SEE. This script draws the
workspace (the arm, the obstacles) next to C-space (where those same obstacles
become strange shapes), grows two RRT trees, and smooths the path. It uses
YOUR functions from planning_maths.py for every step.

Usage:
    python3 toy_planner.py                     # default scene, seed 0
    python3 toy_planner.py --gap 0.30          # wide gap between the two obstacles
    python3 toy_planner.py --gap 0.12          # narrow passage: watch the trees struggle
    python3 toy_planner.py --runs 50           # statistics instead of one picture
    python3 toy_planner.py --runs 20 --eps 1.0 --delta 0.5   # coarse checking: count real collisions
"""
import argparse
import time

import numpy as np

from planning_maths import checks_needed, path_length, rrt_steer, shortcut

L1, L2 = 1.0, 1.0
LEVER = [L1 + L2, L2]          # worst-case lever arm of each joint (Step 2, section 4)
DELTA = 0.01                   # max workspace motion between collision checks (m)


def link_points(q, n=12):
    """Points along both links for configuration q (used for collision checks)."""
    q1, q2 = q
    elbow = np.array([L1 * np.cos(q1), L1 * np.sin(q1)])
    tip = elbow + [L2 * np.cos(q1 + q2), L2 * np.sin(q1 + q2)]
    s = np.linspace(0, 1, n)[:, None]
    return np.vstack([s * elbow, elbow + s * (tip - elbow)]), elbow, tip


def make_obstacles(gap):
    """Two discs with a gap between them that the arm must reach through."""
    r = 0.35
    cx = 1.5                    # beyond link 1's reach: only link 2 can touch these
    half = gap / 2 + r
    return [(np.array([cx, half]), r), (np.array([cx, -half]), r), (np.array([-1.1, 1.0]), 0.3)]


def truly_free(path, obstacles, fine=0.002):
    """Re-check a path far more finely than the planner did (2 mm by default)."""
    global DELTA
    saved, DELTA = DELTA, fine
    try:
        return all(segment_free(a, b, obstacles) for a, b in zip(path[:-1], path[1:]))
    finally:
        DELTA = saved


def config_free(q, obstacles):
    pts, _, _ = link_points(q)
    return all(np.min(np.linalg.norm(pts - c, axis=1)) > r for c, r in obstacles)


def segment_free(a, b, obstacles):
    n = max(1, checks_needed(np.asarray(b) - np.asarray(a), LEVER, DELTA))
    return all(config_free(a + (b - a) * t, obstacles) for t in np.linspace(0, 1, n + 1))


class Tree:
    def __init__(self, root):
        self.nodes = [np.asarray(root, float)]
        self.parent = [-1]

    def nearest(self, q):
        return int(np.argmin(np.linalg.norm(np.array(self.nodes) - q, axis=1)))

    def add(self, q, parent):
        self.nodes.append(q)
        self.parent.append(parent)
        return len(self.nodes) - 1

    def path_to_root(self, i):
        out = []
        while i != -1:
            out.append(self.nodes[i])
            i = self.parent[i]
        return out


def extend(tree, q_target, eps, obstacles):
    i = tree.nearest(q_target)
    q_new = rrt_steer(tree.nodes[i], q_target, eps)
    if segment_free(tree.nodes[i], q_new, obstacles):
        return tree.add(q_new, i), q_new
    return None, None


def rrt_connect(start, goal, obstacles, eps=0.2, max_iters=5000, rng=None):
    rng = rng or np.random.default_rng()
    ta, tb = Tree(start), Tree(goal)
    for it in range(max_iters):
        q_rand = rng.uniform(-np.pi, np.pi, 2)
        ia, qa = extend(ta, q_rand, eps, obstacles)
        if ia is not None:
            # CONNECT: greedily extend the other tree toward the new node
            while True:
                ib, qb = extend(tb, qa, eps, obstacles)
                if ib is None:
                    break
                if np.linalg.norm(qb - qa) < 1e-9:
                    pa, pb = ta.path_to_root(ia)[::-1], tb.path_to_root(ib)
                    path = pa + pb[1:]
                    if not np.allclose(path[0], start):
                        path = path[::-1]
                    return path, (ta, tb), it + 1
        ta, tb = tb, ta                      # alternate which tree explores
    return None, (ta, tb), max_iters


def plan_once(gap, seed, eps):
    obstacles = make_obstacles(gap)
    start, goal = np.array([2.2, -0.6]), np.array([0.0, 0.0])    # goal: reach straight through the gap
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    path, trees, iters = rrt_connect(start, goal, obstacles, eps=eps, rng=rng)
    t_plan = time.perf_counter() - t0
    short = shortcut(path, lambda a, b: segment_free(a, b, obstacles), rng=rng) if path else None
    return obstacles, start, goal, path, short, trees, iters, t_plan


def draw(gap, obstacles, start, goal, path, short, trees, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (axw, axc) = plt.subplots(1, 2, figsize=(12, 5.5))
    # --- workspace ---
    for c, r in obstacles:
        axw.add_patch(plt.Circle(c, r, color="0.55"))
    for q in (short or [])[:: max(1, len(short or []) // 8)] + ([short[-1]] if short else []):
        _, e, t = link_points(q)
        axw.plot([0, e[0], t[0]], [0, e[1], t[1]], "-o", color="tab:blue", alpha=0.35, ms=3)
    for q, col in ((start, "tab:green"), (goal, "tab:red")):
        _, e, t = link_points(q)
        axw.plot([0, e[0], t[0]], [0, e[1], t[1]], "-o", color=col, lw=2.5, ms=4)
    axw.set_aspect("equal"); axw.set_xlim(-2.2, 2.2); axw.set_ylim(-2.2, 2.2)
    axw.set_title(f"Workspace (gap = {gap:.2f} m): start green, goal red")
    # --- C-space ---
    g = np.linspace(-np.pi, np.pi, 181)
    occ = np.array([[not config_free((a, b), obstacles) for a in g] for b in g])
    axc.imshow(occ, origin="lower", extent=[-np.pi, np.pi, -np.pi, np.pi], cmap="Greys", alpha=0.5)
    for tr, col in zip(trees, ("tab:orange", "tab:purple")):
        for i, p in enumerate(tr.parent):
            if p >= 0:
                a, b = tr.nodes[p], tr.nodes[i]
                axc.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=0.6)
    if not path:
        axc.text(0, 0, "NO PATH FOUND", ha="center", fontsize=14, color="tab:red")
    if path:
        P = np.array(path); axc.plot(P[:, 0], P[:, 1], color="black", lw=1.5, label=f"raw {path_length(path):.2f} rad")
    if short:
        S = np.array(short); axc.plot(S[:, 0], S[:, 1], color="tab:blue", lw=2.5, label=f"shortcut {path_length(short):.2f} rad")
    axc.plot(*start, "o", color="tab:green", ms=8); axc.plot(*goal, "o", color="tab:red", ms=8)
    axc.set_xlabel("q1 (rad)"); axc.set_ylabel("q2 (rad)"); axc.legend(loc="upper right", fontsize=8) if path else None
    axc.set_title("C-space: grey = collision, trees orange/purple")
    fig.tight_layout(); fig.savefig(out, dpi=120)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", type=float, default=0.30)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--delta", type=float, default=DELTA,
                    help="max workspace motion between collision checks (m)")
    args = ap.parse_args()
    globals()["DELTA"] = args.delta

    if args.runs == 1:
        obs, s, g, path, short, trees, iters, t = plan_once(args.gap, args.seed, args.eps)
        if not path:
            print(f"FAILED after {iters} iterations ({t:.2f} s)")
        else:
            print(f"found after {iters} iterations, {sum(len(tr.nodes) for tr in trees)} nodes, {t:.2f} s")
            print(f"path length raw {path_length(path):.3f} rad -> shortcut {path_length(short):.3f} rad "
                  f"({100 * (1 - path_length(short) / path_length(path)):.0f}% shorter)")
        print("wrote", draw(args.gap, obs, s, g, path, short, trees, f"toy_gap_{args.gap:.2f}.png"))
        return

    ok, its, times, raw, sm, hit = 0, [], [], [], [], 0
    for seed in range(args.runs):
        obs, _, _, path, short, _, iters, t = plan_once(args.gap, seed, args.eps)
        if path:
            ok += 1; its.append(iters); times.append(t)
            raw.append(path_length(path)); sm.append(path_length(short))
            hit += not (truly_free(path, obs) and truly_free(short, obs))
    print(f"gap {args.gap:.2f} m, eps {args.eps}, delta {args.delta} m, {args.runs} runs: "
          f"success {ok}/{args.runs}")
    if ok:
        print(f"  re-checked at 2 mm: {hit} of {ok} 'successful' paths actually pass through an obstacle")
    if ok:
        print(f"  iterations median {np.median(its):.0f}, max {max(its)}")
        print(f"  plan time  median {np.median(times):.2f} s")
        print(f"  length     raw {np.median(raw):.2f} -> shortcut {np.median(sm):.2f} rad (median)")


if __name__ == "__main__":
    main()
