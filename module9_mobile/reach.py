"""
Module 9 lab — reachability map and where to park (maths §5).
Map building is given (it is just IK in a loop); scoring parks is YOUR code (TODO 7-8).

    python3 reach.py build            # ~1 min: writes reach_map.npz
    python3 reach.py park             # best park distance, nominal and robust to parking noise
"""
import argparse
import time

import numpy as np

from kinematics import KinematicChain

READY = np.array([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
TOOL_Z = (0.18, 0.22)            # tool0 heights for picks: TCP 3-7 cm above the tote floor, d_tcp 0.15
YAWS = (0.0, np.pi / 2)          # two closing directions
GRID = 0.025
TOTE_IN = (0.30, 0.40)           # inside x (depth, away from the arm), y (width)


def top_down(x, y, z, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])      # z down, x along yaw
    T[:3, 3] = x, y, z
    return T


def build(path="reach_map.npz", urdf="ur5e_kinematic.urdf"):
    ur = KinematicChain.from_urdf(urdf, "base_link", "tool0")
    xs = np.arange(0.10, 0.95 + 1e-9, GRID)
    ys = np.arange(-0.50, 0.50 + 1e-9, GRID)
    R = np.zeros((len(xs), len(ys)))
    rng = np.random.default_rng(0)
    t0 = time.time()
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            score = []
            for z in TOOL_Z:
                for yaw in YAWS:
                    r = ur.ik(top_down(x, y, z, yaw), READY, rng=rng, restarts=2)
                    score.append(ur.manipulability(r.q) if r.success else 0.0)
            R[i, j] = np.mean(score)
    R /= R.max()
    np.savez(path, xs=xs, ys=ys, R=R)
    print(f"reach map {R.shape} in {time.time() - t0:.0f} s -> {path}")
    return xs, ys, R


def lookup(xs, ys, R, pts):
    """R at points (N, 2) in the arm frame (nearest cell); outside the grid = 0."""
    i = np.round((pts[:, 0] - xs[0]) / GRID).astype(int)
    j = np.round((pts[:, 1] - ys[0]) / GRID).astype(int)
    ok = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(ys))
    out = np.zeros(len(pts))
    out[ok] = R[i[ok], j[ok]]
    return out


def tote_targets(n=5):
    """Pick points across the tote interior, in the TOTE frame (centre = origin), 3 cm from the walls."""
    gx = np.linspace(-TOTE_IN[0] / 2 + 0.03, TOTE_IN[0] / 2 - 0.03, n)
    gy = np.linspace(-TOTE_IN[1] / 2 + 0.03, TOTE_IN[1] / 2 - 0.03, n)
    return np.array([(x, y) for x in gx for y in gy])


# ---- TODO 7 ----------------------------------------------------------------------------------------
def park_score(xs, ys, R, d, err=(0.0, 0.0, 0.0), targets=None):
    """S = the WEAKEST target's reach score (maths §5), for the arm parked so the tote centre is d
    straight ahead, with a parking error err = (dx, dy, dth) of the BASE.
    The tote seen from a base that moved by err: p_arm = Rot(-dth) (p_nominal - (dx, dy))."""
    if targets is None:
        targets = tote_targets()
    dx, dy, dth = err
    p_nom = np.asarray(targets, dtype=float) + [d, 0.0]          # tote centre d straight ahead
    c, s = np.cos(-dth), np.sin(-dth)
    p_arm = (p_nom - [dx, dy]) @ np.array([[c, -s], [s, c]]).T   # row-vector form of Rot(-dth) p
    return float(lookup(xs, ys, R, p_arm).min())


# ---- TODO 8 ----------------------------------------------------------------------------------------
def robust_park(xs, ys, R, sigma=(0.015, 0.015, np.radians(1.0)), n=200, ds=None, seed=0):
    """For each candidate d: mean park_score over n parking errors ~ N(0, diag(sigma^2)) (maths §5).
    Use the SAME error samples for every d (a fair comparison). Returns (ds, nominal S, expected S)."""
    if ds is None:
        ds = np.arange(0.40, 0.95 + 1e-9, 0.01)
    ds = np.asarray(ds, dtype=float)
    errs = np.random.default_rng(seed).normal(size=(n, 3)) * np.asarray(sigma, dtype=float)
    targets = tote_targets()
    nom = np.array([park_score(xs, ys, R, d, targets=targets) for d in ds])
    exp = np.array([np.mean([park_score(xs, ys, R, d, e, targets) for e in errs]) for d in ds])
    return ds, nom, exp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "park"])
    ap.add_argument("--sigma-xy", type=float, default=0.015)
    ap.add_argument("--sigma-deg", type=float, default=1.0)
    args = ap.parse_args()
    if args.cmd == "build":
        build()
        return
    m = np.load("reach_map.npz")
    xs, ys, R = m["xs"], m["ys"], m["R"]
    ds, nom, exp = robust_park(xs, ys, R, (args.sigma_xy, args.sigma_xy, np.radians(args.sigma_deg)))
    for d, a, b in zip(ds, nom, exp):
        if abs(round(d * 100) % 5) < 1e-9:
            print(f"  d = {d:.2f} m   S nominal {a:.3f}   E[S] with parking noise {b:.3f}")
    print(f"best nominal d = {ds[np.argmax(nom)]:.2f} m (S = {nom.max():.3f});  "
          f"best ROBUST d = {ds[np.argmax(exp)]:.2f} m (E[S] = {exp.max():.3f})")
    ok = ds[nom > 0]
    print(f"every tote target reachable for d in [{ok.min():.2f}, {ok.max():.2f}] m" if len(ok) else "no d reaches the whole tote")


if __name__ == "__main__":
    main()
