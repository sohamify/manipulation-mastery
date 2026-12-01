"""Module 9 tests: python3 -m pytest test_mobile.py -v"""
import math

import numpy as np
import pytest

from mobile import (com_x, dock_control, estimate_tote, eye_in_hand_pairs, in_arm_frame, max_decel, se2,
                    tool_error_cov)


# ---- TODO 1 §1 ------------------------------------------------------------------------------------
def test_se2_and_frame_chain():
    T = se2(1.0, 2.0, np.pi / 2)
    assert np.allclose(T @ [1, 0, 0, 1], [1, 3, 0, 1])                    # x axis turned to +y
    item = se2(2.0, 2.0, 0.0)
    base, arm = se2(1.0, 0.0, np.pi / 2), se2(0.2, 0.0, 0.0)              # arm 0.2 m ahead of base centre
    assert np.allclose(in_arm_frame(base, arm, item)[:2, 3], [1.8, -1.0])  # base at (1, 0) facing +y


# ---- TODO 2 §2 ------------------------------------------------------------------------------------
def test_tool_error_cov_lever_arm():
    S = tool_error_cov((0.7, 0.0), 0.01, 0.01, np.radians(1.0))
    assert S[0, 0] == pytest.approx(1e-4)
    assert math.sqrt(S[1, 1]) == pytest.approx(math.hypot(0.01, 0.7 * np.radians(1.0)), rel=1e-6)   # 1.6 cm
    assert np.allclose(S, S.T)


# ---- TODO 3 §4 ------------------------------------------------------------------------------------
def test_eye_in_hand_pairs_satisfy_ax_xb():
    rng = np.random.default_rng(0)

    def rnd():
        a = rng.normal(size=3)
        th = np.linalg.norm(a)
        k = a / th
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        T = np.eye(4)
        T[:3, :3] = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
        T[:3, 3] = rng.normal(size=3) * 0.3
        return T
    X, Y = rnd(), rnd()
    Bs = [rnd() for _ in range(4)]
    Cs = [np.linalg.inv(X) @ np.linalg.inv(B) @ Y for B in Bs]               # B X C = Y
    pairs = eye_in_hand_pairs(Bs, Cs)
    assert len(pairs) == 6
    for A, B in pairs:
        assert np.allclose(A @ X, X @ B, atol=1e-9)


# ---- TODO 4 §6 ------------------------------------------------------------------------------------
def simulate_dock(start, goal, dt=0.05, T=40.0):
    x = np.array(start, float)
    for _ in range(int(T / dt)):
        v, w = dock_control(x, goal)
        x += dt * np.array([v * np.cos(x[2]), v * np.sin(x[2]), w])
    return x


@pytest.mark.parametrize("start", [(-1.0, 0.3, 0.0), (-0.8, -0.4, 0.4), (-1.2, 0.0, -0.3)])
def test_dock_control_converges(start):
    goal = (0.0, 0.0, 0.0)
    x = simulate_dock(start, goal)
    assert math.hypot(x[0], x[1]) < 0.02
    assert abs(x[2]) < math.radians(3)


def test_dock_control_limits():
    v, w = dock_control((-5.0, 3.0, 2.0), (0.0, 0.0, 0.0))
    assert abs(v) <= 0.2 + 1e-12 and abs(w) <= 0.8 + 1e-12


# ---- TODO 5 §7 ------------------------------------------------------------------------------------
def test_tip_over():
    xc = com_x([2.4, 20.6], [0.0, 0.15])
    assert xc == pytest.approx(20.6 * 0.15 / 23.0)
    assert max_decel(0.0, 0.15, 0.3) == pytest.approx(9.81 * 0.5)
    assert max_decel(0.2, 0.15, 0.3) < 0                                     # COM past the support: tips


# ---- TODO 6 §3 ------------------------------------------------------------------------------------
def tote_rim(cx, cy, yaw, step=0.004):
    ix, iy = 0.30 + 0.01, 0.40 + 0.01                                        # wall centre lines
    pts = []
    for t in np.arange(-0.5, 0.5, step / iy):
        pts += [(ix / 2, t * iy), (-ix / 2, t * iy)]
    for t in np.arange(-0.5, 0.5, step / ix):
        pts += [(t * ix, iy / 2), (t * ix, -iy / 2)]
    P = np.array(pts)
    c, s = np.cos(yaw), np.sin(yaw)
    P = P @ np.array([[c, -s], [s, c]]).T + [cx, cy]
    floor = np.random.default_rng(0).uniform(-0.1, 0.1, (500, 2)) + [cx, cy]
    return np.vstack([np.c_[P, np.full(len(P), 0.15)], np.c_[floor, np.zeros(len(floor))]])


@pytest.mark.parametrize("pose", [(0.50, 0.00, 0.0), (0.52, -0.01, np.radians(2.0)), (0.48, 0.02, np.radians(-3.0))])
def test_estimate_tote(pose):
    est = estimate_tote(tote_rim(*pose))
    assert est is not None
    assert np.allclose(est[:2], pose[:2], atol=0.003)
    assert est[2] == pytest.approx(pose[2], abs=np.radians(0.5))


def test_estimate_tote_none_without_rim():
    flat = np.c_[np.random.default_rng(1).uniform(0, 1, (300, 2)), np.zeros(300)]
    assert estimate_tote(flat) is None


# ---- TODO 7-8 §5 ----------------------------------------------------------------------------------
def toy_map():
    from reach import GRID
    xs = np.arange(0.10, 0.95 + 1e-9, GRID)
    ys = np.arange(-0.50, 0.50 + 1e-9, GRID)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    r = np.hypot(X, Y)
    R = np.clip(1 - np.abs(r - 0.6) / 0.35, 0, 1)                           # best ring at 0.6 m
    return xs, ys, R


def test_park_score_and_error():
    from reach import lookup, park_score, tote_targets
    xs, ys, R = toy_map()
    s = park_score(xs, ys, R, 0.6)
    assert s == pytest.approx(lookup(xs, ys, R, tote_targets() + [0.6, 0.0]).min())
    moved = park_score(xs, ys, R, 0.6, err=(0.05, 0.0, 0.0))               # base 5 cm closer = tote 5 cm nearer
    assert moved == pytest.approx(park_score(xs, ys, R, 0.55))
    assert park_score(xs, ys, R, 1.2) == 0.0


def test_robust_park_shape_and_fairness():
    from reach import robust_park
    xs, ys, R = toy_map()
    ds, nom, exp = robust_park(xs, ys, R, n=40, ds=np.arange(0.5, 0.71, 0.05))
    assert len(ds) == len(nom) == len(exp) == 5
    _, _, exp2 = robust_park(xs, ys, R, n=40, ds=np.arange(0.5, 0.71, 0.05))
    assert np.allclose(exp, exp2)                                             # same samples every time
    _, nom0, exp0 = robust_park(xs, ys, R, sigma=(0, 0, 0), n=5, ds=ds)
    assert np.allclose(nom0, exp0)


# ---- TODO 9 §8 ------------------------------------------------------------------------------------
def run_mission(capacity, seed=0, **kw):
    from bt_core import Status, Tree
    from cap_cell_sim import PRESETS
    from mission_sim import MissionCell
    from mission_tree import build_mission_tree, new_mission_blackboard
    cell = MissionCell({"red_box": 4, "blue_cylinder": 2}, PRESETS[kw.pop("faults", "none")], "fast", seed, **kw)
    bb = new_mission_blackboard({"red_box": 3, "blue_cylinder": 2}, capacity)
    tree = Tree(build_mission_tree(bb, cell), cell.clock)
    while cell.t < 3600:
        s = tree.tick()
        if s != Status.RUNNING:
            break
        cell.advance(0.1)
    return s, cell, bb


def test_mission_batching():
    from bt_core import Status
    s1, c1, _ = run_mission(1)
    s5, c5, bb = run_mission(5)
    assert s1 == s5 == Status.SUCCESS
    assert c1.stats["unload"] == 5 and c5.stats["unload"] == 1
    assert sorted(c5.dropped) == sorted(["red_box"] * 3 + ["blue_cylinder"] * 2)
    assert c5.t < c1.t / 2


def test_mission_honest_under_faults():
    from collections import Counter
    for seed in range(5):
        s, cell, bb = run_mission(5, seed, faults="realistic", nav_fail=0.1, dock_fail=0.1)
        assert Counter(cell.dropped) == Counter({c: n for c, n in bb["delivered"].items() if n})
