"""Module 5 tests: python3 -m pytest test_handeye.py -v"""
import numpy as np
import pytest

from calib_sim import X_NOMINAL, axis_angle, measure, sample_poses, true_camera, true_marker
from handeye import (angle_consistent, angle_deg, axxb_conditioning, calibrate_axxb, calibrate_points,
                     inv, kabsch, motion_pairs, pose_error, residuals_mm, rotvec, solve_marker)


def clean_data(mode="wide", n=12, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = true_camera(seed), true_marker()
    qs = sample_poses(n, X, Y, rng, mode)
    Bs, Cs = measure(qs, X, Y, rng, sigma_mm=0.0, sigma_deg=0.0)
    return X, Y, Bs, Cs


# ---- §3 log map ------------------------------------------------------------------
@pytest.mark.parametrize("angle", [0.0, 1e-4, 0.3, 1.5, 3.0, np.pi - 1e-7, np.pi])
def test_rotvec_roundtrip(angle):
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    r = rotvec(axis_angle(axis, angle))
    assert np.linalg.norm(r) == pytest.approx(angle, abs=1e-6)
    if angle > 1e-3:   # at pi the axis sign is ambiguous: +a and -a are the same rotation
        assert abs(abs(r @ axis) - angle) < 1e-5


def test_angle_deg():
    assert angle_deg(axis_angle([0, 0, 1], np.radians(37))) == pytest.approx(37, abs=1e-9)


# ---- §4, §6 Kabsch ---------------------------------------------------------------
def test_kabsch_recovers_transform():
    rng = np.random.default_rng(1)
    R = axis_angle(rng.normal(size=3), 1.1)
    t = np.array([0.2, -0.1, 0.4])
    P = rng.normal(size=(20, 3))
    Rk, tk = kabsch(P, P @ R.T + t)
    assert np.allclose(Rk, R, atol=1e-10) and np.allclose(tk, t, atol=1e-10)


def test_kabsch_uncentred_for_directions():
    rng = np.random.default_rng(2)
    R = axis_angle(rng.normal(size=3), 0.7)
    D = rng.normal(size=(10, 3))
    Rk, tk = kabsch(D, D @ R.T, centre=False)
    assert np.allclose(Rk, R, atol=1e-10) and np.allclose(tk, 0)


def test_calibrate_points_exact():
    X, Y, Bs, Cs = clean_data()
    assert np.allclose(calibrate_points(Bs, Cs, Y), X, atol=1e-9)


# ---- §2 motion pairs -------------------------------------------------------------
def test_motion_pairs_satisfy_axxb():
    X, Y, Bs, Cs = clean_data(n=6)
    pairs = motion_pairs(Bs, Cs)
    assert len(pairs) == 15                                      # n(n-1)/2
    for A, B in pairs:
        assert np.allclose(A @ X, X @ B, atol=1e-9)              # the equation itself
        assert angle_deg(A[:3, :3]) == pytest.approx(angle_deg(B[:3, :3]), abs=1e-6)


def test_angle_check_flags_bad_capture():
    rng = np.random.default_rng(3)
    X, Y = true_camera(3), true_marker()
    qs = sample_poses(8, X, Y, rng)
    Bs, Cs = measure(qs, X, Y, rng, 0.0, 0.0, outlier=2)
    ok = angle_consistent(motion_pairs(Bs, Cs), tol_deg=1.0)
    k, bad = 0, []
    for i in range(8):
        for j in range(i + 1, 8):
            if not ok[k]:
                bad.append((i, j))
            k += 1
    assert bad and all(2 in p for p in bad)                       # only pairs with pose 2


# ---- §3-5 AX = XB ---------------------------------------------------------------
def test_axxb_exact():
    X, Y, Bs, Cs = clean_data()
    assert np.allclose(calibrate_axxb(motion_pairs(Bs, Cs)), X, atol=1e-8)


def test_axxb_does_not_need_marker_offset():
    rng = np.random.default_rng(4)
    X, Y = true_camera(4), true_marker(bracket_err_mm=10.0, seed=4)   # marker 10 mm off CAD
    qs = sample_poses(12, X, Y, rng)
    Bs, Cs = measure(qs, X, Y, rng, 0.0, 0.0)
    assert np.allclose(calibrate_axxb(motion_pairs(Bs, Cs)), X, atol=1e-8)
    assert pose_error(X, calibrate_points(Bs, Cs, true_marker()))[0] > 2.0  # the shortcut is fooled


def test_degenerate_set_is_detected():
    _, _, Bs, Cs = clean_data(mode="wrist")
    assert axxb_conditioning(motion_pairs(Bs, Cs)).min() < 1e-6
    _, _, Bs, Cs = clean_data(mode="wide")
    assert axxb_conditioning(motion_pairs(Bs, Cs)).min() > 1.0


# ---- §7, §9 marker and validation -------------------------------------------------
def test_solve_marker_and_residuals():
    X, Y, Bs, Cs = clean_data()
    assert np.allclose(solve_marker(X, Bs, Cs), Y, atol=1e-9)
    assert residuals_mm(X, Y, Bs, Cs).max() < 1e-6
    wrong = X_NOMINAL                                              # the uncalibrated camera
    assert residuals_mm(wrong, Y, Bs, Cs).min() > 10.0


def test_pose_error():
    T = np.eye(4)
    T2 = np.eye(4)
    T2[:3, :3], T2[:3, 3] = axis_angle([0, 1, 0], np.radians(2)), (0.003, 0.004, 0)
    mm, deg = pose_error(T, T2)
    assert mm == pytest.approx(5.0) and deg == pytest.approx(2.0)
    assert np.allclose(inv(T2) @ T2, np.eye(4))
