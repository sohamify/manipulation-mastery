"""Tests for trajectory.py — they reproduce the Step 2 worked examples."""
import numpy as np
import pytest
from trajectory import (QUINTIC_APEAK, QUINTIC_VPEAK, cubic_rest_to_rest, poly_eval,
                        quintic_coeffs, quintic_min_duration, quintic_rest_to_rest,
                        sync_duration, trapezoid_duration)

T_FINE = np.linspace(0, 2.0, 200001)


def test_cubic_worked_example_2_1():
    q, v, a = cubic_rest_to_rest(0.0, 1.0, 2.0, T_FINE)
    assert np.isclose(q[len(q)//2], 0.5)
    assert np.isclose(v.max(), 0.75, atol=1e-6)
    assert np.isclose(a[0], 1.5)             # the jump at t = 0


def test_quintic_worked_example_3_1():
    q, v, a = quintic_rest_to_rest(0.0, 1.0, 2.0, T_FINE)
    assert np.isclose(q[-1], 1.0) and np.isclose(v[-1], 0) and np.isclose(a[-1], 0)
    assert np.isclose(a[0], 0.0)              # no jump
    assert np.isclose(v.max(), 0.9375, atol=1e-6)
    assert np.isclose(a.max(), 1.443, atol=1e-3)
    assert np.isclose(T_FINE[a.argmax()], 0.42, atol=0.01)


def test_quintic_peak_constants():
    assert np.isclose(QUINTIC_VPEAK, 1.875) and np.isclose(QUINTIC_APEAK, 5.7735, atol=1e-4)


def test_general_quintic_meets_all_six_conditions():
    rng = np.random.default_rng(3)
    for _ in range(50):
        q0, v0, a0, qf, vf, af = rng.normal(size=6)
        T = rng.uniform(0.2, 3.0)
        c = quintic_coeffs(q0, v0, a0, qf, vf, af, T)
        assert np.allclose(poly_eval(c, 0.0), (q0, v0, a0))
        assert np.allclose(poly_eval(c, T), (qf, vf, af))


def test_general_quintic_matches_rest_to_rest():
    c = quintic_coeffs(0.3, 0, 0, 1.3, 0, 0, 2.0)
    t = np.linspace(0, 2.0, 101)
    for got, want in zip(poly_eval(c, t), quintic_rest_to_rest(0.3, 1.3, 2.0, t)):
        assert np.allclose(got, want)


def test_min_duration_worked_example_4_1():
    T = quintic_min_duration(1.5, np.pi, 2.0)
    assert np.isclose(T, 2.081, atol=1e-3)             # acceleration-limited
    assert quintic_min_duration(-1.5, np.pi, 2.0) == T  # direction doesn't matter


def test_min_duration_actually_respects_limits():
    T = quintic_min_duration(1.5, np.pi, 2.0)
    _, v, a = quintic_rest_to_rest(0, 1.5, T, np.linspace(0, T, 100001))
    assert np.abs(v).max() <= np.pi + 1e-9 and np.abs(a).max() <= 2.0 + 1e-6


def test_trapezoid_worked_example_5_1():
    T, triangular = trapezoid_duration(1.5, np.pi, 2.0)
    assert triangular and np.isclose(T, 1.732, atol=1e-3)
    T2, tri2 = trapezoid_duration(10.0, np.pi, 2.0)    # long move: has a cruise phase
    assert not tri2 and np.isclose(T2, 10/np.pi + np.pi/2)


def test_sync_duration_slowest_joint_wins():
    deltas = [1.0, 0.3, 2.0]
    assert np.isclose(sync_duration(deltas, np.pi, 2.0), quintic_min_duration(2.0, np.pi, 2.0))
