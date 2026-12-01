"""Tests for planning_maths.py — they reproduce the Module 3 Step 2 worked examples."""
import numpy as np
import pytest
from planning_maths import (checks_needed, curvature_speed_limit, motion_bound, path_length,
                            rrt_steer, samples_for_confidence, shortcut, weighted_distance,
                            wrap_angle)


def test_wrap_angle_section_2():
    assert np.isclose(wrap_angle(3.0 - (-3.0)), -0.2832, atol=1e-4)
    assert np.isclose(wrap_angle(0.5), 0.5)


def test_weighted_distance():
    assert np.isclose(weighted_distance([0, 0], [3, 4]), 5.0)
    # shoulder (weight 1.0^2) counts far more than the wrist (weight 0.1^2)
    assert weighted_distance([0, 0], [1, 0], [1.0, 0.01]) > 5 * weighted_distance([0, 0], [0, 1], [1.0, 0.01])


def test_rrt_steer_worked_example_3_1():
    assert np.allclose(rrt_steer([0, 0], [3, 4], 0.5), [0.3, 0.4])


def test_rrt_steer_stops_at_sample_when_close():
    assert np.allclose(rrt_steer([0, 0], [0.1, 0.1], 0.5), [0.1, 0.1])


def test_steer_never_exceeds_eps():
    rng = np.random.default_rng(0)
    for _ in range(100):
        a, b = rng.normal(size=(2, 6)) * 3
        assert np.linalg.norm(rrt_steer(a, b, 0.3) - a) <= 0.3 + 1e-12


def test_collision_check_count_worked_example_4_1():
    dq, r = [0.6, 0.3, 0.8], [1.0, 0.95, 0.55]
    assert np.isclose(motion_bound(dq, r), 1.325)
    assert checks_needed(dq, r, 0.005) == 266
    assert motion_bound([-0.6, 0.3, -0.8], r) == motion_bound(dq, r)   # direction doesn't matter


def test_narrow_passage_worked_example_5_1():
    assert np.isclose(samples_for_confidence(0.01), 298.07, atol=0.01)
    f = (0.1 / (4 * np.pi)) ** 3
    assert np.isclose(samples_for_confidence(f), 5.94e6, rtol=1e-3)


def test_path_length_and_shortcut_worked_example_6_1():
    path = [[0, 0], [1, 1], [2, 0]]
    assert np.isclose(path_length(path), 2 * np.sqrt(2))
    short = shortcut(path, lambda a, b: True, rng=np.random.default_rng(1))
    assert np.isclose(path_length(short), 2.0)


def test_shortcut_respects_obstacles_and_never_lengthens():
    rng = np.random.default_rng(2)
    path = [np.array([0.0, 0.0])] + [rng.uniform(-1, 3, 2) for _ in range(8)] + [np.array([2.0, 0.0])]
    blocked = lambda a, b: not (min(a[0], b[0]) < 1.0 < max(a[0], b[0]))  # wall at x = 1
    short = shortcut(path, blocked, attempts=500, rng=rng)
    assert path_length(short) <= path_length(path) + 1e-12
    assert np.allclose(short[0], path[0]) and np.allclose(short[-1], path[-1])


def test_curvature_speed_limit_worked_example_8_1():
    assert np.isclose(curvature_speed_limit(1.0, 1.5, 1 / 0.2), 0.5477, atol=1e-4)
    assert curvature_speed_limit(1.0, 1.5, 0.0) == 1.0       # straight line: velocity limit
    assert curvature_speed_limit(1.0, 1.5, 0.1) == 1.0       # gentle bend: velocity still wins
