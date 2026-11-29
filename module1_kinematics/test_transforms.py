"""Tests for Lesson 1. All must pass before moving to Lesson 2."""
import numpy as np
import pytest

from transforms import (
    rot_x, rot_y, rot_z, rpy_to_matrix, matrix_to_rpy, skew,
    axis_angle_to_matrix, make_transform, invert_transform,
    transform_point, urdf_origin_to_transform, is_rotation_matrix,
)

rng = np.random.default_rng(42)
PI = np.pi
X, Y, Z = np.eye(3)


# --- elementary rotations ---------------------------------------------------
def test_rot_z_quarter_turn_sends_x_to_y():
    assert np.allclose(rot_z(PI / 2) @ X, Y)


def test_rot_x_quarter_turn_sends_y_to_z():
    assert np.allclose(rot_x(PI / 2) @ Y, Z)


def test_rot_y_quarter_turn_sends_z_to_x():  # the classic sign trap
    assert np.allclose(rot_y(PI / 2) @ Z, X)


@pytest.mark.parametrize("f", [rot_x, rot_y, rot_z])
def test_elementary_are_proper_rotations(f):
    for a in rng.uniform(-PI, PI, 50):
        assert is_rotation_matrix(f(a))


# --- URDF rpy ---------------------------------------------------------------
def test_rpy_order_is_fixed_axis_xyz():
    # Only correct if roll is applied first and yaw last.
    R = rpy_to_matrix(PI / 2, 0.0, PI / 2)
    assert np.allclose(R @ X, Y)
    assert np.allclose(R @ Y, Z)
    assert np.allclose(R @ Z, X)


def test_rpy_round_trip():
    for _ in range(200):
        r, y = rng.uniform(-PI + 1e-3, PI - 1e-3, 2)
        p = rng.uniform(-PI / 2 + 1e-3, PI / 2 - 1e-3)
        assert np.allclose(matrix_to_rpy(rpy_to_matrix(r, p, y)), (r, p, y), atol=1e-9)


# --- axis-angle -------------------------------------------------------------
def test_skew_matches_cross():
    for _ in range(50):
        v, w = rng.normal(size=(2, 3))
        assert np.allclose(skew(v) @ w, np.cross(v, w))


def test_axis_angle_matches_elementary():
    for a in rng.uniform(-PI, PI, 20):
        assert np.allclose(axis_angle_to_matrix([0, 0, 1], a), rot_z(a))
        assert np.allclose(axis_angle_to_matrix([0, 1, 0], a), rot_y(a))
        assert np.allclose(axis_angle_to_matrix([1, 0, 0], a), rot_x(a))


def test_axis_angle_unnormalised_axis_and_invariance():
    for _ in range(50):
        axis = rng.normal(size=3) * 5.0           # deliberately not unit length
        a = rng.uniform(-PI, PI)
        R = axis_angle_to_matrix(axis, a)
        assert is_rotation_matrix(R)
        u = axis / np.linalg.norm(axis)
        assert np.allclose(R @ u, u)              # axis is left unchanged
        assert np.isclose((np.trace(R) - 1) / 2, np.cos(a))  # angle recovered


# --- homogeneous transforms -------------------------------------------------
def _random_T():
    R = axis_angle_to_matrix(rng.normal(size=3), rng.uniform(-PI, PI))
    return make_transform(R, rng.normal(size=3))


def test_make_transform_layout():
    T = make_transform(rot_z(0.3), [1, 2, 3])
    assert T.shape == (4, 4)
    assert np.allclose(T[:3, 3], [1, 2, 3])
    assert np.allclose(T[3], [0, 0, 0, 1])


def test_inverse_is_inverse():
    for _ in range(100):
        T = _random_T()
        assert np.allclose(invert_transform(T) @ T, np.eye(4))
        assert np.allclose(T @ invert_transform(T), np.eye(4))


def test_transform_point_rotates_then_translates():
    T = make_transform(rot_z(PI / 2), [1, 0, 0])
    assert np.allclose(transform_point(T, [1, 0, 0]), [1, 1, 0])


def test_chaining_inner_frames_cancel():
    T_ab, T_bc = _random_T(), _random_T()
    p_c = rng.normal(size=3)
    via_b = transform_point(T_ab, transform_point(T_bc, p_c))
    direct = transform_point(T_ab @ T_bc, p_c)
    assert np.allclose(via_b, direct)


def test_urdf_origin():
    T = urdf_origin_to_transform([0, 0, 0.1625], [0, 0, PI])
    assert np.allclose(T[:3, 3], [0, 0, 0.1625])
    assert np.allclose(T[:3, :3] @ X, -X)
