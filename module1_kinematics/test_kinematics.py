"""Tests for kinematics.py. Run:  python3 -m pytest test_kinematics.py -v"""
from pathlib import Path

import numpy as np
import pytest

from kinematics import KinematicChain, orientation_error, pose_error
from transforms import axis_angle_to_matrix, rpy_to_matrix

HERE = Path(__file__).parent
PI = np.pi
rng = np.random.default_rng(7)


@pytest.fixture(scope="module")
def planar():
    return KinematicChain.from_urdf(HERE / "planar2.urdf", "base", "tip")


@pytest.fixture(scope="module")
def ur5e():
    return KinematicChain.from_urdf(HERE / "ur5e_kinematic.urdf", "base_link", "tool0")


def random_rotation():
    return axis_angle_to_matrix(rng.normal(size=3), rng.uniform(-PI, PI))


# --- parsing (should pass immediately) --------------------------------------
def test_ur5e_has_six_active_joints(ur5e):
    assert ur5e.joint_names == [
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    ]


# --- forward kinematics (Step 2, §7) ----------------------------------------
def test_planar_fk_worked_example_7_1(planar):
    T = planar.fk([0.0, PI / 2])
    assert np.allclose(T[:3, 3], [1, 1, 0])


def test_planar_fk_matches_closed_form(planar):
    for q1, q2 in rng.uniform(-PI, PI, (50, 2)):
        x = np.cos(q1) + np.cos(q1 + q2)
        y = np.sin(q1) + np.sin(q1 + q2)
        assert np.allclose(planar.fk([q1, q2])[:3, 3], [x, y, 0])


def test_ur5e_zero_pose_prediction(ur5e):
    # Predicted by hand from DH in Step 2, example 7.2
    T = ur5e.fk(np.zeros(6))
    assert np.allclose(T[:3, 3], [0.8172, 0.2329, 0.0628], atol=1e-4)


def test_fk_returns_valid_transform(ur5e):
    for _ in range(20):
        T = ur5e.fk(ur5e.random_q(rng))
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
        assert np.allclose(T[3], [0, 0, 0, 1])


# --- orientation error (Step 2, §9a) ----------------------------------------
def test_orientation_error_zero_for_identical():
    R = random_rotation()
    assert np.allclose(orientation_error(R, R), 0, atol=1e-9)


def test_orientation_error_recovers_rotation():
    # applying exp(e) to R_current must give R_target
    for _ in range(200):
        Rc, Rt = random_rotation(), random_rotation()
        e = orientation_error(Rt, Rc)
        th = np.linalg.norm(e)
        assert th <= PI + 1e-9
        Rrec = axis_angle_to_matrix(e, th) @ Rc if th > 1e-12 else Rc
        assert np.allclose(Rrec, Rt, atol=1e-6)


def test_orientation_error_near_pi():
    Rc = random_rotation()
    for angle in [PI, PI - 1e-6, PI - 1e-3]:
        axis = rng.normal(size=3)
        Rt = axis_angle_to_matrix(axis, angle) @ Rc
        e = orientation_error(Rt, Rc)
        assert np.isclose(np.linalg.norm(e), angle, atol=1e-5)
        assert np.allclose(axis_angle_to_matrix(e, np.linalg.norm(e)) @ Rc, Rt, atol=1e-5)


# --- Jacobian (Step 2, §8) --------------------------------------------------
def test_planar_jacobian_worked_example_8_1(planar):
    J = planar.jacobian([0.0, PI / 2])
    assert J.shape == (6, 2)
    assert np.allclose(J[:2], [[-1, -1], [1, 0]])
    assert np.allclose(J[5], [1, 1])          # both joints spin about z


def test_ur5e_jacobian_matches_finite_differences(ur5e):
    for _ in range(20):
        q = ur5e.random_q(rng)
        assert np.allclose(ur5e.jacobian(q), ur5e.numerical_jacobian(q), atol=1e-5)


@pytest.mark.parametrize("q, name", [
    ([0.3, -1.2, 1.5, 0.2, 0.0, 0.4], "wrist (wrist_2 = 0)"),
    ([0.3, -1.2, 0.0, 0.2, 0.5, 0.4], "elbow (elbow = 0, arm straight)"),
])
def test_ur5e_singularities(ur5e, q, name):
    assert ur5e.manipulability(q) < 1e-6, name
    assert ur5e.manipulability([0.3, -1.2, 1.5, 0.2, 0.5, 0.4]) > 1e-3   # a healthy pose


# --- inverse kinematics (Step 2, §9) ----------------------------------------
def test_planar_ik_reaches_reachable_target(planar):
    T_target = planar.fk([-0.1774, 1.5308])      # the converged answer of example 9.1
    q, ok, iters = planar.ik_dls(T_target, [0.0, PI / 2])
    assert ok and iters < 20
    assert np.allclose(planar.fk(q)[:3, 3], T_target[:3, 3], atol=1e-4)


def test_ur5e_ik_single_seed_from_nearby(ur5e):
    q_true = np.array([0.4, -1.3, 1.6, -1.8, -1.5, 0.2])
    q, ok, _ = ur5e.ik_dls(ur5e.fk(q_true), q_true + 0.2)
    assert ok
    e = pose_error(ur5e.fk(q_true), ur5e.fk(q))
    assert np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3


def test_ur5e_ik_respects_joint_limits(ur5e):
    for _ in range(10):
        res = ur5e.ik(ur5e.fk(ur5e.random_q(rng)), np.zeros(6), rng=rng)
        assert np.all(res.q >= ur5e.lower - 1e-12) and np.all(res.q <= ur5e.upper + 1e-12)


def test_ur5e_ik_success_rate_with_restarts(ur5e):
    home = np.array([0, -PI / 2, PI / 2, -PI / 2, -PI / 2, 0])
    results = [ur5e.ik(ur5e.fk(ur5e.random_q(rng)), home, rng=rng) for _ in range(50)]
    rate = np.mean([r.success for r in results])
    assert rate >= 0.95, f"success rate {rate:.0%}"
