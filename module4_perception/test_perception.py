"""Tests for perception.py — they reproduce the Module 4 Step 2 worked examples."""
import numpy as np
import pytest

from perception import (axis_error, backproject, crop_box, fit_circle, fit_plane, kabsch,
                        min_area_rect, pca, project, ransac_iterations, ransac_plane,
                        rotation_angle, transform_points, wrap_period, yaw_error)

K = np.array([[525.0, 0, 319.5], [0, 525.0, 239.5], [0, 0, 1]])
rng = np.random.default_rng(4)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# --- camera geometry (§1-3) ---------------------------------------------------------
def test_projection_worked_example_1_1():
    assert np.allclose(project(np.array([0.10, -0.05, 0.80]), K), [[385.125, 206.6875]])


def test_backprojection_worked_example_2_1():
    depth = np.zeros((480, 640), np.uint16)
    depth[300, 400] = 750                                  # 16UC1: millimetres
    P, pix = backproject(depth, K, 0.001)
    assert P.shape == (1, 3) and np.allclose(P[0], [0.1150, 0.086428571, 0.75])
    assert tuple(pix[0]) == (300, 400)                     # (row v, column u)


def test_backprojection_skips_holes_and_inverts_projection():
    depth = rng.integers(500, 1500, (48, 64)).astype(np.uint16)
    depth[::7, ::5] = 0                                     # holes
    Kc = np.array([[50.0, 0, 31.5], [0, 50.0, 23.5], [0, 0, 1]])
    P, pix = backproject(depth, Kc, 0.001)
    assert len(P) == np.count_nonzero(depth)
    assert np.allclose(project(P, Kc), pix[:, ::-1])       # back to (u, v)


def test_optical_to_base_worked_example_3_1():
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]
    T[:3, 3] = [0.5, 0.0, 1.0]
    assert np.allclose(transform_points(T, np.array([[0.1150, 0.0864, 0.75]])), [[0.4136, -0.1150, 0.25]])


def test_crop_box():
    P = np.array([[0, 0, 0], [1, 1, 1], [0.5, 0.5, 2.0]])
    assert crop_box(P, (-0.1, -0.1, -0.1), (1.0, 1.0, 1.0)).tolist() == [True, True, False]


# --- planes (§5) ----------------------------------------------------------------------
def test_fit_plane_exact():
    P = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1.0]])
    n, d = fit_plane(P)
    assert np.isclose(abs(n[2]), 1) and np.allclose(P @ n + d, 0)


def test_ransac_iterations_worked_example_5_1():
    assert ransac_iterations(0.6) == 19 and ransac_iterations(0.3) == 169


def test_ransac_finds_floor_despite_objects_and_is_unbiased():
    floor = np.column_stack([rng.uniform(0, 0.3, 6000), rng.uniform(0, 0.4, 6000),
                             rng.normal(0, 0.004, 6000)])          # 4 mm noise, like the camera
    box = np.column_stack([rng.uniform(0.1, 0.2, 3000), rng.uniform(0.1, 0.16, 3000),
                           rng.uniform(0.0, 0.05, 3000)])          # an object standing on it
    n, d, inl = ransac_plane(np.vstack([floor, box]), 0.006, 60, np.random.default_rng(1))
    if n[2] < 0:
        n, d = -n, -d
    assert np.degrees(np.arccos(n[2])) < 0.3                       # tilt
    assert abs(d) < 0.0015                                         # offset under 1.5 mm
    assert inl[:6000].mean() > 0.8 and inl[6000:].mean() < 0.2


# --- shape (§6) ------------------------------------------------------------------------
def rect_points(a, b, yaw, n=4000, centre=(0.0, 0.0)):
    P = np.column_stack([rng.uniform(-a / 2, a / 2, n), rng.uniform(-b / 2, b / 2, n)])
    c, s = np.cos(yaw), np.sin(yaw)
    return P @ np.array([[c, -s], [s, c]]).T + centre


def test_pca_worked_example_6_1():
    c, w, V = pca(rect_points(0.10, 0.06, np.radians(30)))
    assert np.allclose(np.sqrt(w), [0.0289, 0.0173], atol=0.001)
    yaw = np.arctan2(V[1, 0], V[0, 0])
    assert np.degrees(yaw_error(np.radians(30), yaw, np.pi)) < 1.5   # up to the 180 deg ambiguity


def test_min_area_rect_recovers_box():
    centre, (a, b), yaw = min_area_rect(rect_points(0.10, 0.06, np.radians(-70), centre=(0.5, 0.1)))
    assert np.allclose(centre, [0.5, 0.1], atol=0.002)
    assert np.allclose([a, b], [0.10, 0.06], atol=0.003)
    assert np.degrees(yaw_error(np.radians(-70), yaw, np.pi)) < 1.0


def test_min_area_rect_handles_a_square():
    # PCA's yaw is undefined for a square; the rectangle fit still finds the edges (mod 90 deg)
    _, (a, b), yaw = min_area_rect(rect_points(0.06, 0.06, np.radians(25)))
    assert abs(a - b) < 0.004
    assert np.degrees(yaw_error(np.radians(25), yaw, np.pi / 2)) < 1.5


def test_fit_circle():
    th = rng.uniform(0, 2 * np.pi, 500)
    r = 0.03 * np.sqrt(rng.uniform(0, 1, 500))
    P = np.column_stack([0.45 + r * np.cos(th), -0.1 + r * np.sin(th)])
    rim = np.column_stack([0.45 + 0.03 * np.cos(th), -0.1 + 0.03 * np.sin(th)])
    c, rad = fit_circle(rim)
    assert np.allclose(c, [0.45, -0.1], atol=1e-6) and np.isclose(rad, 0.03)
    c2, _ = fit_circle(P)                                   # filled disc: centre still right
    assert np.allclose(c2, [0.45, -0.1], atol=0.002)


# --- registration (§7) ------------------------------------------------------------------
def test_kabsch_worked_example_7_1():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]])
    R, t = kabsch(P, P @ rz(np.pi / 2).T + [1, 2, 0])
    assert np.allclose(R, rz(np.pi / 2)) and np.allclose(t, [1, 2, 0])


def test_kabsch_random_and_no_reflection():
    for _ in range(20):
        A = rng.normal(size=(30, 3))
        Rt = rz(rng.uniform(-np.pi, np.pi)) @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
        Rt *= np.sign(np.linalg.det(Rt))
        tt = rng.normal(size=3)
        R, t = kabsch(A, A @ Rt.T + tt + rng.normal(0, 1e-4, (30, 3)))
        assert np.isclose(np.linalg.det(R), 1) and np.allclose(R, Rt, atol=1e-3)


def test_kabsch_flat_cloud_never_returns_a_reflection():
    # A box's top face is FLAT. Without the det guard, ~30% of these come back as mirror images.
    for _ in range(200):
        A = np.column_stack([rng.normal(size=(30, 2)), np.zeros(30)])
        Rt = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        Rt *= np.sign(np.linalg.det(Rt))
        R, _ = kabsch(A, A @ Rt.T + rng.normal(0, 1e-3, (30, 3)))
        assert np.linalg.det(R) > 0


# --- errors (§8) -------------------------------------------------------------------------
def test_symmetry_aware_error_worked_example_8_1():
    assert np.isclose(np.degrees(rotation_angle(rz(np.radians(92)))), 92)
    assert np.isclose(np.degrees(yaw_error(0.0, np.radians(92), np.pi / 2)), 2)   # cube
    assert np.isclose(np.degrees(yaw_error(0.0, np.radians(178), np.pi)), 2)      # box
    assert np.isclose(wrap_period(np.radians(181), np.pi), np.radians(1))


def test_axis_error_ignores_flip():
    e1 = axis_error([0, 0, 1], [0.05, 0, 0.9987])
    e2 = axis_error([0, 0, 1], [-0.05, 0, -0.9987])
    assert np.isclose(np.degrees(e1), 2.87, atol=0.01) and np.isclose(e1, e2)
