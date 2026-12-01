"""Module 6 tests: python3 -m pytest test_grasping.py -v"""
import numpy as np
import pytest

from grasping import (Gripper, antipodal, box_grasps, collision_count, cylinder_grasps, grasp_frame,
                      sample_antipodal, score, silhouette, suction_check, tool0_targets, wrap)

GR = Gripper()


# ---- §1 ---------------------------------------------------------------------------
def test_grasp_frame_is_a_rotation_and_top_down():
    for phi in (0.0, 0.7, -2.5):
        G = grasp_frame((0.5, 0.1, 0.03), phi)
        R = G[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(R[:, 2], [0, 0, -1])                        # approach straight down
        assert np.allclose(R[:, 0], [np.cos(phi), np.sin(phi), 0])     # closing direction
        assert np.allclose(G[:3, 3], [0.5, 0.1, 0.03])
    assert np.allclose(grasp_frame((0, 0, 0), 0.0)[:3, :3], np.diag([1, -1, -1]))   # = TOOL_DOWN


# ---- §2, §3 -------------------------------------------------------------------------
def test_box_grasps_two_symmetric():
    gs = box_grasps(0.4445, 0.0296, 0.05, np.radians(15.6), (0.10, 0.06, 0.05), GR)
    assert len(gs) == 2                                    # long side 0.10 does not fit 85 mm
    phis = sorted(np.degrees([g.phi for g in gs]))
    assert np.allclose(phis, [-74.4, 105.6], atol=1e-6)    # maths §2 worked example
    for g in gs:
        assert g.width == pytest.approx(0.06) and g.G[2, 3] == pytest.approx(0.03)


def test_box_long_side_with_wide_gripper():
    wide = Gripper(open_max=0.12)
    assert len(box_grasps(0.5, 0, 0.05, 0.0, (0.10, 0.06, 0.05), wide)) == 4


def test_cylinder_family():
    gs = cylinder_grasps(0.5, 0.0, 0.08, 0.03, 0.08, GR)
    assert len(gs) == 24
    assert all(g.width == pytest.approx(0.06) and g.G[2, 3] == pytest.approx(0.06) for g in gs)
    assert len({round(float(wrap(g.phi)), 6) for g in gs}) == 24


# ---- §5 -----------------------------------------------------------------------------
def test_antipodal_maths_examples():
    l = np.array([0.0, 1.0])
    n1, n2 = -l, l
    assert antipodal(l, n1, n2, 0.3)[0]
    t = np.radians(20)
    n2_tilt = np.array([np.sin(t), np.cos(t)])
    assert not antipodal(l, n1, n2_tilt, 0.3)[0]          # 0.940 < cos 16.7 = 0.958
    assert antipodal(l, n1, n2_tilt, 0.5)[0]              # 0.940 >= cos 26.6 = 0.894
    ok, align = antipodal(l, n1, n2_tilt, 0.5)
    assert align == pytest.approx(np.cos(t))


# ---- §8 -----------------------------------------------------------------------------
def rectangle_points(yaw, L=0.10, W=0.06, step=0.0018, top=0.05):
    u, v = np.meshgrid(np.arange(-L / 2, L / 2, step), np.arange(-W / 2, W / 2, step))
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = 0.5 + c * u - s * v, 0.0 + s * u + c * v
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, top)], axis=1)


@pytest.mark.parametrize("yaw_deg", [0.0, 30.0, -70.0])
def test_sampled_grasps_rediscover_the_short_side(yaw_deg):
    P = rectangle_points(np.radians(yaw_deg))
    xy, n = silhouette(P)
    gs = sample_antipodal(xy, n, 0.05, GR, mu=0.5)
    assert len(gs) >= 10
    widths = np.array([g.width for g in gs])
    # straight across: 6 cm; tilted up to the cone angle: 6 / cos(26.6 deg) = 6.7 cm; never the 10 cm side
    assert widths.min() > 0.057 and widths.max() < 0.071
    # the cone lets tilted grasps through; the best-ALIGNED ones must be straight across
    short_axis = np.radians(yaw_deg) + np.pi / 2
    best = sorted(gs, key=lambda g: -g.align)[:10]
    err = np.degrees(np.abs(wrap(2 * (np.array([g.phi for g in best]) - short_axis))) / 2)
    assert np.median(err) < 3.0


# ---- §9 -----------------------------------------------------------------------------
def test_collision_count():
    G = grasp_frame((0.5, 0.0, 0.03), 0.0)
    w = 0.06
    between = np.array([[0.5, 0.0, 0.03], [0.52, 0.005, 0.05]])          # the object itself
    in_finger = np.array([[0.5 + 0.03 + GR.margin + 0.005, 0.0, 0.05]])  # x past the open finger face
    in_palm = np.array([[0.5, 0.0, 0.03 + GR.finger_L + 0.02]])
    far = np.array([[0.7, 0.2, 0.03]])
    assert collision_count(G, between, GR, w) == 0
    assert collision_count(G, in_finger, GR, w) == 1
    assert collision_count(G, in_palm, GR, w) == 1
    assert collision_count(G, far, GR, w) == 0
    G90 = grasp_frame((0.5, 0.0, 0.03), np.pi / 2)                       # fingers now along y
    assert collision_count(G90, in_finger, GR, w) == 0


# ---- §10 ----------------------------------------------------------------------------
def test_score_wrist_term_maths_example():
    gs = box_grasps(0.4445, 0.0296, 0.05, np.radians(15.6), (0.10, 0.06, 0.05), GR)
    res = {round(float(np.degrees(g.phi)), 1): score(g, np.array([0.4445, 0.0296]), 0.0) for g in gs}
    assert res[105.6][1]["wrist"] == pytest.approx(0.413, abs=1e-3)
    assert res[-74.4][1]["wrist"] == pytest.approx(0.587, abs=1e-3)
    assert res[-74.4][0] > res[105.6][0]
    assert res[-74.4][1]["com"] == pytest.approx(1.0)


def test_score_off_centre():
    g = box_grasps(0.5, 0.0, 0.05, 0.0, (0.10, 0.06, 0.05), GR)[0]        # closing along y
    _, parts = score(g, np.array([0.53, 0.0]), 0.0)                       # centroid 3 cm along x
    assert parts["d_com_mm"] == pytest.approx(30.0) and parts["com"] == pytest.approx(0.4)


# ---- §11 ----------------------------------------------------------------------------
def disk_points(n=215, r=0.015, z=0.05, noise=0.0034, rng=None, tilt_deg=0.0):
    rng = rng or np.random.default_rng(0)
    a, rr = rng.uniform(0, 2 * np.pi, n), r * np.sqrt(rng.uniform(0, 1, n))
    x, y = rr * np.cos(a), rr * np.sin(a)
    return np.stack([x, y, z + np.tan(np.radians(tilt_deg)) * x + rng.normal(0, noise, n)], axis=1)


def test_suction_flat_ok():
    r = suction_check(disk_points(), 215, sigma=0.0034)
    assert r["ok"] and r["rms_mm"] < 5 and r["tilt_deg"] < 20


def test_suction_rejects_edge_tilt_and_holes():
    P = disk_points()
    P[P[:, 0] > 0.005, 2] = 0.0                                  # a third of the cup over the floor
    assert not suction_check(P, 215, sigma=0.0034)["ok"]
    assert not suction_check(disk_points(noise=0.0, tilt_deg=30), 215, sigma=0.0034)["ok"]
    assert not suction_check(disk_points(n=150), 215, sigma=0.0034)["ok"]      # 70% coverage


# ---- §12 ----------------------------------------------------------------------------
def test_tool0_targets():
    G = grasp_frame((0.45, 0.03, 0.03), 0.3)
    T, T_pre = tool0_targets(G, 0.15, 0.10)
    assert np.allclose(T[:3, 3], [0.45, 0.03, 0.18]) and np.allclose(T_pre[:3, 3], [0.45, 0.03, 0.28])
    assert np.allclose(T[:3, :3], G[:3, :3])
    G2 = G.copy()
    G2[:3, :3] = G[:3, :3] @ np.array([[1, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])
    T2, _ = tool0_targets(G2, 0.15)
    assert np.allclose(T2[:3, 3], G2[:3, 3] - 0.15 * G2[:3, 2])            # back along ITS approach axis
