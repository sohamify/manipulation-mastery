"""
Module 5 lab — a simulated eye-to-hand calibration cell (complete, given).

* The camera is meant to be at Module 4's NOMINAL pose (0.5, 0, 1.0), looking down.
  The TRUE pose differs by a hidden mounting error (a translation and a rotation).
* A marker sits on the tool: nominally 5 cm along tool z, facing up at the camera.
* For each robot pose q: B = FK(q); the camera "measures" C = X^-1 B Y + noise
  (the same loop X C = B Y as the maths, section 1).

Everything returns 4x4 numpy arrays. Nothing here is hidden from you: read it, but
pretend you don't know X_true / Y_true when you write the solvers.
"""
import numpy as np

from ur5e_fk import fk

# ---- nominal geometry (what the URDF / CAD says) ----------------------------------
R_NOM = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
X_NOMINAL = np.eye(4)
X_NOMINAL[:3, :3], X_NOMINAL[:3, 3] = R_NOM, (0.50, 0.00, 1.00)

Y_NOMINAL = np.eye(4)                       # marker: 5 cm along tool z, flipped to face up
Y_NOMINAL[:3, :3] = np.diag([1.0, -1.0, -1.0])
Y_NOMINAL[:3, 3] = (0.0, 0.0, 0.05)

FX = FY = 525.0
CX, CY = 319.5, 239.5
W, H = 640, 480

# A tool-down pose with the marker under the camera (IK solution from Module 1, manipulability 0.08)
Q_CENTRE = np.array([-0.27, -1.54, 1.89, -1.93, -1.57, -1.84])
SPREAD = {"wide": np.array([0.35, 0.25, 0.25, 0.45, 0.45, 0.8]),
          "small": np.array([0.35, 0.25, 0.25, 0.45, 0.45, 0.8]) * 0.15}


def axis_angle(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def true_camera(seed=0, trans_mm=20.0, rot_deg=3.0):
    """Nominal pose with a hidden mounting error of EXACTLY trans_mm and rot_deg (random directions)."""
    rng = np.random.default_rng(1000 + seed)
    d = rng.normal(size=3)
    P = np.eye(4)
    P[:3, :3] = axis_angle(rng.normal(size=3), np.radians(rot_deg))
    P[:3, 3] = trans_mm / 1000 * d / np.linalg.norm(d)
    return X_NOMINAL @ P                    # error expressed in the camera's own frame


def true_marker(bracket_err_mm=0.0, seed=0):
    """The real marker offset: nominal + an optional bracket error you don't know about."""
    rng = np.random.default_rng(2000 + seed)
    Y = Y_NOMINAL.copy()
    if bracket_err_mm:
        d = rng.normal(size=3)
        Y[:3, 3] += bracket_err_mm / 1000 * d / np.linalg.norm(d)
    return Y


def visible(C):
    """Marker inside the image (40 px margin), 0.3-1.2 m away, facing the camera within 60 deg."""
    p = C[:3, 3]
    if not 0.3 < p[2] < 1.2:
        return False
    u, v = FX * p[0] / p[2] + CX, FY * p[1] / p[2] + CY
    facing = -C[2, 2]                       # marker z vs camera -z (towards the camera)
    return 40 < u < W - 40 and 40 < v < H - 40 and facing > np.cos(np.radians(60))


def sample_poses(n, X_true, Y_true, rng, mode="wide", max_tries=20000):
    """Joint configurations near Q_CENTRE whose marker the camera can see.
    mode 'wide'  : all joints vary (rotations of 20-40 deg between poses)
    mode 'small' : the same, 15% of the spread (rotations of a few degrees)
    mode 'wrist' : ONLY wrist_3 varies -> every motion rotates about the same axis (degenerate)"""
    qs = []
    for _ in range(max_tries):
        if mode == "wrist":
            q = Q_CENTRE.copy()
            q[5] += rng.uniform(-1.2, 1.2)
        else:
            q = Q_CENTRE + rng.uniform(-1, 1, 6) * SPREAD[mode]
        if visible(inv(X_true) @ fk(q) @ Y_true):
            qs.append(q)
            if len(qs) == n:
                break
    return np.array(qs)


def measure(qs, X_true, Y_true, rng, sigma_mm=1.0, sigma_deg=0.2, outlier=None):
    """Robot poses B_i = FK(q_i) and noisy camera measurements C_i of the marker.
    Noise: sigma_mm across the image, 2x along the depth axis; sigma_deg on rotation.
    outlier=k: measurement k is taken while the robot is still moving (from a different pose)."""
    Bs, Cs = [], []
    for i, q in enumerate(qs):
        B = fk(q)
        q_seen = q + (rng.normal(0, 0.05, 6) if outlier == i else 0)
        C = inv(X_true) @ fk(q_seen) @ Y_true
        C[:3, :3] = C[:3, :3] @ axis_angle(rng.normal(size=3), np.radians(rng.normal(0, sigma_deg)))
        C[:3, 3] += rng.normal(0, 1, 3) * np.array([1, 1, 2]) * sigma_mm / 1000
        Bs.append(B)
        Cs.append(C)
    return Bs, Cs
