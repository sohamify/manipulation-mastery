"""
Module 5 lab — UR5e forward kinematics, base_link -> tool0 (complete, given).

The same chain you built from the URDF in Module 1, written out joint by joint
(values from ur_description's ur5e/default_kinematics.yaml). Calibration needs
FK to know where the tool is for every robot pose (B_i in the maths).
"""
import numpy as np

PI = np.pi


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _T(xyz, rpy):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _rpy(*rpy), xyz
    return T


def _rotz(q):
    c, s = np.cos(q), np.sin(q)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


# (origin xyz, origin rpy, is_active) for each joint from base_link to tool0
CHAIN = [
    ((0, 0, 0), (0, 0, PI), False),                                   # base_link -> base_link_inertia
    ((0, 0, 0.1625), (0, 0, 0), True),                                # shoulder_pan
    ((0, 0, 0), (PI / 2, 0, 0), True),                                # shoulder_lift
    ((-0.425, 0, 0), (0, 0, 0), True),                                # elbow
    ((-0.3922, 0, 0.1333), (0, 0, 0), True),                          # wrist_1
    ((0, -0.0997, 0), (PI / 2, 0, 0), True),                          # wrist_2
    ((0, 0.0996, 0), (PI / 2, PI, PI), True),                         # wrist_3
    ((0, 0, 0), (0, -PI / 2, -PI / 2), False),                        # wrist_3 -> flange
    ((0, 0, 0), (PI / 2, 0, PI / 2), False),                          # flange -> tool0
]
_FIXED = [_T(x, r) for x, r, _ in CHAIN]


def fk(q):
    """4x4 pose of tool0 in base_link for joint vector q (6,)."""
    T, k = np.eye(4), 0
    for Tj, (_, _, active) in zip(_FIXED, CHAIN):
        T = T @ Tj
        if active:
            T = T @ _rotz(q[k])
            k += 1
    return T
