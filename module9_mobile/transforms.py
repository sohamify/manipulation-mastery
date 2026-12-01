"""
Module 1 · Lesson 1 — Rigid-body transforms from scratch.

Fill in every TODO. Do NOT use scipy or tf_transformations here:
the point is to build these yourself. Only NumPy.

Run the tests with:   python3 -m pytest test_transforms.py -v
Goal: all tests green.
"""
import numpy as np


# ---------------------------------------------------------------------------
# 1. Elementary rotations (angles in radians, right-hand rule)
# ---------------------------------------------------------------------------
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]])

def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]])   # minus sign bottom-left: y turns z toward x

def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])


# ---------------------------------------------------------------------------
# 2. URDF roll-pitch-yaw
#    URDF <origin rpy="r p y"/> means: rotate about the FIXED x by r,
#    then the FIXED y by p, then the FIXED z by y.
#    Fixed-axis rotations compose right-to-left:  R = Rz(y) @ Ry(p) @ Rx(r)
# ---------------------------------------------------------------------------
def rpy_to_matrix(roll, pitch, yaw):
    # fixed axes: roll first, yaw last -> read right to left
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def matrix_to_rpy(R):
    """
    Inverse of rpy_to_matrix. Assume pitch is strictly inside (-pi/2, pi/2).

    Derivation — write out R = Rz(y) Ry(p) Rx(r) symbolically:

        R = | cy*cp   cy*sp*sr - sy*cr   cy*sp*cr + sy*sr |
            | sy*cp   sy*sp*sr + cy*cr   sy*sp*cr - cy*sr |
            | -sp     cp*sr              cp*cr            |

    So:
        pitch = atan2(-R[2,0], hypot(R[2,1], R[2,2]))   # = atan2(sin p, cos p)
        roll  = atan2(R[2,1], R[2,2])                   # = atan2(sr*cp, cr*cp)
        yaw   = atan2(R[1,0], R[0,0])                   # = atan2(sy*cp, cy*cp)
    """
    # pitch = asin(-R[2, 0]), but atan2 is safer & handles cp=0 gracefully
    pitch = np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2]))
    # roll and yaw share a factor of cos(pitch), so the ratio is clean
    roll  = np.arctan2(R[2, 1], R[2, 2])
    yaw   = np.arctan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


# ---------------------------------------------------------------------------
# 3. Axis-angle (Rodrigues' formula) — this is what a revolute joint does:
#    rotate by the joint angle about the joint's <axis xyz="..."/>.
#    R = I + sin(t) K + (1 - cos(t)) K @ K,  K = skew(unit axis)
# ---------------------------------------------------------------------------
def skew(v):
    """3x3 skew-symmetric matrix such that skew(v) @ w == np.cross(v, w)."""
    x, y, z = v
    return np.array([[ 0, -z,  y],
                     [ z,  0, -x],
                     [-y,  x,  0]])


def axis_angle_to_matrix(axis, angle):
    """Axis need not be unit length — normalise it first."""
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)                # MUST be a unit vector
    K = skew(u)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


# ---------------------------------------------------------------------------
# 4. Homogeneous transforms (4x4)
#    T_a_b maps coordinates expressed in frame b into frame a:
#        p_a = T_a_b @ [p_b, 1]
#    Chaining:  T_a_c = T_a_b @ T_b_c   (inner letters cancel)
# ---------------------------------------------------------------------------
def make_transform(R, p):
    """Build a 4x4 from a 3x3 rotation and a 3-vector translation."""
    T = np.eye(4)                            # bottom row is already [0 0 0 1]
    T[:3, :3] = R
    T[:3, 3]  = p
    return T


def invert_transform(T):
    """Closed-form inverse. Do NOT call np.linalg.inv.
    Hint: inverse of [R p; 0 1] is [R^T  -R^T p; 0 1]."""
    R, p = T[:3, :3], T[:3, 3]
    return make_transform(R.T, -R.T @ p)     # not -p !


def transform_point(T, p):
    """Apply a 4x4 transform to a 3D point, return a 3-vector."""
    return (T @ np.append(p, 1.0))[:3]       # add the 1, multiply, drop it


def urdf_origin_to_transform(xyz, rpy):
    """A URDF <origin xyz=... rpy=...> as a 4x4. One line using the above."""
    return make_transform(rpy_to_matrix(*rpy), xyz)


# ---------------------------------------------------------------------------
# 5. Sanity check helper (already done for you)
# ---------------------------------------------------------------------------
def is_rotation_matrix(R, tol=1e-9):
    return (
        R.shape == (3, 3)
        and np.allclose(R.T @ R, np.eye(3), atol=tol)
        and abs(np.linalg.det(R) - 1.0) < tol
    )