"""
Module 9 lab — the wrist camera: its mount, the look pose, and eye-in-hand calibration data (complete).

    X = T_tool0_cam  (unknown to the robot; the TRUE one has a hidden mounting error, as in Module 5)
    Y = T_base_marker (a calibration marker lying on the table, also unknown)
    loop: B_i X C_i = Y   with B_i = FK(q_i), C_i = marker seen by the camera   (maths §4)
"""
import numpy as np

from calib_sim import axis_angle, inv
from kinematics import KinematicChain

FX, CX, CY, W, H = 525.0, 319.5, 239.5, 640, 480
LOOK_Z = 0.60                    # tool0 height at the look pose
CAM_OFFSET = 0.07                # camera sits 7 cm along tool0's x, beside the gripper

X_NOMINAL = np.eye(4)            # camera optical frame in tool0: z along tool z (down), image x along -tool y
X_NOMINAL[:3, :3] = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
X_NOMINAL[:3, 3] = (CAM_OFFSET, 0.0, 0.0)

READY = np.array([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
_ur = None


def arm():
    global _ur
    if _ur is None:
        _ur = KinematicChain.from_urdf("ur5e_kinematic.urdf", "base_link", "tool0")
    return _ur


def true_mount(seed=0, trans_mm=4.0, rot_deg=1.5):
    """The real camera mount: nominal + an unknown error (exact size, random direction)."""
    rng = np.random.default_rng(3000 + seed)
    d = rng.normal(size=3)
    P = np.eye(4)
    P[:3, :3] = axis_angle(rng.normal(size=3), np.radians(rot_deg))
    P[:3, 3] = trans_mm / 1000 * d / np.linalg.norm(d)
    return X_NOMINAL @ P


def look_pose(tote_xy):
    """tool0 pose that puts the camera straight above the tote centre, looking down (arm frame)."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = (tote_xy[0] - CAM_OFFSET, tote_xy[1], LOOK_Z)
    return T


def marker_pose(xy=(0.45, 0.0)):
    """A flat marker on the table, facing up."""
    Y = np.eye(4)
    Y[:3, 3] = (xy[0], xy[1], 0.0)
    return Y


def visible(T_cam_marker):
    p = T_cam_marker[:3, 3]
    if not 0.2 < p[2] < 1.0:
        return False
    u, v = FX * p[0] / p[2] + CX, FX * p[1] / p[2] + CY
    return 40 < u < W - 40 and 40 < v < H - 40 and -T_cam_marker[2, 2] > np.cos(np.radians(55))


def calibration_poses(n, X_true, Y, rng, centre=None, tilt_deg=25.0, max_tries=4000):
    """Tool poses around a look pose above the marker, tilted up to tilt_deg about random axes and
    turned about the camera axis, kept only if IK succeeds and the marker is in view."""
    centre = look_pose(Y[:2, 3] + np.array([0.0, 0.0])) if centre is None else centre
    ur, out = arm(), []
    for _ in range(max_tries):
        T = centre.copy()
        T[:3, 3] += rng.uniform(-0.08, 0.08, 3) * np.array([1, 1, 0.6])
        R_tilt = axis_angle(rng.normal(size=3), np.radians(rng.uniform(5, tilt_deg)))
        T[:3, :3] = T[:3, :3] @ R_tilt @ axis_angle([0, 0, 1], rng.uniform(-1.2, 1.2))
        if not visible(inv(T @ X_true) @ Y):
            continue
        r = ur.ik(T, READY, rng=rng, restarts=2)
        if r.success:
            out.append(r.q)
            if len(out) == n:
                break
    return np.array(out)


def measure(qs, X_true, Y, rng, sigma_mm=1.0, sigma_deg=0.2):
    """B_i = FK(q_i); C_i = (B_i X)^-1 Y + noise (1 mm across, 2 mm deep, 0.2 deg)."""
    ur = arm()
    Bs, Cs = [], []
    for q in qs:
        B = ur.fk(q)
        C = inv(B @ X_true) @ Y
        C[:3, :3] = C[:3, :3] @ axis_angle(rng.normal(size=3), np.radians(rng.normal(0, sigma_deg)))
        C[:3, 3] += rng.normal(0, 1, 3) * np.array([1, 1, 2]) * sigma_mm / 1000
        Bs.append(B)
        Cs.append(C)
    return Bs, Cs
