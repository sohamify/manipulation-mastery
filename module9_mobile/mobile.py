"""Module 9 lab — mobile.py: the mobile-manipulation maths in code (TODO 1-6, maths §1-§4, §6, §7)."""
import numpy as np

from handeye import inv
from perception import min_area_rect


# ---- TODO 1 (§1) ------------------------------------------------------------------------------
def se2(x, y, th):
    """Planar pose -> 4x4 (rotation about z only)."""
    c, s = np.cos(th), np.sin(th)
    return np.array([
        [c, -s, 0.0, x],
        [s,  c, 0.0, y],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def in_arm_frame(T_map_base, T_base_arm, T_map_item):
    """T_arm_item = (T_map_base T_base_arm)^-1 T_map_item  (§1)."""
    T_map_arm = T_map_base @ T_base_arm
    return inv(T_map_arm) @ T_map_item


# ---- TODO 2 (§2) ------------------------------------------------------------------------------
def tool_error_cov(p_xy, sx, sy, sth):
    """2x2 covariance of a point p (base frame) for base errors with std (sx, sy, sth):
    J = [[1, 0, -p_y], [0, 1, p_x]],  Sigma_p = J diag(sx^2, sy^2, sth^2) J^T."""
    px, py = p_xy
    J = np.array([[1.0, 0.0, -py],
                  [0.0, 1.0,  px]])
    D = np.diag([sx * sx, sy * sy, sth * sth])
    return J @ D @ J.T


# ---- TODO 3 (§4) ------------------------------------------------------------------------------
def eye_in_hand_pairs(Bs, Cs):
    """Motion pairs for a camera ON the tool: B_i X C_i = Y  ->  A = B_i^-1 B_j,  B = C_i C_j^-1."""
    pairs = []
    for i in range(len(Bs) - 1):
        for j in range(i + 1, len(Bs)):
            A = inv(Bs[i]) @ Bs[j]
            B = Cs[i] @ inv(Cs[j])
            pairs.append((A, B))
    return pairs


# ---- TODO 4 (§6) ------------------------------------------------------------------------------
def dock_control(pose, goal, k_rho=0.3, k_alpha=0.8, k_beta=-0.15, v_max=0.2, w_max=0.8):
    """Polar-coordinate docking law for a differential-drive base (§6).
    pose, goal: (x, y, theta). Returns (v, omega). Drives forward to the goal, arriving with the
    goal's heading. rho = distance; alpha = angle to the goal relative to the heading;
    beta = goal heading - heading - alpha (all wrapped to (-pi, pi])."""
    x, y, th = pose
    gx, gy, gth = goal
    dx, dy = gx - x, gy - y
    rho = float(np.hypot(dx, dy))
    alpha = _wrap(np.arctan2(dy, dx) - th)
    beta = _wrap(gth - th - alpha)

    # Polar-coordinate control (Siegwart, "Introduction to Autonomous Mobile Robots" §6):
    # v drives the range to zero, omega turns the heading and zeroes the final heading error.
    v = k_rho * rho * np.cos(alpha)
    omega = k_alpha * alpha + k_beta * beta

    # If the goal is behind us (|alpha| > pi/2), reverse instead of spinning:
    if abs(alpha) > np.pi / 2:
        v = -k_rho * rho * np.cos(alpha)

    v = float(np.clip(v, -v_max, v_max))
    omega = float(np.clip(omega, -w_max, w_max))
    return v, omega


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---- TODO 5 (§7) ------------------------------------------------------------------------------
def com_x(masses, xs):
    """Combined centre of mass along x."""
    m = np.asarray(masses, dtype=float)
    x = np.asarray(xs, dtype=float)
    total = m.sum()
    if total == 0.0:
        raise ValueError("total mass is zero")
    return float((m * x).sum() / total)


def max_decel(x_com, x_support, h_com, g=9.81):
    """Largest braking deceleration before tipping over the front support at x_support:
    the ZMP x_com + h a / g must stay behind it  ->  a = g (x_support - x_com) / h.
    (Braking pushes the ZMP FORWARD, towards the front support.) <= 0 means it already tips."""
    if h_com <= 0.0:
        raise ValueError("h_com must be positive")
    return float(g * (x_support - x_com) / h_com)


# ---- TODO 6 (§3) ------------------------------------------------------------------------------
def estimate_tote(points, rim_z=0.13, nominal_yaw=0.0):
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError("points must be (N, 3+)")
    rim = pts[pts[:, 2] > rim_z][:, :2]
    if len(rim) < 3:
        return None                                  # no rim in view: the caller must look again

    (cx, cy), (w, h), ang = min_area_rect(rim)

    # A rectangle's yaw is ambiguous modulo pi/2 (square) or pi (general).
    # Pick the candidate whose wrapped distance to nominal_yaw is smallest,
    # then wrap the chosen yaw into (-pi, pi].
    candidates = [ang + k * np.pi / 2 for k in range(4)]
    yaw = min(candidates, key=lambda a: abs(_wrap(a - nominal_yaw)))
    yaw = _wrap(yaw)
    return float(cx), float(cy), float(yaw)

def _wrap_half(a):
    """To (-pi/2, pi/2]: a rectangle looks the same turned by pi."""
    return (a + np.pi / 2) % np.pi - np.pi / 2