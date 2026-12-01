"""
Module 5 lab — hand-eye calibration solvers (YOUR CODE).

Conventions (maths §1):  X = camera pose in base_link (eye-to-hand: what we want)
                         Y = marker pose in tool0     (fixed, roughly known from CAD)
                         B_i = tool0 in base_link     (FK / TF, for pose i)
                         C_i = marker in camera       (the detector, for pose i)
                         loop:  X C_i = B_i Y
All poses are 4x4 numpy arrays. Run the tests after each function:
    python3 -m pytest test_handeye.py -v
"""
import numpy as np


# ---- given helpers ---------------------------------------------------------------
def inv(T):
    """Inverse of a rigid transform: [R t]^-1 = [R^T  -R^T t]."""
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def angle_deg(R):
    """Rotation angle of R in degrees (maths §2: trace(R) = 1 + 2 cos theta)."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def pose_error(T_true, T_est):
    """(translation error in mm, rotation error in deg) between two poses."""
    return (1000 * float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])),
            angle_deg(T_true[:3, :3].T @ T_est[:3, :3]))


def axxb_conditioning(pairs):
    """Singular values of the stacked (R_A - I) blocks (maths §5). Smallest ~0 -> degenerate."""
    M = np.vstack([A[:3, :3] - np.eye(3) for A, _ in pairs])
    return np.linalg.svd(M, compute_uv=False)


# ---- TODO 1: log map (maths §3) ---------------------------------------------------
def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        return th * B[:, i] / np.sqrt(B[i, i])
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th * w / (2 * np.sin(th))


# ---- TODO 2: Kabsch (maths §4, Module 4) ----------------------------------------
def kabsch(P, Q, centre=True):
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    pb = P.mean(axis=0) if centre else np.zeros(3)
    qb = Q.mean(axis=0) if centre else np.zeros(3)
    U, _, Vt = np.linalg.svd((P - pb).T @ (Q - qb))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, qb - R @ pb


def calibrate_points(Bs, Cs, Y):
    p_base = np.array([(B @ Y)[:3, 3] for B in Bs])     # marker centre via FK + CAD
    p_cam = np.array([C[:3, 3] for C in Cs])            # the same centre, seen by the camera
    R, t = kabsch(p_cam, p_base)                         # p_base = R p_cam + t  ->  that IS X
    return make_T(R, t)

# ---- TODO 4: motions (maths §2) ------------------------------------------------
def motion_pairs(Bs, Cs):
    pairs = []
    for i in range(len(Bs)):
        for j in range(i + 1, len(Bs)):
            pairs.append((Bs[j] @ inv(Bs[i]), Cs[j] @ inv(Cs[i])))
    return pairs


def angle_consistent(pairs, tol_deg=1.0, min_deg=0.0):
    out = []
    for A, B in pairs:
        a, b = angle_deg(A[:3, :3]), angle_deg(B[:3, :3])
        out.append(abs(a - b) < tol_deg and min(a, b) > min_deg)
    return np.array(out)


# ---- TODO 5: AX = XB (maths §3-4) ----------------------------------------------
def calibrate_axxb(pairs):
    a = np.array([rotvec(A[:3, :3]) for A, _ in pairs])     # robot motion axes (base frame)
    b = np.array([rotvec(B[:3, :3]) for _, B in pairs])     # seen motion axes (camera frame)
    R, _ = kabsch(b, a, centre=False)                        # a_k = R_X b_k
    M = np.vstack([A[:3, :3] - np.eye(3) for A, _ in pairs])
    rhs = np.concatenate([R @ B[:3, 3] - A[:3, 3] for A, B in pairs])
    t, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    return make_T(R, t)


# ---- TODO 6: the other unknown and validation (maths §7, §9) --------------------
def solve_marker(X, Bs, Cs):
    Ys = [inv(B) @ X @ C for B, C in zip(Bs, Cs)]              # Y_i from the loop
    U, _, Vt = np.linalg.svd(sum(Y[:3, :3] for Y in Ys))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return make_T(R, np.mean([Y[:3, 3] for Y in Ys], axis=0))


def residuals_mm(X, Y, Bs, Cs):
    return np.array([1000 * np.linalg.norm((X @ C)[:3, 3] - (B @ Y)[:3, 3])
                     for B, C in zip(Bs, Cs)])
