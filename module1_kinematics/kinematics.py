"""
Module 1 · Step 3 — Kinematics library: FK, Jacobian, DLS inverse kinematics.

Fill in the five TODO blocks. Everything marked "given" is plumbing.
Each TODO references the section of Step 2 (the maths) it implements.

Run:  python3 -m pytest test_kinematics.py -v
Order to work in: orientation_error -> fk_with_axes -> jacobian -> manipulability -> ik_dls
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from transforms import axis_angle_to_matrix, make_transform
from urdf_chain import Joint, load_chain


# ---------------------------------------------------------------------------
# Errors between poses
# ---------------------------------------------------------------------------
def vee(M: np.ndarray) -> np.ndarray:
    """(given) [M21 - M12, M02 - M20, M10 - M01] — the vector inside a skew part."""
    return np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])


def orientation_error(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """Rotation vector e = theta * u (in the BASE frame) that takes R_current to
    R_target, i.e.  axis_angle(e) @ R_current == R_target.      [Step 2, §5 and §9a]

    1. R = R_target @ R_current.T
    2. theta = arccos((trace(R) - 1) / 2)   <- np.clip the argument to [-1, 1]!
    3. three cases:
       - theta ~ 0  (< 1e-7):  return 0.5 * vee(R)        (sin(theta) ~ theta)
       - theta ~ pi (pi - theta < 1e-4): sin(theta) ~ 0, so the vee formula fails.
             Near pi, R ~ 2 u u^T - I, so B = (R + I) / 2 ~ u u^T.
             Take column i of B with the largest diagonal entry: u = B[:, i] / sqrt(B[i, i])
             return theta * u
       - otherwise: return theta / (2 sin(theta)) * vee(R)
    """
    # TODO
    raise NotImplementedError


def pose_error(T_target: np.ndarray, T_current: np.ndarray) -> np.ndarray:
    """(given) 6-vector [position error ; orientation error], both in the base frame."""
    return np.concatenate([
        T_target[:3, 3] - T_current[:3, 3],
        orientation_error(T_target[:3, :3], T_current[:3, :3]),
    ])


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    iterations: int   # total over all restarts
    restarts: int     # 0 = solved from the first seed
    pos_err: float    # metres
    rot_err: float    # radians
    time_s: float


# ---------------------------------------------------------------------------
# The kinematic chain
# ---------------------------------------------------------------------------
class KinematicChain:
    def __init__(self, joints: list[Joint]):
        self.joints = joints                                   # includes fixed joints
        self.active = [j for j in joints if j.type != "fixed"]
        self.n = len(self.active)
        self.joint_names = [j.name for j in self.active]
        self.lower = np.array([j.lower for j in self.active])
        self.upper = np.array([j.upper for j in self.active])

    @classmethod
    def from_urdf(cls, urdf, base: str, tip: str) -> "KinematicChain":
        return cls(load_chain(urdf, base, tip))

    # -- forward kinematics -------------------------------------------------
    def fk_with_axes(self, q):
        """Walk the chain once and return
             T_tip : 4x4 pose of the tip in the base frame
             P     : (n, 3) position of each ACTIVE joint, in the base frame
             Z     : (n, 3) unit axis of each ACTIVE joint, in the base frame
        [Step 2, §7b:  T = prod( T_origin_i @ Rot(axis_i, q_i) )]

        Pseudocode:
            T = I4; k = 0
            for each joint j in self.joints (fixed ones too):
                T = T @ j.T_origin
                if j is not fixed:
                    record P[k] = T[:3, 3]  and  Z[k] = T[:3, :3] @ j.axis
                    (record BEFORE applying the rotation — why doesn't it matter? think!)
                    T = T @ make_transform(axis_angle_to_matrix(j.axis, q[k]), [0, 0, 0])
                    k += 1
        """
        # TODO
        raise NotImplementedError

    def fk(self, q) -> np.ndarray:
        """(given)"""
        return self.fk_with_axes(q)[0]

    # -- Jacobian -------------------------------------------------------------
    def jacobian(self, q) -> np.ndarray:
        """6 x n geometric Jacobian in the base frame.           [Step 2, §8b]
        Column i:  top    = z_i x (p_tip - p_i)
                   bottom = z_i
        """
        # TODO
        raise NotImplementedError

    def numerical_jacobian(self, q, h: float = 1e-6) -> np.ndarray:
        """(given) Finite-difference Jacobian, used only to TEST your jacobian().
        Column i = pose_error(FK(q + h e_i), FK(q)) / h"""
        q = np.asarray(q, float)
        T0 = self.fk(q)
        J = np.zeros((6, self.n))
        for i in range(self.n):
            dq = np.zeros(self.n)
            dq[i] = h
            J[:, i] = pose_error(self.fk(q + dq), T0) / h
        return J

    def manipulability(self, q) -> float:
        """Yoshikawa manipulability  w = sqrt(det(J J^T)).       [Step 2, §8c]
        Guard against tiny negative determinants from round-off (use max(det, 0))."""
        # TODO
        raise NotImplementedError

    # -- inverse kinematics ---------------------------------------------------
    def ik_dls(self, T_target, q0, max_iters=200, lam=0.05,
               pos_tol=1e-4, rot_tol=1e-3, max_step=0.2):
        """Damped-least-squares IK from ONE seed.                [Step 2, §9b]
        Returns (q, success: bool, iterations: int).

            q = clip(q0, lower, upper)
            for it in range(max_iters):
                e = pose_error(T_target, FK(q))
                if |e[:3]| < pos_tol and |e[3:]| < rot_tol: return q, True, it
                J  = jacobian(q)
                dq = J^T (J J^T + lam^2 I6)^-1 e      <- use np.linalg.solve, never inv
                if |dq| > max_step: scale dq down to length max_step
                q  = clip(q + dq, lower, upper)
            return q, False, max_iters
        """
        # TODO
        raise NotImplementedError

    def random_q(self, rng, span: float = np.pi) -> np.ndarray:
        """(given) Random configuration inside the limits, each joint within ±span."""
        lo = np.maximum(self.lower, -span)
        hi = np.minimum(self.upper, span)
        return rng.uniform(lo, hi)

    def ik(self, T_target, q_seed, rng=None, restarts: int = 10, **kw) -> IKResult:
        """(given) ik_dls from q_seed; if it fails, retry from random seeds."""
        rng = rng or np.random.default_rng()
        t0 = time.perf_counter()
        seed, total = np.asarray(q_seed, float), 0
        for r in range(restarts + 1):
            q, ok, it = self.ik_dls(T_target, seed, **kw)
            total += it
            if ok:
                break
            seed = self.random_q(rng)
        e = pose_error(T_target, self.fk(q))
        return IKResult(q, ok, total, r, float(np.linalg.norm(e[:3])),
                        float(np.linalg.norm(e[3:])), time.perf_counter() - t0)
