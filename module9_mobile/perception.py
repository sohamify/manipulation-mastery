"""
Module 4 lab — perception maths (Step 2, sections 1-8).
Fill in each TODO (the lab doc walks you through them). NumPy + SciPy only.
Run:  python3 -m pytest test_perception.py -v
"""
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

def project(P_opt, K):
    P = np.atleast_2d(P_opt)
    return np.column_stack([K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2],
                            K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]])

def backproject(depth, K, depth_scale=0.001):
    v, u = np.nonzero(depth)                      # only valid pixels: holes are 0
    Z = depth[v, u].astype(float) * depth_scale   # 16UC1 millimetres -> metres
    X = (u - K[0, 2]) * Z / K[0, 0]
    Y = (v - K[1, 2]) * Z / K[1, 1]
    return np.column_stack([X, Y, Z]), np.column_stack([v, u])

def transform_points(T, P):
    return P @ T[:3, :3].T + T[:3, 3]             # every row: R p + t

def crop_box(P, lo, hi):
    return np.all((P >= np.asarray(lo)) & (P <= np.asarray(hi)), axis=1)


def fit_plane(P):
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[-1]                                   # direction of LEAST spread = normal
    return n, -n @ c

def ransac_iterations(w, s=3, p=0.99):
    return int(np.ceil(np.log(1 - p) / np.log(1 - w ** s)))

def ransac_plane(P, threshold, iterations, rng=None, refine=3):
    rng = rng or np.random.default_rng()
    best = np.zeros(len(P), bool)
    for _ in range(iterations):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue                             # 3 points in a line: no plane
        n /= norm
        inl = np.abs((P - a) @ n) < threshold
        if inl.sum() > best.sum():
            best = inl
    inl = best
    n, d = fit_plane(P[inl])                     # least squares on the inliers ...
    inl = np.abs(P @ n + d) < threshold
    for _ in range(refine):                      # ... then REFINE: re-select, refit
        n, d = fit_plane(P[inl])
        inl = np.abs(P @ n + d) < threshold
    return n, d, inl


def pca(P):
    c = P.mean(axis=0)
    w, V = np.linalg.eigh(np.cov((P - c).T))     # eigh: for symmetric matrices, ascending
    order = np.argsort(w)[::-1]                  # largest spread first
    return c, w[order], V[:, order]

def min_area_rect(P2):
    hull = P2[ConvexHull(P2).vertices]           # only the outline matters
    best = None
    for i in range(len(hull)):                   # the best rectangle has one side ON a hull edge
        e = hull[(i + 1) % len(hull)] - hull[i]
        th = np.arctan2(e[1], e[0])
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]])
        q = hull @ R                             # coordinates along / across that edge
        lo, hi = q.min(axis=0), q.max(axis=0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, R @ ((lo + hi) / 2), hi - lo, th)
    _, centre, (a, b), th = best
    if b > a:
        a, b, th = b, a, th + np.pi / 2          # report the LONG side's direction
    return centre, (a, b), wrap_period(th, np.pi)

def fit_circle(P2):
    x, y = P2[:, 0], P2[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    return np.array([cx, cy]), float(np.sqrt(sol[2] + cx * cx + cy * cy))

def kabsch(P, Q):
    pb, qb = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - pb).T @ (Q - qb))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))   # never return a mirror image
    R = Vt.T @ D @ U.T
    return R, qb - R @ pb

def wrap_period(a, period):
    return (a + period / 2) % period - period / 2

def rotation_angle(R):
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))

def yaw_error(yaw_true, yaw_est, period):
    return abs(wrap_period(yaw_est - yaw_true, period))

def axis_error(a_true, a_est):
    a, b = np.asarray(a_true, float), np.asarray(a_est, float)
    return float(np.arccos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1)))

# ---- clustering (given) ---------------------------------------------------------------
def cluster(P, radius, min_points=20):
    """Connected components: points closer than `radius` belong to the same object."""
    tree = cKDTree(P)
    pairs = tree.query_pairs(radius, output_type="ndarray")
    parent = np.arange(len(P))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(len(P))])
    labels = np.full(len(P), -1)
    next_id = 0
    for r in np.unique(roots):
        idx = roots == r
        if idx.sum() >= min_points:
            labels[idx] = next_id
            next_id += 1
    return labels
