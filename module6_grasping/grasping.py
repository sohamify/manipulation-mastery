"""
Module 6 lab — grasp generation, checking and ranking (YOUR CODE: TODO 1-8).

Frames (maths §1): a grasp G is the TCP pose, z = approach (into the object),
x = closing direction, y = z x x. Top-down: z = (0, 0, -1), x = (cos phi, sin phi, 0).
Run the tests after each TODO:   python3 -m pytest test_grasping.py -v
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


# ---- given: data types and helpers ------------------------------------------------
@dataclass
class Gripper:
    """A parallel-jaw gripper as boxes in the GRASP frame (z = approach, x = closing).
    Sizes are close to a Robotiq 2F-85 on a short coupling."""
    open_max: float = 0.085      # widest opening (m)
    margin: float = 0.005        # extra opening per side before closing
    finger_t: float = 0.010      # finger thickness (along x)
    finger_b: float = 0.020      # finger width (along y)
    finger_L: float = 0.045      # finger length (along z)
    palm_h: float = 0.050        # palm height
    palm_b: float = 0.030
    body_r: float = 0.0375       # coupling + motor, as a box of half-size body_r
    d_tcp: float = 0.150         # tool0 -> TCP (fingertip centre)

    def boxes(self, w_open):
        """[(lo, hi), ...] axis-aligned boxes in the grasp frame for an opening w_open."""
        h, t, b, L = w_open / 2, self.finger_t, self.finger_b / 2, self.finger_L
        wp = self.open_max / 2 + t
        return [
            (np.array([h, -b, -L]), np.array([h + t, b, 0.0])),                       # finger +x
            (np.array([-h - t, -b, -L]), np.array([-h, b, 0.0])),                     # finger -x
            (np.array([-wp, -self.palm_b / 2, -L - self.palm_h]), np.array([wp, self.palm_b / 2, -L])),
            (np.array([-self.body_r, -self.body_r, -self.d_tcp]),
             np.array([self.body_r, self.body_r, -L - self.palm_h])),
        ]


@dataclass
class Grasp:
    G: np.ndarray               # 4x4 TCP pose in base_link
    width: float                # contact-to-contact distance (m)
    phi: float                  # closing yaw (rad)
    align: float = 1.0          # min(-l.n1, l.n2): 1 = perfectly antipodal
    source: str = ""            # "box", "cylinder", "sampled"
    score: float = 0.0
    parts: dict = field(default_factory=dict)


def wrap(a):
    """Angle to (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(a), 2 * np.pi)


def silhouette(P, cell=0.002, sigma=1.5):
    """Top-down outline of an object's points P (N, 3): (xy (M, 2), outward normals (M, 2)).
    Rasterise -> close small gaps -> fill holes -> boundary pixels; the normal is minus the
    gradient of a smoothed mask (it points from inside to outside)."""
    xy = P[:, :2]
    lo = xy.min(axis=0) - 6 * cell
    idx = np.floor((xy - lo) / cell).astype(int)
    shape = idx.max(axis=0) + 7
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1]] = True
    occ = ndimage.binary_closing(occ, iterations=2)
    occ = ndimage.binary_fill_holes(occ)
    edge = occ & ~ndimage.binary_erosion(occ)
    sm = ndimage.gaussian_filter(occ.astype(float), sigma)
    gx, gy = np.gradient(sm)
    ii, jj = np.nonzero(edge)
    n = -np.stack([gx[ii, jj], gy[ii, jj]], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return lo + (np.stack([ii, jj], axis=1) + 0.5) * cell, n


def dedupe(grasps, d_pos=0.005, d_ang=np.radians(10)):
    """Keep the best-aligned grasp among near-duplicates (within d_pos and d_ang)."""
    kept = []
    for g in sorted(grasps, key=lambda g: -g.align):
        if all(np.linalg.norm(g.G[:3, 3] - k.G[:3, 3]) > d_pos or abs(wrap(g.phi - k.phi)) > d_ang
               for k in kept):
            kept.append(g)
    return kept


# ---- TODO 1 (§1) --------------------------------------------------------------------
def grasp_frame(p, phi):
    x = np.array([np.cos(phi), np.sin(phi), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    G = np.eye(4)
    G[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    G[:3, 3] = p
    return G



# ---- TODO 2 (§2, §3) ------------------------------------------------------------------
def box_grasps(x, y, top, yaw, size, gripper, d_max=0.02, h_clear=0.01):
    L, W, H = size
    d = min(d_max, H - h_clear)
    out = []
    for axis_yaw, w in ((yaw + np.pi / 2, W), (yaw, L)):          # across short side, long side
        if w + 2 * gripper.margin > gripper.open_max:
            continue
        for phi in (axis_yaw, axis_yaw + np.pi):
            phi = float(wrap(phi))
            out.append(Grasp(grasp_frame((x, y, top - d), phi), w, phi, 1.0, "box"))
    return out


def cylinder_grasps(x, y, top, r, h, gripper, n=24, d_max=0.02, h_clear=0.01):
    if 2 * r + 2 * gripper.margin > gripper.open_max:
        return []
    d = min(d_max, h - h_clear)
    return [Grasp(grasp_frame((x, y, top - d), float(wrap(phi))), 2 * r, float(wrap(phi)), 1.0, "cylinder")
            for phi in np.arange(n) * 2 * np.pi / n]



# ---- TODO 3 (§5) ----------------------------------------------------------------------
def antipodal(l, n1, n2, mu):
    ca = np.cos(np.arctan(mu))
    a1 = -np.sum(l * n1, axis=-1)          # finger 1 pushes along +l, into -n1
    a2 = np.sum(l * n2, axis=-1)           # finger 2 pushes along -l, into -n2
    return (a1 >= ca) & (a2 >= ca), np.minimum(a1, a2)


def sample_antipodal(xy, normals, top, gripper, mu=0.5, w_min=0.01, depth=0.02, cell=0.002):
    d = xy[None, :, :] - xy[:, None, :]                  # d[i, j] = b_j - b_i
    w = np.linalg.norm(d, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        l = d / w[..., None]                               # NaN on the diagonal: fails the test
    ok, align = antipodal(l, normals[:, None, :], normals[None, :, :], mu)
    ok &= (w >= w_min) & (w + 2 * gripper.margin <= gripper.open_max)
    out = []
    for i, j in zip(*np.nonzero(ok)):
        c = (xy[i] + xy[j]) / 2
        phi = float(np.arctan2(l[i, j, 1], l[i, j, 0]))
        out.append(Grasp(grasp_frame((c[0], c[1], top - depth), phi), float(w[i, j]) + cell, phi,
                         float(align[i, j]), "sampled"))
    return dedupe(out)



# ---- TODO 5 (§9) ----------------------------------------------------------------------
def collision_count(G, cloud, gripper, width):
    R, p = G[:3, :3], G[:3, 3]
    near = cloud[np.linalg.norm(cloud - p, axis=1) < 0.25]
    q = (near - p) @ R                                    # R^T (q - p), row by row
    n = 0
    for lo, hi in gripper.boxes(width + 2 * gripper.margin):
        n += int(np.all((q >= lo) & (q <= hi), axis=1).sum())
    return n


def score(g, centroid_xy, phi_ref, mu=0.5, w_ideal=0.045, d_max=0.05,
          weights=(0.35, 0.30, 0.15, 0.20)):
    ca = np.cos(np.arctan(mu))
    s_align = float(np.clip((g.align - ca) / (1 - ca), 0, 1))
    m, l = g.G[:2, 3], g.G[:2, 0]
    v = centroid_xy - m
    d_com = float(np.linalg.norm(v - (v @ l) * l))
    s_com = float(np.clip(1 - d_com / d_max, 0, 1))
    s_width = float(np.clip(1 - abs(g.width - w_ideal) / w_ideal, 0, 1))
    s_wrist = float(1 - abs(wrap(g.phi - phi_ref)) / np.pi)
    parts = dict(align=s_align, com=s_com, width=s_width, wrist=s_wrist, d_com_mm=1000 * d_com)
    return float(np.dot(weights, [s_align, s_com, s_width, s_wrist])), parts



# ---- TODO 7 (§11) ---------------------------------------------------------------------
def suction_check(disk, n_expected, sigma, max_tilt_deg=20.0, min_coverage=0.9, flat_k=1.5):
    res = dict(ok=False, n=len(disk), coverage=len(disk) / n_expected, rms_mm=np.inf, tilt_deg=90.0)
    if len(disk) < 10:
        return res
    c = disk.mean(axis=0)
    _, _, Vt = np.linalg.svd(disk - c)
    n = Vt[2] * np.sign(Vt[2, 2])                  # plane normal, pointing up
    rms = float(np.sqrt(np.mean(((disk - c) @ n) ** 2)))
    tilt = float(np.degrees(np.arccos(min(1.0, abs(n[2])))))
    res.update(rms_mm=1000 * rms, tilt_deg=tilt,
               ok=bool(res["coverage"] >= min_coverage and rms <= flat_k * sigma and tilt <= max_tilt_deg))
    return res

def tool0_targets(G, d_tcp, h=0.10):
    def back(T, dz):
        B = np.eye(4)
        B[2, 3] = -dz
        return T @ B                    # right-multiply: move along T's OWN z
    return back(G, d_tcp), back(G, d_tcp + h)