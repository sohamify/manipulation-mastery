"""
Capstone C2 — 2.5-D collision checks with a height map (YOUR CODE: TODO 4-6, capstone maths §6).
Test:  python3 -m pytest test_capstone.py -v -k "height or collides"
"""
import numpy as np


class HeightMap:
    """H[i, j] = highest cloud point in cell (i, j). Empty cells = `floor`.
    Then every cell takes the max of its 3 x 3 neighbourhood: obstacles grow by one cell, so a
    hole in the depth image next to an object can never hide that object."""

    def __init__(self, cloud, cell=0.004, floor=0.0, grow=True):
        from scipy.ndimage import maximum_filter
        self.cell = cell
        self.lo = cloud[:, :2].min(axis=0) - 2 * cell
        idx = np.floor((cloud[:, :2] - self.lo) / cell).astype(int)
        H = np.full(idx.max(axis=0) + 3, floor, dtype=float)
        np.maximum.at(H, (idx[:, 0], idx[:, 1]), cloud[:, 2])
        self.H = maximum_filter(H, size=3) if grow else H
        self.floor = floor

    def max_under(self, xy):
        idx = np.floor((xy - self.lo) / self.cell).astype(int)
        inside = (idx[:, 0] >= 0) & (idx[:, 1] >= 0) & (idx[:, 0] < self.H.shape[0]) & (idx[:, 1] < self.H.shape[1])
        out = np.full(len(xy), self.floor)
        out[inside] = self.H[idx[inside, 0], idx[inside, 1]]
        return out


def footprint_points(lo, hi, cell):
    """Grid of (x, y) points covering the rectangle [lo, hi] (grasp frame) at half-cell spacing."""
    xs = np.arange(lo[0], hi[0] + 1e-9, cell / 2)
    ys = np.arange(lo[1], hi[1] + 1e-9, cell / 2)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def collides(G, hm, gripper, width, clearance=0.002):
    assert np.allclose(G[:3, 2], [0, 0, -1], atol=1e-6), "height maps only check top-down grasps"
    R2, p = G[:2, :2], G[:3, 3]
    for lo, hi in gripper.boxes(width + 2 * gripper.margin):
        pts = footprint_points(lo, hi, hm.cell) @ R2.T + p[:2]
        if hm.max_under(pts).max() > p[2] - hi[2] + clearance:
            return True
    return False
