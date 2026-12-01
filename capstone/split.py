"""
Capstone C3 — splitting touching items (YOUR CODE: TODO 1-3, capstone maths §5).
Test:  python3 -m pytest test_capstone.py -v -k "count or kmeans or fit_item"
Check: python3 check_split.py   and   python3 check_split.py --tote
"""
import numpy as np
from matplotlib.colors import rgb_to_hsv

from detect import TOP_BAND, Detection, detect
from perception import fit_circle, min_area_rect, pca
from scene_sim import CATALOG, FX

MIN_GROUP = 150            # fewer same-colour points than this: a sliver, not an item
TOL_COUNT = 0.25           # |r - n| must be below this to trust the count
TOL_SIZE = 0.008           # fitted box sides within 8 mm of the catalogue
TOL_RADIUS = 0.005


# ---- given ---------------------------------------------------------------------------------
def point_classes(colours):
    """Per-point colour class (the same thresholds as detect.classify, point by point)."""
    hsv = rgb_to_hsv(colours.astype(float) / 255.0)
    h, s = hsv[:, 0], hsv[:, 1]
    out = np.full(len(colours), "", dtype=object)
    out[(s >= 0.35) & ((h < 0.05) | (h > 0.95))] = "red_box"
    out[(s >= 0.35) & (h > 0.55) & (h < 0.72)] = "blue_cylinder"
    return out


def top_area(cls):
    spec = CATALOG[cls]
    if spec["shape"] == "box":
        return spec["size"][0] * spec["size"][1]
    return np.pi * spec["radius"] ** 2


# ---- TODO 1: how many items? ----------------------------------------------------------------
def count_items(n_top, cam_z, top_z, cls):
    pixel = ((cam_z - top_z) / FX) ** 2
    r = n_top * pixel / top_area(cls)
    n = int(round(r))
    if n < 1 or abs(r - n) >= TOL_COUNT:
        return 0, r
    return n, r


def kmeans(xy, k, iters=20):
    c, _, V = pca(xy)
    s = (xy - c) @ V[:, 0]
    order = np.argsort(s)
    centres = np.array([xy[order[int(round(q * (len(xy) - 1)))]] for q in np.linspace(0, 1, k)])
    labels = np.zeros(len(xy), int)
    for it in range(iters):
        d = np.linalg.norm(xy[:, None, :] - centres[None, :, :], axis=2)
        new = np.argmin(d, axis=1)
        if it > 0 and np.array_equal(new, labels):
            break
        labels = new
        centres = np.array([xy[labels == j].mean(axis=0) if np.any(labels == j) else centres[j]
                            for j in range(k)])
    return labels, centres


def fit_item(cls, top_xy, n_expected):
    spec = CATALOG[cls]
    ratio = len(top_xy) / n_expected
    if spec["shape"] == "box":
        centre, size, yaw = min_area_rect(top_xy)
        L, W = spec["size"][:2]
        a, b = sorted(size, reverse=True)
        ok = abs(a - L) < TOL_SIZE and abs(b - W) < TOL_SIZE and 0.8 < ratio < 1.2
        return ok, centre, float(yaw), tuple(float(v) for v in size)
    centre, r = fit_circle(top_xy)
    r = r * np.sqrt(2)          # a least-squares circle through a FILLED disk returns R / sqrt(2)
    return abs(r - spec["radius"]) < TOL_RADIUS and 0.8 < ratio < 1.2, centre, 0.0, (2 * r, 2 * r)


# ---- given: the splitter -------------------------------------------------------------------------
def _height(cls):
    spec = CATALOG[cls]
    return spec["size"][2] if spec["shape"] == "box" else spec["height"]


def split_blob(P, colours, cam_z):
    """Explain one blob as catalogue items, colour by colour.
    Returns [(Detection, points)]: validated items (flag "split") and, for a colour group that
    could not be explained, one residual detection flagged "merged?" (never a guessed pose)."""
    pc = point_classes(colours)
    found = []
    for cls in ("red_box", "blue_cylinder"):
        G = P[pc == cls]
        if len(G) < MIN_GROUP:
            continue
        top = G[G[:, 2] > np.percentile(G[:, 2], 95) - TOP_BAND]
        top_z = float(np.median(top[:, 2]))
        n, r = count_items(len(top), cam_z, top_z, cls)
        items = []
        if n >= 1:
            n_exp = top_area(cls) / ((cam_z - top_z) / FX) ** 2
            labels = np.zeros(len(top), int) if n == 1 else kmeans(top[:, :2], n)[0]
            cent = np.array([top[labels == j, :2].mean(axis=0) for j in range(n)])
            owner = np.argmin(np.linalg.norm(G[:, None, :2] - cent[None], axis=2), axis=1)
            for j in range(n):
                ok, centre, yaw, size = fit_item(cls, top[labels == j, :2], n_exp)
                if not ok:
                    items = None
                    break
                pts = G[owner == j]
                items.append((Detection(cls, float(centre[0]), float(centre[1]), top_z - _height(cls) / 2,
                                        yaw, int(len(pts)), size, "split"), pts))
        if items:
            found += items
        else:                                          # could not explain this colour: say so
            c = top[:, :2].mean(axis=0)
            found.append((Detection(cls, float(c[0]), float(c[1]), top_z - _height(cls) / 2, 0.0,
                                    int(len(G)), (0.0, 0.0), "merged?"), G))
    return found


def detect_split(depth, rgb, K, T_base_cam, debug=None):
    """Module 4 detect(), then each blob is re-examined colour by colour (maths §5).
    A blob is replaced when it is flagged, or when it turns out to hold more than one item.
    Returns [(Detection, points)]: the planner needs each item's own points."""
    dbg = {}
    dets = detect(depth, rgb, K, T_base_cam, debug=dbg)
    P, labels, colours = dbg["P"], dbg["labels"], dbg["colours"]
    cam_z = float(T_base_cam[2, 3])
    out = []
    for k, d in enumerate(dets):
        idx = labels == k
        parts = split_blob(P[idx], colours[idx], cam_z) if d.cls != "unknown" else []
        if d.flag or len(parts) > 1:
            out += parts or [(d, P[idx])]
        else:
            out.append((d, P[idx]))
    if debug is not None:
        debug.update(dbg)
    return out
