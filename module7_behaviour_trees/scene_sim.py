#!/usr/bin/env python3
"""
Module 4 lab — a synthetic overhead RGB-D camera for the picking cell (complete).

Renders the Module 3 cell (table, tote, items in the tote) from a pinhole camera
1.0 m above the tote, looking straight down, by ray casting every pixel. Adds the
imperfections of a real stereo depth camera (maths §4 noise model, holes, flying
pixels at edges) and returns the exact ground-truth pose of every item.

Usage:
    python3 scene_sim.py --seed 0                  # writes scene_000.npz + scene_000.png
    python3 scene_sim.py --seed 0 --n 20           # scenes 000..019
    python3 scene_sim.py --seed 0 --touching       # items placed against each other
    python3 scene_sim.py --seed 0 --clean          # perfect depth (no noise/holes/flying pixels)
"""
import argparse
from dataclasses import dataclass, asdict

import numpy as np

# ---- camera (maths §1–3) ---------------------------------------------------------
W, H = 640, 480
FX = FY = 525.0
CX, CY = 319.5, 239.5
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
CAM_POS = np.array([0.50, 0.00, 1.00])
# optical z = base -z (down), optical x = base -y; optical y = z x x = base -x   (maths ex. 3.1)
R_BASE_OPT = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
T_BASE_CAM = np.eye(4)
T_BASE_CAM[:3, :3], T_BASE_CAM[:3, 3] = R_BASE_OPT, CAM_POS

# ---- cell geometry (same as Module 3 cell_scene.py) -------------------------------
TOTE_C = (0.50, 0.00)
TOTE_IN = (0.30, 0.40)          # inside x, y
TOTE_H, WALL_T = 0.15, 0.01
TABLE_TOP = -0.01

# ---- item catalogue (what the order file can ask for) ------------------------------
CATALOG = {
    "red_box": dict(shape="box", size=(0.10, 0.06, 0.05), rgb=(200, 35, 30)),
    "blue_cylinder": dict(shape="cylinder", radius=0.03, height=0.08, rgb=(30, 70, 205)),
}
COLORS = dict(table=(115, 115, 110), tote_floor=(85, 88, 95), tote_wall=(60, 62, 70))


@dataclass
class Item:
    cls: str
    x: float
    y: float
    z: float          # centre height
    yaw: float        # rad (boxes; 0 for cylinders)


# ---- ray casting -------------------------------------------------------------------
def pixel_rays(R=R_BASE_OPT):
    """Ray directions in the BASE frame, scaled so that t along the ray = optical depth Z."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d_opt = np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(u, float)], -1)   # z = 1
    return d_opt @ R.T


def hit_box(o, d, centre, half, yaw):
    """Slab test for a box rotated by yaw about z. Returns t (inf where missed)."""
    c, s = np.cos(-yaw), np.sin(-yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    p = Rz @ (o - centre)
    dd = d @ Rz.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-np.asarray(half) - p) / dd
        t2 = (np.asarray(half) - p) / dd
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= tmin) & (tmin > 0)
    return np.where(hit, tmin, np.inf)


def hit_cylinder(o, d, cx, cy, z0, r, h):
    """Upright cylinder from z0 to z0+h. Returns (t, is_cap)."""
    ox, oy = o[0] - cx, o[1] - cy
    a = d[..., 0] ** 2 + d[..., 1] ** 2
    b = 2 * (ox * d[..., 0] + oy * d[..., 1])
    cc = ox ** 2 + oy ** 2 - r ** 2
    disc = b * b - 4 * a * cc
    with np.errstate(invalid="ignore", divide="ignore"):
        ts = (-b - np.sqrt(disc)) / (2 * a)
    zs = o[2] + ts * d[..., 2]
    side = np.where((disc >= 0) & (ts > 0) & (zs >= z0) & (zs <= z0 + h), ts, np.inf)
    tc = (z0 + h - o[2]) / d[..., 2]
    px, py = o[0] + tc * d[..., 0] - cx, o[1] + tc * d[..., 1] - cy
    cap = np.where((tc > 0) & (px ** 2 + py ** 2 <= r ** 2), tc, np.inf)
    return np.minimum(side, cap), cap <= side


def render(items, rng, clean=False, T_cam=None):
    """T_cam: the camera's TRUE pose in base_link (Module 5). Default: the nominal pose."""
    T_cam = T_BASE_CAM if T_cam is None else T_cam
    d = pixel_rays(T_cam[:3, :3])
    o = T_cam[:3, 3]
    depth = np.full((H, W), np.inf)
    rgb = np.zeros((H, W, 3))
    label = np.full((H, W), -1)          # index into items, -1 = background

    def draw(t, colour, shade, lab=-1):
        nonlocal depth
        closer = t < depth
        depth = np.where(closer, t, depth)
        rgb[closer] = np.asarray(colour, float) * (shade[closer, None] if np.ndim(shade) else shade)
        label[closer] = lab

    tx, ty = TOTE_C
    ix, iy = TOTE_IN
    draw(hit_box(o, d, np.array([0.5, 0, TABLE_TOP - 0.025]), (0.8, 0.8, 0.025), 0.0), COLORS["table"], 1.0)
    draw(hit_box(o, d, np.array([tx, ty, -WALL_T / 2]), (ix / 2 + WALL_T, iy / 2 + WALL_T, WALL_T / 2), 0.0),
         COLORS["tote_floor"], 1.0)
    for cx_, cy_, hx, hy in [(tx + ix / 2 + WALL_T / 2, ty, WALL_T / 2, iy / 2 + WALL_T),
                             (tx - ix / 2 - WALL_T / 2, ty, WALL_T / 2, iy / 2 + WALL_T),
                             (tx, ty + iy / 2 + WALL_T / 2, ix / 2, WALL_T / 2),
                             (tx, ty - iy / 2 - WALL_T / 2, ix / 2, WALL_T / 2)]:
        draw(hit_box(o, d, np.array([cx_, cy_, TOTE_H / 2]), (hx, hy, TOTE_H / 2), 0.0), COLORS["tote_wall"], 1.0)

    for k, it in enumerate(items):
        spec = CATALOG[it.cls]
        if spec["shape"] == "box":
            sx, sy, sz = spec["size"]
            t = hit_box(o, d, np.array([it.x, it.y, it.z]), (sx / 2, sy / 2, sz / 2), it.yaw)
            zhit = o[2] + t * d[..., 2]
            shade = np.where(np.abs(zhit - (it.z + sz / 2)) < 1e-6, 1.0, 0.7)   # top face brighter
        else:
            t, is_cap = hit_cylinder(o, d, it.x, it.y, it.z - spec["height"] / 2, spec["radius"], spec["height"])
            shade = np.where(is_cap, 1.0, 0.7)
        draw(t, spec["rgb"], shade, k)

    rgb = np.clip(rgb + rng.normal(0, 0 if clean else 6, rgb.shape), 0, 255).astype(np.uint8)

    if not clean:
        sigma = depth ** 2 * 0.1 / (FX * 0.05)                 # maths §4: Z^2 sigma_d / (f b)
        depth = depth + rng.normal(0, 1, depth.shape) * sigma
        # flying pixels: at depth edges, some pixels get a value between the two surfaces
        gx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
        gy = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
        edge = (np.maximum(gx, gy) > 0.02) & (rng.random(depth.shape) < 0.5)
        mix = rng.random(depth.shape)
        nb = np.roll(depth, 1, axis=1)
        depth = np.where(edge, mix * depth + (1 - mix) * nb, depth)
        # holes: random dropouts + a few blobs (missing depth = 0, as real drivers report)
        holes = rng.random(depth.shape) < 0.01
        for _ in range(4):
            hu, hv, hr = rng.integers(0, W), rng.integers(0, H), rng.integers(3, 10)
            yy, xx = np.ogrid[:H, :W]
            holes |= (xx - hu) ** 2 + (yy - hv) ** 2 < hr ** 2
        depth = np.where(holes, 0.0, depth)

    depth_mm = np.clip(np.round(depth * 1000), 0, 65535).astype(np.uint16)   # 16UC1, millimetres
    return rgb, depth_mm, label


# ---- scene generation ----------------------------------------------------------------
def footprint_radius(cls):
    spec = CATALOG[cls]
    if spec["shape"] == "box":
        return 0.5 * np.hypot(*spec["size"][:2])
    return spec["radius"]


def random_items(rng, n_box=2, n_cyl=1, touching=False, margin=0.01):
    items = []
    classes = ["red_box"] * n_box + ["blue_cylinder"] * n_cyl
    rng.shuffle(classes)
    tx, ty = TOTE_C
    for cls in classes:
        r = footprint_radius(cls)
        for _ in range(500):
            if touching and items:
                ref = items[rng.integers(len(items))]
                ang = rng.uniform(0, 2 * np.pi)
                dist = footprint_radius(ref.cls) + r - rng.uniform(0.0, 0.02)
                x, y = ref.x + dist * np.cos(ang), ref.y + dist * np.sin(ang)
            else:
                x = rng.uniform(tx - TOTE_IN[0] / 2 + r + margin, tx + TOTE_IN[0] / 2 - r - margin)
                y = rng.uniform(ty - TOTE_IN[1] / 2 + r + margin, ty + TOTE_IN[1] / 2 - r - margin)
            if abs(x - tx) > TOTE_IN[0] / 2 - r - margin or abs(y - ty) > TOTE_IN[1] / 2 - r - margin:
                continue
            min_gap = -0.005 if touching else 0.01
            if all(np.hypot(x - o.x, y - o.y) > footprint_radius(o.cls) + r + min_gap for o in items):
                break
        else:
            continue
        spec = CATALOG[cls]
        if spec["shape"] == "box":
            items.append(Item(cls, x, y, spec["size"][2] / 2, rng.uniform(-np.pi, np.pi)))
        else:
            items.append(Item(cls, x, y, spec["height"] / 2, 0.0))
    return items


def make_scene(seed, touching=False, clean=False, T_cam=None):
    rng = np.random.default_rng(seed)
    items = random_items(rng, touching=touching)
    rgb, depth_mm, label = render(items, rng, clean=clean, T_cam=T_cam)
    gt = [asdict(i) for i in items]
    return dict(rgb=rgb, depth=depth_mm, label=label, K=K, T_base_cam=T_BASE_CAM,
                gt_cls=np.array([g["cls"] for g in gt]),
                gt_pose=np.array([[g["x"], g["y"], g["z"], g["yaw"]] for g in gt]))


def save_png(scene, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].imshow(scene["rgb"]); ax[0].set_title("colour")
    dm = np.where(scene["depth"] > 0, scene["depth"], np.nan)
    im = ax[1].imshow(dm, cmap="viridis"); ax[1].set_title("depth (mm), holes = white")
    fig.colorbar(im, ax=ax[1], fraction=0.035)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--touching", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--prefix", default="scene")
    args = ap.parse_args()
    for k in range(args.n):
        s = make_scene(args.seed + k, args.touching, args.clean)
        name = f"{args.prefix}_{args.seed + k:03d}"
        np.savez_compressed(name + ".npz", **s)
        if args.n <= 3:
            save_png(s, name + ".png")
        print(f"{name}: " + ", ".join(f"{c}@({p[0]:.3f},{p[1]:.3f}) yaw {np.degrees(p[3]):.0f}deg"
                                     for c, p in zip(s["gt_cls"], s["gt_pose"])))


if __name__ == "__main__":
    main()
