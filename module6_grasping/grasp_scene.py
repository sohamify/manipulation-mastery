#!/usr/bin/env python3
"""
Module 6 lab — plan grasps for ONE tote scene and draw them (complete, no ROS).

Usage:
    python3 grasp_scene.py --seed 7                 # writes grasps_007.png
    python3 grasp_scene.py --seed 1 --touching
    python3 grasp_scene.py --seed 7 --top 5         # list the 5 best grasps per object
"""
import argparse

import numpy as np

from grasp_planner import plan_scene
from scene_sim import make_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--touching", action="store_true")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()
    sc = make_scene(args.seed, touching=args.touching)
    plans, cloud = plan_scene(sc["depth"], sc["rgb"], sc["K"], sc["T_base_cam"])

    print("ground truth:")
    for c, p in zip(sc["gt_cls"], sc["gt_pose"]):
        print(f"  {c:<14} ({p[0]:.4f}, {p[1]:.4f})  yaw {np.degrees(p[3]):7.1f} deg")
    for i, p in enumerate(plans):
        d = p.det
        print(f"\n[{i}] {d.cls} {d.flag} at ({d.x:.4f}, {d.y:.4f}): {p.n_candidates} candidates, "
              f"{p.n_free} collision-free, {len(p.rejected)} rejected")
        for r, g in enumerate(p.grasps[:args.top]):
            pt = g.parts
            print(f"   #{r + 1} {g.source:<8} phi {np.degrees(g.phi):7.1f} deg  w {1000 * g.width:5.1f} mm  "
                  f"score {g.score:.3f} = align {pt['align']:.2f} com {pt['com']:.2f} "
                  f"width {pt['width']:.2f} wrist {pt['wrist']:.2f}   (line {pt['d_com_mm']:.1f} mm from centroid)")
        if p.rejected:
            worst = max(p.rejected, key=lambda gh: gh[1])
            print(f"   rejected example: {worst[0].source} phi {np.degrees(worst[0].phi):.1f} deg, "
                  f"{worst[1]} points inside the gripper")
        s = p.suction
        print("   suction: " + ("none (no flat, covered spot)" if s is None else
                                 f"({s['xy'][0]:.4f}, {s['xy'][1]:.4f})  rms {s['rms_mm']:.1f} mm  "
                                 f"coverage {s['coverage']:.2f}  tilt {s['tilt_deg']:.1f} deg  "
                                 f"{s['d_com_mm']:.1f} mm from centroid"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 7))
    sub = cloud[::3]
    ax.scatter(-sub[:, 1], sub[:, 0], c=sub[:, 2], s=1, cmap="viridis")
    for p in plans:
        for g, col, lw in [(g, "0.6", 0.6) for g in p.grasps[1:]] + ([(p.grasps[0], "r", 2.5)] if p.grasps else []):
            m, l, h = g.G[:2, 3], g.G[:2, 0], g.width / 2
            a, b = m - h * l, m + h * l
            ax.plot([-a[1], -b[1]], [a[0], b[0]], color=col, lw=lw)
        if p.suction:
            x, y = p.suction["xy"]
            ax.add_patch(plt.Circle((-y, x), 0.015, fill=False, ec="w", lw=1.5))
    ax.set_aspect("equal")
    ax.set_xlabel("-y (m)")
    ax.set_ylabel("x (m)")
    ax.set_title("best jaw grasp (red), other free grasps (grey), suction cup (white)")
    out = f"grasps_{args.seed:03d}{'_touching' if args.touching else ''}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
