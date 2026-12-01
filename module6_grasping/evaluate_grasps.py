#!/usr/bin/env python3
"""
Module 6 lab — would the best grasp actually work? Checked against the TRUE scene (complete).

For every detected object, the planner's best parallel-jaw grasp is tested against the
ground-truth geometry the planner never saw:
    fits      the true object width along the closing line < the open fingers
    antipodal the TRUE surface normals where the fingers land pass §5 (mu = 0.5)
    single    the open fingers' span crosses no OTHER true object that reaches up to the fingertips
    centred   the line misses the true centre by < 10 mm (§6: twist)
A grasp is GOOD when all four hold. Suction is checked too: the cup disk on ONE true top face.

Usage:
    python3 evaluate_grasps.py                    # 20 separated scenes
    python3 evaluate_grasps.py --touching         # 20 scenes with items against each other
    python3 evaluate_grasps.py --no-sampled       # analytic grasps only (unknowns still sampled)
"""
import argparse

import numpy as np

from grasp_planner import plan_scene
from grasping import Gripper
from scene_sim import CATALOG, make_scene


def inside(obj, xy, pad=0.0):
    cls, (x, y, z, yaw) = obj
    spec = CATALOG[cls]
    d = np.atleast_2d(xy) - (x, y)
    if spec["shape"] == "cylinder":
        return np.linalg.norm(d, axis=1) <= spec["radius"] + pad
    c, s = np.cos(yaw), np.sin(yaw)
    u = d @ np.array([[c, -s], [s, c]])                    # into the box frame
    L, W, _ = spec["size"]
    return (np.abs(u[:, 0]) <= L / 2 + pad) & (np.abs(u[:, 1]) <= W / 2 + pad)


def top_of(obj):
    cls, (x, y, z, yaw) = obj
    spec = CATALOG[cls]
    return z + (spec["height"] if spec["shape"] == "cylinder" else spec["size"][2]) / 2


def normal_at(obj, p):
    cls, (x, y, z, yaw) = obj
    d = np.asarray(p) - (x, y)
    if CATALOG[cls]["shape"] == "cylinder":
        return d / np.linalg.norm(d)
    c, s = np.cos(yaw), np.sin(yaw)
    u = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    L, W, _ = CATALOG[cls]["size"]
    k = int(np.argmax(np.abs(u) / (np.array([L, W]) / 2)))
    n_local = np.zeros(2)
    n_local[k] = np.sign(u[k])
    return np.array([c * n_local[0] - s * n_local[1], s * n_local[0] + c * n_local[1]])


def check_grasp(g, truth, gripper, mu=0.5):
    m, l = g.G[:2, 3], g.G[:2, 0]
    half = g.width / 2 + gripper.margin
    t = np.linspace(-half, half, 401)
    line = m + t[:, None] * l
    hit = [inside(o, line) for o in truth]
    owners = [k for k, h in enumerate(hit) if h.any()]
    if not owners:
        return dict(good=False, why="misses every object")
    k = max(owners, key=lambda k: hit[k].sum())
    # another object only matters if it reaches up to the fingertips (a finger can pass over a lower box)
    tip_z = g.G[2, 3]
    single = all(j == k or top_of(truth[j]) < tip_z for j in owners)
    tin = t[hit[k]]
    fits = tin.min() > -half and tin.max() < half
    n1, n2 = normal_at(truth[k], m + tin.min() * l), normal_at(truth[k], m + tin.max() * l)
    ca = np.cos(np.arctan(mu))
    anti = (-l @ n1 >= ca) and (l @ n2 >= ca)
    v = np.array(truth[k][1][:2]) - m
    off = float(np.linalg.norm(v - (v @ l) * l))
    good = fits and anti and single and off < 0.010
    why = ", ".join(n for n, ok in (("too wide", fits), ("not antipodal", anti),
                                    ("straddles 2 objects", single), ("off-centre", off < 0.010)) if not ok)
    return dict(good=good, why=why or "ok", obj=k, off_mm=1000 * off)


def check_suction(s, truth, r_c=0.015):
    ring = np.array(s["xy"]) + r_c * np.stack([np.cos(a := np.linspace(0, 2 * np.pi, 24, endpoint=False)),
                                                np.sin(a)], axis=1)
    on = [inside(o, ring).all() for o in truth]
    return sum(on) == 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--touching", action="store_true")
    ap.add_argument("--no-sampled", action="store_true")
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    gripper = Gripper()
    rows = []
    for s_id in range(args.seed, args.seed + args.scenes):
        sc = make_scene(s_id, touching=args.touching)
        truth = [(str(c), tuple(p)) for c, p in zip(sc["gt_cls"], sc["gt_pose"])]
        plans, _ = plan_scene(sc["depth"], sc["rgb"], sc["K"], sc["T_base_cam"], gripper,
                              sampled=not args.no_sampled)
        for p in plans:
            r = dict(scene=s_id, cls=p.det.cls, flag=p.det.flag, free=p.n_free, cands=p.n_candidates,
                     suction=p.suction is not None and check_suction(p.suction, truth),
                     suction_found=p.suction is not None)
            if p.grasps:
                b = p.grasps[0]
                r.update(check_grasp(b, truth, gripper), source=b.source, score=b.score)
            else:
                r.update(good=False, why="no collision-free grasp", source="-")
            rows.append(r)
            if not r["good"] or not r["suction"]:
                print(f"  scene {s_id:3d} {p.det.cls:<14}{p.det.flag:<9} jaw: {r['why']:<28} "
                      f"(best {r['source']}, {r['free']}/{r['cands']} free)   suction: "
                      f"{'GOOD' if r['suction'] else ('found, bad' if r['suction_found'] else 'none')}")
    n = len(rows)
    jaw = sum(r["good"] for r in rows)
    suc = sum(r["suction"] for r in rows)
    either = sum(r["good"] or r["suction"] for r in rows)
    print(f"\n{args.scenes} {'touching' if args.touching else 'separated'} scenes, {n} detected objects"
          f"{' (analytic only)' if args.no_sampled else ''}")
    print(f"parallel jaw: best grasp GOOD for {jaw}/{n} ({100 * jaw / n:.0f}%)")
    print(f"suction:      best cup GOOD for  {suc}/{n} ({100 * suc / n:.0f}%)")
    print(f"either:       {either}/{n} ({100 * either / n:.0f}%)")
    src = {}
    for r in rows:
        src[r["source"]] = src.get(r["source"], 0) + 1
    print("best grasp came from:", src)


if __name__ == "__main__":
    main()
