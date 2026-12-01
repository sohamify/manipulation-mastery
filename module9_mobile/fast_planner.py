"""
Capstone — the Module 6 planner, made fast (complete, uses YOUR heightmap.py and split.py).

Changes from grasp_planner.plan_object, each from capstone maths §2/§6:
    collisions  : one height map per item instead of point counting   (§6)
    corridor    : not checked separately - with a vertical approach in 2.5-D, the grasp pose is
                  the LOWEST the gripper ever gets, so if it is clear the whole descent is clear
    sampled     : grid de-duplication (O(n)) instead of dedupe()'s O(n^2) loop - found by profiling
    detection   : split.detect_split, so touching items arrive as separate items
"""
import numpy as np
from scipy.spatial import cKDTree

from grasp_planner import MU, PHI_REF, ObjectPlan, scene_cloud
from grasping import (Gripper, Grasp, antipodal, box_grasps, cylinder_grasps, grasp_frame,
                      score, silhouette, suction_check)
from scene_sim import CATALOG
from heightmap import HeightMap, collides
from scene_sim import FX
from split import detect_split


MAX_OFF_CENTRE = 0.008    # sampled grasps on a KNOWN item must pass this close to its centre (M6 maths §6)


def sample_fast(xy, normals, top, gripper, mu=MU, w_min=0.01, depth=0.02, cell=0.002,
                d_pos=0.005, d_ang=np.radians(10)):
    """Module 6 sample_antipodal with a GRID de-duplication: one grasp per (5 mm x 5 mm x 10 deg) bin,
    the best-aligned. O(n) instead of dedupe()'s O(n^2) Python loop, and it keeps every distinct
    candidate - capping by alignment first would throw away the tilted grasps that squeeze past walls."""
    d = xy[None, :, :] - xy[:, None, :]
    w = np.linalg.norm(d, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        l = d / w[..., None]
    ok, align = antipodal(l, normals[:, None, :], normals[None, :, :], mu)
    ok &= (w >= w_min) & (w + 2 * gripper.margin <= gripper.open_max)
    ii, jj = np.nonzero(ok)
    if len(ii) == 0:
        return []
    c = (xy[ii] + xy[jj]) / 2
    phi = np.arctan2(l[ii, jj, 1], l[ii, jj, 0])
    key = np.column_stack([np.floor(c / d_pos), np.floor((phi + np.pi) / d_ang)]).astype(np.int64)
    order = np.argsort(-align[ii, jj])                       # best first ...
    _, first = np.unique(key[order], axis=0, return_index=True)
    keep = order[first]                                      # ... so each bin keeps its best
    return [Grasp(grasp_frame((c[k, 0], c[k, 1], top - depth), float(phi[k])),
                  float(w[ii[k], jj[k]]) + cell, float(phi[k]), float(align[ii[k], jj[k]]), "sampled")
            for k in keep]


def candidates(det, P_obj, gripper, sampled=True):
    """grasp_planner.candidates with the fast sampler."""
    top = float(np.percentile(P_obj[:, 2], 95))
    out = []
    if det.flag == "merged?":
        pass
    elif det.cls == "red_box":
        out += box_grasps(det.x, det.y, top, det.yaw, CATALOG["red_box"]["size"], gripper)
    elif det.cls == "blue_cylinder":
        spec = CATALOG["blue_cylinder"]
        out += cylinder_grasps(det.x, det.y, top, spec["radius"], spec["height"], gripper)
    if sampled or det.cls == "unknown" or det.flag == "merged?":
        xy, nrm = silhouette(P_obj[P_obj[:, 2] > top - 0.012])
        out += sample_fast(xy, nrm, top, gripper)
    return out, top


def plan_item(det, P_obj, cloud, gripper, cam_z=1.0, sampled=True, phi_ref=PHI_REF, tree=None):
    plan = ObjectPlan(det, P_obj)
    cands, top = candidates(det, P_obj, gripper, sampled)
    plan.n_candidates = len(cands)
    near_target = cKDTree(P_obj).query(cloud, distance_upper_bound=0.003)[0] < np.inf
    centroid = P_obj[:, :2].mean(axis=0)
    local = np.linalg.norm(cloud[:, :2] - centroid, axis=1) < 0.16
    hm = HeightMap(cloud[~near_target & local])
    known = det.cls != "unknown" and det.flag != "merged?"
    for g in cands:
        if known and g.source == "sampled":
            m, l = g.G[:2, 3], g.G[:2, 0]
            v = centroid - m
            if np.linalg.norm(v - (v @ l) * l) > MAX_OFF_CENTRE:
                continue              # a catalogue item: the centre is known, don't grip it far off it
        if collides(g.G, hm, gripper, g.width):
            plan.rejected.append((g, 1))
            continue
        g.score, g.parts = score(g, centroid, phi_ref, MU)
        plan.grasps.append(g)
    plan.grasps.sort(key=lambda g: -g.score)
    plan.n_free = len(plan.grasps)

    Z = cam_z - top
    sigma = Z ** 2 * 0.1 / (FX * 0.05)
    n_exp = np.pi * 0.015 ** 2 / (Z / FX) ** 2
    top_pts = P_obj[P_obj[:, 2] > top - 0.012, :2]
    tree = tree or cKDTree(cloud[:, :2])
    best = None
    lo, hi = top_pts.min(axis=0), top_pts.max(axis=0)
    for gx in np.arange(lo[0], hi[0] + 1e-9, 0.01):
        for gy in np.arange(lo[1], hi[1] + 1e-9, 0.01):
            r = suction_check(cloud[tree.query_ball_point((gx, gy), 0.015)], n_exp, sigma)
            if not r["ok"]:
                continue
            d = float(np.linalg.norm(np.array([gx, gy]) - centroid))
            r.update(xy=(float(gx), float(gy)), top=top, d_com_mm=1000 * d,
                     score=0.5 * (1 - min(d / 0.05, 1)) + 0.5 * min(r["coverage"], 1.0))
            if best is None or r["score"] > best["score"]:
                best = r
    plan.suction = best
    return plan


def plan_scene_fast(depth, rgb, K, T_base_cam, gripper=None, sampled=True):
    gripper = gripper or Gripper()
    items = detect_split(depth, rgb, K, T_base_cam)
    cloud = scene_cloud(depth, K, T_base_cam)
    tree = cKDTree(cloud[:, :2])
    cam_z = float(T_base_cam[2, 3])
    return [plan_item(d, pts, cloud, gripper, cam_z, sampled, tree=tree) for d, pts in items], cloud
