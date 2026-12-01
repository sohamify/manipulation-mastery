"""
Module 6 lab — the grasp pipeline: detections + cloud -> ranked, collision-free grasps (complete).

    for each detected object:
        candidates : analytic (box / cylinder, from the Module 4 pose) + 2.5-D antipodal samples
        filter     : gripper boxes vs the scene cloud (target removed), at the grasp AND 10 cm up
        rank       : score() -> best first
        suction    : best flat, covered, central spot on the top face
Everything here calls YOUR functions in grasping.py.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from detect import detect
from grasping import (Gripper, box_grasps, collision_count, cylinder_grasps, sample_antipodal,
                      score, silhouette, suction_check)
from perception import backproject, crop_box, transform_points
from scene_sim import CATALOG, FX, TOTE_C, TOTE_IN

PHI_REF = -np.pi / 2       # closing yaw of the gripper at READY (tool0 x = base -y): wrist_3 "home"
MU = 0.5
MAX_HITS = 5               # cloud points allowed inside the gripper (flying pixels)
CORRIDOR = (0.02, 0.05, 0.10)   # also check the gripper this far back along the approach


@dataclass
class ObjectPlan:
    det: object
    points: np.ndarray
    n_candidates: int = 0
    n_free: int = 0
    grasps: list = field(default_factory=list)       # collision-free, ranked
    rejected: list = field(default_factory=list)     # (grasp, hits)
    suction: dict = None


def scene_cloud(depth, K, T_base_cam):
    """Every valid depth point in base_link, around the tote INCLUDING its walls."""
    P = transform_points(T_base_cam, backproject(depth, K, 0.001)[0])
    lo = (TOTE_C[0] - TOTE_IN[0] / 2 - 0.08, TOTE_C[1] - TOTE_IN[1] / 2 - 0.08, -0.03)
    hi = (TOTE_C[0] + TOTE_IN[0] / 2 + 0.08, TOTE_C[1] + TOTE_IN[1] / 2 + 0.08, 0.40)
    return P[crop_box(P, lo, hi)]


def voxel_down(P, size=0.004):
    """One point per occupied voxel (the first one): ~10x fewer points for collision checks."""
    _, keep = np.unique(np.floor(P / size).astype(np.int64), axis=0, return_index=True)
    return P[keep]


def candidates(det, P_obj, gripper, sampled=True):
    top = float(np.percentile(P_obj[:, 2], 95))
    out = []
    if det.flag == "merged?":
        pass                     # the pose is of a blob, not an item: analytic grasps would be fiction
    elif det.cls == "red_box":
        out += box_grasps(det.x, det.y, top, det.yaw, CATALOG["red_box"]["size"], gripper)
    elif det.cls == "blue_cylinder":
        spec = CATALOG["blue_cylinder"]
        out += cylinder_grasps(det.x, det.y, top, spec["radius"], spec["height"], gripper)
    if sampled or det.cls == "unknown" or det.flag == "merged?":
        xy, nrm = silhouette(P_obj[P_obj[:, 2] > top - 0.012])
        out += sample_antipodal(xy, nrm, top, gripper, MU)
    return out, top


def plan_object(det, P_obj, cloud, gripper, cam_z=1.0, sampled=True, phi_ref=PHI_REF):
    plan = ObjectPlan(det, P_obj)
    cands, top = candidates(det, P_obj, gripper, sampled)
    plan.n_candidates = len(cands)
    tree = cKDTree(P_obj)
    near_target = tree.query(cloud, distance_upper_bound=0.003)[0] < np.inf
    centroid = P_obj[:, :2].mean(axis=0)
    local = np.linalg.norm(cloud[:, :2] - centroid, axis=1) < 0.16    # the gripper never reaches further
    others = voxel_down(cloud[~near_target & local])
    for g in cands:
        hits = collision_count(g.G, others, gripper, g.width)
        for dz in CORRIDOR:
            up = g.G.copy()
            up[2, 3] += dz
            hits += collision_count(up, others, gripper, g.width)
        if hits > MAX_HITS:
            plan.rejected.append((g, hits))
            continue
        g.score, g.parts = score(g, centroid, phi_ref, MU)
        plan.grasps.append(g)
    plan.grasps.sort(key=lambda g: -g.score)
    plan.n_free = len(plan.grasps)

    # suction: a 1 cm grid over the top face; the cup sees the WHOLE cloud (an edge overhang shows)
    Z = cam_z - top
    sigma = Z ** 2 * 0.1 / (FX * 0.05)                       # Module 4 §4 noise model
    n_exp = np.pi * 0.015 ** 2 / (Z / FX) ** 2
    top_pts = P_obj[P_obj[:, 2] > top - 0.012, :2]
    tree2 = cKDTree(cloud[:, :2])
    best = None
    lo, hi = top_pts.min(axis=0), top_pts.max(axis=0)
    for gx in np.arange(lo[0], hi[0] + 1e-9, 0.01):
        for gy in np.arange(lo[1], hi[1] + 1e-9, 0.01):
            disk = cloud[tree2.query_ball_point((gx, gy), 0.015)]
            r = suction_check(disk, n_exp, sigma)
            if not r["ok"]:
                continue
            d = float(np.linalg.norm(np.array([gx, gy]) - centroid))
            r.update(xy=(float(gx), float(gy)), top=top, d_com_mm=1000 * d,
                     score=0.5 * (1 - min(d / 0.05, 1)) + 0.5 * min(r["coverage"], 1.0))
            if best is None or r["score"] > best["score"]:
                best = r
    plan.suction = best
    return plan


def plan_scene(depth, rgb, K, T_base_cam, gripper=None, sampled=True):
    gripper = gripper or Gripper()
    dbg = {}
    dets = detect(depth, rgb, K, T_base_cam, debug=dbg)
    cloud = scene_cloud(depth, K, T_base_cam)
    cam_z = float(T_base_cam[2, 3])
    return [plan_object(d, dbg["P"][dbg["labels"] == k], cloud, gripper, cam_z, sampled)
            for k, d in enumerate(dets)], cloud
