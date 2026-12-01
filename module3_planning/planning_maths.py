"""
Module 3 lab — motion-planning maths (Step 2, sections 2–8).
Fill in each TODO (the lab doc walks you through them). NumPy only.
Run:  python3 -m pytest test_planning_maths.py -v
"""
import numpy as np


def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))

def weighted_distance(qa, qb, weights=None):
    d = np.asarray(qb, float) - np.asarray(qa, float)
    w = np.ones_like(d) if weights is None else np.asarray(weights, float)
    return float(np.sqrt(np.sum(w * d * d)))

def rrt_steer(q_near, q_rand, eps):
    q_near, q_rand = np.asarray(q_near, float), np.asarray(q_rand, float)
    d = np.linalg.norm(q_rand - q_near)
    if d <= eps:
        return q_rand.copy()                       # close enough: go all the way
    return q_near + eps * (q_rand - q_near) / d    # else one step of length eps

def motion_bound(dq, lever_arms):
    return float(np.sum(np.abs(dq) * np.asarray(lever_arms, float)))

def checks_needed(dq, lever_arms, delta):
    return int(np.ceil(motion_bound(dq, lever_arms) / delta))

def samples_for_confidence(f, confidence=0.95):
    return float(np.log(1 - confidence) / np.log(1 - f))

def path_length(path):
    p = np.asarray(path, float)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))

def shortcut(path, segment_free, attempts=200, rng=None):
    rng = rng or np.random.default_rng()
    p = [np.asarray(q, float) for q in path]
    for _ in range(attempts):
        if len(p) < 3:
            break
        i, j = sorted(rng.choice(len(p), size=2, replace=False))
        if j - i < 2:
            continue                                # adjacent: nothing to cut
        if segment_free(p[i], p[j]):
            p = p[: i + 1] + p[j:]                  # drop everything strictly between
    return p

def curvature_speed_limit(v_max, a_max, kappa):
    if kappa <= 0:
        return float(v_max)                         # straight line
    return float(min(v_max, np.sqrt(a_max / kappa)))
