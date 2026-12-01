"""Capstone — fuller totes than Module 4's three items (complete, given)."""
from dataclasses import asdict

import numpy as np

from scene_sim import K, T_BASE_CAM, random_items, render


def make_tote(seed, n_box=4, n_cyl=2, touching=True, T_cam=None):
    rng = np.random.default_rng(seed)
    items = random_items(rng, n_box=n_box, n_cyl=n_cyl, touching=touching)
    rgb, depth, label = render(items, rng, T_cam=T_cam)
    return dict(rgb=rgb, depth=depth, label=label, K=K, T_base_cam=T_BASE_CAM if T_cam is None else T_cam,
                items=items, gt_cls=np.array([i.cls for i in items]),
                gt_pose=np.array([[i.x, i.y, i.z, i.yaw] for i in items]))
