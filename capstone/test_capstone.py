"""Capstone tests: python3 -m pytest test_capstone.py -v"""
from collections import Counter

import numpy as np
import pytest

from bt_core import Status, Tree
from cap_cell_sim import PRESETS, CapSimCell
from capstone_tree import build_order_tree, new_order_blackboard, outcome
from grasping import Gripper, grasp_frame
from heightmap import HeightMap, collides
from split import count_items, fit_item, kmeans

FX = 525.0


def box_top(cx, cy, yaw, L=0.10, W=0.06, step=0.0018):
    nu, nv = int(round(L / step)), int(round(W / step))
    u, v = np.meshgrid(np.linspace(-L / 2 + step / 2, L / 2 - step / 2, nu),
                       np.linspace(-W / 2 + step / 2, W / 2 - step / 2, nv))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([cx + c * u.ravel() - s * v.ravel(), cy + s * u.ravel() + c * v.ravel()], axis=1)


# ---- §5 counting ------------------------------------------------------------------------------
def test_count_items_maths_examples():
    n, r = count_items(1830, 1.0, 0.05, "red_box")          # one box top at Z = 0.95
    assert n == 1 and r == pytest.approx(0.998, abs=0.01)
    n, r = count_items(4100, 1.0, 0.05, "red_box")          # self-check 2: r = 2.24
    assert n == 2 and r == pytest.approx(2.236, abs=0.01)
    n, r = count_items(2900, 1.0, 0.05, "red_box")          # r = 1.58: don't know
    assert n == 0
    n, r = count_items(920, 1.0, 0.08, "blue_cylinder")     # one cylinder top at Z = 0.92
    assert n == 1


# ---- §5 k-means ---------------------------------------------------------------------------------
def test_kmeans_finds_the_seam():
    a, b = box_top(0.5, -0.03, 0.0, W=0.06), box_top(0.5, 0.03, 0.0, W=0.06)   # side by side, touching
    xy = np.vstack([a, b])
    labels, centres = kmeans(xy, 2)
    assert len(set(labels[:len(a)])) == 1 and len(set(labels[len(a):])) == 1
    assert labels[0] != labels[-1]
    assert np.allclose(sorted(centres[:, 1]), [-0.03, 0.03], atol=1e-3)


def test_kmeans_is_deterministic():
    xy = np.vstack([box_top(0.45, 0.0, 0.3), box_top(0.55, 0.02, 0.3)])
    assert np.array_equal(kmeans(xy, 2)[0], kmeans(xy, 2)[0])


# ---- §5 validation ------------------------------------------------------------------------------
def test_fit_item_accepts_a_box_and_rejects_a_wrong_split():
    a = box_top(0.5, 0.0, 0.4)
    ok, c, yaw, size = fit_item("red_box", a, len(a))
    assert ok and np.allclose(c, [0.5, 0.0], atol=2e-3)
    half = a[a[:, 0] < 0.5]                                   # half a box: a wrong split
    assert not fit_item("red_box", half, len(a))[0]
    two = np.vstack([a, box_top(0.5, 0.07, 0.4)])             # two boxes as one: too big
    assert not fit_item("red_box", two, len(a))[0]


def test_fit_item_cylinder_filled_disk():
    rng = np.random.default_rng(0)
    r = 0.03 * np.sqrt(rng.uniform(0, 1, 900))
    t = rng.uniform(0, 2 * np.pi, 900)
    disk = np.stack([0.45 + r * np.cos(t), 0.1 + r * np.sin(t)], axis=1)
    ok, c, _, size = fit_item("blue_cylinder", disk, 900)
    assert ok and size[0] == pytest.approx(0.06, abs=0.004)    # NOT 0.042: see fit_item


# ---- §6 height map -------------------------------------------------------------------------------
def test_height_map_values():
    cloud = np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.0], [0.05, 0.05, 0.08], [0.051, 0.051, 0.05]])
    hm = HeightMap(cloud, cell=0.004, grow=False)
    assert hm.max_under(np.array([[0.05, 0.05]]))[0] == pytest.approx(0.08)   # the max of the cell
    assert hm.max_under(np.array([[0.02, 0.08]]))[0] == pytest.approx(0.0)    # empty -> floor
    assert hm.max_under(np.array([[5.0, 5.0]]))[0] == pytest.approx(0.0)      # outside -> floor
    grown = HeightMap(cloud, cell=0.004)
    assert grown.max_under(np.array([[0.05 + 0.004, 0.05]]))[0] == pytest.approx(0.08)   # grown by a cell


def test_collides():
    gr = Gripper()
    floor = np.stack(np.meshgrid(np.linspace(0.3, 0.7, 120), np.linspace(-0.2, 0.2, 120)), -1).reshape(-1, 2)
    cloud = np.column_stack([floor, np.zeros(len(floor))])
    G = grasp_frame((0.5, 0.0, 0.03), 0.0)
    hm = HeightMap(cloud)
    assert not collides(G, hm, gr, 0.06)
    post = np.array([[0.5 + 0.03 + gr.margin + 0.005, 0.0, 0.06]])          # under the +x finger
    assert collides(G, HeightMap(np.vstack([cloud, post])), gr, 0.06)
    assert not collides(grasp_frame((0.5, 0.0, 0.03), np.pi / 2), HeightMap(np.vstack([cloud, post])), gr, 0.06)
    low = np.array([[0.5 + 0.03 + gr.margin + 0.005, 0.0, 0.02]])           # below the fingertips
    assert not collides(G, HeightMap(np.vstack([cloud, low])), gr, 0.06)


# ---- the tree ---------------------------------------------------------------------------------------
ORDERS = [dict(id="o1", bin="A", items={"red_box": 2, "blue_cylinder": 1}),
          dict(id="o2", bin="B", items={"red_box": 2, "blue_cylinder": 1}),
          dict(id="o3", bin="A", items={"blue_cylinder": 1})]


def run_queue(faults="none", seed=0, **kw):
    cell = CapSimCell({"red_box": 4, "blue_cylinder": 2}, PRESETS[faults], "fast", seed)
    labels, picked = [], []
    for o in ORDERS:
        bb = new_order_blackboard(o)
        tree = Tree(build_order_tree(bb, cell, **kw), cell.clock)
        while (s := tree.tick()) == Status.RUNNING:
            cell.advance(0.1)
        labels.append(outcome(bb, s))
        picked.append(Counter(bb["picked"]))
    return cell, labels, picked


def test_outcome_labels():
    class S:
        value = "FAILURE"
    bb = dict(order={"red_box": 0, "blue_cylinder": 1}, unavailable={"blue_cylinder"})
    assert outcome(bb, S) == "FAILED"
    S.value = "SUCCESS"
    assert outcome(bb, S) == "PARTIAL"
    bb["order"]["blue_cylinder"] = 0
    assert outcome(bb, S) == "FULFILLED"


def test_queue_labels_and_bins():
    cell, labels, picked = run_queue()
    assert labels == ["FULFILLED", "FULFILLED", "PARTIAL"]
    assert Counter(cell.bins["A"]) == Counter(red_box=2, blue_cylinder=1)
    assert Counter(cell.bins["B"]) == Counter(red_box=2, blue_cylinder=1)


def test_tuned_tree_is_faster_and_never_returns_to_ready():
    cell, labels, _ = run_queue()
    assert cell.stats["recover"] == 0                   # no trip to READY between picks
    assert cell.stats["perceive"] <= 6 + 3              # one per Verify, + one per order start
    assert cell.t < 60.0


def test_accounts_match_bins_under_faults():
    for seed in range(15):
        cell, labels, picked = run_queue("realistic", seed)
        said = {"A": picked[0] + picked[2], "B": picked[1]}
        assert all(Counter(cell.bins[b]) == said[b] for b in ("A", "B"))
