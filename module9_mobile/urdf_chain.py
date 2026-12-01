"""
Module 1 · Step 3 — URDF parsing (complete, no TODOs: this is plumbing).

Reads a URDF with only the standard library and returns the list of joints
on the path base -> tip, in order. Works on your real `ur5e.urdf` (generated
with xacro) and on the kinematics-only `ur5e_kinematic.urdf` used in tests.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from transforms import urdf_origin_to_transform

SUPPORTED = {"revolute", "continuous", "fixed"}


@dataclass
class Joint:
    name: str
    type: str            # revolute | continuous | fixed
    parent: str
    child: str
    T_origin: np.ndarray  # 4x4, parent frame -> joint frame (at q = 0)
    axis: np.ndarray      # unit 3-vector, in the joint frame
    lower: float
    upper: float


def _vec(text: str | None, default) -> np.ndarray:
    return np.array([float(v) for v in text.split()]) if text else np.array(default, float)


def parse_joints(urdf: str | Path) -> dict[str, Joint]:
    """Return {child_link_name: Joint}. `urdf` is a file path or the XML itself."""
    text = str(urdf)
    if not text.lstrip().startswith("<"):
        text = Path(urdf).read_text()
    root = ET.fromstring(text)

    by_child: dict[str, Joint] = {}
    for j in root.findall("joint"):
        jtype = j.get("type")
        origin = j.find("origin")
        xyz = _vec(origin.get("xyz") if origin is not None else None, [0, 0, 0])
        rpy = _vec(origin.get("rpy") if origin is not None else None, [0, 0, 0])
        axis_el = j.find("axis")
        axis = _vec(axis_el.get("xyz") if axis_el is not None else None, [1, 0, 0])
        axis = axis / np.linalg.norm(axis)
        lim = j.find("limit")
        if jtype == "revolute" and lim is not None:
            lower, upper = float(lim.get("lower", 0)), float(lim.get("upper", 0))
        else:
            lower, upper = -np.inf, np.inf
        child = j.find("child").get("link")
        by_child[child] = Joint(
            name=j.get("name"), type=jtype, parent=j.find("parent").get("link"),
            child=child, T_origin=urdf_origin_to_transform(xyz, rpy),
            axis=axis, lower=lower, upper=upper,
        )
    return by_child


def load_chain(urdf: str | Path, base: str, tip: str) -> list[Joint]:
    """Joints from `base` to `tip`, in order. Walks parent links up from the tip."""
    by_child = parse_joints(urdf)
    chain, link = [], tip
    while link != base:
        if link not in by_child:
            raise ValueError(f"no kinematic path from '{base}' to '{tip}' (stuck at '{link}')")
        joint = by_child[link]
        if joint.type not in SUPPORTED:   # only joints ON the chain need to be supported
            raise NotImplementedError(f"joint '{joint.name}' has type '{joint.type}'")
        chain.append(joint)
        link = joint.parent
    chain.reverse()
    return chain
