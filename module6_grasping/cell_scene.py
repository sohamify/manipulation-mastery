#!/usr/bin/env python3
"""
Module 3 lab — the picking cell's collision objects (complete).

Layout (metres, robot base at the origin, x forward, y left; all poses checked
reachable with tool-down IK and healthy manipulability):
    table   : top surface 1 cm below the robot base
    tote    : centre (0.50, 0.00), inside 0.30 x 0.40, walls 0.15 high, 1 cm thick
    bin_A   : centre (0.00, +0.55), inside 0.25 x 0.25, walls 0.12 high
    bin_B   : centre (0.00, -0.55), same size
    box     : 6 cm cube on the tote floor at (0.50, 0.00)
    thin_wall (experiment only): 5 mm panel standing in front of the robot

Usage:
    python3 cell_scene.py add          # table + tote + bins + box
    python3 cell_scene.py remove       # remove everything this script adds
    python3 cell_scene.py wall         # add the 5 mm thin wall
    python3 cell_scene.py nowall       # remove it
"""
import sys

import rclpy

from moveit_client import MoveItClient, box_object

TABLE_TOP = -0.01
TOTE = dict(prefix="tote", cx=0.50, cy=0.00, ix=0.30, iy=0.40, h=0.15)
BINS = [dict(prefix="bin_A", cx=0.0, cy=0.55, ix=0.25, iy=0.25, h=0.12),
        dict(prefix="bin_B", cx=0.0, cy=-0.55, ix=0.25, iy=0.25, h=0.12)]
BOX = dict(id="box", size=0.06, x=0.50, y=0.00)
WALL_T = 0.01      # container wall thickness
THIN_WALL = dict(id="thin_wall", size=(0.005, 0.60, 0.50), xyz=(0.45, 0.0, 0.45))


def container(prefix, cx, cy, ix, iy, h, t=WALL_T, floor_z=0.0):
    """Open-top box: a floor and four walls, as five collision boxes."""
    ox, oy = ix + 2 * t, iy + 2 * t
    zc = floor_z + h / 2
    return [
        box_object(f"{prefix}_floor", (ox, oy, t), (cx, cy, floor_z - t / 2)),
        box_object(f"{prefix}_wall_xp", (t, oy, h), (cx + ix / 2 + t / 2, cy, zc)),
        box_object(f"{prefix}_wall_xn", (t, oy, h), (cx - ix / 2 - t / 2, cy, zc)),
        box_object(f"{prefix}_wall_yp", (ix, t, h), (cx, cy + iy / 2 + t / 2, zc)),
        box_object(f"{prefix}_wall_yn", (ix, t, h), (cx, cy - iy / 2 - t / 2, zc)),
    ]


def cell_objects():
    objs = [box_object("table", (1.6, 1.6, 0.05), (0.0, 0.0, TABLE_TOP - 0.025))]
    objs += container(**TOTE)
    for b in BINS:
        objs += container(**b)
    s = BOX["size"]
    objs.append(box_object(BOX["id"], (s, s, s), (BOX["x"], BOX["y"], s / 2 + 0.001)))
    return objs


def thin_wall():
    return box_object(THIN_WALL["id"], THIN_WALL["size"], THIN_WALL["xyz"])


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "add"
    rclpy.init()
    c = MoveItClient("cell_scene")
    try:
        c.wait_ready()
        if cmd == "add":
            objs = cell_objects()
            print("added", len(objs), "objects:", c.apply(world_objects=objs))
        elif cmd == "remove":
            ids = [o.id for o in cell_objects()] + [THIN_WALL["id"]]
            c.detach(BOX["id"])
            print("removed:", c.remove(*ids))
        elif cmd == "wall":
            print("thin wall added:", c.apply(world_objects=[thin_wall()]))
        elif cmd == "nowall":
            print("thin wall removed:", c.remove(THIN_WALL["id"]))
        else:
            sys.exit(__doc__)
    finally:
        c.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
