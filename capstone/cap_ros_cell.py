"""
Capstone — the Module 7 ROS cell, upgraded (complete, uses YOUR split.py and heightmap.py).

    perceive : split.detect_split   (touching items arrive as separate items)
    plan     : fast_planner.plan_item  (height map, grid de-duplication)
    place    : to the ORDER's bin; no return to READY afterwards (the tree no longer asks)
    faults   : --slip, --jaw-fail (Module 7) and --drop: right after the lift the item "falls back"
               into the tote at a random spot (fake_camera_m8 re-renders it there)
"""
import json
import time

import numpy as np
from std_msgs.msg import String

from fast_planner import plan_item
from grasp_planner import scene_cloud
from perceive import image_to_numpy
from plan_grasp import LIFT_Z, PLACE_Z, pose_of, scene_objects
from ros_cell import RosCell
from scene_sim import TOTE_C, TOTE_IN
from split import detect_split

BIN_XY = {"A": (0.0, 0.55), "B": (0.0, -0.55)}


class CapRosCell(RosCell):
    def __init__(self, jaw_fail=0.0, slip=0.0, drop=0.0, seed=0):
        super().__init__(jaw_fail=jaw_fail, slip=slip, seed=seed, sampled=True)
        self.drop = drop
        self.drop_pub = self.c.create_publisher(String, "/cell/drop", 10)

    # ---- perceive: with splitting ---------------------------------------------------------------
    def start_perceive(self):
        self.stats["perceive"] += 1

        def run(job):
            for _ in range(2):                        # never a frame from before this request
                self.grabber.latest = {}
                rgb_msg, depth_msg, info = self.grabber.grab()
            T = self.grabber.camera_pose(rgb_msg.header.frame_id)
            K = np.array(info.k).reshape(3, 3)
            depth, rgb = image_to_numpy(depth_msg), image_to_numpy(rgb_msg)
            parts = detect_split(depth, rgb, K, T)
            items, new_tracks = [], {}
            for k, (d, _) in enumerate(parts):
                if d.cls == "unknown":
                    continue
                dist = {i: np.hypot(p[0] - d.x, p[1] - d.y) for i, p in self.tracks.items() if i not in new_tracks}
                tid = min(dist, key=dist.get) if dist and min(dist.values()) < 0.03 else None
                if tid is None:
                    tid, self.next_id = self.next_id, self.next_id + 1
                new_tracks[tid] = (d.x, d.y)
                items.append(dict(id=tid, cls=d.cls, merged=d.flag == "merged?", k=k))
            self.tracks = new_tracks
            self.frame = dict(depth=depth, K=K, T=T, parts=parts, items=items,
                              cloud=scene_cloud(depth, K, T))
            objs, ids = scene_objects([type("P", (), {"det": d}) for d, _ in parts])
            self.c.remove(*self.scene_ids.values())
            self.c.apply(world_objects=objs)
            self.scene_ids = {it["id"]: ids[it["k"]] for it in items if it["k"] in ids}
            job.result = items
            return True
        return self._job(run)

    # ---- plan: the fast planner --------------------------------------------------------------------
    def start_plan(self, item_id):
        self.stats["plan"] += 1

        def run(job):
            fr = self.frame
            it = next((i for i in fr["items"] if i["id"] == item_id), None)
            if it is None:
                return False
            det, pts = fr["parts"][it["k"]]
            p = plan_item(det, pts, fr["cloud"], self.gripper, float(fr["T"][2, 3]))
            jaw = p.grasps[:5]
            job.result = dict(item=item_id, jaw=jaw, suction=p.suction,
                              n=max(len(jaw), 1 if p.suction else 0), xy=(det.x, det.y))
            return job.result["n"] > 0
        return self._job(run)

    # ---- place: per-order bin, optional drop, no return to READY ----------------------------------------
    def start_place(self, bin_id="A"):
        self.stats["place"] += 1
        bx, by = BIN_XY[bin_id]

        def run(job):
            if self.held is not None and self.rng.random() < self.drop:
                self._drop()
                time.sleep(0.5)                       # the tree's Holding? check halts us here
            above = np.array([[1, 0, 0, bx], [0, -1, 0, by], [0, 0, -1, LIFT_Z], [0, 0, 0, 1.0]])
            low = above.copy()
            low[2, 3] = PLACE_Z
            q, _ = self.c.ik(pose_of(above))
            if q is None or not self._joints(q, job) or not self._line(low, job):
                return False
            if self.held is not None:
                self.c.detach(self.held[0])
                self.c.remove(self.held[0])
            return self._line(above, job)

        def done():
            self.held = None
        return self._job(run, done)

    def _drop(self):
        oid = self.held[0]
        cls = oid[4:].rsplit("_", 1)[0]                # scene ids are det_<cls>_<n>
        self.c.detach(oid)
        self.c.remove(oid)
        x = TOTE_C[0] + self.rng.uniform(-1, 1) * (TOTE_IN[0] / 2 - 0.06)
        y = TOTE_C[1] + self.rng.uniform(-1, 1) * (TOTE_IN[1] / 2 - 0.06)
        self.drop_pub.publish(String(data=json.dumps(dict(cls=cls, x=x, y=y, yaw=float(self.rng.uniform(-np.pi, np.pi))))))
        self.held = None
        self.stats["drops"] += 1
