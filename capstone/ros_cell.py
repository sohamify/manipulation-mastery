"""
Module 7 lab — the REAL simulated cell behind the same interface as cell_sim.SimCell (complete).

Every job runs in a worker thread so the tree keeps ticking (RUNNING) while MoveIt works.
Only one job runs at a time: the tree is sequential, so this is enough.

    perceive  : one camera frame -> detections, with ids kept across frames (nearest within 3 cm)
    plan      : Module 6 plan_object for the target -> ranked jaw grasps + a suction spot
    grasp     : jaw: IK pre/grasp, READY -> pre -> down -> attach -> up
                suction: the same, straight above the suction spot, with a cup model
    place     : -> above bin A, down, detach, remove from the scene, back up
    recover   : drop anything held, -> READY
Injected faults (to see the tree work on the real arm): --jaw-fail p, --slip p.
A slip closes on nothing: no attach, and the camera still sees the item.
"""
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from shape_msgs.msg import SolidPrimitive

from grasp_planner import plan_object, scene_cloud
from grasping import Gripper, grasp_frame, tool0_targets
from moveit_client import READY, MoveItClient, make_pose
from perceive import FrameGrabber, image_to_numpy
from plan_grasp import BIN_A, LIFT_Z, MAX_JUMP, PLACE_Z, gripper_object, pose_of, scene_objects
from detect import detect

D_SUCTION = 0.15          # tool0 -> cup lip (m)


class Job:
    """fn(job) -> bool runs in a thread; it may put data in job.result for the leaf to read."""

    def __init__(self, fn, on_done=None):
        self.ok, self.result, self.cancelled, self.on_done = None, None, False, on_done
        self.thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self.thread.start()

    def _run(self, fn):
        try:
            self.ok = bool(fn(self))
        except Exception as e:                      # a crash is a FAILURE, never a hang
            print(f"    job error: {e}")
            self.ok = False


class RosCell:
    def __init__(self, jaw_fail=0.0, slip=0.0, seed=0, sampled=True):
        self.rng = np.random.default_rng(seed)
        self.jaw_fail, self.slip, self.sampled = jaw_fail, slip, sampled
        self.grabber = FrameGrabber()
        self.c = MoveItClient("ros_cell")
        self.c.wait_ready()
        stale = ["box"]                               # Module 3's hand-placed box, Module 6's detections
        try:
            import json
            with open("detections.json") as f:
                stale += [o["id"] for o in json.load(f)]
        except (OSError, ValueError):
            pass
        self.c.remove(*stale)
        self.remove_pub = self.c.create_publisher(Point, "/cell/remove_near", 10)
        self.gripper = Gripper()
        self.tracks = {}                              # id -> (x, y) last seen
        self.next_id = 0
        self.frame = None                             # (depth, rgb, K, T, dets, labels/P)
        self.held = None                              # (scene id, x, y)
        self.scene_ids = {}                           # track id -> MoveIt object id
        self.t0 = time.time()
        self._last = None                             # the previous job (a halted one may still be moving)
        self.stats = dict(perceive=0, plan=0, grasp=0, place=0, recover=0, slips=0, drops=0)

    # ---- the interface ---------------------------------------------------------------------
    def clock(self):
        return time.time() - self.t0

    def advance(self, dt):
        time.sleep(dt)

    @property
    def holding(self):
        return self.held is not None

    def poll(self, job):
        if job.thread.is_alive():
            return "RUNNING"
        if job.on_done and job.ok and not job.cancelled:
            job.on_done()                              # state changes land when the job ENDS,
            job.on_done = None                         # like SimCell: no half-finished states
        return False if job.cancelled else job.ok

    def cancel(self, job):
        job.cancelled = True                          # checked between motion stages

    def _job(self, fn, on_done=None):
        """Start fn in a thread, but never while a halted job is still finishing its motion."""
        prev = self._last

        def run(job):
            if prev is not None:
                prev.thread.join()
            return fn(job)
        self._last = Job(run, on_done)
        return self._last

    # ---- perceive ------------------------------------------------------------------------------
    def start_perceive(self):
        self.stats["perceive"] += 1

        def run(job):
            for _ in range(2):                        # drop any frame buffered before this request
                self.grabber.latest = {}
                rgb_msg, depth_msg, info = self.grabber.grab()
            T = self.grabber.camera_pose(rgb_msg.header.frame_id)
            K = np.array(info.k).reshape(3, 3)
            depth, rgb = image_to_numpy(depth_msg), image_to_numpy(rgb_msg)
            dbg = {}
            dets = detect(depth, rgb, K, T, debug=dbg)
            items, new_tracks = [], {}
            for k, d in enumerate(dets):
                if d.cls == "unknown":
                    continue
                tid = min(self.tracks, key=lambda i: np.hypot(self.tracks[i][0] - d.x, self.tracks[i][1] - d.y),
                          default=None)
                if tid is None or np.hypot(self.tracks[tid][0] - d.x, self.tracks[tid][1] - d.y) > 0.03 \
                        or tid in new_tracks:
                    tid, self.next_id = self.next_id, self.next_id + 1
                new_tracks[tid] = (d.x, d.y)
                items.append(dict(id=tid, cls=d.cls, merged=d.flag == "merged?", k=k))
            self.tracks = new_tracks
            self.frame = dict(depth=depth, rgb=rgb, K=K, T=T, dets=dets, dbg=dbg, items=items)
            # keep MoveIt's picture of the tote in step with the camera's
            objs, ids = scene_objects([type("P", (), {"det": d}) for d in dets])
            self.c.remove(*self.scene_ids.values())
            self.c.apply(world_objects=objs)
            self.scene_ids = {it["id"]: ids[it["k"]] for it in items if it["k"] in ids}
            job.result = items
            return True
        return self._job(run)

    # ---- plan ----------------------------------------------------------------------------------
    def start_plan(self, item_id):
        self.stats["plan"] += 1
        def run(job):
            fr = self.frame
            it = next((i for i in fr["items"] if i["id"] == item_id), None)
            if it is None:
                return False
            k = it["k"]
            cloud = scene_cloud(fr["depth"], fr["K"], fr["T"])
            P_obj = fr["dbg"]["P"][fr["dbg"]["labels"] == k]
            p = plan_object(fr["dets"][k], P_obj, cloud, self.gripper, float(fr["T"][2, 3]), self.sampled)
            jaw = p.grasps[:5]
            job.result = dict(item=item_id, jaw=jaw, suction=p.suction,
                              n=max(len(jaw), 1 if p.suction else 0), xy=(fr["dets"][k].x, fr["dets"][k].y))
            return job.result["n"] > 0
        return self._job(run)

    # ---- grasp -----------------------------------------------------------------------------------
    def start_grasp(self, item_id, method, plan, index=0):
        self.stats["grasp"] += 1

        def run(job):
            if plan is None or self.held is not None:
                return False
            oid = self.scene_ids.get(item_id)
            if method == "jaw":
                if index >= len(plan["jaw"]) or self.rng.random() < self.jaw_fail:
                    return False
                g = plan["jaw"][index]
                self.c.apply(attached=[gripper_object(self.gripper, g.width + 2 * self.gripper.margin)])
                T_g, T_pre = tool0_targets(g.G, self.gripper.d_tcp)
            else:
                s = plan["suction"]
                if s is None:
                    return False
                self.c.apply(attached=[cup_object()])
                G = grasp_frame((s["xy"][0], s["xy"][1], s["top"]), -np.pi / 2)
                T_g, T_pre = tool0_targets(G, D_SUCTION)
            q_pre, code = self.c.ik(pose_of(T_pre))
            if q_pre is None:
                return False
            q_g, code = self.c.ik(pose_of(T_g), seed=q_pre, attempts=0)
            if q_g is None or np.abs(q_g - q_pre).max() > MAX_JUMP:
                return False
            if not (self._joints(q_pre, job) and self._line(T_g, job)):
                return False
            if self.rng.random() < self.slip:
                self.stats["slips"] += 1                       # closes on nothing
            elif oid is not None:
                self.c.attach(oid)
                self.held = (oid, *plan["xy"])
                self.remove_pub.publish(Point(x=float(plan["xy"][0]), y=float(plan["xy"][1]), z=0.0))
            T_up = T_g.copy()
            T_up[2, 3] = LIFT_Z
            return self._line(T_up, job)
        return self._job(run)

    # ---- place / recover --------------------------------------------------------------------------
    def start_place(self):
        self.stats["place"] += 1

        def run(job):
            above = np.array([[1, 0, 0, BIN_A[0]], [0, -1, 0, BIN_A[1]], [0, 0, -1, LIFT_Z], [0, 0, 0, 1.0]])
            low = above.copy()
            low[2, 3] = PLACE_Z
            q, _ = self.c.ik(pose_of(above))
            if q is None or not self._joints(q, job) or not self._line(low, job):
                return False
            if self.held is not None:                  # open: MoveIt forgets the item ...
                self.c.detach(self.held[0])
                self.c.remove(self.held[0])
            return self._line(above, job)

        def done():                                    # ... and the hand is empty when place ENDS
            self.held = None
        return self._job(run, done)

    def start_recover(self):
        self.stats["recover"] += 1

        def run(job):
            self._release()
            return self._joints(np.array(READY), job)
        return self._job(run)

    # ---- helpers -------------------------------------------------------------------------------------
    def _release(self):
        if self.held is not None:
            oid = self.held[0]
            self.c.detach(oid)
            self.c.remove(oid)
            self.held = None

    def _joints(self, q, job):
        if job.cancelled:
            return False
        ok, traj, _, _ = self.c.plan_to_joints(q)
        return ok and not job.cancelled and self.c.execute(traj)[0]

    def _line(self, T, job):
        if job.cancelled:
            return False
        frac, traj = self.c.cartesian([pose_of(T)])
        return frac > 0.999 and not job.cancelled and self.c.execute(traj)[0]

    def shutdown(self):
        self.grabber.destroy_node()
        self.c.destroy_node()


def cup_object(obj_id="gripper"):
    aco = AttachedCollisionObject()
    aco.link_name = "tool0"
    aco.object.id = obj_id
    aco.object.header.frame_id = "tool0"
    aco.object.operation = CollisionObject.ADD
    aco.object.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.03, 0.03, D_SUCTION])]
    aco.object.primitive_poses = [make_pose(0.0, 0.0, D_SUCTION / 2, quat=(0.0, 0.0, 0.0, 1.0))]
    aco.touch_links = ["tool0", "flange", "wrist_3_link"]
    return aco
