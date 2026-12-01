"""
Module 7 lab — a simulated picking cell with a fault injector (complete, given).

The same interface the ROS cell (ros_cell.py) implements, so the SAME tree runs on both:
    perceive()                 -> list of dict(id, cls, merged)          [async job]
    plan_grasps(item_id)       -> list of grasp labels                   [async job]
    grasp(item_id, method, plan, index) -> close on grasp #index, maybe held [async job]
    place()                    -> carry to bin A and release             [async job]
    recover()                  -> release anything, go to READY          [async job]
    holding                    -> gripper sensor: True if an item is in the hand
Every job is started with start_*() and returns a handle; poll(handle) -> "RUNNING" / True / False;
cancel(handle) stops it. Time is simulated: the runner calls advance(dt) once per tick.

Faults (FaultConfig): grasps that fail, grasps that slip, items dropped mid-transport, items
missing from the tote, and MERGED pairs (Module 4's `merged?`): a plan made on a merged blob is
sometimes simply wrong, and then jaw AND suction AND every other grasp from that plan fail
together. Only a fresh perception + plan gets a new chance: the correlated failure of maths §2.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FaultConfig:
    jaw_fail: float = 0.0        # grasp planning/IK fails for the jaw
    suction_fail: float = 0.0    # ... for suction
    slip: float = 0.0            # gripper closes on nothing: the item stays in the tote
    drop: float = 0.0            # item falls out during transport, lands back in the tote
    merged_pairs: int = 0        # pairs of touching red boxes seen as one blob
    merged_fail: float = 0.5     # a plan made on a merged blob is wrong this often, and then
                                 # EVERY grasp from it fails, jaw and suction alike (maths §2)
    missing: dict = field(default_factory=dict)   # e.g. {"blue_cylinder": 1}: fewer than ordered


PRESETS = {
    "none": FaultConfig(),
    "realistic": FaultConfig(jaw_fail=0.06, suction_fail=0.04, slip=0.05, drop=0.03, merged_pairs=1),
    "harsh": FaultConfig(jaw_fail=0.2, suction_fail=0.15, slip=0.1, drop=0.08, merged_pairs=1),
    "missing": FaultConfig(missing={"blue_cylinder": 1}),
}

# seconds per job; "laptop" = your Module 6 run (16 s grasp planning), "fast" = after the tips
TIMING = {
    "laptop": dict(perceive=1.0, plan=16.0, jaw=4.0, suction=3.0, place=3.5, recover=2.0),
    "fast": dict(perceive=1.0, plan=1.0, jaw=4.0, suction=3.0, place=3.5, recover=2.0),
}


class Job:
    def __init__(self, end, outcome):
        self.end, self.outcome, self.cancelled = end, outcome, False


class SimCell:
    def __init__(self, contents, faults=None, timing="fast", seed=0):
        """contents: {"red_box": 3, "blue_cylinder": 2} -> what the tote really holds."""
        self.rng = np.random.default_rng(seed)
        self.f = faults or FaultConfig()
        self.t_job = TIMING[timing]
        self.t = 0.0
        self.items, self.binned, self.next_id = {}, [], 0
        for cls, n in contents.items():
            for _ in range(max(0, n - self.f.missing.get(cls, 0))):
                self.items[self.next_id] = dict(cls=cls, partner=None, moved=0)
                self.next_id += 1
        reds = [i for i, it in self.items.items() if it["cls"] == "red_box"]
        for k in range(min(self.f.merged_pairs, len(reds) // 2)):
            a, b = reds[2 * k], reds[2 * k + 1]
            self.items[a]["partner"], self.items[b]["partner"] = b, a
        self.held, self.events = None, []
        self.stats = dict(perceive=0, plan=0, grasp=0, place=0, recover=0, slips=0, drops=0)

    # ---- time -------------------------------------------------------------------------
    def clock(self):
        return self.t

    def advance(self, dt):
        self.t += dt
        for ev in [e for e in self.events if e[0] <= self.t]:
            self.events.remove(ev)
            ev[1]()

    def poll(self, job):
        if job.cancelled:
            return False
        if self.t < job.end:
            return "RUNNING"
        return job.outcome()

    def cancel(self, job):
        job.cancelled = True
        self.events = [e for e in self.events if e[2] is not job]

    def _job(self, kind, outcome, duration=None):
        self.stats[kind] += 1
        return Job(self.t + (duration if duration is not None else self.t_job[kind]), outcome)

    # ---- sensing ----------------------------------------------------------------------
    @property
    def holding(self):
        return self.held is not None

    def _merged(self, i):
        p = self.items[i]["partner"]
        return p is not None and p in self.items

    def start_perceive(self):
        snap = lambda: [dict(id=i, cls=it["cls"], merged=self._merged(i), version=it["moved"])
                        for i, it in self.items.items()]
        job = self._job("perceive", lambda: True)
        job.result = None

        def done():
            job.result = snap()
            return True
        job.outcome = done
        return job

    def start_plan(self, item_id):
        job = self._job("plan", None)

        def done():
            if item_id not in self.items:
                return False
            job.result = dict(item=item_id, version=self.items[item_id]["moved"], n=5,
                              bad=self._merged(item_id) and self.rng.random() < self.f.merged_fail)
            return True
        job.outcome = done
        return job

    # ---- acting -------------------------------------------------------------------------
    def start_grasp(self, item_id, method, plan, index=0):
        def done():
            it = self.items.get(item_id)
            if it is None or self.held is not None:
                return False
            if plan is None or plan["version"] != it["moved"]:      # the item moved since planning
                return False
            if plan["bad"]:
                return False                                         # wrong segmentation: no grasp works
            p_fail = self.f.jaw_fail if method == "jaw" else self.f.suction_fail
            if self.rng.random() < p_fail:
                return False                                         # no reachable grasp
            if self.rng.random() < self.f.slip:
                self.stats["slips"] += 1
                return True                                          # "closed" ... on nothing
            self.held = (item_id, it["cls"], it["moved"])
            del self.items[item_id]
            return True
        return self._job("grasp", done, self.t_job[method])

    def _put_back(self):
        i, cls, moved = self.held
        self.items[i] = dict(cls=cls, partner=None, moved=moved + 1)   # lands somewhere new
        self.held = None

    def start_place(self):
        job = self._job("place", None)
        if self.held is not None and self.rng.random() < self.f.drop:
            def drop():
                if self.held is not None:
                    self.stats["drops"] += 1
                    self._put_back()
            self.events.append((self.t + self.rng.uniform(0.5, 3.0), drop, job))

        def done():
            if self.held is not None:
                self.binned.append(self.held[1])
                self.held = None
            return True                                # the arm got there and opened, item or not
        job.outcome = done
        return job

    def start_recover(self):
        def done():
            if self.held is not None:
                self._put_back()
            return True
        return self._job("recover", done)
