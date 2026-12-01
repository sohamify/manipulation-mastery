"""
Module 7 lab — the leaves of the order tree (complete, given).

Every leaf talks to the cell through the same small interface (cell_sim.SimCell or
ros_cell.RosCell) and to other leaves only through the blackboard `bb` (a dict):
    order        {cls: how many still to pick}       unavailable  {cls, ...} we gave up on
    items        last perception: [dict(id, cls, merged, ...)]
    target       item id being picked                 target_cls   its class
    plan         grasp plan for the target            grasp_index  which grasp we are on
    failures     {item id: failed PickOne count}      picked       [cls, ...] in the bin
    dirty        the arm moved since the last recover (it may not be at READY)
"""
from bt_core import Action, Condition, Node, F, R, S

MAX_ITEM_FAILS = 3          # give up on one item after this many failed PickOnes


def new_blackboard(order):
    return dict(order=dict(order), unavailable=set(), items=[], target=None, target_cls=None,
                plan=None, grasp_index=-1, failures={}, picked=[], dirty=False)


def order_resolved(bb):
    return all(n <= 0 or c in bb["unavailable"] for c, n in bb["order"].items())


def _job_action(name, bb, cell, start, on_ok=None):
    """An Action around a cell job: RUNNING while the job runs, then SUCCESS/FAILURE."""
    def poll(job):
        r = cell.poll(job)
        if r == "RUNNING":
            return R
        if r and on_ok:
            on_ok(bb, job)
        return S if r else F
    return Action(name, lambda b: start(b), poll, bb, cancel=cell.cancel)


def _instant(name, bb, fn):
    """An Action that finishes on its first tick: fn(bb) -> bool."""
    return Action(name, lambda b: fn(b), lambda ok: S if ok else F, bb)


class Fail(Node):
    def update(self):
        return F


# ---- conditions -----------------------------------------------------------------------
def order_done(bb):
    return Condition("OrderDone?", order_resolved, bb)


def holding(bb, cell):
    return Condition("Holding?", lambda b: cell.holding, bb)


def target_gone(bb):
    return Condition("TargetGone?", lambda b: all(i["id"] != b["target"] for i in b["items"]), bb)


def arm_clean(bb, cell):
    return Condition("ArmClean?", lambda b: not b["dirty"] and not cell.holding, bb)


# ---- actions ----------------------------------------------------------------------------
def perceive(bb, cell, name="Perceive"):
    def ok(b, job):
        b["items"] = job.result
    return _job_action(name, bb, cell, lambda b: cell.start_perceive(), ok)


def choose_target(bb):
    def fn(b):
        need = {c for c, n in b["order"].items() if n > 0 and c not in b["unavailable"]}
        cands = [i for i in b["items"] if i["cls"] in need
                 and b["failures"].get(i["id"], 0) < MAX_ITEM_FAILS]
        if not cands:
            return False
        # clean items first (maths §8: a merged blob may split once a neighbour is gone),
        # then the least-failed, then the lowest id (deterministic)
        best = min(cands, key=lambda i: (i["merged"], b["failures"].get(i["id"], 0), i["id"]))
        b["target"], b["target_cls"] = best["id"], best["cls"]
        b.setdefault("chosen", []).append((best["id"], best["cls"], best["merged"]))
        return True
    return _instant("ChooseTarget", bb, fn)


def mark_unavailable(bb):
    def fn(b):
        new = set()
        for c, n in b["order"].items():
            if n > 0 and c not in b["unavailable"]:
                left = [i for i in b["items"] if i["cls"] == c
                        and b["failures"].get(i["id"], 0) < MAX_ITEM_FAILS]
                if not left:
                    new.add(c)
        b["unavailable"] |= new
        return bool(new)
    return _instant("MarkUnavailable", bb, fn)


def plan_grasps(bb, cell):
    def ok(b, job):
        b["plan"], b["grasp_index"] = job.result, -1
    return _job_action("PlanGrasps", bb, cell, lambda b: cell.start_plan(b["target"]), ok)


def next_grasp(bb):
    def fn(b):
        b["grasp_index"] += 1
        return b["plan"] is not None and b["grasp_index"] < b["plan"]["n"]
    return _instant("NextGrasp", bb, fn)


def grasp(bb, cell, method):
    def start(b):
        b["dirty"] = True
        return cell.start_grasp(b["target"], method, b["plan"], b["grasp_index"])
    return _job_action(f"Grasp{method.capitalize()}", bb, cell, start)


def place(bb, cell):
    def start(b):
        b["dirty"] = True
        return cell.start_place()
    return _job_action("PlaceInBin", bb, cell, start)


def recover(bb, cell):
    def ok(b, job):
        b["dirty"] = False
    return _job_action("Recover", bb, cell, lambda b: cell.start_recover(), ok)


def mark_picked(bb):
    def fn(b):
        b["order"][b["target_cls"]] -= 1
        b["picked"].append(b["target_cls"])
        return True
    return _instant("MarkPicked", bb, fn)


def note_failure(bb):
    def fn(b):
        b["failures"][b["target"]] = b["failures"].get(b["target"], 0) + 1
        return True
    return _instant("NoteFailure", bb, fn)
