"""
Capstone C1/C2 — the order tree, tuned (YOUR CODE: TODO 7-8; capstone maths §2, §4, Module 7 item 3).
Test:  python3 -m pytest test_capstone.py -v -k "outcome or queue or tuned or accounts"
"""
from bt_core import Fallback, ReactiveSequence, RepeatUntil, Retry, Sequence, Timeout
from capstone_leaves import grasp, perceive_if_stale, place, verify
from leaves import (Fail, choose_target, holding, mark_picked, mark_unavailable, new_blackboard,
                    next_grasp, note_failure, order_resolved, plan_grasps, target_gone)
from order_tree import ready_arm


def new_order_blackboard(order):
    """A fresh blackboard for one order: {"id", "bin", "items": {cls: n}}."""
    bb = new_blackboard(order["items"])
    bb.update(order_id=order["id"], bin=order["bin"], fresh=False)
    return bb


# ---- TODO 7: the tuned tree ----------------------------------------------------------------------
def build_order_tree(bb, cell, retries=1, suction_first=True, grasp_timeout=15.0):
    methods = [Timeout("JawTimeout", grasp(bb, cell, "jaw"), grasp_timeout, cell.clock),
               grasp(bb, cell, "suction")]
    if suction_first:
        methods.reverse()
    attempt = Sequence("Attempt", [
        ready_arm(bb, cell),
        next_grasp(bb),
        Fallback("GraspIt", methods),
        holding(bb, cell),
        ReactiveSequence("Transport", [holding(bb, cell), place(bb, cell)]),
        verify(bb, cell),
        target_gone(bb),
        mark_picked(bb),
    ])
    pick_one = Sequence("PickOne", [
        ready_arm(bb, cell),
        perceive_if_stale(bb, cell),
        Fallback("GetTarget", [choose_target(bb),
                               Sequence("GiveUpOnClass", [mark_unavailable(bb), Fail("Fail")])]),
        plan_grasps(bb, cell),
        Fallback("PickTarget", [Retry("TryGrasps", attempt, retries),
                                Sequence("GiveUp", [note_failure(bb), Fail("Fail")])]),
    ])
    return RepeatUntil("FulfilOrder", pick_one, order_resolved, bb, max_failures=5)


def outcome(bb, status):
    if status.value == "FAILURE":
        return "FAILED"
    if any(n > 0 for n in bb["order"].values()):
        return "PARTIAL"
    return "FULFILLED"
