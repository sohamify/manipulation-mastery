"""
Module 7 lab — the order-fulfilment tree (YOUR CODE: TODO 5, maths §8).
Build it from the leaves in leaves.py and the nodes in bt_core.py.
Run:  python3 run_order.py          (one order, traced)
      python3 -m pytest test_bt.py -v -k tree
"""
from bt_core import Fallback, ReactiveSequence, RepeatUntil, Retry, Sequence, Timeout
from leaves import (Fail, arm_clean, choose_target, grasp, holding, mark_picked, mark_unavailable,
                    next_grasp, note_failure, order_resolved, perceive, place, plan_grasps, recover,
                    target_gone)


def ready_arm(bb, cell, name="ReadyArm"):
    return Fallback(name, [arm_clean(bb, cell), recover(bb, cell)])


# ---- TODO 5: build the tree ----------------------------------------------------------------
def build_tree(bb, cell, retries=3, suction_first=False, reactive_transport=True, grasp_timeout=15.0):
    methods = [Timeout("JawTimeout", grasp(bb, cell, "jaw"), grasp_timeout, cell.clock),
               grasp(bb, cell, "suction")]
    if suction_first:
        methods.reverse()
    transport_kind = ReactiveSequence if reactive_transport else Sequence
    attempt = Sequence("Attempt", [
        ready_arm(bb, cell),                              # §8: each retry starts clean ...
        next_grasp(bb),                                   # ... and DIFFERENT (§5)
        Fallback("GraspIt", methods),                     # §4: ordered by t/p
        holding(bb, cell),                                # the gripper sensor catches slips
        transport_kind("Transport", [holding(bb, cell), place(bb, cell)]),   # §1: halt on a drop
        perceive(bb, cell, "Verify"),                     # trust the camera, not the arm
        target_gone(bb),
        mark_picked(bb),
    ])
    pick_one = Sequence("PickOne", [
        ready_arm(bb, cell),
        perceive(bb, cell),
        Fallback("GetTarget", [choose_target(bb),
                               Sequence("GiveUpOnClass", [mark_unavailable(bb), Fail("Fail")])]),
        plan_grasps(bb, cell),
        Fallback("PickTarget", [Retry("TryGrasps", attempt, retries),
                                Sequence("GiveUp", [note_failure(bb), Fail("Fail")])]),
    ])
    return RepeatUntil("FulfilOrder", pick_one, order_resolved, bb, max_failures=5)


def build_script(bb, cell):
    """What Modules 3-6 did, as a tree: one path, no checks, stop at the first failure."""
    pick_one = Sequence("ScriptPick", [perceive(bb, cell), choose_target(bb), plan_grasps(bb, cell),
                                       next_grasp(bb), grasp(bb, cell, "jaw"), place(bb, cell),
                                       mark_picked(bb)])
    return RepeatUntil("ScriptOrder", pick_one, order_resolved, bb, max_failures=0)
