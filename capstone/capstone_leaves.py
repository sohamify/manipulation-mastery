"""
Capstone — the leaves that change from Module 7 (complete, given). Everything else: leaves.py.

    perceive_if_stale : skip the camera if the last frame is still valid (maths §2: Verify's frame
                        IS the next pick's Perceive - nothing moved in between)
    grasp / place     : mark the frame stale when the arm moves; place() goes to the ORDER's bin
                        and leaves the arm "clean" above it - no trip back to READY (maths §2)
"""
from leaves import _job_action


def perceive_if_stale(bb, cell, name="Perceive"):
    def start(b):
        if b.get("fresh"):
            return "cached"
        return cell.start_perceive()

    def poll(job):
        from bt_core import F, R, S
        if job == "cached":
            return S
        r = cell.poll(job)
        if r == "RUNNING":
            return R
        if r:
            bb["items"], bb["fresh"] = job.result, True
        return S if r else F
    from bt_core import Action
    return Action(name, start, poll, bb, cancel=lambda j: None if j == "cached" else cell.cancel(j))


def grasp(bb, cell, method):
    def start(b):
        b["dirty"], b["fresh"] = True, False
        return cell.start_grasp(b["target"], method, b["plan"], b["grasp_index"])
    return _job_action(f"Grasp{method.capitalize()}", bb, cell, start)


def place(bb, cell):
    def start(b):
        b["dirty"], b["fresh"] = True, False
        return cell.start_place(b["bin"])

    def ok(b, job):
        b["dirty"] = False            # above the bin with an empty hand: a fine start for the next pick
    return _job_action("PlaceInBin", bb, cell, start, ok)


def verify(bb, cell):
    def ok(b, job):
        b["items"], b["fresh"] = job.result, True
    return _job_action("Verify", bb, cell, lambda b: cell.start_perceive(), ok)
