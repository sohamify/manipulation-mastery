"""Module 9 lab — mission_tree.py: the fetch mission (YOUR CODE: TODO 9; concepts §8, maths §8)."""
from bt_core import Fallback, RepeatUntil, Retry, Sequence
from capstone_tree import build_order_tree
from leaves import Fail, _instant, _job_action


def new_mission_blackboard(order, capacity):
    """order: {cls: n}. A trip fills at most `capacity` items; bb["order"] is the CURRENT trip's
    sub-order, so the capstone tree works on it unchanged."""
    from capstone_tree import new_order_blackboard
    bb = new_order_blackboard(dict(id="mission", bin="tray", items={c: 0 for c in order}))
    bb.update(mission_order=dict(order), mission_left=dict(order), capacity=capacity,
              delivered={c: 0 for c in order}, short=set())
    return bb


def mission_done(bb):
    """Done when everything ordered has been DELIVERED (or reported short) - picked is not enough."""
    return all(bb["delivered"][c] >= n or c in bb["short"] for c, n in bb["mission_order"].items())


# ---- given leaves ---------------------------------------------------------------------------------
def plan_trip(bb):
    """Load the next trip: up to `capacity` items of what the mission still needs."""
    def fn(b):
        room, sub = b["capacity"], {}
        for c, n in b["mission_left"].items():
            if c in b["short"]:
                continue
            k = min(n, room)
            sub[c], room = k, room - k
        b["order"] = sub
        b["picked"], b["unavailable"] = [], set()
        return sum(sub.values()) > 0
    return _instant("PlanTrip", bb, fn)


def close_trip(bb):
    """What this trip actually picked comes off the mission; what was unavailable becomes a shortage."""
    def fn(b):
        for c in b["picked"]:
            b["mission_left"][c] -= 1
        b["short"] |= set(b["unavailable"])
        b["carried"] = b.get("carried", []) + list(b["picked"])   # a FAILED trip's picks are still in the tray
        return True
    return _instant("CloseTrip", bb, fn)


def deliver(bb):
    def fn(b):
        for c in b.get("carried", []):
            b["delivered"][c] += 1
        b["carried"] = []
        return True
    return _instant("Deliver", bb, fn)


def navigate(bb, cell, station):
    return _job_action(f"NavigateTo({station})", bb, cell, lambda b: cell.start_navigate(station))


def dock(bb, cell):
    def start(b):
        b["fresh"] = False
        return cell.start_dock()
    return _job_action("Dock", bb, cell, start)


def stow(bb, cell):
    return _job_action("Stow", bb, cell, lambda b: cell.start_stow())


def look(bb, cell):
    def start(b):
        b["fresh"], b["dirty"] = False, False
        return cell.start_look()
    return _job_action("Look", bb, cell, start)


def unload(bb, cell):
    return _job_action("Unload", bb, cell, lambda b: cell.start_unload())


# ---- TODO 9: the mission tree --------------------------------------------------------------------
def build_mission_tree(bb, cell, nav_retries=2, dock_retries=2):
    """The whole fetch mission, one trip per tick of the outer loop:

        RepeatUntil(mission_done, max_failures=3)
          Sequence Trip
            PlanTrip
            GoTo(tote):  Stow -> Retry(Navigate) -> Retry(Dock)      never drive with the arm out
            Look                                                      coarse -> fine (maths §3)
            Fallback PickTrip: [ Module 8's build_order_tree on this trip's sub-order,
                                 Sequence(CloseTrip, Fail) ]          a failed trip still books its picks
            CloseTrip
            GoTo(drop)
            Unload
            Deliver

    Every leaf you need is above; RepeatUntil / Retry / Fallback / Sequence are your Module 7 bt_core."""
    def go_to(station):
        return Sequence(f"GoTo({station})", [
            stow(bb, cell),                                              # never drive with the arm out
            Retry(f"RetryNavigate({station})", navigate(bb, cell, station), nav_retries),
            Retry(f"RetryDock({station})", dock(bb, cell), dock_retries),
        ])

    pick_trip = Fallback("PickTrip", [
        build_order_tree(bb, cell),
        Sequence("BookFailedTrip", [close_trip(bb), Fail("Fail")]),     # a failed trip still books its picks
    ])
    trip = Sequence("Trip", [
        plan_trip(bb),
        go_to("tote"),
        look(bb, cell),
        pick_trip,
        close_trip(bb),
        go_to("drop"),
        unload(bb, cell),
        deliver(bb),
    ])
    return RepeatUntil("Mission", trip, mission_done, bb, max_failures=3)
