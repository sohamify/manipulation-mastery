"""Module 7 tests: python3 -m pytest test_bt.py -v"""
from collections import Counter

import pytest

from bt_core import F, R, S, Fallback, Inverter, Node, ReactiveSequence, Retry, Sequence, Timeout, Tree
from cell_sim import PRESETS, SimCell
from leaves import new_blackboard
from order_tree import build_script, build_tree


class Script(Node):
    """A test leaf: returns the given statuses one per tick (the last one repeats)."""

    def __init__(self, name, *statuses):
        super().__init__(name)
        self.seq, self.ticks, self.halts = list(statuses), 0, 0

    def update(self):
        s = self.seq[min(self.ticks, len(self.seq) - 1)]
        self.ticks += 1
        return s

    def on_halt(self):
        self.halts += 1


# ---- §1 Sequence ------------------------------------------------------------------------
def test_sequence_and():
    a, b, c = Script("a", S), Script("b", F), Script("c", S)
    assert Sequence("s", [a, b, c]).tick() == F
    assert c.ticks == 0                                  # stops at the first FAILURE


def test_sequence_memory_resumes():
    a, b = Script("a", S), Script("b", R, R, S)
    seq = Sequence("s", [a, b])
    assert [seq.tick() for _ in range(3)] == [R, R, S]
    assert a.ticks == 1                                  # a is NOT re-ticked while b runs
    assert seq.tick() == S and a.ticks == 2              # finished: starts again from a


def test_sequence_restarts_after_failure():
    a, b = Script("a", S), Script("b", F, S)
    seq = Sequence("s", [a, b])
    assert seq.tick() == F
    assert seq.tick() == S and a.ticks == 2               # ticked again WITHOUT a reset: from child 0


# ---- §1 ReactiveSequence ------------------------------------------------------------------
def test_reactive_rechecks_and_halts():
    cond, act = Script("ok?", S, S, F), Script("move", R)
    rs = ReactiveSequence("rs", [cond, act])
    assert rs.tick() == R and rs.tick() == R
    assert rs.tick() == F                                # the condition failed on tick 3 ...
    assert cond.ticks == 3 and act.ticks == 2            # ... checked EVERY tick
    assert act.halts == 1                                # ... and the running move was halted


# ---- §1 Fallback ------------------------------------------------------------------------------
def test_fallback_or():
    a, b, c = Script("a", F), Script("b", S), Script("c", S)
    assert Fallback("f", [a, b, c]).tick() == S
    assert c.ticks == 0
    assert Fallback("f", [Script("x", F), Script("y", F)]).tick() == F


def test_fallback_memory_resumes():
    a, b = Script("a", F), Script("b", R, S)
    fb = Fallback("f", [a, b])
    assert [fb.tick(), fb.tick()] == [R, S]
    assert a.ticks == 1


# ---- §1 decorators ------------------------------------------------------------------------------
def test_retry_succeeds_on_third_attempt():
    child = Script("try", F, F, S)
    r = Retry("r", child, 3)
    assert [r.tick(), r.tick(), r.tick()] == [R, R, S]    # RUNNING between attempts, not a loop


def test_retry_gives_up():
    r = Retry("r", Script("try", F), 2)
    assert [r.tick(), r.tick()] == [R, F]
    assert [r.tick(), r.tick()] == [R, F]                 # counter reset after giving up


def test_retry_resets_composite_child():
    calls = Counter()

    class Count(Script):
        def update(self):
            calls[self.name] += 1
            return super().update()
    seq = Sequence("s", [Count("first", S), Count("second", F, S)])
    r = Retry("r", seq, 3)
    assert r.tick() == R and r.tick() == S
    assert calls["first"] == 2                            # the retried Sequence starts from child 0


def test_timeout_halts_child():
    t = [0.0]
    child = Script("slow", R)
    to = Timeout("to", child, 1.0, lambda: t[0])
    assert to.tick() == R
    t[0] = 0.5
    assert to.tick() == R
    t[0] = 1.2
    assert to.tick() == F and child.halts == 1


def test_inverter():
    assert Inverter("i", Script("x", S)).tick() == F
    assert Inverter("i", Script("x", F)).tick() == S
    assert Inverter("i", Script("x", R)).tick() == R


def test_halt_propagates_down():
    inner = Script("move", R)
    rs = ReactiveSequence("rs", [Script("ok?", S, F), Sequence("work", [Script("a", S), inner])])
    assert rs.tick() == R and rs.tick() == F
    assert inner.halts == 1                               # halted through the Sequence


# ---- the order tree (TODO 5) --------------------------------------------------------------------
def run(tree_builder, faults, seed, order=None, contents=None):
    contents = contents or {"red_box": 3, "blue_cylinder": 2}
    order = order or {"red_box": 2, "blue_cylinder": 2}
    cell = SimCell(contents, PRESETS[faults], "fast", seed)
    bb = new_blackboard(order)
    tree = Tree(tree_builder(bb, cell), cell.clock)
    status = None
    while cell.t < 900:
        status = tree.tick()
        if status != R:
            break
        cell.advance(0.1)
    return status, bb, cell


def test_tree_no_faults():
    status, bb, cell = run(build_tree, "none", 0)
    assert status == S and Counter(cell.binned) == Counter(red_box=2, blue_cylinder=2)
    assert cell.stats["grasp"] == 4 and cell.t == pytest.approx(49.0, abs=0.15)


def test_tree_reports_missing_items():
    status, bb, cell = run(build_tree, "missing", 0)
    assert status == S and bb["unavailable"] == {"blue_cylinder"}
    assert Counter(cell.binned) == Counter(red_box=2, blue_cylinder=1)


def test_tree_never_believes_a_slip():
    for seed in range(30):
        status, bb, cell = run(build_tree, "realistic", seed)
        assert Counter(bb["picked"]) == Counter(cell.binned)   # its count always matches the bin


def test_tree_beats_script():
    good = lambda b: sum(run(b, "realistic", s)[0] == S and
                         Counter(run(b, "realistic", s)[2].binned) == Counter(red_box=2, blue_cylinder=2)
                         for s in range(20))
    assert good(build_tree) >= 18 and good(build_script) <= 10
