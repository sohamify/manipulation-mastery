"""
Module 7 lab — a small behaviour-tree engine (YOUR CODE: TODO 1-4, maths §1).

The same semantics py_trees and BehaviorTree.CPP implement, in ~150 lines you can read.
Run the tests after each TODO:   python3 -m pytest test_bt.py -v -k "sequence"   (etc.)
"""
from enum import Enum


class Status(Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RUNNING = "RUNNING"


S, F, R = Status.SUCCESS, Status.FAILURE, Status.RUNNING


# ---- given: the base class and leaves ------------------------------------------------
class Node:
    """Every node: tick() -> Status, halt() stops a RUNNING node. `status` keeps the last result."""

    def __init__(self, name):
        self.name = name
        self.status = None
        self.children = []
        self.tracer = None           # set by Tree: called as tracer(node, status) on every change

    def tick(self):
        s = self.update()
        if self.tracer and (s != self.status or (s != R and isinstance(self, Action))):
            self.tracer(self, s)          # log changes, and every finished Action
        self.status = s
        return s

    def update(self):
        raise NotImplementedError

    def halt(self):
        """Stop this node (and anything below it) if it is RUNNING. Leaves override on_halt()."""
        if self.status == R:
            for c in self.children:
                c.halt()
            self.on_halt()
        self.reset()

    def on_halt(self):
        pass

    def reset(self):
        """Forget progress (indexes, counters) so the next tick starts fresh."""
        self.status = None


class Condition(Node):
    """fn(bb) -> bool. Instant: SUCCESS or FAILURE, never RUNNING (maths §7)."""

    def __init__(self, name, fn, bb):
        super().__init__(name)
        self.fn, self.bb = fn, bb

    def update(self):
        return S if self.fn(self.bb) else F


class Action(Node):
    """Wraps an asynchronous job. start(bb) launches it and returns a handle;
    poll(handle) -> Status (RUNNING while it works); cancel(handle) on halt."""

    def __init__(self, name, start, poll, bb, cancel=None):
        super().__init__(name)
        self._start, self._poll, self._cancel, self.bb = start, poll, cancel, bb
        self.handle = None

    def update(self):
        if self.handle is None:
            self.handle = self._start(self.bb)
        s = self._poll(self.handle)
        if s != R:
            self.handle = None
        return s

    def on_halt(self):
        if self.handle is not None and self._cancel:
            self._cancel(self.handle)

    def reset(self):
        super().reset()
        self.handle = None


# ---- TODO 1: Sequence (with memory) -------------------------------------------------
class Sequence(Node):
    def __init__(self, name, children):
        super().__init__(name)
        self.children = list(children)
        self.i = 0

    def update(self):
        """Memory sequence (§1): tick children[self.i], self.i onward.
        RUNNING -> return RUNNING (keep self.i: resume here next tick)
        FAILURE -> self.i = 0, return FAILURE
        SUCCESS -> self.i += 1, next child.  All succeeded -> self.i = 0, return SUCCESS"""
        while self.i < len(self.children):
            s = self.children[self.i].tick()
            if s == R:
                return R                    # keep self.i: resume HERE next tick
            if s == F:
                self.i = 0
                return F
            self.i += 1
        self.i = 0
        return S

    def reset(self):
        super().reset()
        self.i = 0


# ---- TODO 2: ReactiveSequence ----------------------------------------------------------
class ReactiveSequence(Node):
    def __init__(self, name, children):
        super().__init__(name)
        self.children = list(children)

    def update(self):
        """Reactive sequence (§1): tick EVERY child from the first, every tick.
        The first child that is not SUCCESS: halt() every LATER child, return its status.
        All succeeded -> SUCCESS."""
        for k, c in enumerate(self.children):
            s = c.tick()
            if s != S:
                for later in self.children[k + 1:]:
                    later.halt()            # anything after us may be mid-job: stop it
                return s
        return S


# ---- TODO 3: Fallback (with memory) ------------------------------------------------------
class Fallback(Node):
    def __init__(self, name, children):
        super().__init__(name)
        self.children = list(children)
        self.i = 0

    def update(self):
        """Memory fallback (§1): the mirror of Sequence.
        RUNNING -> RUNNING (keep self.i);  SUCCESS -> self.i = 0, SUCCESS;
        FAILURE -> next child.  All failed -> self.i = 0, FAILURE"""
        while self.i < len(self.children):
            s = self.children[self.i].tick()
            if s == R:
                return R
            if s == S:
                self.i = 0
                return S
            self.i += 1
        self.i = 0
        return F

    def reset(self):
        super().reset()
        self.i = 0


# ---- TODO 4: decorators ---------------------------------------------------------------
class Retry(Node):
    def __init__(self, name, child, n):
        super().__init__(name)
        self.children = [child]
        self.n = n
        self.k = 0

    def update(self):
        """Retry(n) (§1): tick the child.
        RUNNING -> RUNNING;  SUCCESS -> self.k = 0, SUCCESS
        FAILURE -> self.k += 1; if self.k < self.n: reset the child and return RUNNING
                   (the next attempt starts on the NEXT tick); else self.k = 0, FAILURE"""
        s = self.children[0].tick()
        if s == R:
            return R
        if s == S:
            self.k = 0
            return S
        self.k += 1
        if self.k < self.n:
            self.children[0].reset()        # the next attempt starts fresh ...
            return R                         # ... on the NEXT tick
        self.k = 0
        return F

    def reset(self):
        super().reset()
        self.k = 0


class Timeout(Node):
    def __init__(self, name, child, seconds, clock):
        super().__init__(name)
        self.children = [child]
        self.seconds = seconds
        self.clock = clock
        self.t0 = None

    def update(self):
        """Timeout (§1): remember self.t0 = self.clock() on the first tick of a run.
        Tick the child. If it is still RUNNING and clock() - t0 > seconds: halt() the child,
        clear t0, return FAILURE. When the child finishes, clear t0 and return its status."""
        if self.t0 is None:
            self.t0 = self.clock()
        s = self.children[0].tick()
        if s == R and self.clock() - self.t0 > self.seconds:
            self.children[0].halt()
            self.t0 = None
            return F
        if s != R:
            self.t0 = None
        return s

    def reset(self):
        super().reset()
        self.t0 = None


class Inverter(Node):
    def __init__(self, name, child):
        super().__init__(name)
        self.children = [child]

    def update(self):
        """SUCCESS <-> FAILURE; RUNNING stays RUNNING."""
        return {S: F, F: S, R: R}[self.children[0].tick()]


# ---- given: a tree runner with a trace -----------------------------------------------------
class Tree:
    def __init__(self, root, clock):
        self.root, self.clock, self.log = root, clock, []
        self._wire(root)

    def _wire(self, n, depth=0):
        n.tracer = lambda node, s: self.log.append((self.clock(), node.name, s.value))
        n.depth = depth
        for c in n.children:
            self._wire(c, depth + 1)

    def tick(self):
        return self.root.tick()

    def render(self, node=None, indent=""):
        node = node or self.root
        kind = type(node).__name__
        mark = {"Sequence": "->", "ReactiveSequence": "=>", "Fallback": "?", "Retry": "Retry",
                "Timeout": "Timeout", "Inverter": "!", "Condition": "(c)", "Action": "(a)",
                "Fail": "(x)", "RepeatUntil": "RepeatUntil"}.get(kind, kind)
        extra = f"({node.n})" if kind == "Retry" else (f"({node.seconds}s)" if kind == "Timeout" else "")
        lines = [f"{indent}{mark}{extra} {node.name}"]
        for c in node.children:
            lines += self.render(c, indent + "    ").splitlines()
        return "\n".join(lines)


class RepeatUntil(Node):
    """Re-run the child until done(bb) is true (-> SUCCESS). Each time the child finishes it is
    reset and run again. More than max_failures FAILUREs in a row -> FAILURE (call a human)."""

    def __init__(self, name, child, done, bb, max_failures=5):
        super().__init__(name)
        self.children = [child]
        self.done, self.bb, self.max_failures, self.fails = done, bb, max_failures, 0

    def update(self):
        if self.done(self.bb):
            return S
        s = self.children[0].tick()
        if s == R:
            return R
        self.fails = 0 if s == S else self.fails + 1
        self.children[0].reset()
        if self.done(self.bb):
            return S
        return F if self.fails > self.max_failures else R