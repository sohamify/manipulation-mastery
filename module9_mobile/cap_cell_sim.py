"""Capstone — the Module 7 simulated cell with two bins and fuller totes (complete, given)."""
from cell_sim import FaultConfig, PRESETS, SimCell, TIMING  # noqa: F401  (re-exported)

BINS = ("A", "B")


class CapSimCell(SimCell):
    """SimCell, but place() takes a bin, and the bin contents are kept per bin."""

    def __init__(self, contents, faults=None, timing="fast", seed=0):
        super().__init__(contents, faults, timing, seed)
        self.bins = {b: [] for b in BINS}
        self.current_bin = "A"            # used when a Module 7 tree calls start_place() without a bin

    def start_place(self, bin_id=None):
        bin_id = bin_id or self.current_bin
        job = super().start_place()
        before = len(self.binned)
        inner = job.outcome

        def done():
            r = inner()
            if len(self.binned) > before:            # an item really went in: record which bin
                self.bins[bin_id].append(self.binned[-1])
            return r
        job.outcome = done
        return job
