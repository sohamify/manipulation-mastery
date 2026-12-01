"""
Module 9 lab — a simulated mobile picker: drive, dock, look, pick into an onboard tray, drive, unload
(complete, given). Same job interface as the capstone cells, plus:

    start_navigate(station)   drive there (distance / speed + 2 s), may fail (blocked)  [nav_fail]
    start_dock()              10 s, may fail                                          [dock_fail]
    start_stow()              fold the arm (3 s)
    start_look()              arm to the look pose above the tote (3 s)
    start_unload()            4 s per item in the tray -> the drop station
"""
from cap_cell_sim import CapSimCell
from cell_sim import Job

STATIONS = {"tote": (0.0, 0.0), "drop": (10.0, 0.0)}


class MissionCell(CapSimCell):
    def __init__(self, contents, faults=None, timing="fast", seed=0, speed=0.3, nav_fail=0.0,
                 dock_fail=0.0, stations=None):
        super().__init__(contents, faults, timing, seed)
        self.bins["tray"] = []
        self.dropped = []
        self.speed, self.nav_fail, self.dock_fail = speed, nav_fail, dock_fail
        self.stations = stations or STATIONS
        self.at, self.docked, self.stowed = "tote", False, True
        self.stats.update(navigate=0, dock=0, stow=0, look=0, unload=0, distance=0.0)

    def _timed(self, kind, seconds, outcome):
        self.stats[kind] = self.stats.get(kind, 0) + 1
        return Job(self.t + seconds, outcome)

    def start_navigate(self, station):
        a, b = self.stations[self.at], self.stations[station]
        dist = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
        fail = self.rng.random() < self.nav_fail

        def done():
            if not self.stowed:
                return False                         # never drive with the arm out
            if fail:
                return False
            self.at, self.docked = station, False
            self.stats["distance"] += dist
            return True
        return self._timed("navigate", (dist / self.speed + 2.0) * (0.5 if fail else 1.0), done)

    def start_dock(self):
        fail = self.rng.random() < self.dock_fail

        def done():
            self.docked = not fail
            return self.docked
        return self._timed("dock", 10.0, done)

    def start_stow(self):
        def done():
            self.stowed = True
            return True
        return self._timed("stow", 3.0, done)

    def start_look(self):
        def done():
            self.stowed = False
            return self.docked and self.at == "tote"
        return self._timed("look", 3.0, done)

    def start_grasp(self, item_id, method, plan, index=0):
        self.stowed = False
        return super().start_grasp(item_id, method, plan, index)

    def start_unload(self):
        n = len(self.bins["tray"])

        def done():
            if self.at != "drop" or not self.docked:
                return False
            self.dropped += self.bins["tray"]
            self.bins["tray"] = []
            return True
        return self._timed("unload", 4.0 * max(n, 1), done)
