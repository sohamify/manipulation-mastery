#!/usr/bin/env python3
"""
Capstone — turn a run log into the numbers that matter (complete).

    python3 report.py run.jsonl

Time per stage comes from each action's RUNNING -> SUCCESS/FAILURE span in the log.
"""
import json
import sys
from collections import Counter, defaultdict

LEAVES = ("Perceive", "Verify", "PlanGrasps", "NextGrasp", "GraspJaw", "GraspSuction", "JawTimeout",
          "Holding?", "PlaceInBin", "TargetGone?", "Recover")
GROUPS = {"thinking": ("Perceive", "Verify", "PlanGrasps"),
          "moving": ("GraspJaw", "GraspSuction", "PlaceInBin"),
          "returning": ("Recover",)}


def main():
    events = [json.loads(line) for line in open(sys.argv[1])]
    start, spans, fails, picks, orders = {}, defaultdict(list), Counter(), 0, {}
    for e in events:
        key = (e["order"], e["node"])
        if e["status"] == "RUNNING":
            start[key] = e["t"]
        else:
            if key in start:
                spans[e["node"]].append(e["t"] - start.pop(key))
            if e["status"] == "FAILURE" and e["node"] in LEAVES:
                fails[e["node"]] += 1
            if e["node"] == "MarkPicked" and e["status"] == "SUCCESS":
                picks += 1
        orders.setdefault(e["order"], [e["t"], e["t"]])[1] = e["t"]
    total = sum(b - a for a, b in orders.values())
    print(f"{len(orders)} orders, {picks} items picked, {total:.1f} s of order time "
          f"-> {total / max(picks, 1):.1f} s per item, {3600 * picks / max(total, 1e-9):.0f} picks/hour\n")
    print(f"{'stage':<14}{'calls':>6}{'mean s':>9}{'total s':>9}{'per item':>10}")
    for group, names in GROUPS.items():
        for n in names:
            if spans[n]:
                print(f"{n:<14}{len(spans[n]):>6}{sum(spans[n]) / len(spans[n]):>9.2f}{sum(spans[n]):>9.1f}"
                      f"{sum(spans[n]) / max(picks, 1):>10.2f}")
        g = sum(sum(spans[n]) for n in names)
        print(f"  {group:<12}{'':>6}{'':>9}{g:>9.1f}{g / max(picks, 1):>10.2f}  ({100 * g / max(total, 1e-9):.0f}%)")
    print("\nfailures by node:", dict(fails.most_common()) or "none")


if __name__ == "__main__":
    main()
