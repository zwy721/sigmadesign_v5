"""Audit the published files and primary paired endpoint with the Python standard library."""
import collections
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORACLE, FIXED, DYNAMIC = "ORACLE_NATIVE", "PRED_FIXED", "PRED_DYNAMIC"


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["split"], int(row["id"]), int(row["seed"]), row["arm"]


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable assertions.")
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    tasks = read_csv("TASKS.csv")
    results = read_csv("PER_TRAJECTORY_RESULTS.csv")
    assert len(results) == len(tasks) == len(set(map(key, tasks))) == 666
    assert collections.Counter(map(key, results)) == collections.Counter(map(key, tasks))
    assert json.loads((ROOT / "INTERFACE_CHECK.json").read_bytes())["passed"]
    steps = collections.defaultdict(list)
    aborted = set()
    with (ROOT / "CONDITION_TRACE.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            trajectory = key(event)
            k = int(event["k"])
            steps[trajectory].append(k)
            if event.get("aborted"):
                aborted.add(trajectory)
            elif k < 17:
                assert event["position_reset_A"] == 0
                assert event["dummy"] == 2 * len(event["selected"])
                assert event["refreshed"] == (k == 0 or (trajectory[3] == DYNAMIC and k % 2 == 0))
    assert set(steps) == set(map(key, tasks))
    pairs = collections.defaultdict(dict)
    parents = set()
    for row in results:
        identity = key(row)
        completed = row["status"] == "ok"
        assert (identity in aborted) == (not completed)
        assert steps[identity] == list(range(int(row["NFE"]) + 1))
        if completed:
            assert int(row["NFE"]) == 17
        if row["split"] == "MAIN" and int(row["N"]) > 1:
            passed = (completed and int(row["output_n"]) > 0 and
                      all(row[k] == "1" for k in ("all_atoms", "connected", "valid",
                                                   "geometry", "collision_ok", "region_ok")))
            assert int(row["success"]) == int(passed)
            parents.add(row["parent"])
            pairs[identity[1:3]][row["arm"]] = int(passed)
    assert len(parents) == 58 and len(pairs) == 180
    totals = {arm: sum(group[arm] for group in pairs.values()) for arm in (ORACLE, FIXED, DYNAMIC)}
    deltas = collections.Counter(group[DYNAMIC] - group[FIXED] for group in pairs.values())
    summary = {r["arm"]: r for r in read_csv("SUMMARY.csv")
               if r["split"] == "MAIN" and r["stratum"] == "multi"}
    for arm, count in totals.items():
        assert count == int(summary[arm]["successes"]) and int(summary[arm]["n"]) == len(pairs)
    diff = summary["DYNAMIC-FIXED"]
    assert (deltas[1], deltas[-1]) == (int(diff["win"]), int(diff["loss"]))
    delta_pp = 100 * (deltas[1] - deltas[-1]) / len(pairs)
    assert abs(delta_pp - float(diff["delta_pp"])) < 1e-9
    print("PASS", len(results), "trajectories,", len(aborted), "aborted,",
          sum(map(len, steps.values())), "events,", len(parents), "parents")
    print(totals, "per", len(pairs), "main multi-fragment trials")
    print(f"DYNAMIC - FIXED = {delta_pp:+.2f} pp, {deltas[1]} wins, {deltas[-1]} losses")


if __name__ == "__main__":
    main()
