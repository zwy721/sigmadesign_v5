"""Check compatibility of already stored labels. Reads the training SQLite file without running a model."""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
import sqlite3

from sigmadesign.joint.runtime import sha
from sigmadesign5.templates import legal_options
from common import ORIGINAL, arguments, load_pt, read_json, write_json


def index_patterns(bodies):
    support = {}
    for key, body in bodies.items():
        bits = [0] * len(body["codes"])
        for index, pattern in enumerate(body["patterns"]):
            for candidate in pattern:
                bits[candidate] |= 1 << index
        support[key] = bits
    return support


def feasible(keys, edges, support):
    """Bit k in a fragment's mask permits its k-th published pattern. Edges use local IDs."""
    masks = [-1] * len(keys)
    used = [set() for _ in keys]
    for f, g, pairs in edges:
        a, b = support[keys[f]], support[keys[g]]
        ma = mb = 0
        for x, y in pairs:
            ma |= a[x]
            mb |= b[y]
        masks[f] &= ma
        masks[g] &= mb
        if not masks[f] or not masks[g]:
            return False

    def choose(remaining):
        if not remaining:
            return True
        possible = []
        for f, g, pairs in remaining:
            a, b = support[keys[f]], support[keys[g]]
            allowed = [(x, y) for x, y in pairs if a[x] & masks[f] and b[y] & masks[g]
                       and x not in used[f] and y not in used[g]]
            if not allowed:
                return False
            possible.append((f, g, allowed))
        best = min(range(len(possible)), key=lambda i: len(possible[i][2]))
        f, g, options = possible.pop(best)
        old_f, old_g = masks[f], masks[g]
        for x, y in options:
            masks[f], masks[g] = old_f & support[keys[f]][x], old_g & support[keys[g]][y]
            used[f].add(x)
            used[g].add(y)
            if choose(possible):
                return True
            used[f].remove(x)
            used[g].remove(y)
            masks[f], masks[g] = old_f, old_g
        return False

    return choose(edges)


def checker(directory):
    bodies = load_pt(directory / "bodies.pt")
    support = index_patterns(bodies)
    codes = {k: list(map(tuple, body["codes"].tolist())) for k, body in bodies.items()}

    @lru_cache(maxsize=65536)
    def same_chemistry(left, sa, right, sb, condition):
        legal = legal_options(bodies[left], sa, bodies[right], sb)
        return tuple((x, y) for x, y, kind in legal.tolist() if kind == 1 and codes[left][x] == condition)

    def check(row, *, projection=False):
        targets = row["targets"]
        all_bonds = targets["bonds"]
        if not projection and (any(r["bond"] != 1 for r in all_bonds) or
                               any(r["bond"] != "SINGLE" for r in targets["unreachable"])):
            return "non_single_present"
        bonds = [r for r in all_bonds if r["bond"] == 1]
        if any(r["bond"] == "SINGLE" for r in targets["unreachable"]) or any(not r["equivalent"] for r in bonds):
            return "incomplete_single_labels"
        if not bonds:
            return "empty"
        keys = [r["body"] for r in row["inputs"]["fragments"]]
        local, chemical = [], []
        for bond in bonds:
            (f, sa), (g, sb) = bond["ends"]
            if f == g:
                raise ValueError("Expected cross-fragment pairs only")
            tied = list(map(tuple, bond["equivalent"]))
            local.append((f, g, tied))
        if feasible(keys, local, support):
            return "joint_gold"
        # Same bond, site, reciprocal port conditions and length tolerance. Only drop the local RMS cutoff.
        for bond, (f, g, tied) in zip(bonds, local, strict=True):
            (_, sa), (_, sb) = bond["ends"]
            condition = codes[keys[f]][tied[0][0]]
            pairs = same_chemistry(keys[f], sa, keys[g], sb, condition)
            if not set(tied).issubset(pairs):
                raise ValueError("Local supervision contains an invalid pair")
            chemical.append((f, g, pairs))
        return "chemistry_only" if feasible(keys, chemical, support) else "no_joint_chemistry"

    return check


def rows(folder):
    manifest = read_json(folder / "manifest.json")
    for name in ("official.sqlite", "bodies.pt"):
        if sha(folder / name) != manifest["files"][name]:
            raise ValueError(f"Wrong input {folder / name}")
    db = sqlite3.connect((folder / "official.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        for idx, payload in db.execute("SELECT id,record FROM examples WHERE ok=1 ORDER BY id"):
            item = json.loads(payload)
            if idx != item["id"]:
                raise ValueError("Misaligned row")
            yield item
    finally:
        db.close()


def run(out):
    with (out / "JOINT_CHEMISTRY.csv").open() as stream:
        reference = {int(r["id"]): ("joint_gold" if r["geometry_ties"] == "True" else
                     "chemistry_only" if r["true_chemistry"] == "True" else "no_joint_chemistry")
                     for r in csv.DictReader(stream)}
    check_test = checker(out / "prepared/test")
    verified = {}
    for r in rows(out / "prepared/test"):
        result = check_test(r, projection=True)
        if result not in {"empty", "incomplete_single_labels"}:
            verified[r["id"]] = result
    if verified != reference:
        raise ValueError("The independent pattern search disagrees with the test witnesses")
    folder = ORIGINAL / "data/train"
    check = checker(folder)
    counts = Counter()
    parents = defaultdict(set)
    by_degree = defaultdict(Counter)
    single_parents = defaultdict(set)
    target = out / "cache/training_label_status.csv"
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "parent_graph_id", "status"])
        for r in rows(folder):
            status = check(r)
            parent = r["source"]["graph_id"]
            parents[status].add(parent)
            counts[status] += 1
            writer.writerow([r["id"], parent, status])
            if status in {"joint_gold", "chemistry_only", "no_joint_chemistry"}:
                degrees = Counter(f for bond in r["targets"]["bonds"] for f, _ in bond["ends"])
                by_degree[max(degrees.values())][status] += 1
                single_parents[parent].add(status)
            if counts.total() % 20000 == 0:
                print("Checked", counts.total(), dict(counts), flush=True)
    if counts.total() != read_json(folder / "manifest.json")["accepted"]:
        raise ValueError("Not all accepted complexes were audited")
    complete = sum(sum(n.values()) for n in by_degree.values())
    summary = dict(
        definitions=dict(population="Accepted records counted once, before training resampling. Fixed indexed sites.",
            exclusion_order=["non_single_present", "incomplete_single_labels", "empty"],
            joint_gold="every Single has a simultaneous choice in the stored equivalent sets",
            chemistry_only="only after removing the per-edge 0.05 A geometry cutoff, keeping true chemistry",
            no_joint_chemistry="no simultaneous solution even with the correct local chemistry and no geometry cutoff",
            algorithm="exact search with a bit set per fragment and distinct candidate IDs; no search budget"),
        training_complexes=counts.total(), counts=counts, complete_singles=complete,
        correct_chemistry_feasible=counts["joint_gold"] + counts["chemistry_only"],
        parents_by_status_nonexclusive={k: len(v) for k, v in parents.items()},
        complete_distinct_parents=len(single_parents),
        parents_with_multiple_statuses=sum(len(v) > 1 for v in single_parents.values()),
        by_max_fragment_degree=dict(sorted(by_degree.items())),
        test_cases_checked_with_independent_solver=len(verified), test_counts=Counter(verified.values()),
        detail=str(target.relative_to(out)), detail_sha256=sha(target))
    write_json(out / "TRAIN_LABEL_AUDIT.json", summary)
    print("Accepted records", counts.total(), "complete single-only rows", complete, dict(counts), flush=True)


if __name__ == "__main__":
    run(arguments(__doc__).out)
