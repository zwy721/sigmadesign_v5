"""Prepare the named CrossDocked splits with stable official IDs and resumable CPU workers."""

from collections import Counter
from functools import partial
import io
import json
from multiprocessing import get_context
from pathlib import Path
import sqlite3
import time
import zlib

import torch
from rdkit import rdBase
from sigmadesign.joint.release_dataset import PAIR_LEDGER, load_official_train, read_official_ledger, read_population
from sigmadesign.joint.release_graphs import indexed_graphs, read_observation, _source_maps
from sigmadesign.joint.release_templates import load
from sigmadesign.joint.runtime import sha

from .connection_data import SCHEMA, prepare_pair, read_pocket
from .connection_input import Layouts
from .templates import BOND_NAMES, TemplateBank


_bank = None
_ledger = None
_eligible = None
_layouts = None


def pack_pocket(pocket, frame):
    payload = dict(graph=pocket.graph, element=pocket.element, residue_names=pocket.residue_names,
                   atom_ids=pocket.atom_ids, frame=vars(frame))
    stream = io.BytesIO()
    torch.save(payload, stream)
    return zlib.compress(stream.getvalue(), level=1)


def one_pair(job, *, root, split):
    index, (p, l) = job
    pocket, ligand = root / p, root / l
    is_train = split == "train"
    graph_id = _ledger[index]["graph_id"] if is_train else None
    try:
        if is_train and graph_id not in _eligible:
            raise ValueError("Registered parent contains a core outside the release vocabulary")
        row = prepare_pair(_bank, pocket, ligand, root, graph_id, allow_partial=True, require_cut=is_train)
        if is_train:
            if row["source"]["graph_id"] != graph_id or row["source"]["ligand_sha256"] != _ledger[index]["sdf_sha256"]:
                raise ValueError("Ligand identity or file checksum differs from the release ledger")
            if not row["targets"]["bonds"]:
                layout = _layouts.get(tuple(f["body"] for f in row["inputs"]["fragments"]))
                if not len(layout.pairs):
                    raise ValueError("No legal cross-fragment pair to supervise")
    except (ValueError, KeyError, OSError, RuntimeError, IndexError) as exc:
        detail = getattr(exc, "diagnostics", {})
        message = str(exc)
        code = detail.get("failure_stage", message.split(" for isolated core ")[0].split(":")[0])
        failure = dict(id=index, split=split, pocket=p, ligand=l, graph_id=graph_id, reason=message, category=code)
        if not is_train:
            try:
                source = read_observation(_bank.library, ligand)
                types = [b[2] for b in source.rep.bonds if b[-1]]
                failure.update(fragments=len(source.rep.units), cut_bonds=len(types), cut_bond_types=types)
            except (ValueError, KeyError, OSError, RuntimeError, IndexError) as err:
                failure["partition_error"] = str(err)
        return index, False, json.dumps(failure, ensure_ascii=False), None, None
    row.update(id=index, split=split)
    digest = row["inputs"]["pocket_sha256"]
    packed = pack_pocket(*read_pocket(pocket, digest))
    return index, True, json.dumps(row, separators=(",", ":"), allow_nan=False), digest, packed


def _finish(db, out, pairs, split, source, started):
    used, reasons, graphs = set(), Counter(), set()
    accepted = 0
    partial = 0
    with (out / "rejected.jsonl").open("w") as rejected:
        for i, ok, raw in db.execute("SELECT id,ok,record FROM examples ORDER BY id"):
            row = json.loads(raw)
            if row["id"] != i or row["split"] != split:
                raise ValueError("Official IDs or split membership changed during preparation")
            p, l = ((row["inputs"]["pocket"], row["source"]["ligand"]) if ok else (row["pocket"], row["ligand"]))
            if (p, l) != pairs[i]:
                raise ValueError(f"Pair paths do not match official {split} ID {i}")
            if ok:
                accepted += 1
                graph_id = row["source"]["graph_id"]
                if graph_id is not None:
                    graphs.add(graph_id)
                if split == "train" and graph_id not in _eligible:
                    raise ValueError(f"Unregistered training graph at official index {i}")
                partial += bool(row["targets"]["unreachable"] or any(not b["equivalent"] for b in row["targets"]["bonds"]))
                used.update(f["body"] for f in row["inputs"]["fragments"])
            else:
                reasons[row["category"]] += 1
                print(raw, file=rejected)
    if accepted + sum(reasons.values()) != len(pairs):
        raise ValueError("Official split is incomplete")
    db.close()
    torch.save({k: _bank.body(k) for k in sorted(used)}, out / "bodies.pt")
    files = {k: sha(out / k) for k in ("bodies.pt", "official.sqlite", "rejected.jsonl")}
    manifest = dict(schema=SCHEMA, storage="official_sqlite", release=_bank.library.release_name,
                    release_key=_bank.library.release_manifest["release_key"], **source, attempted=len(pairs),
                    accepted=accepted, rejected=sum(reasons.values()), split_counts={split: accepted},
                    accepted_registered_parents=len(graphs), partial_supervision=partial, exclusions=dict(reasons),
                    bond_classes=BOND_NAMES, bodies=len(used), files=files,
                    prepare_seconds=round(time.monotonic()-started, 2))
    temporary = out / ".manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(out / "manifest.json")
    print(json.dumps({k: manifest[k] for k in ("official_split", "attempted", "accepted", "rejected")}), flush=True)
    return manifest


def prepare_split(args, bank, split, pairs):
    out, root = args.out / split, args.data_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = dict(data_root=str(root), official_split=split, split_sha256=sha(args.split_file))
    if split == "train":
        source.update(registered_parents=len({r["graph_id"] for r in _ledger}), vocabulary_covered_parents=len(_eligible),
                      ledger_sha256=sha(Path(bank.library.release) / PAIR_LEDGER),
                      vocabulary_covered_pairs=sum(r["graph_id"] in _eligible for r in _ledger))
    config = json.dumps(dict(**source, schema=SCHEMA, release=bank.library.release_manifest["release_key"],
                             prepare_code=[sha(Path(__file__).with_name(n)) for n in
                                           ("official_data.py", "connection_data.py", "templates.py",
                                            "pocket_repair.py")]), sort_keys=True)
    db = sqlite3.connect(out / "official.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS provenance (config TEXT PRIMARY KEY)")
    provenance = db.execute("SELECT config FROM provenance").fetchone()
    if provenance and provenance[0] != config:
        raise ValueError(f"Different split, template release or preparation code in {out}")
    if (out / "manifest.json").exists():
        db.close()
        return json.loads((out / "manifest.json").read_text())
    db.execute("INSERT OR IGNORE INTO provenance VALUES (?)", (config,))
    db.execute("CREATE TABLE IF NOT EXISTS examples (id INTEGER PRIMARY KEY, ok INTEGER, record TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS pockets (sha TEXT PRIMARY KEY, payload BLOB NOT NULL)")
    db.commit()
    done = {i for (i,) in db.execute("SELECT id FROM examples")}
    db.close()  # Each forked worker inherits only the read-only release and template caches.
    jobs = [(i, pair) for i, pair in enumerate(pairs) if i not in done]
    started = time.monotonic()
    print(f"{split} preparing {len(jobs)} of {len(pairs)} official pairs with {args.workers} workers", flush=True)
    worker = partial(one_pair, root=root, split=split)
    pool = get_context("fork").Pool(args.workers) if args.workers > 1 else None
    try:
        db = sqlite3.connect(out / "official.sqlite")
        results = pool.imap(worker, jobs, chunksize=4) if pool else map(worker, jobs)
        for n, (i, ok, record, digest, payload) in enumerate(results, len(done)+1):
            if ok:
                db.execute("INSERT OR IGNORE INTO pockets VALUES (?,?)", (digest, payload))
            db.execute("INSERT INTO examples VALUES (?,?,?)", (i, ok, record))
            if n % 128 == 0:
                db.commit()
            if n % 2000 == 0:
                print(f"{split} {n}/{len(pairs)}", flush=True)
        db.commit()
    finally:
        if pool:
            pool.terminate()
            pool.join()
    return _finish(db, out, pairs, split, source, started)


def prepare_official(args):
    global _bank, _ledger, _eligible, _layouts
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    torch.set_num_threads(1)
    rdBase.DisableLog("rdApp.warning")
    frozen_train, _ = load_official_train(args.split_file)
    official = torch.load(args.split_file, map_location="cpu", weights_only=True)
    pairs = {name: [tuple(row[:2]) for row in official[name]] for name in ("train", "test")}
    if (len(pairs["train"]) != 100000 or len(pairs["test"]) != 100 or
            any(len(rows) != len(set(rows)) for rows in pairs.values()) or set(pairs["train"]).intersection(pairs["test"])):
        raise ValueError("Expected the disjoint official 100,000/100 CrossDocked2020 split")
    population = read_population(args.library)
    _ledger = read_official_ledger(args.library, population, frozen_train)
    _eligible = frozenset(population.graphs.keys() - population.excluded)
    print(f"Verified {len(_ledger)} training pairs, {len(population.parents)} registered parents, "
          f"{len(_eligible)} with all cores in the released vocabulary", flush=True)
    library = load(args.library)
    _bank = TemplateBank(library)
    _layouts = Layouts(_bank.bodies)
    index = indexed_graphs(library)
    _ = index._constitutional
    _source_maps(Path(library.release).resolve())
    for key in sorted(_bank.groups, key=lambda k: len(_bank.groups[k]), reverse=True)[:96]:
        _bank.body(key)
    names = ("test", "train") if args.split == "both" else (args.split,)
    return {name: prepare_split(args, _bank, name, pairs[name]) for name in names}
