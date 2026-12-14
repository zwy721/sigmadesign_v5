"""Preprocess real PDB/SDF pairs. Only the preparation step sees the intact ligand."""

from collections import Counter
from functools import lru_cache
import base64
import hashlib
import io
import json
from pathlib import Path
import random
import sqlite3
import zlib

import numpy as np
import torch

from sigmadesign.joint.fragments import load_pocket
from sigmadesign.joint.pocket_frame import ProteinFrame
from sigmadesign.joint.release_chemistry import environment, port_kind
from sigmadesign.joint.release_graphs import read_observation
from sigmadesign.joint.release_templates import load
from sigmadesign.joint.runtime import sha
from sigmadesign.joint.state import Pocket

from . import soft_labels
from .pocket_repair import recover_pocket
from .templates import (BOND_NAMES, LABEL_TIE_ANGSTROM, TemplateBank, atom_orders, body_key,
                        fit_core, isolated_core, label_distance, legal_options)


SCHEMA = "sigmadesign-v5/1"


@lru_cache(maxsize=48)
def read_pocket(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Pocket content differs from prepared input: {path}")
    try:
        pocket = load_pocket(path)
    except ValueError as original:
        if not str(original).startswith("Empty or invalid protein pocket:"):
            raise
        try:
            pocket = recover_pocket(path)
        except (ValueError, RuntimeError) as detail:
            raise original from detail
    frame = ProteinFrame.from_pocket(pocket)
    return frame.local_pocket(pocket), frame


def prepare_pair(bank, pocket_path, ligand_path, root, graph_id=None, *, allow_partial=False, require_cut=False):
    source = read_observation(bank.library, ligand_path, graph_id=graph_id)
    if len(source.rep.units) < 2 and (require_cut or not allow_partial):
        raise ValueError("Single fragment has no cross-fragment supervision")
    pocket_sha = sha(pocket_path)
    _, frame = read_pocket(pocket_path, pocket_sha)
    xyz = frame.local_points(torch.from_numpy(source.xyz)).numpy()
    fragments, bodies, owners = [], [], {}
    for slot, unit in enumerate(source.rep.units):
        atoms = list(unit.rigid_atom_set)
        mol = isolated_core(source.molecule, atoms)
        key = body_key(unit.core_id, mol)
        body = bank.body(key)
        order, rotation, center = fit_core(body["q"].double().numpy(), xyz[atoms],
                                           atom_orders(mol, bank.reference_mol(key)))
        for i, src in enumerate(np.asarray(atoms)[order]):
            owners[int(src)] = (slot, i)
        bodies.append(body)
        fragments.append(dict(body=key, R0=rotation.tolist(), T0=center.tolist()))

    # From here on the full molecule is used exclusively for supervision.
    labels, unreachable = [], []
    for edge in source.molecule.GetBonds():
        left, right = edge.GetBeginAtomIdx(), edge.GetEndAtomIdx()
        if owners[left][0] == owners[right][0]:
            continue
        if owners[left][0] > owners[right][0]:
            left, right = right, left
        (i, atom_a), (j, atom_b) = owners[left], owners[right]
        a, b = bodies[i], bodies[j]
        site_a, site_b = a["site"].tolist(), b["site"].tolist()
        if atom_a not in site_a or atom_b not in site_b:
            if allow_partial:
                unreachable.append(dict(atoms=[[i, atom_a], [j, atom_b]], bond=str(edge.GetBondType()),
                                        reason="missing_site"))
                continue
            raise ValueError(f"No published candidate at true site {i}/{atom_a} or {j}/{atom_b}")
        sa, sb = site_a.index(atom_a), site_b.index(atom_b)
        options = legal_options(a, sa, b, sb).numpy()
        name = str(edge.GetBondType())
        if allow_partial and (not len(options) or name not in BOND_NAMES):
            unreachable.append(dict(atoms=[[i, atom_a], [j, atom_b]], bond=name, reason="missing_legal_pair_or_type"))
            if len(options):
                unreachable[-1]["ends"] = [[i, sa], [j, sb]]
            continue
        bond = BOND_NAMES.index(name)
        states = [port_kind(name, int(edge.GetStereo()), environment(source.molecule.GetAtomWithIdx(atom)))
                  for atom in (left, right)]
        codes = a["codes"].numpy()[options[:, 0]]
        valid = ((options[:, 2] == bond) & (codes[:, 1] == bank.condition_ids.get(states[0], -1)) &
                 (codes[:, 2] == bank.condition_ids.get(states[1], -1)))
        choices = options[valid, :2]
        if not len(choices):
            if allow_partial:
                labels.append(dict(ends=[[i, sa], [j, sb]], bond=bond, equivalent=[]))
                continue
            raise ValueError(f"Unrepresented true template chemistry or length at slots {i}, {j}")
        residuals = []
        for k, (s, site, peer) in enumerate(((i, sa, right), (j, sb, left))):
            pose = fragments[s]
            peer_local = (xyz[peer] - pose["T0"]) @ np.asarray(pose["R0"])
            residuals.append(label_distance(bodies[s], site, choices[:, k], peer_local))
        error = np.sqrt((residuals[0] ** 2 + residuals[1] ** 2) / 2)
        equivalent = choices[error <= error.min() + LABEL_TIE_ANGSTROM]
        labels.append(dict(ends=[[i, sa], [j, sb]], bond=bond, equivalent=equivalent.tolist()))
    if not labels and not allow_partial:
        raise ValueError("No observed cut bond")
    relative = lambda p: str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
    return dict(inputs=dict(pocket=relative(pocket_path), pocket_sha256=pocket_sha, fragments=fragments),
                targets=(dict(bonds=labels, unreachable=unreachable) if allow_partial else dict(bonds=labels)),
                source=dict(ligand=relative(ligand_path), graph_id=source.graph_id,
                ligand_sha256=sha(ligand_path), smiles=source.smiles))


def split_for(smiles, seed, fraction):
    key = hashlib.sha256(f"{seed}|{smiles}".encode()).digest()
    return "val" if int.from_bytes(key[:8], "big") / 2**64 < fraction else "train"


def source_pairs(args, root):
    if args.pocket is not None or args.ligand is not None:
        if args.pocket is None or args.ligand is None:
            raise ValueError("Provide both --pocket and --ligand")
        return [(args.pocket.resolve(), args.ligand.resolve(), None)]
    if args.pairs:
        with args.pairs.open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        pairs = [(root / row["pocket"], root / row["ligand"], row.get("graph_id")) for row in rows]
    else:
        official = torch.load(args.split_file, map_location="cpu", weights_only=True)["train"]
        pairs = [(root / p, root / l, None) for p, l, *_ in official]
    random.Random(args.seed).shuffle(pairs)
    return pairs[:args.limit]


def prepare(args):
    root = args.data_root.resolve()
    pairs = source_pairs(args, root)
    if not pairs:
        raise ValueError("No source complexes")
    library = load(args.library)
    bank = TemplateBank(library)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    split_count, reasons = Counter(), Counter()
    used = set()
    with (out / "records.jsonl").open("w") as records, (out / "rejected.jsonl").open("w") as rejects:
        for index, (pocket, ligand, graph_id) in enumerate(pairs):
            try:
                row = prepare_pair(bank, pocket, ligand, root, graph_id)
            except (ValueError, KeyError, OSError, RuntimeError, IndexError) as exc:
                reasons[type(exc).__name__] += 1
                print(json.dumps(dict(index=index, pocket=str(pocket), ligand=str(ligand), reason=str(exc))), file=rejects)
                continue
            group = split_for(row["source"]["smiles"], args.seed, args.val_fraction)
            row.update(split=group, id=index)
            split_count[group] += 1
            used.update(f["body"] for f in row["inputs"]["fragments"])
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=records)
    torch.save({k: bank.bodies[k] for k in sorted(used)}, out / "bodies.pt")
    manifest = dict(schema=SCHEMA, release=library.release_name, release_key=library.release_manifest["release_key"],
                    data_root=str(root), attempted=len(pairs), accepted=sum(split_count.values()),
                    rejected=sum(reasons.values()), split_counts=dict(split_count), seed=args.seed,
                    val_fraction=args.val_fraction, bodies=len(used), bond_classes=BOND_NAMES,
                    files={k: sha(out / k) for k in ("bodies.pt", "records.jsonl")})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not used:
        raise ValueError(f"No usable complexes. See {out / 'rejected.jsonl'}")
    return manifest


class Dataset:
    def __init__(self, directory, root=None, *, catalog_only=False):
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text())
        self.soft = self.manifest["schema"] == soft_labels.SCHEMA
        if self.soft:
            config = self.manifest["labels"]
            required = {"bodies.pt", "official.sqlite", self.manifest["pocket_source"]}
            if not required.issubset(self.manifest["files"]):
                raise ValueError("Incomplete soft cache fingerprints")
            soft_labels.validate(config)
            if (self.manifest["storage"] != "soft_sqlite" or
                    self.manifest["fingerprint"] != soft_labels.fingerprint(config) or
                    self.manifest["release_key"] != config["release_key"] or
                    self.manifest["files"]["bodies.pt"] != config["bodies_sha256"]):
                raise ValueError("Incompatible soft label cache")
            self.tau = config["tau_A"]
        elif self.manifest.get("storage") == "soft_sqlite" or "labels" in self.manifest:
            raise ValueError("Soft cache cannot be read as a legacy dataset")
        if (not self.soft and self.manifest["schema"] != SCHEMA) or self.manifest["bond_classes"] != list(BOND_NAMES):
            raise ValueError("Incompatible prepared dataset")
        for name, digest in self.manifest["files"].items():
            if catalog_only and name != "bodies.pt":
                continue
            if sha(directory / name) != digest:
                raise ValueError(f"Prepared dataset checksum mismatch: {name}")
        self.root = Path(root or self.manifest["data_root"])
        self.bodies = torch.load(directory / "bodies.pt", weights_only=True, map_location="cpu")
        self.path = directory / "records.jsonl"
        self.offsets, self.splits = [], {"train": [], "val": [], "test": []}
        self.db = None
        if catalog_only:
            return
        if self.soft or self.manifest.get("storage") == "official_sqlite":
            path = (directory / "official.sqlite").resolve()
            self.db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
            if self.soft:
                if self.db.execute("SELECT fingerprint FROM provenance").fetchall() != [(self.manifest["fingerprint"],)]:
                    raise ValueError("Soft database fingerprint mismatch")
                base = (directory / self.manifest["pocket_source"]).resolve()
                self.pocket_db = sqlite3.connect(base.as_uri() + "?mode=ro&immutable=1", uri=True)
            split = self.manifest["official_split"]
            self.splits[split] = [i for (i,) in self.db.execute("SELECT id FROM examples WHERE ok=1 ORDER BY id")]
            return
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                self.splits[json.loads(line)["split"]].append(len(self.offsets))
                self.offsets.append(offset)

    def __getitem__(self, index):
        if self.db is not None:
            row = self.db.execute("SELECT record FROM examples WHERE id=?", (index,)).fetchone()
            if row is None:
                raise IndexError(index)
            item = json.loads(row[0])
            if "targets" in item:
                target = item["targets"]
                if self.soft != (target.get("method") == soft_labels.METHOD):
                    raise ValueError("Mixed template cache generations")
                if self.soft:
                    target["tau_A"] = self.tau
                    for label in target["bonds"]:
                        label["domain_bytes"], label["support"] = self._domain(label["domain"])
                        if label["cost"] is not None:
                            label["cost"] = base64.b64decode(label["cost"], validate=True)
            return item
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())

    @lru_cache(maxsize=4096)
    def _domain(self, digest):
        row = self.db.execute("SELECT options,support FROM domains WHERE digest=?", (digest,)).fetchone()
        if row is None:
            raise ValueError("Missing soft template domain")
        return row

    def pocket(self, inputs):
        if self.db is not None:
            return self._stored_pocket(inputs["pocket"], inputs["pocket_sha256"])
        return read_pocket(self.root / inputs["pocket"], inputs["pocket_sha256"])

    @lru_cache(maxsize=48)
    def _stored_pocket(self, path, digest):
        record = self.db.execute("SELECT payload FROM pockets WHERE sha=?", (digest,)).fetchone()
        if record is None and self.soft:
            record = self.pocket_db.execute("SELECT payload FROM pockets WHERE sha=?", (digest,)).fetchone()
        blob, = record
        snapshot = torch.load(io.BytesIO(zlib.decompress(blob)), weights_only=True, map_location="cpu")
        graph = snapshot["graph"]
        xyz = graph["pos"]
        pocket = Pocket(self.root / path, graph, xyz, snapshot["element"], snapshot["residue_names"],
                        snapshot["atom_ids"], xyz.new_zeros(3))
        return pocket, ProteinFrame(**snapshot["frame"])
