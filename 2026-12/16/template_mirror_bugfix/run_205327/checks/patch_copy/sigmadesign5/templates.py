"""Build one port dictionary per isolated chemical core from the repaired release."""

import ast
from collections import defaultdict
from itertools import chain
import json

import numpy as np
from rdkit import Chem
import torch

from sigmadock.chem.processing import mol_to_chemical_graph
from sigmadesign.joint.release_chemistry import describe_chemistry, environment, join_release_stubs
from sigmadesign.joint.release_fitting import alignment


BOND_NAMES = ("NoBond", "SINGLE", "DOUBLE")
# Same anchor, chemical condition, and tip position within this tolerance: one direction.
MERGE_ANGSTROM = 0.20
LENGTH_TOLERANCE = 0.25
LABEL_TIE_ANGSTROM = 0.05


def normalize_capped(mol):
    # A formerly substituted CH2 can retain the parent's obsolete tetrahedral tag
    # after capping. Round-trip the isolated graph and restore physical atom order.
    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    order = ast.literal_eval(mol.GetProp("_smilesAtomOutputOrder"))
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    clean = Chem.MolFromSmiles(smiles, parser)
    if clean is None or clean.GetNumAtoms() != len(order) or len(order) != mol.GetNumAtoms():
        raise ValueError(f"Isolated-core atom order did not round-trip: {smiles}")
    return Chem.RenumberAtoms(clean, np.argsort(order).tolist())


def isolated_core(parent, atoms):
    """Cap the cut bonds with H and retain local atom order and internal stereochemistry."""
    local = {source: i for i, source in enumerate(atoms)}
    exits = []
    for a in atoms:
        atom = parent.GetAtomWithIdx(a)
        for edge in atom.GetBonds():
            peer = edge.GetOtherAtom(atom)
            if peer.GetIdx() not in local:
                exits.append(dict(source_anchor=a, source_peer=peer.GetIdx(), source_bond=edge.GetIdx(),
                                  anchor=local[a], bond_type=int(edge.GetBondType()), stereo=int(edge.GetStereo()),
                                  peer=environment(peer), bond_class="cut"))
    stub, ports, stereo = describe_chemistry(parent, atoms, exits)
    capped = join_release_stubs((dict(stub=stub, ports=ports, internal_double_stereo=stereo, q=atoms),), ())
    return normalize_capped(capped)


def body_key(identity, mol):
    return f"{identity}/{Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)}"


def atom_orders(source, reference):
    """Each row lists indices in source, in the order of the reference atoms."""
    matches = source.GetSubstructMatches(reference, useChirality=True, uniquify=False, maxMatches=0)
    if not matches:
        raise ValueError("No stereochemistry-preserving atom map between isolated cores")
    return np.asarray(matches, dtype=np.int64)


def fit_core(reference, source, orders):
    """Fit using owned atoms exclusively, including when resolving symmetric atom orders."""
    center = source.mean(axis=0)
    target = source[orders] - center
    rotations = alignment(np.broadcast_to(reference, target.shape), target)
    error = np.square(reference @ rotations - target).sum(axis=(1, 2))
    # Exact symmetries can differ by SVD roundoff. Use stable atom order for ties.
    best = np.flatnonzero(error <= error.min() + 1e-10)[0]
    return orders[best], rotations[best].T, center


def descriptor(kind, peer):
    _, stereo, own = json.loads(kind)
    _, _, other = json.loads(peer)
    hybrid = {"S": 0, "SP": 1, "SP2": 2, "SP3": 3, "SP3D": 4, "SP3D2": 5}
    def encode(env):
        z, charge, aromatic, state = env
        return [z / 16., charge / 2., aromatic, hybrid.get(state, 6) / 6.]
    return [*encode(own), *encode(other), stereo / 6.]



def _compatible_order(core, molecule, source, q, order, rotation, rmsd, delta, multiple):
    """Preserve complete donor states. Do not reject an intrinsically acute donor."""
    inverse = np.argsort(order)

    def geometry(v, neighbors):
        cosine = (neighbors @ v) / (np.linalg.norm(neighbors, axis=1) * np.linalg.norm(v))
        angles = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
        return angles, np.linalg.norm(neighbors - v, axis=1).min()

    for port in core.ports:
        anchor = port.anchor
        linked = [n.GetIdx() for n in molecule.GetAtomWithIdx(anchor).GetNeighbors()]
        if not linked:
            continue
        tip = np.asarray(port.dummy) - source[anchor]
        before, dist0 = geometry(tip, source[linked] - source[anchor])
        after, dist1 = geometry(tip @ rotation, q[inverse[linked]] - q[inverse[anchor]])
        shift = np.abs(after - before).max()
        if not np.isfinite(shift):
            raise ValueError("Invalid port geometry")
        # A unique mapping cannot be a permutation artifact. For an acute
        # angle in another conformer, allow for one full tip merge radius.
        acute = after.min() < 80. <= before.min() and (multiple or dist1 < 1.75 + MERGE_ANGSTROM)
        if shift > 10. and (acute or dist1 < 1.75 <= dist0):
            return False
        if multiple and shift > 25. and (delta > 0.16 or rmsd > 0.30):
            return False
    return True


class TemplateBank:
    def __init__(self, library):
        self.library = library
        self.groups = defaultdict(list)
        self.bodies = {}
        self.molecules = [normalize_capped(core.mol) for core in library.cores]
        for index, mol in enumerate(self.molecules):
            self.groups[body_key(library.identity_of[index], mol)].append(index)
        conditions = {s for c in library.cores for p in c.ports for s in (p.kind, *p.accepts)}
        self.condition_ids = {s: i for i, s in enumerate(sorted(conditions))}

    def body(self, key):
        if key not in self.groups:
            raise ValueError(f"No repaired fixed template for isolated core {key}")
        if key not in self.bodies:
            self.bodies[key] = self._build(key)
        return self.bodies[key]

    def reference_mol(self, key):
        return self.molecules[self.groups[key][0]]

    def _build(self, key):
        ref = self.library.cores[self.groups[key][0]]
        q = ref.xyz.double().numpy()
        directions = defaultdict(list)
        patterns = []
        for row_id in self.groups[key]:
            core = self.library.cores[row_id]
            orders = atom_orders(self.molecules[row_id], self.reference_mol(key))
            source = core.xyz.double().numpy()
            rotations = alignment(source[orders], np.broadcast_to(q, source[orders].shape))
            errors = np.sqrt(np.square(source[orders] @ rotations - q).sum(axis=2).mean(axis=1))
            for order, rotation, rmsd in zip(orders, rotations, errors, strict=True):
                if not _compatible_order(core, self.molecules[row_id], source, q, order, rotation,
                                         rmsd, rmsd - errors.min(), len(orders) > 1):
                    continue
                inverse = np.argsort(order)
                state = len(patterns)
                patterns.append([])
                for port in core.ports:
                    a = int(inverse[port.anchor])
                    tip = q[a] + (np.asarray(port.dummy) - source[port.anchor]) @ rotation
                    for partner in port.accepts:
                        directions[a, port.bond, port.kind, partner].append((tip, state, row_id, port.key))

        # Keep an actual released direction as each representative. Merge only within one chemical state.
        candidates = defaultdict(list)
        origins = []
        for (a, bond, kind, partner), donors in sorted(directions.items()):
            points = np.stack([d[0] for d in donors])
            available = np.ones(len(points), dtype=bool)
            for i, point in enumerate(points):
                if available[i]:
                    cluster = available & (np.square(points - point).sum(axis=1) <= MERGE_ANGSTROM ** 2)
                    for member in np.flatnonzero(cluster):
                        patterns[donors[member][1]].append(len(origins))
                    available[cluster] = False
                    record = self.library.rows[donors[i][2]]
                    origins.append(dict(kind=record["kind"], record_id=record["record_id"], port=donors[i][3],
                                        conformer_id=record["conformer_id"]))
                    candidates[a].append((point, BOND_NAMES.index(bond), self.condition_ids[kind],
                                          self.condition_ids[partner], descriptor(kind, partner)))
        atoms = sorted(candidates)
        offsets = np.cumsum([0, *(len(candidates[a]) for a in atoms)])
        rows = list(chain.from_iterable(candidates[a] for a in atoms))
        mol = Chem.Mol(self.reference_mol(key))
        conf = Chem.Conformer(len(q))
        for i, pos in enumerate(q):
            conf.SetAtomPosition(i, pos)
        mol.AddConformer(conf)
        graph = mol_to_chemical_graph(mol)
        _, singular, axes = np.linalg.svd(q, full_matrices=False)
        rank = int((singular > max(0.035, singular[0] * 0.01)).sum())
        return dict(key=key, q=ref.xyz, x=graph["atom_features"],
                    edge=graph["edge_index"].long().reshape(2, -1),
                    attr=graph["bond_features"].float().reshape(-1, 4),
                    site=torch.tensor(atoms, dtype=torch.long), offsets=offsets.tolist(),
                    tip=torch.tensor(np.asarray([r[0] for r in rows]).reshape(-1, 3), dtype=torch.float32),
                    codes=torch.tensor([r[1:4] for r in rows], dtype=torch.long).reshape(-1, 3),
                    desc=torch.tensor([r[4] for r in rows], dtype=torch.float32).reshape(-1, 9),
                    origins=origins, patterns=sorted({tuple(sorted(p)) for p in patterns}),
                    rank=rank, axis=torch.tensor(axes[0], dtype=torch.float32),
                    permutations=torch.from_numpy(atom_orders(mol, mol)))


def legal_options(body_a, site_a, body_b, site_b):
    """Return body-local candidate indices [i,j,bond] for one undirected site pair."""
    a, end_a = body_a["offsets"][site_a:site_a + 2]
    b, end_b = body_b["offsets"][site_b:site_b + 2]
    left, right = body_a["codes"][a:end_a].numpy(), body_b["codes"][b:end_b].numpy()
    length_a = np.linalg.norm((body_a["tip"][a:end_a] - body_a["q"][body_a["site"][site_a]]).numpy(), axis=1)
    length_b = np.linalg.norm((body_b["tip"][b:end_b] - body_b["q"][body_b["site"][site_b]]).numpy(), axis=1)
    mask = ((left[:, None, 0] == right[:, 0]) & (left[:, None, 1] == right[:, 2]) &
            (left[:, None, 2] == right[:, 1]) & (np.abs(length_a[:, None] - length_b) <= LENGTH_TOLERANCE))
    if body_a.get("single_only") or body_b.get("single_only"):
        mask &= left[:, None, 0] == 1
    i, j = np.nonzero(mask)
    return torch.from_numpy(np.column_stack((i + a, j + b, left[i, 0])))


def label_distance(body, site, candidates, peer_local):
    """Minimum tip error over rotations that the clean core atoms cannot determine."""
    anchor = body["q"][body["site"][site]].double().numpy()
    tips = body["tip"][candidates].double().numpy() - anchor
    peer = peer_local - anchor
    if body["rank"] == 0:
        return np.abs(np.linalg.norm(tips, axis=-1) - np.linalg.norm(peer))
    if body["rank"] == 1:
        axis = body["axis"].double().numpy()
        t, p = tips @ axis, peer @ axis
        perpendicular = np.linalg.norm(tips - t[:, None] * axis, axis=1) - np.linalg.norm(peer - p * axis)
        return np.hypot(t - p, perpendicular)
    return np.linalg.norm(tips - peer, axis=1)
