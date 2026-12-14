"""Pose-independent candidate topology and single-time SigmaDock observations."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, combinations

import torch
from torch import nn
from torch_geometric.data import Batch, Data

from sigmadock.chem.processing import get_global_interaction_graph
from sigmadock.diff.denoiser import SigmaDockDenoiser
from sigmadock.oracle import HPARAMS
from sigmadesign.joint.native import native_model_state, read_native_checkpoint

from .net.model import EquiformerV2
from . import soft_labels
from .templates import BOND_NAMES, legal_options


SCALE = HPARAMS.general.dimensional_scale


@dataclass
class Layout:
    bodies: tuple
    ends: list                       # global site -> (fragment, body-local site)
    atom_fragment: torch.Tensor
    site_atom: torch.Tensor
    candidate_site: torch.Tensor
    candidate_offsets: list           # body-local candidate index -> global index
    q: torch.Tensor
    tips: torch.Tensor
    x: torch.Tensor
    desc: torch.Tensor
    edge: torch.Tensor
    attr: torch.Tensor
    pairs: torch.Tensor
    allowed: torch.Tensor
    options: list                     # per site pair: [global candidate A, B, bond class]


class Layouts:
    def __init__(self, bodies):
        self.bodies = bodies
        self.get = lru_cache(maxsize=32)(self._make)
        self.site_options = lru_cache(maxsize=8192)(self._options)

    def _options(self, a, sa, b, sb):
        return legal_options(self.bodies[a], sa, self.bodies[b], sb)

    def _make(self, keys):
        bodies = tuple(self.bodies[k] for k in keys)
        atom_offsets = list(accumulate((len(b["q"]) for b in bodies), initial=0))
        offsets = list(accumulate((len(b["tip"]) for b in bodies), initial=0))
        ends = [(f, s) for f, body in enumerate(bodies) for s in range(len(body["site"]))]
        atom_frag = torch.repeat_interleave(torch.arange(len(keys)), torch.tensor([len(b["q"]) for b in bodies]))
        site = torch.cat([b["site"] + off for b, off in zip(bodies, atom_offsets)])
        counts = torch.cat([torch.tensor(b["offsets"]).diff() for b in bodies])
        candidate_site = torch.repeat_interleave(torch.arange(len(ends)), counts)
        pairs, options, masks = [], [], []
        for a, b in combinations(range(len(ends)), 2):
            (i, sa), (j, sb) = ends[a], ends[b]
            if i == j:
                continue
            choices = self.site_options(keys[i], sa, keys[j], sb)
            if len(choices):
                pairs.append((a, b))
                mask = torch.zeros(len(BOND_NAMES), dtype=torch.bool)
                mask[0] = True
                mask[choices[:, 2].unique()] = True
                masks.append(mask)
                options.append(choices + torch.tensor([offsets[i], offsets[j], 0]))
        def cat(name):
            return torch.cat([b[name] for b in bodies])
        return Layout(bodies, ends, atom_frag, site, candidate_site, offsets, cat("q"), cat("tip"),
                      cat("x"), cat("desc"), torch.cat([b["edge"] + off for b, off in zip(bodies, atom_offsets)], 1),
                      cat("attr"), torch.tensor(pairs, dtype=torch.long).reshape(-1, 2),
                      torch.stack(masks) if masks else torch.empty(0, len(BOND_NAMES), dtype=torch.bool), options)


@dataclass
class Observation:
    layout: Layout
    graph: Data
    core_pos: torch.Tensor
    tips: torch.Tensor
    pocket_pos: torch.Tensor
    time: torch.Tensor


def place(layout, pocket, rotations, centers, time):
    """Place all cores and dummy tips in the same pocket-centered frame, in Å."""
    def transform(points, fragments):
        return (rotations[fragments] @ points.unsqueeze(-1)).squeeze(-1) + centers[fragments]

    core = transform(layout.q, layout.atom_fragment)
    cand_frag = layout.atom_fragment[layout.site_atom[layout.candidate_site]]
    tips = transform(layout.tips, cand_frag)
    ligand = dict(pos=core, x=layout.x, edge_index=layout.edge, edge_attr=layout.attr,
                  edge_entity=torch.full((layout.edge.shape[1],), HPARAMS.get_edge_idx("ligand_bonds")),
                  node_entity=torch.full((len(core),), HPARAMS.get_node_idx("ligand_atom")),
                  mask=torch.ones(len(core), dtype=torch.bool), frag_counter=layout.atom_fragment,
                  frag_atom_idx=torch.arange(len(core)), frag_idx_map=layout.atom_fragment)
    graph = Data(**get_global_interaction_graph(pocket.graph, ligand))
    return Observation(layout, graph, core, tips, pocket.xyz, time)


def build_connection_inputs(inputs, dataset, layouts, diffuser, times):
    """Exactly one time per complex and one independent SE(3) draw per fragment."""
    if times.shape != (len(inputs),) or not ((times > 0) & (times <= 1)).all():
        raise ValueError("Expected one noise time in (0, 1] per complex")
    fragments = [row["fragments"] for row in inputs]
    sizes = [len(parts) for parts in fragments]
    flat = [part for parts in fragments for part in parts]
    centers = torch.tensor([part["T0"] for part in flat], dtype=torch.float32)
    rotations = torch.tensor([part["R0"] for part in flat], dtype=torch.float32)
    t_frag = times.repeat_interleave(torch.tensor(sizes))
    noisy = diffuser.forward_marginal(centers / SCALE, rotations, t_frag)
    r_chunks = noisy["R_t"].float().split(sizes)
    t_chunks = (noisy["T_t"].float() * SCALE).split(sizes)
    return [place(layouts.get(tuple(p["body"] for p in parts)), dataset.pocket(row)[0], r, t, time)
            for row, parts, r, t, time in zip(inputs, fragments, r_chunks, t_chunks, times, strict=True)]


class FrozenEncoder(nn.Module):
    def __init__(self, checkpoint, cache, device):
        super().__init__()
        contents = read_native_checkpoint(checkpoint)
        hp = contents["hyper_parameters"]
        model = EquiformerV2(**hp["equiformer_config"])
        model.load_state_dict(native_model_state(contents, ema=True), strict=True)
        self.native = SigmaDockDenoiser(model, **{**hp["denoiser_config"], "cache_path": cache})
        self.width = model.sphere_channels_all
        self.requires_grad_(False).to(device).eval()

    def train(self, mode=True):
        return super().train(False)

    def graph(self, observations):
        batch = Batch.from_data_list([obs.graph.clone() for obs in observations])
        # The native edge builder takes pocket-relative, scaled coordinates.
        pos = batch.ref_pos / SCALE
        return self.native._update_batch(batch, pos_0=pos, pos_t=pos)

    @torch.no_grad()
    def forward(self, observations):
        device = next(self.parameters()).device
        batch = self.graph(observations).to(device)
        time = torch.stack([obs.time for obs in observations]).to(device)
        scalars = self.native.model(batch, time, return_scalar_features=True)
        return scalars.split([len(obs.pocket_pos) + len(obs.core_pos) for obs in observations])


def supervision(layout, targets):
    """Map labels onto the independently enumerated candidate graph."""
    pairs = {(layout.ends[a], layout.ends[b]): i for i, (a, b) in enumerate(layout.pairs.tolist())}
    labels = torch.zeros(len(pairs), dtype=torch.long)
    equivalent = {}
    stride = len(layout.tips)
    partial = "unreachable" in targets
    soft = targets.get("method") == soft_labels.METHOD
    if "method" in targets and not soft:
        raise ValueError("Unknown template label method")
    for label in targets["bonds"]:
        a, b = map(tuple, label["ends"])
        if soft:
            if a >= b or "equivalent" in label:
                raise ValueError("Expected ordered soft labels only")
            e = pairs[a, b]
            if labels[e] or not layout.allowed[e, 1]:
                raise ValueError("Repeated or incompatible true single")
            labels[e] = 1
            choices = layout.options[e]
            local = choices[choices[:, 2] == 1, :2] - torch.tensor(
                [layout.candidate_offsets[a[0]], layout.candidate_offsets[b[0]]])
            signal = soft_labels.unpack(label, local.numpy(), targets["tau_A"])
            if signal is not None:
                equivalent[e] = signal
            continue
        eq = torch.tensor(label["equivalent"], dtype=torch.long).reshape(-1, 2)
        if a > b:
            a, b, eq = b, a, eq.flip(1)
        e = pairs[a, b]
        bond = label["bond"]
        if labels[e] or (not layout.allowed[e, bond] and not partial):
            raise ValueError("Repeated or incompatible true bond")
        labels[e] = bond
        if partial and not len(eq):
            continue
        choices = layout.options[e]
        choices = choices[choices[:, 2] == bond, :2]
        eq += torch.tensor([layout.candidate_offsets[a[0]], layout.candidate_offsets[b[0]]])
        mask = torch.isin(choices[:, 0] * stride + choices[:, 1], eq[:, 0] * stride + eq[:, 1])
        if mask.sum().item() != len(eq) or not len(eq):
            raise ValueError("Equivalent template labels are absent from the candidate graph")
        equivalent[e] = mask
    for missed in targets.get("unreachable", []):
        if "ends" in missed:
            # A legal site pair with an unmodelled chemical type is positive for detection.
            a, b = sorted(map(tuple, missed["ends"]))
            edge = pairs[a, b]
            if labels[edge]:
                raise ValueError("Repeated cross-fragment edge")
            labels[edge] = len(BOND_NAMES)
    return labels, equivalent
