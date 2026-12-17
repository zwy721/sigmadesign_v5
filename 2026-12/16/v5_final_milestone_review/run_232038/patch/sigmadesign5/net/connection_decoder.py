"""Masked site/pocket attention, undirected bonds and conditional joint templates."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from sigmadock.net.timestep_embedder import SinusoidalTimeEmbedding
from ..templates import BOND_NAMES


def mlp(n_in, hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_out))


class ConnectionLayer(nn.Module):
    def __init__(self, dim, heads, ffn):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.self_norm, self.cross_norm, self.pocket_norm, self.ffn_norm = (nn.LayerNorm(dim) for _ in range(4))
        self.ffn = mlp(dim, ffn, dim)

    def forward(self, z, pocket, ss_bias, sp_bias):
        q = self.self_norm(z)
        z = z + self.self_attention(q, q, q, attn_mask=ss_bias, need_weights=False)[0]
        p = self.pocket_norm(pocket)
        z = z + self.cross_attention(self.cross_norm(z), p, p, attn_mask=sp_bias, need_weights=False)[0]
        return z + self.ffn(self.ffn_norm(z))


@dataclass
class Context:
    obs: object
    z: torch.Tensor
    geometry: torch.Tensor
    pos: torch.Tensor
    tips: torch.Tensor
    unit: torch.Tensor
    candidate_h: torch.Tensor


def padded_bias(biases, queries, keys):
    # Heads become part of the batch dimension in nn.MultiheadAttention.
    # Only real keys participate, including for padded queries whose outputs are discarded.
    rows = []
    for bias in biases:
        _, q, k = bias.shape
        padded = F.pad(bias, (0, 0, 0, queries - q))
        rows.append(F.pad(padded, (0, keys - k), value=-torch.inf))
    return torch.cat(rows, dim=0)


class ConnectionDecoder(nn.Module):
    def __init__(self, node_width, dim=256, time_dim=64, layers=3, heads=8, ffn=1024, n_rbf=32):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0, 20, n_rbf))
        self.register_buffer("chem_scale", torch.tensor([16, 4, 2, 5, 4, 6, 1, 1, 3, 2], dtype=torch.float))
        self.time = SinusoidalTimeEmbedding(time_dim)
        self.site_proj = mlp(2 * node_width + 11 + time_dim, dim, dim)
        self.pocket_proj = mlp(node_width + 10, dim, dim)
        pair_dim = 3 * n_rbf + 2
        self.site_bias = mlp(pair_dim, 64, heads)
        self.pocket_bias = mlp(n_rbf + 1, 64, heads)
        self.layers = nn.ModuleList(ConnectionLayer(dim, heads, ffn) for _ in range(layers))
        self.bond_head = nn.Sequential(nn.Linear(2 * dim + pair_dim, dim), nn.SiLU(), nn.Linear(dim, 128),
                                       nn.SiLU(), nn.Linear(128, len(BOND_NAMES)))
        self.bond_embedding = nn.Embedding(len(BOND_NAMES), 16)
        self.candidate_proj = mlp(10, 32, 32)
        self.template_head = mlp(2 * dim + 2 * 32 + 16 + 5, dim, 1)

    def rbf(self, d):
        return torch.exp(-0.5 * ((d.unsqueeze(-1) - self.centers) / (self.centers[1] - self.centers[0])) ** 2)

    def _project(self, obs, hidden):
        device = hidden.device
        layout = obs.layout
        pocket, core = hidden.split([len(obs.pocket_pos), len(obs.core_pos)])
        site = layout.site_atom.to(device)
        frag = layout.atom_fragment.to(device)
        pooled = core.new_zeros(len(layout.bodies), core.shape[1]).index_add_(0, frag, core)
        pooled = pooled / frag.bincount()[:, None]
        candidate_site = layout.candidate_site.to(device)
        chemistry = layout.x.to(device) / self.chem_scale
        count = candidate_site.bincount(minlength=len(site)).float().log1p()
        t = self.time(obs.time.reshape(1).to(device)).expand(len(site), -1)
        z = self.site_proj(torch.cat([core[site], pooled[frag[site]], chemistry[site], count[:, None], t], -1))
        p = self.pocket_proj(torch.cat([pocket, obs.graph.x[:len(pocket)].to(device) / self.chem_scale], -1))
        pos, tips = obs.core_pos.to(device)[site], obs.tips.to(device)
        cdist = lambda x, y: torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")
        d = cdist(pos, pos)
        residual = d.new_full(d.shape, torch.inf)
        residual.scatter_reduce_(0, candidate_site[:, None].expand(-1, len(site)), cdist(tips, pos), reduce="amin")
        same = (frag[site, None] == frag[site][None, :]).float()
        g = torch.cat([self.rbf(d), torch.log1p(d / 4)[:, :, None], self.rbf(residual), self.rbf(residual.T),
                       same.unsqueeze(-1)], -1)
        dp = cdist(pos, obs.pocket_pos.to(device))
        gp = torch.cat([self.rbf(dp), torch.log1p(dp / 4).unsqueeze(-1)], -1)
        vectors = tips - pos[candidate_site]
        length = vectors.norm(dim=-1, keepdim=True)
        candidate_h = self.candidate_proj(torch.cat([layout.desc.to(device), length], -1))
        context = Context(obs, z, g, pos, tips, F.normalize(vectors, dim=-1), candidate_h)
        return context, p, self.site_bias(g).permute(2, 0, 1), self.pocket_bias(gp).permute(2, 0, 1)

    def forward(self, observations, node_features):
        rows = [self._project(o, h) for o, h in zip(observations, node_features, strict=True)]
        contexts, pockets, ss, sp = zip(*rows)
        z = pad_sequence([c.z for c in contexts], batch_first=True)
        pocket = pad_sequence(pockets, batch_first=True)
        ss = padded_bias(ss, z.size(1), z.size(1))
        sp = padded_bias(sp, z.size(1), pocket.size(1))
        for layer in self.layers:
            z = layer(z, pocket, ss, sp)
        for index, c in enumerate(contexts):
            c.z = z[index, :len(c.pos)]
        return contexts

    def predict_bonds(self, c):
        layout = c.obs.layout
        a, b = layout.pairs.to(c.z.device).T
        def score(i, j):
            return self.bond_head(torch.cat([c.z[i], c.z[j], c.geometry[i, j]], -1))
        logits = (score(a, b) + score(b, a)) * 0.5
        return logits.masked_fill(~layout.allowed.to(c.z.device), -torch.inf)

    def _template_score(self, c, a, b, i, j, bonds):
        delta = F.normalize(c.pos[b] - c.pos[a], dim=-1)
        exact = torch.stack([(c.tips[i] - c.pos[b]).norm(dim=-1), (c.tips[j] - c.pos[a]).norm(dim=-1),
                             (c.unit[i] * delta).sum(-1), -(c.unit[j] * delta).sum(-1),
                             (c.unit[i] * c.unit[j]).sum(-1)], -1)
        features = torch.cat([c.z[a].expand(len(i), -1), c.z[b].expand(len(i), -1), self.bond_embedding(bonds),
                              c.candidate_h[i], c.candidate_h[j], exact], -1)
        return self.template_head(features).squeeze(-1)

    def predict_templates(self, c, edge, bond):
        layout = c.obs.layout
        a, b = layout.pairs[edge].tolist()
        options = layout.options[edge]
        choices = options[options[:, 2] == bond].to(c.z.device)
        if not len(choices):
            raise ValueError("Requested bond has no legal joint templates")
        scores = []
        for chunk in choices.split(2048):
            i, j, bonds = chunk.T
            uv = self._template_score(c, a, b, i, j, bonds)
            vu = self._template_score(c, b, a, j, i, bonds)
            scores.append((uv + vu) * 0.5)
        return choices[:, :2], torch.cat(scores)
