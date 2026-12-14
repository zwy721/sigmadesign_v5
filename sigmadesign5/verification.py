"""End-to-end checks on a real complex and a trained decoder."""

from dataclasses import replace
from unittest.mock import patch

import torch
from sigmadock.net.model import EquiformerV2 as UpstreamEquiformer
from sigmadock.oracle import HPARAMS
from sigmadesign.joint.runtime import seed_all

from .connection_input import SCALE, build_connection_inputs, place, supervision
from .objective import connection_loss


def _snapshot(decoder, c, order, positive):
    layout = c.obs.layout
    logits = decoder.predict_bonds(c).cpu()
    bonds, templates = {}, {}
    for e, ends in enumerate(layout.pairs.tolist()):
        (f, s), (g, t) = [layout.ends[i] for i in ends]
        a, b = (order[f], s), (order[g], t)
        key = tuple(sorted((a, b)))
        for k in layout.allowed[e].nonzero().flatten().tolist():
            bonds[key, k] = float(logits[e, k])
        if key in positive:
            choices, scores = decoder.predict_templates(c, e, positive[key])
            for (i, j), score in zip(choices.tolist(), scores.tolist(), strict=True):
                pair = (i - layout.candidate_offsets[f], j - layout.candidate_offsets[g])
                templates[key, pair if a < b else pair[::-1]] = score
    return bonds, templates


def _differences(first, second):
    diffs = {}
    for name, a, b in zip(("bond_logits", "template_logits"), first, second, strict=True):
        if a.keys() != b.keys():
            raise AssertionError(f"{name}: candidate identities changed")
        diffs[name] = max((abs(a[k] - b[k]) for k in a), default=0.)
    return diffs


def _check_edges(encoder, obs):
    graph = encoder.graph([obs])
    src, dst = graph.edge_index
    protein = len(obs.pocket_pos)
    chemical = graph.edge_entity == HPARAMS.get_edge_idx("ligand_bonds")
    ligand = graph.frag_idx_map
    if not ((ligand[src[chemical]] >= 0) & (ligand[src[chemical]] == ligand[dst[chemical]])).all():
        raise AssertionError("Cross-fragment chemical edge in encoder input")
    boundary = torch.tensor(HPARAMS.get_edge_group_indices("boundary"))
    if torch.isin(graph.edge_entity, boundary).any() or not (
            graph.node_entity[protein:] == HPARAMS.get_node_idx("ligand_atom")).all():
        raise AssertionError("Boundary edges or occupied port flags in encoder input")
    torch.testing.assert_close(graph.pos_0, graph.pos_t)
    return graph


def verify(dataset, layouts, encoder, decoder, seed):
    decoder.eval()
    indices = dataset.splits["val"] or dataset.splits["train"]
    for index in indices:
        row = dataset[index]
        inputs = row["inputs"]
        layout = layouts.get(tuple(f["body"] for f in inputs["fragments"]))
        labels, masks = supervision(layout, row["targets"])
        if dataset.soft:
            competing = any(len(target.mask) > 1 for target in masks.values())
        else:
            competing = any(mask.any() and not mask.all() for mask in masks.values())
        if (labels == 0).any() and competing:
            break
    else:
        raise ValueError("Check needs a complex with negative pairs and competing positive templates")
    pocket, _ = dataset.pocket(inputs)
    parts = inputs["fragments"]
    n = len(parts)
    order = list(range(n))
    rev = order[::-1]
    t = torch.tensor(.45)
    seed_all(seed)
    diffuser = encoder.native.diffuser
    with patch.object(diffuser, "forward_marginal", wraps=diffuser.forward_marginal) as marginal:
        observations = build_connection_inputs([inputs], dataset, layouts, diffuser, t[None])
        assert marginal.call_count == 1
        t_fragment = marginal.call_args.args[2]
        torch.testing.assert_close(t_fragment, t.expand(n))
    seed_all(seed)
    t0 = torch.tensor([p["T0"] for p in parts])
    r0 = torch.tensor([p["R0"] for p in parts])
    noisy = diffuser.forward_marginal(t0 / SCALE, r0, t_fragment)
    r, centers = noisy["R_t"].float(), noisy["T_t"].float() * SCALE
    obs = place(layout, pocket, r, centers, t)
    torch.testing.assert_close(obs.core_pos, observations[0].core_pos)
    expected_len = (layout.tips - layout.q[layout.site_atom[layout.candidate_site]]).norm(dim=-1)
    actual_len = (obs.tips - obs.core_pos[layout.site_atom[layout.candidate_site]]).norm(dim=-1)
    rigid_error = (expected_len - actual_len).abs().max().item()
    assert rigid_error < 1e-4
    assert not torch.allclose((r @ r0.transpose(1, 2))[0], (r @ r0.transpose(1, 2))[1])
    assert not torch.allclose((centers - t0)[0], (centers - t0)[1])
    base_graph = _check_edges(encoder, obs)
    # Move both ends of a positive to different sides of the pocket.
    e = next(iter(masks))
    (f, _), (g, _) = (layout.ends[i] for i in layout.pairs[e].tolist())
    separated = centers.clone()
    separated[f, 0] += 150
    separated[g, 0] -= 150
    far = place(layout, pocket, r, separated, t)
    far_graph = _check_edges(encoder, far)
    positive_distance = torch.diff(far.core_pos[layout.site_atom[layout.pairs[e]]], dim=0).norm().item()
    assert positive_distance > 200 and supervision(far.layout, row["targets"])[0][e] > 0

    model = encoder.native.model
    device = next(model.parameters()).device
    base_graph = base_graph.to(device)
    time = t.reshape(1).to(device)
    normalized = []
    with torch.no_grad():
        seed_all(seed)
        hook = model.norm.register_forward_hook(lambda mod, args, output: normalized.append(output))
        try:
            original_force = UpstreamEquiformer.forward(model, base_graph.clone(), time)
        finally:
            hook.remove()
        seed_all(seed)
        default_force = model(base_graph.clone(), time)
        torch.testing.assert_close(default_force, original_force, rtol=0, atol=0)
        scalar = []
        offset = 0
        for degree in model.lmax_list:
            scalar.append(normalized[0][:, offset, :])
            offset += (degree + 1) ** 2
        seed_all(seed)
        h = encoder([obs])
        torch.testing.assert_close(h[0], torch.cat(scalar, -1), rtol=0, atol=0)
        seed_all(seed)
        pocket_change = (encoder([far])[0][:len(pocket.xyz)] - h[0][:len(pocket.xyz)]).abs().max().item()

    rot = torch.tensor([[.36, -.48, .80], [.80, .60, 0.], [-.48, .64, .60]])
    delta = torch.tensor([4., -8., 2.])
    xyz = pocket.xyz @ rot.T + delta
    moved = replace(pocket, xyz=xyz, graph={**pocket.graph, "pos": xyz})
    rotated = place(layout, moved, rot @ r, centers @ rot.T + delta, t)
    permuted = place(layouts.get(tuple(parts[i]["body"] for i in rev)), pocket, r[rev], centers[rev], t)
    positive = {tuple(map(tuple, label["ends"])): label["bond"] for label in row["targets"]["bonds"]}
    with torch.no_grad():
        reference = _snapshot(decoder, decoder([obs], h)[0], order, positive)
        def snapshot(other, permutation):
            seed_all(seed)
            return _snapshot(decoder, decoder([other], encoder([other]))[0], permutation, positive)
        rotation_diff = _differences(reference, snapshot(rotated, order))
        permutation_diff = _differences(reference, snapshot(permuted, rev))
        # Different numbers of sites and pocket atoms exercise both padding masks.
        other = next((dataset[i]["inputs"] for i in indices if len(dataset[i]["inputs"]["fragments"]) != n), inputs)
        second, = build_connection_inputs([other], dataset, layouts, diffuser, torch.tensor([.8]))
        together = decoder([obs, second], [h[0], encoder([second])[0]])[0]
        batch_diff = _differences(reference, _snapshot(decoder, together, order, positive))
    for diff in (rotation_diff, permutation_diff, batch_diff):
        if max(diff.values()) > 2e-4:
            raise AssertionError(f"Prediction invariance exceeded 0.0002 logits: {diff}")

    decoder.zero_grad(set_to_none=True)
    with (patch.object(model.force_block, "forward", side_effect=AssertionError("Unexpected pose head")) as force,
          patch.object(model, "forward", wraps=model.forward) as forward):
        context = decoder([obs], encoder([obs]))
        loss, _, _ = connection_loss(decoder, context, [row["targets"]])
        loss.backward()
        assert forward.call_count == 1 and force.call_count == 0
    gradients = {name: sum(float(p.grad.detach().abs().sum()) for p in mod.parameters() if p.grad is not None)
                 for name, mod in decoder.named_children()}
    assert all(value > 0 for value in gradients.values())
    assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
    assert all(not m.training for m in encoder.modules())
    return dict(record_index=index, fragments=n, sites=len(layout.ends), candidates=len(layout.tips),
                pairs=len(layout.pairs), positive_edges=len(positive), rigid_max_error_A=rigid_error,
                retained_positive_distance_A=positive_distance, native_edges=base_graph.edge_index.size(1),
                displaced_native_edges=far_graph.edge_index.size(1), pocket_scalar_change=pocket_change,
                native_default_force_exact=True, post_norm_scalar_exact=True, native_forwards=1, force_forwards=0,
                native_gradients=0, decoder_gradient_l1=gradients, rigid_transform_max_abs=rotation_diff,
                fragment_permutation_max_abs=permutation_diff, padded_batch_max_abs=batch_diff)
