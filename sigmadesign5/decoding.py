"""Decode predicted bonds while respecting simultaneous port states from the release."""

import torch

def bond_decision(logits):
    prob = logits.softmax(-1)
    return 1 - prob[:, 0], 1 + logits[:, 1:].argmax(-1)


def select_links(decoder, context, threshold, prediction=None):
    layout = context.obs.layout
    score, bonds = prediction if prediction is not None else bond_decision(decoder.predict_bonds(context))
    states = [body["patterns"] for body in layout.bodies]
    used = [set() for _ in states]
    links = []
    order = score.argsort(descending=True, stable=True)
    for edge in order[score[order] >= threshold].tolist():
        bond = int(bonds[edge])
        choices, logits = decoder.predict_templates(context, edge, bond)
        ends = [layout.ends[s] for s in layout.pairs[edge].tolist()]
        legal = torch.ones(len(choices), dtype=torch.bool, device=logits.device)
        for side, (f, _) in enumerate(ends):
            if used[f]:
                remaining = {i for pattern in states[f] for i in pattern} - used[f]
                ids = torch.tensor(sorted(remaining), device=logits.device, dtype=torch.long)
                legal &= torch.isin(choices[:, side] - layout.candidate_offsets[f], ids)
        if not legal.any():
            continue
        choice = int(logits.masked_fill(~legal, -torch.inf).argmax())
        ids = choices[choice].tolist()
        for (f, _), global_id in zip(ends, ids, strict=True):
            candidate = global_id - layout.candidate_offsets[f]
            used[f].add(candidate)
            states[f] = [p for p in states[f] if candidate in p]
        links.append((edge, bond, float(score[edge]), ids, float(logits.softmax(0)[choice])))
    return links
