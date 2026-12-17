"""Molecule-balanced bond classification and versioned template supervision."""

import torch
from torch.nn import functional as F

from .connection_input import supervision
from .soft_labels import SoftTarget


def connection_loss(decoder, contexts, targets, template_weight=1.0):
    bond_losses, template_losses = [], []
    for context, target in zip(contexts, targets, strict=True):
        layout = context.obs.layout
        labels, equivalent = supervision(layout, target)
        logits = decoder.predict_bonds(context)
        capped = labels.clamp_max(logits.size(-1) - 1)
        typed = (labels == capped) & layout.allowed.gather(1, capped[:, None]).flatten()
        labels = labels.to(logits.device)
        ce = F.cross_entropy(logits, torch.where(typed, capped, 0).to(logits.device), reduction="none")
        if not typed.all():
            detected = torch.logsumexp(logits, dim=1) - torch.logsumexp(logits[:, 1:], dim=1)
            ce = torch.where(typed.to(logits.device), ce, detected)
        positive = labels > 0
        groups = [ce[mask].mean() for mask in (positive, ~positive) if mask.any()]
        zero = context.z.sum() * 0
        bond_losses.append(torch.stack(groups).mean() if groups else zero)
        marginal = []
        for edge, mask in equivalent.items():
            if isinstance(mask, SoftTarget):
                if len(mask.mask) > 1:
                    _, scores = decoder.predict_templates(context, edge, int(labels[edge]))
                    marginal.append(mask.loss(scores))
            elif len(mask) > 1:
                _, scores = decoder.predict_templates(context, edge, int(labels[edge]))
                marginal.append(scores.logsumexp(0) - scores[mask.to(scores.device)].logsumexp(0))
        template_losses.append(torch.stack(marginal).mean() if marginal else zero)
    bond = torch.stack(bond_losses).mean()
    template = torch.stack(template_losses).mean()
    return bond + template_weight * template, bond, template
