"""Versioned sparse supervision. No cached cost or chemistry is used by the decoder."""
from dataclasses import dataclass
import hashlib
import json
import math
import numpy as np
import torch

SCHEMA = "sigmadesign-v5/soft-2"
METHOD = "rms-soft-ce-v1"
COST = "angstrom/sqrt((left_tip_error^2+right_tip_error^2)/2)/clean-fit-rank-aware-v1"
SCALE = "train/median-of-edge-positive-delta-medians-v1"


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(config):
    if (config["method"], config["cost"], config["scale"], config["scope"]) != (
            METHOD, COST, SCALE, ["NoBond", "SINGLE"]):
        raise ValueError("Incompatible template objective or geometry")
    if not math.isfinite(config["tau_A"]) or config["tau_A"] <= 0:
        raise ValueError("Invalid template temperature in Angstrom")


def domain_bytes(choices):
    return np.asarray(choices, dtype="<i4").reshape(-1, 2).tobytes()


def distribution(cost, tau):
    if cost.ndim != 1 or cost.numel() == 0 or not math.isfinite(tau) or tau <= 0:
        raise ValueError("Expected nonempty costs and a positive finite temperature")
    cost = cost.double()
    if not torch.isfinite(cost).all() or (cost < 0).any():
        raise ValueError("Invalid geometric costs")
    return torch.softmax(-(cost - cost.min()) / tau, dim=0)


@dataclass
class SoftTarget:
    mask: torch.Tensor
    cost: torch.Tensor
    tau: float

    def loss(self, scores):
        if scores.shape != self.mask.shape:
            raise ValueError("Template prediction domain changed")
        q = distribution(self.cost, self.tau)
        logp = scores.double().log_softmax(0)
        return -torch.dot(q.to(scores.device), logp[self.mask.to(scores.device)])


def unpack(label, choices, tau):
    # U is ordered exactly as predict_templates. K is indexed by a separate
    # boolean mask even for an option with a numerically tiny probability.
    if label["bond"] != 1 or domain_bytes(choices) != label["domain_bytes"]:
        raise ValueError("Stale template option order or bond type")
    mask = torch.from_numpy(np.unpackbits(np.frombuffer(label["support"], dtype=np.uint8),
                                         count=len(choices)).astype(bool))
    if not label["valid"]:
        if not label.get("reason") or label["cost"] is not None:
            raise ValueError("Invalid masked template reason or cost")
        return None
    cost = torch.from_numpy(np.frombuffer(label["cost"], dtype="<f8").copy())
    if not cost.numel() or cost.numel() != int(mask.sum()):
        raise ValueError("Invalid sparse support")
    return SoftTarget(mask, cost, tau)
