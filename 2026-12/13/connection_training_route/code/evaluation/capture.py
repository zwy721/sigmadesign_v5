"""Replay each distinct noisy input once and cache every single-bond score and joint template logit."""

import time

import torch
from sigmadesign.joint.runtime import paths, seed_all, sha
from sigmadesign5.connection_data import Dataset
from sigmadesign5.connection_input import FrozenEncoder, Layouts, SCALE, build_connection_inputs
from sigmadesign5.decoding import bond_decision
from sigmadesign5.evaluation import NOISE_LEVELS
from sigmadesign5.net.connection_decoder import ConnectionDecoder
from sigmadesign5.train_connection import device_info, read_checkpoint

from common import (BEFORE, FORMAL, ROOT, SEED, arguments, checkpoints, content_hash, layout_hash, load_pt,
                    read_json, record_layout, relative, save_pt, tensors_hash, write_json)


def score_heads(decoder, obs, features):
    context, = decoder([obs], features)
    layout = obs.layout
    if (not layout.allowed[:, 1].all() or layout.allowed[:, 2:].any()
            or any(not (choices[:, 2] == 1).all() for choices in layout.options)):
        raise ValueError("This replay expects only Single and NoBond to be enabled on the frozen test candidates")
    logits = decoder.predict_bonds(context)
    if not torch.isneginf(logits[:, 2:]).all():
        raise ValueError("There is an active out-of-scope bond class")
    probabilities, bond = bond_decision(logits)
    if not (bond == 1).all():
        raise ValueError("Non-single prediction")
    values = []
    for edge, options in enumerate(layout.options):
        choices, scores = decoder.predict_templates(context, edge, 1)
        if not torch.equal(choices.cpu(), options[:, :2]):
            raise ValueError("Published pair order and model order differ")
        values.append(scores)
    values = torch.cat(values)
    if not torch.isfinite(logits[:, :2]).all() or not torch.isfinite(values).all():
        raise ValueError("Non-finite scores")
    return dict(bond_logits=logits[:, :2].cpu(), score=probabilities.cpu(), templates=values.cpu())


def check_shared_input(old, new, before, after, i):
    if i not in old.splits["test"]:
        return
    if old[i] != new[i] or layout_hash(before) != layout_hash(after):
        raise ValueError(f"Changed old input or candidate graph for {i}, use a separate cache")
    for left, right in zip(before.bodies, after.bodies, strict=True):
        if (left["patterns"] != right["patterns"] or not torch.equal(left["permutations"], right["permutations"])
                or not torch.equal(left["codes"], right["codes"])):
            raise ValueError(f"Changed port semantics in {i}")
    a = old.pocket(old[i]["inputs"])[0].graph
    b = new.pocket(new[i]["inputs"])[0].graph
    if a.keys() != b.keys() or not all(torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k] for k in a):
        raise ValueError(f"Changed previously parsed pocket graph for {i}")


@torch.no_grad()
def capture(args):
    start = time.monotonic()
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("GPU evaluation required")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    seed_all(SEED)
    original = Dataset(BEFORE)
    repaired = Dataset(args.out / "prepared/test")
    if not set(original.splits["test"]).issubset(repaired.splits["test"]):
        raise ValueError("Repaired preparation dropped a historical input")
    old_layouts, layout_cache = Layouts(original.bodies), Layouts(repaired.bodies)
    conf = read_json(FORMAL / "config.json")
    native = paths()["checkpoint"]
    if sha(native) != conf["native_sha256"] or conf["test_files"] != original.manifest["files"]:
        raise ValueError("Official inputs or frozen checkpoint differ")
    encoder = FrozenEncoder(native, paths()["cache"], device).eval()
    if any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("The native encoder must be frozen")
    decoders = {}
    fingerprints = {}
    reports = {}
    for step, path in checkpoints().items():
        model = ConnectionDecoder(encoder.width).to(device).eval()
        saved = read_checkpoint(path, model, conf["native_sha256"], repaired)
        if (saved["step"] != step or saved["dataset"] != conf["training_files"]
                or any(saved["config"][k] != conf[k] for k in ("seed", "lr", "batch_size", "weight_decay", "template_weight"))):
            raise ValueError("Training provenance mismatch")
        decoders[step] = model.requires_grad_(False)
        reports[step] = read_json(path.parent.parent / "test.json")
        fingerprints[step] = sha(path)
    meta = dict(**device_info(device), torch_version=str(torch.__version__), native=relative(native),
                native_sha256=conf["native_sha256"], model_files={name: sha(ROOT / "sigmadesign5" / name) for name in
                ("net/model.py", "net/connection_decoder.py", "connection_input.py", "decoding.py")},
                scale_angstrom=float(SCALE), seed=SEED, checkpoints=fingerprints,
                score_cache_version=1, capture_script_sha256=sha(__file__), prepared_bodies=sha(args.out / "prepared/test/bodies.pt"))
    identity = content_hash(meta)
    completed, reused, records = 0, 0, []
    for i in range(100):
        before = record_layout(original, old_layouts, i)
        after = record_layout(repaired, layout_cache, i)
        check_shared_input(original, repaired, before, after, i)
        if after is None or not len(after.pairs):
            continue
        inputs = repaired[i]["inputs"]
        signature = layout_hash(after)
        offsets = torch.tensor([0, *(len(t) for t in after.options)]).cumsum(0)
        save_pt(args.out / f"cache/layouts/{i:03d}.pt",
                dict(pair_sites=after.pairs, ends=after.ends, candidate_offsets=after.candidate_offsets,
                     choices=torch.cat(after.options)[:, :2], offsets=offsets, signature=signature))
        for level, (name, low, high) in enumerate(NOISE_LEVELS):
            seed = SEED + 1009 * level + 10007 * i
            seed_all(seed)
            t = low + (high - low) * torch.rand(1)
            for report in reports.values():
                entry = report["complexes"][i]
                if (entry["id"] != i or entry["bins"][name]["t"] != t.item()
                        or entry["bins"][name]["candidate_pairs"] != (0 if before is None else len(before.pairs))):
                    raise ValueError("Historical time or graph mismatch")
            obs, = build_connection_inputs([inputs], repaired, layout_cache, encoder.native.diffuser, t)
            record = dict(id=i, noise=name, seed=seed, t=t.item(), shared=before is not None,
                          inputs_sha256=content_hash(inputs), layout_sha256=signature,
                          noisy_xyz_sha256=tensors_hash(obs.pocket_pos, obs.core_pos, obs.tips),
                          candidates=len(after.pairs), template_pairs=int(offsets[-1]))
            cache = args.out / f"cache/scores/{i:03d}/{name}.pt"
            key = content_hash([identity, record])
            if cache.exists() and load_pt(cache)["key"] == key:
                reused += 1
            else:
                features = encoder([obs])
                scores = {step: score_heads(decoder, obs, features) for step, decoder in decoders.items()}
                if record["noisy_xyz_sha256"] != tensors_hash(obs.pocket_pos, obs.core_pos, obs.tips):
                    raise ValueError("Pose changed during evaluation")
                save_pt(cache, dict(key=key, sample=record, scores=scores))
                completed += 1
            records.append(dict(**record, key=key, sha256=sha(cache)))
        if (completed + reused) % 30 == 0:
            print(f"{completed} distinct inputs scored, {reused} loaded", flush=True)
    meta.update(input_count=len(records), newly_scored_inputs=completed, reused_inputs=reused,
                feature_sharing="Only across checkpoints for the same ID, time, geometry, pocket and candidate graph",
                seconds=round(time.monotonic() - start, 2),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device), records=records)
    write_json(args.out / "SCORE_CACHE.json", meta)
    print(f"Verified {len(records)} noisy inputs across {len(decoders)} checkpoints on {device}", flush=True)


if __name__ == "__main__":
    capture(arguments(__doc__, gpu=True))
