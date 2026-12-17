"""SigmaDesign v5 stage-one commands."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import random

import torch
from sigmadesign.joint.runtime import paths, save_checkpoint, seed_all, sha

from .connection_data import Dataset, SCHEMA, prepare
from .connection_input import FrozenEncoder, Layouts, build_connection_inputs, place
from .decoding import select_links
from .evaluation import test_official, validate
from .formal import run_official
from .net.connection_decoder import ConnectionDecoder
from .objective import connection_loss
from .official_data import prepare_official
from .templates import BOND_NAMES
from .verification import verify


def runtime(args):
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_device(torch.device(args.device))
    seed_all(args.seed)
    data = Dataset(args.data, args.data_root, catalog_only=bool(getattr(args, "posed_input", None)))
    requested = getattr(args, "template_objective", None)
    if requested is not None and data.soft != (requested == "soft-ce"):
        raise ValueError("Training objective and prepared cache version disagree")
    override = getattr(args, "template_tau", None)
    if override is not None:
        if not data.soft or not math.isfinite(override) or override <= 0:
            raise ValueError("A positive finite tau in Å requires the soft cache")
        data.tau = override
    native_sha = sha(args.native_checkpoint)
    encoder = FrozenEncoder(args.native_checkpoint, args.so3_cache, args.device)
    decoder = ConnectionDecoder(encoder.width).to(args.device)
    return data, Layouts(data.bodies), encoder, decoder, native_sha


def read_checkpoint(path, decoder, native_sha, data):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved.get("schema"), saved.get("native_sha256"), saved.get("release_key")) != (
            SCHEMA, native_sha, data.manifest["release_key"]):
        raise ValueError("Connection checkpoint, native encoder and fragment release must agree")
    expected = saved.get("config", {}).get("label_fingerprint")
    if expected is not None and expected != data.manifest.get("fingerprint"):
        raise ValueError("Soft checkpoint and catalogue fingerprint differ")
    decoder.load_state_dict(saved["decoder"], strict=True)
    return saved


def device_info(device):
    if torch.device(device).type == "cuda":
        props = torch.cuda.get_device_properties(device)
        return dict(device=str(device), gpu_name=props.name, gpu_uuid=str(props.uuid))
    return dict(device=str(device))


def train(args):
    data, layouts, encoder, decoder, native_sha = runtime(args)
    indices = data.splits["train"]
    if not indices:
        raise ValueError("No training complexes in this split")
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    config = dict(batch_size=args.batch_size, seed=args.seed, lr=args.lr, weight_decay=args.weight_decay,
                  template_weight=args.template_weight, grad_clip=1.0)
    if data.soft:
        config.update(template_objective="soft-ce", template_tau=data.tau, label_fingerprint=data.manifest["fingerprint"])
    step = 0
    if args.resume:
        saved = read_checkpoint(args.resume, decoder, native_sha, data)
        if saved["config"] != config or saved["dataset"] != data.manifest["files"]:
            raise ValueError("Resume requires the same training configuration and prepared data")
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
        if args.steps <= step:
            raise ValueError(f"--steps is the total budget and must exceed checkpoint step {step}")
    args.out.mkdir(parents=True, exist_ok=False)
    @lru_cache(maxsize=2)
    def epoch_order(epoch):
        order = indices.copy()
        random.Random(args.seed + epoch).shuffle(order)
        return order

    decoder.train()
    with (args.out / "training.jsonl").open("w", buffering=1) as log:
        while step < args.steps:
            seed_all(args.seed + 1_000_003 * (step + 1))
            start = step * args.batch_size
            rows = []
            for position in range(start, start + args.batch_size):
                epoch, offset = divmod(position, len(indices))
                rows.append(data[epoch_order(epoch)[offset]])
            times = .01 + .99 * torch.rand(len(rows))
            observations = build_connection_inputs([r["inputs"] for r in rows], data, layouts,
                                                   encoder.native.diffuser, times)
            optimizer.zero_grad(set_to_none=True)
            contexts = decoder(observations, encoder(observations))
            loss, bond, template = connection_loss(decoder, contexts, [r["targets"] for r in rows],
                                                   args.template_weight)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            stats = dict(step=step, loss=loss.item(), bond_loss=bond.item(), template_loss=template.item(),
                         gradient_norm=norm.item(), times=times.tolist(), ids=[r["id"] for r in rows])
            print(json.dumps(stats, allow_nan=False), file=log)
            if step % args.checkpoint_every == 0 or step == args.steps:
                save_checkpoint(args.out / "checkpoint.pt", dict(schema=SCHEMA, step=step, config=config,
                                dataset=data.manifest["files"], release_key=data.manifest["release_key"],
                                native_sha256=native_sha, decoder=decoder.state_dict(), optimizer=optimizer.state_dict()))
    summary = dict(**stats, **device_info(args.device), training_complexes=len(indices),
                   decoder_parameters=sum(p.numel() for p in decoder.parameters()),
                   native_parameters=sum(p.numel() for p in encoder.parameters()),
                   native_trainable=sum(p.numel() for p in encoder.parameters() if p.requires_grad),
                   native_gradients=sum(p.grad is not None for p in encoder.parameters()), checkpoint="checkpoint.pt")
    write_report(args.out / "summary.json", summary)
    return summary


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        print(json.dumps(report, indent=2, allow_nan=False), file=stream)


def evaluate(args):
    data, layouts, encoder, decoder, native_sha = runtime(args)
    saved = read_checkpoint(args.checkpoint, decoder, native_sha, data)
    report = validate(data, data.splits["val"][:args.limit], encoder, decoder, layouts,
                      batch_size=args.batch_size, seed=args.seed, threshold=args.threshold)
    report.update(checkpoint_step=saved["step"], data=str(args.data), bond_classes=BOND_NAMES)
    write_report(args.out, report)
    return report


def evaluate_official(args):
    data, layouts, encoder, decoder, native_sha = runtime(args)
    saved = read_checkpoint(args.checkpoint, decoder, native_sha, data)
    report = test_official(data, encoder, decoder, layouts, seed=args.seed, threshold=args.threshold,
                           single_only=args.single_only)
    report.update(checkpoint_step=saved["step"], checkpoint_sha256=sha(args.checkpoint), **device_info(args.device))
    write_report(args.out, report)
    return {k: v for k, v in report.items() if k != "complexes"}


def check(args):
    data, layouts, encoder, decoder, native_sha = runtime(args)
    saved = read_checkpoint(args.checkpoint, decoder, native_sha, data)
    report = verify(data, layouts, encoder, decoder, args.seed)
    report["checkpoint_step"] = saved["step"]
    write_report(args.out, report)
    return report


@torch.no_grad()
def predict(args):
    data, layouts, encoder, decoder, native_sha = runtime(args)
    read_checkpoint(args.checkpoint, decoder, native_sha, data)
    decoder.eval()
    seed_all(args.seed)
    if args.posed_input:
        # Current fragment poses in the supplied PDB world frame, with no ligand or targets.
        spec = json.loads(args.posed_input.read_text())
        path = (data.root / spec["pocket"]).resolve()
        pocket, frame = data.pocket(dict(pocket=str(path), pocket_sha256=sha(path)))
        parts = spec["fragments"]
        if not parts:
            raise ValueError("--posed-input needs at least one fragment")
        layout = layouts.get(tuple(p["body"] for p in parts))
        rotation = torch.tensor([p["R"] for p in parts], dtype=torch.float64)
        centers = torch.tensor([p["T"] for p in parts], dtype=torch.float64)
        if (rotation.shape != (len(parts), 3, 3) or centers.shape != (len(parts), 3) or
                not centers.isfinite().all() or not torch.allclose(rotation.transpose(1, 2) @ rotation,
                torch.eye(3, dtype=rotation.dtype).expand_as(rotation), atol=1e-5) or not (rotation.det() > 0).all()):
            raise ValueError("Expected a proper 3D rotation and finite Å translation per fragment")
        obs = place(layout, pocket, (frame.axes.T @ rotation).float(), frame.local_points(centers).float(),
                    torch.tensor(args.time))
    else:
        inputs = data[args.index]["inputs"]
        pocket, frame = data.pocket(inputs)
        if args.time:
            obs, = build_connection_inputs([inputs], data, layouts, encoder.native.diffuser, torch.tensor([args.time]))
        else:
            parts = inputs["fragments"]
            obs = place(layouts.get(tuple(p["body"] for p in parts)), pocket, torch.tensor([p["R0"] for p in parts]),
                        torch.tensor([p["T0"] for p in parts]), torch.tensor(0.))
    layout = obs.layout
    links = []
    selected = []
    if len(layout.pairs):
        context, = decoder([obs], encoder([obs]))
        selected = select_links(decoder, context, args.threshold)
    for edge, bond, score, ids, probability in selected:
        sites = [layout.ends[a] for a in layout.pairs[edge].tolist()]
        ends = []
        for candidate, (f, s) in zip(ids, sites, strict=True):
            local_id = candidate - layout.candidate_offsets[f]
            ends.append(dict(fragment=f, body=layout.bodies[f]["key"], atom=int(layout.bodies[f]["site"][s]),
                             body_candidate=local_id, template_source=layout.bodies[f]["origins"][local_id],
                             tip_A=frame.world_points(obs.tips[candidate]).tolist()))
        links.append(dict(ends=ends, bond=BOND_NAMES[bond], connection_score=score, template_probability=probability))
    report = dict(input=str(args.posed_input) if args.posed_input else args.index, time=args.time, seed=args.seed,
                  threshold=args.threshold, candidate_pairs=len(layout.pairs), links=links)
    write_report(args.out, report)
    return report


def parser():
    defaults = paths()
    cli = argparse.ArgumentParser(prog="sigmadesign-v5", description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Prepare static cores, library directions and cut-bond labels")
    prep.add_argument("--data-root", type=Path, default=defaults["data"])
    prep.add_argument("--library", type=Path, default=defaults["library"])
    inputs = prep.add_mutually_exclusive_group()
    inputs.add_argument("--split-file", type=Path, default=defaults["split"], help="Official named train split")
    inputs.add_argument("--pairs", type=Path, help="JSONL with pocket and ligand paths")
    inputs.add_argument("--pocket", type=Path)
    prep.add_argument("--ligand", type=Path)
    prep.add_argument("--limit", type=int, help="Number of real pairs to attempt after seeded shuffle")
    prep.add_argument("--seed", type=int, default=2026)
    prep.add_argument("--val-fraction", type=float, default=0.2)
    prep.add_argument("--out", type=Path, required=True)
    prep.set_defaults(run=prepare)
    official = sub.add_parser("prepare-official", help="Join the fragment release ledger to the official CrossDocked splits")
    official.add_argument("--data-root", type=Path, default=defaults["data"])
    official.add_argument("--library", type=Path, default=defaults["library"])
    official.add_argument("--split-file", type=Path, default=defaults["split"])
    official.add_argument("--workers", type=int, default=16)
    official.add_argument("--split", choices=("both", "test", "train"), default="both",
                          help="Prepare one named split for a separate evaluation or both by default")
    official.add_argument("--out", type=Path, required=True)
    official.set_defaults(run=prepare_official)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, required=True)
    common.add_argument("--data-root", type=Path, help="Override root of the prepared PDB paths")
    common.add_argument("--device", default="cpu")
    common.add_argument("--native-checkpoint", type=Path, default=defaults["checkpoint"])
    common.add_argument("--so3-cache", type=Path, default=defaults["cache"])
    common.add_argument("--seed", type=int, default=2026)
    common.add_argument("--out", type=Path, required=True)
    tr = sub.add_parser("train", parents=[common], help="Train only the stage-one decoder")
    tr.add_argument("--steps", type=int, required=True, help="Total optimizer updates, including any resumed steps")
    tr.add_argument("--batch-size", type=int, default=2)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--weight-decay", type=float, default=1e-4)
    tr.add_argument("--template-weight", type=float, default=1.)
    tr.add_argument("--checkpoint-every", type=int, default=100)
    tr.add_argument("--resume", type=Path)
    tr.add_argument("--template-objective", choices=("legacy", "soft-ce"), default="legacy")
    tr.add_argument("--template-tau", type=float, help="Override training-derived soft temperature in Angstrom")
    tr.set_defaults(run=train)
    formal = sub.add_parser("run-official", parents=[common], help="Resume training and score the 100 official test IDs at each milestone")
    formal.add_argument("--steps", type=int, default=30000)
    formal.add_argument("--test-every", type=int, default=3000)
    formal.add_argument("--checkpoint-every", type=int, default=100)
    formal.add_argument("--batch-size", type=int, default=4)
    formal.add_argument("--lr", type=float, default=3e-4)
    formal.add_argument("--weight-decay", type=float, default=1e-4)
    formal.add_argument("--template-weight", type=float, default=1.)
    formal.add_argument("--template-objective", choices=("legacy", "soft-ce"), default="legacy")
    formal.add_argument("--threshold", type=float, default=.5)
    formal.set_defaults(run=run_official)
    ck = sub.add_parser("check", parents=[common], help="Verify the native scalar tap, gradients and symmetries")
    ck.add_argument("--checkpoint", type=Path, required=True)
    ck.set_defaults(run=check)
    test = sub.add_parser("test", parents=[common], help="Score every ID in the fixed official 100-complex split")
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--threshold", type=float, default=.5)
    test.add_argument("--single-only", action="store_true", help="Project historical checkpoints and references to NoBond / Single")
    test.set_defaults(run=evaluate_official)
    for command, function in (("evaluate", evaluate), ("predict", predict)):
        p = sub.add_parser(command, parents=[common])
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--threshold", type=float, default=.5)
        if command == "evaluate":
            p.add_argument("--batch-size", type=int, default=2)
            p.add_argument("--limit", type=int)
        else:
            source = p.add_mutually_exclusive_group()
            source.add_argument("--index", type=int, default=0, help="Zero-based prepared record index")
            source.add_argument("--posed-input", type=Path, help="JSON pocket and current world-frame R/T per body")
            p.add_argument("--time", type=float, default=.5)
        p.set_defaults(run=function)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command == "prepare":
        if not 0 <= args.val_fraction <= 1 or (args.limit is not None and args.limit < 1):
            cli.error("Use a positive --limit and --val-fraction in [0, 1]")
    for name in ("batch_size", "steps", "checkpoint_every", "test_every", "limit", "lr"):
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            cli.error(f"--{name.replace('_', '-')} must be positive")
    if not 0 <= getattr(args, "threshold", .5) <= 1:
        cli.error("--threshold must be in [0, 1]")
    if not 0 <= getattr(args, "time", .5) <= 1 or getattr(args, "index", 0) < 0:
        cli.error("Use --time in [0, 1] and a nonnegative record index")
    if min(getattr(args, "weight_decay", 0), getattr(args, "template_weight", 0)) < 0:
        cli.error("Loss weight and weight decay must be nonnegative")
    print(json.dumps(args.run(args), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
