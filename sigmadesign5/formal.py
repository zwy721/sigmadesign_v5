"""Resumable CrossDocked training with immutable checkpoints and fixed held-out evaluation."""

import csv
import fcntl
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import tempfile
from time import time

import torch
from sigmadesign.joint.runtime import sha
from . import soft_labels


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run_command(parts, log):
    with log.open("a", buffering=1) as stream:
        subprocess.run([sys.executable, "-B", "-m", "sigmadesign5.train_connection", *map(str, parts)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def best_checkpoint(stage, previous):
    best, best_step = previous, -1
    for path in sorted(stage.glob("train-*/checkpoint.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        step = int(saved["step"])
        if step > best_step:
            best, best_step = path, step
    return best, best_step


def summarize(out, reports):
    fields = ("step", "noise", "complexes", "candidate_pairs", "positives", "tp", "fp", "fn",
              "precision", "recall", "pr_auc", "average_precision", "typed_recall", "template_accuracy",
              "exact_graphs", "decoded_exact_graphs", "decoded_symmetry_graph_recovery",
              "decoded_exact_nontrivial_graphs", "nontrivial_decoded_recovery")
    if "template_soft_ce" in next(iter(reports[0]["bins"].values())):
        fields = tuple("template_soft_ce" if key == "template_accuracy" else key for key in fields)
    temporary = out / ".metrics.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for report in reports:
            for name, metrics in report["bins"].items():
                writer.writerow(dict(step=report["checkpoint_step"], noise=name, **metrics))
    temporary.replace(out / "metrics.csv")


def plot_test_history(out, reports):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 6.2), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True)
    steps = [row["checkpoint_step"] / 1000 for row in reports]
    for axis, (metric, label) in zip(axes.flat, (("average_precision", "Average precision"),
              ("recall", "Bond recall"), ("precision", "Bond precision"),
              ("decoded_symmetry_graph_recovery", "Complete graph recovery")), strict=True):
        for noise, color in (("low", "#146B72"), ("medium", "#B45D15"), ("high", "#6359A4")):
            values = [row["bins"][noise][metric] for row in reports]
            axis.plot(steps, values, marker="o", markersize=4, color=color, label=noise.title())
        axis.set(title=label, ylim=(-.025, 1.025), xticks=steps)
        axis.grid(axis="y", alpha=.22)
    for axis in axes[1]:
        axis.set_xlabel("Training step (thousands)")
    axes[0, 0].legend(title="Noise", frameon=False)
    fig.suptitle("SigmaDesign v5 on the 100 official CrossDocked2020 test complexes")
    temp = out / ".test_history.png"
    fig.savefig(temp, dpi=160)
    temp.replace(out / "test_history.png")


def verify_sampling(train, out, steps, batch_size, seed):
    uri = (train / "official.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as db:
        available = [i for (i,) in db.execute("SELECT id FROM examples WHERE ok=1 ORDER BY id")]
    recorded = {}
    for path in sorted(out.glob("step_*/train-*/training.jsonl")):
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                event = json.loads(line)
                recorded[event["step"]] = event["ids"]
    if set(recorded) != set(range(1, steps + 1)):
        raise ValueError("The training journals do not account for every optimizer step")
    seen, ordered, current_epoch = set(), [], -1
    for step in range(1, steps + 1):
        sampled = recorded[step]
        if len(sampled) != batch_size:
            raise ValueError(f"Unexpected batch size at step {step}")
        for position, actual in enumerate(sampled, (step - 1) * batch_size):
            epoch, index = divmod(position, len(available))
            if epoch != current_epoch:
                ordered = available.copy()
                random.Random(seed + epoch).shuffle(ordered)
                current_epoch = epoch
            if actual != ordered[index]:
                raise ValueError(f"Training input differs from the registered split or seed at position {position}")
            seen.add(actual)
    return dict(training_samples=steps * batch_size, training_complexes=len(available),
                unique_training_complexes_seen=len(seen), complete_epochs=steps * batch_size // len(available))


def _run(args):
    if args.steps % args.test_every:
        raise ValueError("Total steps must include a test at the final milestone")
    train, test = (args.data / split for split in ("train", "test"))
    manifests = [json.loads((directory / "manifest.json").read_text()) for directory in (train, test)]
    if ([m.get("official_split") for m in manifests] != ["train", "test"]
            or [m["attempted"] for m in manifests] != [100000, 100]
            or manifests[0]["split_sha256"] != manifests[1]["split_sha256"]
            or manifests[0]["release_key"] != manifests[1]["release_key"]):
        raise ValueError("Training and test data must come from the same verified release and official named split")
    config = dict(device=args.device, seed=args.seed, steps=args.steps, test_every=args.test_every,
                  checkpoint_every=args.checkpoint_every, batch_size=args.batch_size, lr=args.lr,
                  weight_decay=args.weight_decay, template_weight=args.template_weight, threshold=args.threshold,
                  split_sha256=manifests[0]["split_sha256"], release_key=manifests[0]["release_key"],
                  training_files=manifests[0]["files"], test_files=manifests[1]["files"],
                  native_sha256=sha(args.native_checkpoint), training_complexes=manifests[0]["accepted"],
                  test_complexes=manifests[1]["attempted"])
    soft = getattr(args, "template_objective", "legacy") == "soft-ce"
    if any((m.get("schema") == soft_labels.SCHEMA) != soft for m in manifests):
        raise ValueError("Select matching training and diagnostic objectives")
    if soft:
        if manifests[0]["labels"] != manifests[1]["labels"]:
            raise ValueError("Train and diagnostic soft label settings differ")
        config.update(template_objective=args.template_objective, label_fingerprint=manifests[0]["fingerprint"])
    out = args.out
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f"The existing run in {out} has a different configuration or input fingerprint")
    write_json(path, config)
    common = ["--device", args.device, "--seed", args.seed, "--native-checkpoint", args.native_checkpoint,
              "--so3-cache", args.so3_cache]
    if args.data_root:
        common.extend(("--data-root", args.data_root))
    reports, previous = [], None
    for target in range(args.test_every, args.steps + 1, args.test_every):
        stage = out / f"step_{target:06d}"
        stage.mkdir(exist_ok=True)
        saved, step = best_checkpoint(stage, previous)
        if step > target:
            raise ValueError(f"Checkpoint step {step} exceeds milestone {target}")
        if step < target:
            attempt = stage / f"train-{len(list(stage.glob('train-*'))) + 1:02d}"
            write_json(out / "progress.json", dict(phase="train", target_step=target, updated_unix=time(),
                       training_log=str(attempt / "training.jsonl"), completed_tests=[r["checkpoint_step"] for r in reports]))
            print(f"Training through step {target}, output {attempt}", flush=True)
            command = ["train", "--data", train, "--out", attempt, "--steps", target,
                       "--checkpoint-every", args.checkpoint_every, "--batch-size", args.batch_size, "--lr", args.lr,
                       "--weight-decay", args.weight_decay, "--template-weight", args.template_weight, *common]
            if soft:
                command.extend(("--template-objective", args.template_objective))
            if saved is not None:
                command.extend(("--resume", saved))
            run_command(command, stage / "train.log")
            saved = attempt / "checkpoint.pt"
            if json.loads((attempt / "summary.json").read_text())["step"] != target:
                raise ValueError(f"Training did not reach requested step {target}")
        report_path = stage / "test.json"
        if not report_path.exists():
            write_json(out / "progress.json", dict(phase="test", target_step=target, checkpoint=str(saved),
                       updated_unix=time(), completed_tests=[r["checkpoint_step"] for r in reports]))
            print(f"Testing all 100 complexes at step {target} on {args.device}", flush=True)
            with tempfile.TemporaryDirectory(dir=stage, prefix=".evaluation-") as tmp:
                pending = Path(tmp) / "test.json"
                run_command(["test", "--data", test, "--out", pending, "--checkpoint", saved,
                             "--threshold", args.threshold, *common], stage / "test.log")
                os.replace(pending, report_path)
        report = json.loads(report_path.read_text())
        if (report["checkpoint_step"] != target or report["checkpoint_sha256"] != sha(saved)
                or report["requested_complexes"] != 100 or [x["id"] for x in report["complexes"]] != list(range(100))
                or any(m["complexes"] != 100 for m in report["bins"].values())):
            raise ValueError(f"Incomplete or inconsistent held-out evaluation at step {target}")
        reports.append(report)
        summarize(out, reports)
        previous = saved
        print(f"Step {target} decoded exact graphs out of 100: " +
              ", ".join(f"{name} {m['decoded_exact_graphs']}" for name, m in report["bins"].items()), flush=True)
    sampling = verify_sampling(train, out, args.steps, args.batch_size, args.seed)
    plot_test_history(out, reports)
    result = dict(phase="complete", step=args.steps, completed_tests=[r["checkpoint_step"] for r in reports],
                  checkpoint=str(previous), metrics=str(out / "metrics.csv"), plot=str(out / "test_history.png"),
                  device=args.device, **sampling)
    write_json(out / "progress.json", result)
    return result


def run_official(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(args)
