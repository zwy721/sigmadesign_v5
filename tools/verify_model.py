"""Verify the archived v5 Python sources, optionally replay two sealed decoder inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("2026-12/13/connection_autonomous_overnight")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {path}")


def verify_sources():
    code = read(ROOT / ARCHIVE / "SOURCE.json")["config"]["code"]
    expected = {name: value for name, value in code.items()
                if name.startswith("sigmadesign5/") and name.endswith(".py")}
    local = {p.relative_to(ROOT).as_posix() for p in (ROOT / "sigmadesign5").rglob("*.py")}
    if not expected or local != set(expected):
        raise ValueError(f"Module list differs from archive: {local.symmetric_difference(expected)}")
    for name, digest in expected.items():
        check(ROOT / name, digest)
    print(f"Verified {len(expected)} model source files against {ARCHIVE}/SOURCE.json")


def replay(project):
    from types import SimpleNamespace
    import torch
    sys.path.insert(0, str(ROOT))
    from sigmadesign5.connection_data import Dataset
    from sigmadesign5.connection_input import Layouts, Observation
    from sigmadesign5.net.connection_decoder import ConnectionDecoder

    torch.set_num_threads(1)
    experiments = project / "experiments"
    runs = experiments / ARCHIVE / "runs"
    ckpt = experiments / ARCHIVE.parent / "shared_connector_joint/runs/step_000000/checkpoint.pt"
    check(ckpt, read(ROOT / ARCHIVE / "FINAL_SELECTION.json")["sha256"])

    def load(p):
        return torch.load(p, map_location="cpu", weights_only=True)

    dataset = Dataset(experiments / "2026-12/12/library_label_fix/runs/data/train")
    inputs = json.loads(dataset.db.execute(
        "SELECT json_extract(record,'$.inputs') FROM examples WHERE id=?", (80939,)).fetchone()[0])
    pocket, _ = dataset.pocket(inputs)
    layout = Layouts(dataset.bodies).get(tuple(f["body"] for f in inputs["fragments"]))
    tag = "calibration_check_80939_low"
    with torch.inference_mode():
        for seed in ("920001", "920002"):
            seal = read(runs / "eval" / seed / "base/sealed.json")
            directory = runs / "inputs" / seed
            check(directory / "index.json", seal["inputs"])
            check(directory / (tag + ".pt"), read(directory / "index.json")[tag]["file"])
            score_file = runs / "scores" / seed / "base.pt"
            check(score_file, seal["scores"])
            expected = load(score_file)[tag]
            x = load(directory / (tag + ".pt"))
            torch.testing.assert_close(pocket.xyz, x["pocket"], rtol=0, atol=0)
            obs = Observation(layout, SimpleNamespace(x=pocket.graph["x"]),
                              x["core"], x["tips"], x["pocket"], x["time"])
            decoder = ConnectionDecoder(x["h"].shape[-1]).eval()
            decoder.load_state_dict(load(ckpt)["decoder"], strict=True)
            context, = decoder([obs], [x["h"]])
            logits = decoder.predict_bonds(context)
            if not torch.isneginf(logits[:, 2:]).all():
                raise ValueError("Unexpected bond class enabled")
            templates = []
            for i, options in enumerate(layout.options):
                ids, scores = decoder.predict_templates(context, i, 1)
                torch.testing.assert_close(ids, options[:, :2], rtol=0, atol=0)
                templates.append(scores)
            for key, value in (("bond", logits[:, :2]), ("templates", torch.cat(templates))):
                ref = expected[key]
                torch.testing.assert_close(value, ref, atol=1e-4, rtol=0)
                error = (value - ref).abs().max().item()
                print(f"{tag} {seed} {key} shape={list(value.shape)} max_abs_error={error:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, help="Original v5 project with local run artifacts")
    args = parser.parse_args()
    verify_sources()
    if args.experiment_root:
        replay(args.experiment_root.resolve())
