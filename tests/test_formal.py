import json
from pathlib import Path
import random
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from sigmadesign.joint.runtime import sha
from sigmadesign5.formal import run_official, verify_sampling


class FormalRecoveryTest(unittest.TestCase):
    def test_sampling_audit_follows_official_ids_across_the_epoch_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with sqlite3.connect(root / "official.sqlite") as db:
                db.execute("CREATE TABLE examples (id INTEGER PRIMARY KEY, ok INTEGER)")
                db.executemany("INSERT INTO examples VALUES (?,?)", ((0, 0), (1, 1), (2, 1), (3, 1)))
            samples = []
            for epoch in range(2):
                ids = [1, 2, 3]
                random.Random(7 + epoch).shuffle(ids)
                samples.extend(ids)
            attempt = root / "step_000002" / "train-01"
            attempt.mkdir(parents=True)
            (attempt / "training.jsonl").write_text("".join(json.dumps(dict(step=i+1, ids=samples[i*2:i*2+2])) + "\n"
                                                            for i in range(2)))
            result = verify_sampling(root, root, 2, 2, 7)
            self.assertEqual((result["unique_training_complexes_seen"], result["complete_epochs"]), (3, 1))

    def test_failed_test_resumes_at_the_same_checkpoint_before_more_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split, size in (("train", 100000), ("test", 100)):
                folder = root / split
                folder.mkdir()
                manifest = dict(official_split=split, attempted=size, split_sha256="split", release_key="release",
                                accepted=size, files={})
                (folder / "manifest.json").write_text(json.dumps(manifest))
            native = root / "native"
            native.touch()
            args = SimpleNamespace(out=root / "run", data=root, data_root=None, device="cpu", seed=7, steps=4,
                                   test_every=2, checkpoint_every=1, batch_size=2, lr=.0003, weight_decay=.0001,
                                   template_weight=1., native_checkpoint=native, so3_cache=root, threshold=.5)
            events = []
            def child(command, log):
                def arg(key):
                    return command[command.index(key) + 1]
                path = Path(arg("--out"))
                if command[0] == "train":
                    step = arg("--steps")
                    events.append(("train", step))
                    path.mkdir()
                    torch.save(dict(step=step), path / "checkpoint.pt")
                    (path / "summary.json").write_text(json.dumps(dict(step=step)))
                    return
                checkpoint = arg("--checkpoint")
                step = torch.load(checkpoint, weights_only=True)["step"]
                events.append(("test", step))
                if len(events) == 2:
                    raise RuntimeError("interrupted evaluation")
                report = dict(checkpoint_step=step, checkpoint_sha256=sha(checkpoint), requested_complexes=100,
                              complexes=[dict(id=i) for i in range(100)],
                              bins={k: dict(complexes=100, decoded_exact_graphs=0) for k in ("low", "medium", "high")})
                path.write_text(json.dumps(report))
            with (patch("sigmadesign5.formal.run_command", side_effect=child),
                  patch("sigmadesign5.formal.plot_test_history"), patch("sigmadesign5.formal.verify_sampling", return_value={})):
                with self.assertRaisesRegex(RuntimeError, "interrupted evaluation"):
                    run_official(args)
                self.assertEqual(run_official(args)["completed_tests"], [2, 4])
                run_official(args)
            self.assertEqual(events, [("train", 2), ("test", 2), ("test", 2), ("train", 4), ("test", 4)])
