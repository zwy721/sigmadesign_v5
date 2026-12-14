import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from sigmadesign5 import soft_labels as soft
from sigmadesign5.connection_data import Dataset, SCHEMA
from sigmadesign5.templates import BOND_NAMES


class SoftLabels(unittest.TestCase):
    def test_normalize_on_u_and_retain_low_probability_support(self):
        cost = torch.tensor([0., .2, 900.], dtype=torch.double)
        t = soft.SoftTarget(torch.tensor([True, False, True, True]), cost, .3)
        scores = torch.zeros(4, dtype=torch.double, requires_grad=True)
        loss = t.loss(scores)
        loss.backward()
        q = soft.distribution(cost, t.tau)
        self.assertEqual(t.mask.sum().item(), 3)
        self.assertAlmostEqual(loss.item(), np.log(4))
        self.assertAlmostEqual(scores.grad[1].item(), .25)
        self.assertTrue(torch.allclose(scores.grad[t.mask], .25 - q))
        self.assertGreater(q[1], 0)
        self.assertLess(t.loss(torch.tensor([1., -4., .4, -3.])).item(), loss.item())

    def test_single_equal_and_invalid(self):
        for n in [1, 3]:
            target = soft.SoftTarget(torch.ones(n, dtype=torch.bool), torch.ones(n), 1.)
            scores = torch.zeros(n, requires_grad=True)
            loss = target.loss(scores)
            self.assertAlmostEqual(loss.item(), np.log(n))
            loss.backward()
            self.assertLess(scores.grad.abs().max().item(), 1.e-8)
        for cost, tau in [([], 1.), ([float("nan")], 1.), ([1], 0.), ([1], float("inf"))]:
            with self.assertRaises(ValueError):
                soft.distribution(torch.tensor(cost), tau)

    def test_empty_support_and_index_guard(self):
        u = [[1, 7], [3, 7]]
        label = dict(bond=1, domain_bytes=soft.domain_bytes(u), support=bytes([0]),
                     cost=None, valid=False, reason="wrong_chemistry")
        self.assertIsNone(soft.unpack(label, u, 1.))
        with self.assertRaises(ValueError):
            soft.unpack(label, u[::-1], 1.)
        label.update(valid=True, cost=np.array([1.], dtype="<f8").tobytes())
        with self.assertRaises(ValueError):
            soft.unpack(label, u, 1.)

    def test_cache_generation_guard(self):
        config = dict(cost=soft.COST, method=soft.METHOD, scale=soft.SCALE, scope=["NoBond", "SINGLE"], tau_A=.31)
        self.assertNotEqual(soft.fingerprint(config), soft.fingerprint(dict(config, tau_A=.30)))
        with tempfile.TemporaryDirectory() as d:
            manifest = dict(schema=SCHEMA, storage="soft_sqlite", labels=config, bond_classes=BOND_NAMES)
            (Path(d) / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "legacy"):
                Dataset(d)
            manifest.update(schema=soft.SCHEMA, storage="official_sqlite", pocket_source="old",
                            fingerprint=soft.fingerprint(config), files={"bodies.pt":"", "official.sqlite":"", "old":""})
            (Path(d) / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Incompatible soft"):
                Dataset(d)
