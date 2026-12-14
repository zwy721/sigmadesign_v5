import unittest
from types import SimpleNamespace

import numpy as np
from rdkit import Chem
import torch

from sigmadesign5.decoding import select_links
from sigmadesign5.evaluation import Metrics, _single_reference, graph_recovered, precision_recall_curve
from sigmadesign5.objective import connection_loss
from sigmadesign5.pocket_repair import repair_carbonyl_contact
from sigmadesign5.templates import isolated_core, legal_options


class ConnectionTests(unittest.TestCase):
    def test_recover_only_an_inferred_carbonyl_contact(self):
        pdb = """ATOM   5299  C   GLY A 714      38.412  -3.398  -0.552  1.00 17.68         A C
ATOM   5300  O   GLY A 714      39.279  -2.773  -1.147  1.00 15.87         A O
ATOM   5338  CD1 ILE A 718      40.427  -1.568  -0.625  1.00 28.95         A C
"""
        raw = Chem.MolFromPDBBlock(pdb, sanitize=False, removeHs=False)
        self.assertIsNotNone(raw.GetBondBetweenAtoms(1, 2))
        fixed, serials = repair_carbonyl_contact(pdb)
        self.assertEqual(serials, (5300, 5338))
        self.assertIsNone(fixed.GetBondBetweenAtoms(1, 2))
        self.assertEqual(fixed.GetBondBetweenAtoms(0, 1).GetBondType(), Chem.BondType.DOUBLE)
        np.testing.assert_array_equal(raw.GetConformer().GetPositions(), fixed.GetConformer().GetPositions())
        with self.assertRaisesRegex(ValueError, "explicit connectivity"):
            repair_carbonyl_contact(pdb + "CONECT 5300 5338\n")
        with self.assertRaises(ValueError):
            repair_carbonyl_contact(pdb.replace(" CD1 ILE A 718", " CD1 GLY A 714"))

    def test_removed_neighbors_leave_same_isolated_chemistry(self):
        for smiles in ("CCO", "CCN", "C[C@@H](F)Cl"):
            mol = isolated_core(Chem.MolFromSmiles(smiles), [0, 1])
            self.assertEqual(Chem.MolToSmiles(mol), "CC")
            self.assertTrue(all(a.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()))

    def test_double_candidates_require_reciprocity_and_consistent_lengths(self):
        def body(codes, lengths):
            tips = torch.tensor([[length, 0, 0] for length in lengths])
            return dict(offsets=[0, len(codes)], site=torch.tensor([0]), q=torch.zeros(1, 3),
                        tip=tips, codes=torch.tensor(codes))
        a = body([[2, 10, 20]], [1.32])
        b = body([[2, 20, 10], [1, 20, 10], [2, 20, 11], [2, 20, 10]], [1.35, 1.35, 1.35, 1.8])
        self.assertEqual(legal_options(a, 0, b, 0).tolist(), [[0, 0, 2]])
        self.assertEqual(legal_options(b, 0, a, 0).tolist(), [[0, 0, 2]])

    def test_molecule_balancing_and_equivalent_joint_probability(self):
        layout = SimpleNamespace(ends=[(0, 0), (1, 0), (2, 0)], pairs=torch.tensor([[0, 1], [0, 2], [1, 2]]),
                                 allowed=torch.ones(3, 3, dtype=torch.bool), candidate_offsets=[0, 2, 4, 5],
                                 options=[torch.tensor([[0, 2, 2], [0, 3, 2], [1, 2, 2]])], tips=torch.zeros(5, 3))
        context = SimpleNamespace(obs=SimpleNamespace(layout=layout), z=torch.zeros(3, 1))
        p = torch.tensor([[.25, .25, .50], [.8, .1, .1], [.6, .2, .2]], requires_grad=True)
        u = torch.tensor([.2, .3, .5], requires_grad=True)
        def templates(c, edge, bond):
            self.assertEqual((edge, bond), (0, 2))
            return None, u.log()
        decoder = SimpleNamespace(predict_bonds=lambda c: p.log(), predict_templates=templates)
        target = {"bonds": [dict(ends=[[0, 0], [1, 0]], bond=2, equivalent=[[0, 0], [1, 0]])]}
        total, bond, template = connection_loss(decoder, [context], [target])
        expected = -.5 * (np.log(.50) + .5 * (np.log(.8) + np.log(.6)))
        self.assertAlmostEqual(float(bond.detach()), expected, places=6)
        self.assertAlmostEqual(float(template.detach()), -np.log(.7), places=6)
        total.backward()
        self.assertIsNotNone(p.grad)
        self.assertIsNotNone(u.grad)

    def test_one_automorphism_must_explain_all_edges(self):
        square = [[(sign * a + shift) % 4 for a in range(4)] for sign in (1, -1) for shift in range(4)]
        def body(key, perms):
            return dict(key=key, site=torch.arange(len(perms[0])), permutations=torch.tensor(perms))
        layout = SimpleNamespace(bodies=[body("ring", square), body("A", [[0]]), body("B", [[0]])],
                                 ends=[(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (2, 0)])
        truth = {(0, 4, 1), (1, 5, 2)}
        self.assertTrue(graph_recovered(layout, truth, {(1, 4, 1), (2, 5, 2)}))
        self.assertFalse(graph_recovered(layout, truth, {(0, 4, 1), (2, 5, 2)}))

    def test_decoding_uses_a_joint_binding_and_distinct_directions(self):
        layout = SimpleNamespace(bodies=[dict(patterns=[(0,), (1,)]), dict(patterns=[(0,)]), dict(patterns=[(0,)])],
                                 ends=[(0, 0), (1, 0), (2, 0)], pairs=torch.tensor([[0, 1], [0, 2]]),
                                 candidate_offsets=[0, 2, 3, 4])
        ctx = SimpleNamespace(obs=SimpleNamespace(layout=layout))
        decoder = SimpleNamespace(predict_bonds=lambda c: torch.tensor([[0., 4., -10.], [0., 3., -10.]]),
                                  predict_templates=lambda c, e, b: (torch.tensor([[0, 2]] if e == 0 else [[1, 3]]),
                                                                     torch.zeros(1)))
        self.assertEqual([link[0] for link in select_links(decoder, ctx, .5)], [0])
        layout.bodies[0]["patterns"] = [(0, 1)]
        self.assertEqual([link[0] for link in select_links(decoder, ctx, .5)], [0, 1])
        decoder.predict_templates = lambda c, e, b: (torch.tensor([[0, 2 + e]]), torch.zeros(1))
        self.assertEqual([link[0] for link in select_links(decoder, ctx, .5)], [0])

    def test_pr_curve_handles_ties_and_missing_positives(self):
        y = np.array([0, 1, 0, 1])
        auc, ap, threshold = precision_recall_curve(y, np.full(4, .5))
        self.assertEqual((auc, ap, threshold), (.75, .5, .5))
        self.assertEqual(precision_recall_curve(np.zeros(4), np.ones(4)), (None, None, None))

    def test_published_candidates_without_the_true_type_remain_positive(self):
        layout = SimpleNamespace(ends=[(0, 0), (1, 0)], pairs=torch.tensor([[0, 1]]),
                                 allowed=torch.tensor([[True, True, False]]), tips=torch.zeros(2, 3))
        ctx = SimpleNamespace(obs=SimpleNamespace(layout=layout), z=torch.zeros(2, 1))
        logits = torch.tensor([[0., 0., -torch.inf]], requires_grad=True)
        decoder = SimpleNamespace(predict_bonds=lambda _: logits)
        targets = dict(bonds=[dict(ends=[[0, 0], [1, 0]], bond=2, equivalent=[])], unreachable=[])
        loss, _, virtual = connection_loss(decoder, [ctx], [targets])
        loss.backward()
        self.assertAlmostEqual(float(loss.detach()), np.log(2), places=6)
        self.assertEqual(float(virtual), 0.)
        self.assertLess(float(logits.grad[0, 1]), 0.)

    def test_unavailable_complexes_stay_in_graph_and_edge_denominators(self):
        metrics = Metrics()
        metrics.without_candidates(3, input_available=False)
        metrics.without_candidates(0, input_available=True)
        metrics.without_candidates(None, input_available=False)
        report = metrics.report()
        self.assertEqual((report["complexes"], report["positives"], report["fn"]), (3, 3, 3))
        self.assertEqual(report["decoded_symmetry_graph_recovery"], 1/3)
        self.assertEqual(report["average_precision"], 0.)
        self.assertEqual(precision_recall_curve(np.array([1]), np.array([.9]), missed=1)[:2], (.5, .5))

    def test_single_projection_preserves_old_labels_and_types_of_rejected_references(self):
        row = dict(targets=dict(bonds=[dict(bond=1), dict(bond=2)], unreachable=[dict(bond="SINGLE")]))
        scoped = _single_reference(row, None)
        self.assertEqual(scoped["targets"]["bonds"], [dict(bond=1)])
        self.assertEqual(len(row["targets"]["bonds"]), 2)
        self.assertEqual(len(scoped["targets"]["unreachable"]), 1)
        rejected = dict(cut_bonds=3, cut_bond_types=["SINGLE", "DOUBLE", "SINGLE"])
        self.assertEqual(_single_reference(rejected, None)["cut_bonds"], 2)

    def test_separate_threshold_and_decoded_counts_and_ap(self):
        layout = SimpleNamespace(bodies=[dict(patterns=[(0,)]), dict(patterns=[(0,)]), dict(patterns=[(0,)])],
                                 ends=[(0, 0), (1, 0), (2, 0)], pairs=torch.tensor([[0, 1], [0, 2]]),
                                 candidate_offsets=[0, 1, 2, 3], allowed=torch.tensor([[True, True, False]] * 2),
                                 options=[torch.tensor([[0, 1, 1]]), torch.tensor([[0, 2, 1]])], tips=torch.zeros(3, 3))
        context = SimpleNamespace(obs=SimpleNamespace(layout=layout))
        decoder = SimpleNamespace(predict_bonds=lambda c: torch.tensor([[0., 4.], [0., 3.]]),
                                  predict_templates=lambda c, e, b: (layout.options[e][:, :2], torch.zeros(1)))
        target = dict(bonds=[dict(ends=[[0, 0], [1, 0]], bond=1, equivalent=[[0, 0]])], unreachable=[])
        m = Metrics(single_only=True)
        m.add(decoder, context, target, .5)
        m.without_candidates(1, input_available=False)
        report = m.report()
        self.assertEqual((report["raw_threshold"]["fp"], report["decoded"]["fp"]), (1, 0))
        self.assertEqual((report["decoded"]["recall"], report["decoded"]["candidate_recall"]), (.5, 1.))
        self.assertEqual((report["average_precision"], report["candidate_average_precision"]), (.5, 1.))
        self.assertEqual(report["conditional_template_accuracy"], 1.)
        self.assertIsNone(Metrics(single_only=True).report()["decoded"]["precision"])


if __name__ == "__main__":
    unittest.main()
