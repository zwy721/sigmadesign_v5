"""Validation of bond and template predictions at stratified noise levels."""

import networkx as nx
import numpy as np
import torch

from sigmadesign.joint.runtime import seed_all
from .connection_input import build_connection_inputs, supervision
from .decoding import bond_decision, select_links
from .soft_labels import SoftTarget, METHOD


def _site_graph(layout, edges):
    graph = nx.Graph()
    for f, body in enumerate(layout.bodies):
        graph.add_node((f,), label=("fragment", body["key"]))
    for site_a, site_b, bond in edges:
        ends = []
        for site in (site_a, site_b):
            f, local_site = layout.ends[site]
            body = layout.bodies[f]
            atom = int(body["site"][local_site])
            vertex = (f, atom)
            orbit = int(body["permutations"][:, atom].min())
            graph.add_node(vertex, label=("site", body["key"], orbit))
            graph.add_edge((f,), vertex, kind=0)
            ends.append(vertex)
        graph.add_edge(*ends, kind=bond)
    return graph


def graph_recovered(layout, truth, prediction):
    """One consistent chemical automorphism per fragment, including identical-fragment exchanges."""
    if truth == prediction:
        return True
    if len(truth) != len(prediction):
        return False
    observed, proposed = (_site_graph(layout, rows) for rows in (truth, prediction))
    matcher = nx.isomorphism.GraphMatcher(observed, proposed,
                                         node_match=lambda a, b: a["label"] == b["label"],
                                         edge_match=lambda a, b: a["kind"] == b["kind"])
    for mapping in matcher.isomorphisms_iter():
        consistent = True
        for f, body in enumerate(layout.bodies):
            atoms = [node[1] for node in observed if len(node) == 2 and node[0] == f]
            if atoms:
                dest = [mapping[f, a][1] for a in atoms]
                if not (body["permutations"][:, atoms] == torch.tensor(dest)).all(1).any():
                    consistent = False
                    break
        if consistent:
            return True
    return False


def precision_recall_curve(labels, scores, missed=0):
    """Group tied scores before integrating. AP is the step integral, AUC uses trapezoids."""
    order = np.argsort(-scores, kind="stable")
    y, score = labels[order], scores[order]
    if not len(y) or not y.any():
        return (0., 0., None) if missed else (None, None, None)
    last = np.r_[np.nonzero(np.diff(score))[0], len(score)-1]
    tp = np.cumsum(y)[last]
    precision, recall = tp / (1 + last), tp / (y.sum() + missed)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    p, r = np.r_[1., precision], np.r_[0., recall]
    ap = np.sum(np.diff(r) * p[1:])
    return float(np.trapezoid(p, r)), float(ap), float(score[last[np.argmax(f1)]])


class Metrics:
    def __init__(self, *, single_only=False):
        self.single_only = single_only
        self.y, self.scores = [], []
        self.soft_ce = []
        self.soft = False
        self.graphs = self.exact = self.positive = self.types = 0
        self.decoded_exact = self.detected_correct_type = 0
        self.templates = self.ambiguous = self.ambiguous_correct = 0
        self.scorable_templates = self.missed = 0
        self.tp = self.fp = self.fn = 0
        self.decoded_tp = self.decoded_fp = 0

    def add(self, decoder, context, targets, threshold):
        layout = context.obs.layout
        labels, equivalent = supervision(layout, targets)
        logits = decoder.predict_bonds(context)
        enabled = layout.allowed[:, 1] if self.single_only else torch.ones_like(labels, dtype=torch.bool)
        score, bond = bond_decision(logits[:, :2] if self.single_only else logits)
        score = score.masked_fill(~enabled.to(score.device), -1.)
        pred = torch.where(score.cpu() >= threshold, bond.cpu(), 0)
        positive = labels > 0
        self.y.extend(positive[enabled].tolist())
        self.scores.extend(score.cpu()[enabled].tolist())
        self.tp += int(((pred > 0) & positive).sum())
        self.fp += int(((pred > 0) & ~positive).sum())
        self.fn += int(((pred == 0) & positive & enabled).sum())
        self.types += int(((bond.cpu() == labels) & positive & enabled).sum())
        self.detected_correct_type += int(((pred == labels) & positive).sum())
        self.positive += int((positive & enabled).sum())
        self.soft |= targets.get("method") == METHOD
        self.scorable_templates += len(equivalent)
        outside = sum("ends" not in row for row in targets.get("unreachable", ()))
        missed = outside + int((positive & ~enabled).sum())
        self.miss_bonds(missed)
        for edge, mask in equivalent.items():
            _, u = decoder.predict_templates(context, edge, int(labels[edge]))
            if isinstance(mask, SoftTarget):
                self.soft_ce.append(float(mask.loss(u)))
                self.ambiguous += int(len(mask.mask) > 1)
                continue
            correct = int(mask[int(u.argmax())])
            self.templates += correct
            if len(mask) > 1:
                self.ambiguous += 1
                self.ambiguous_correct += correct
        def edges(classes):
            return {(*layout.pairs[e].tolist(), int(classes[e])) for e in classes.nonzero().flatten().tolist()}
        truth = edges(labels)
        exact = not missed and graph_recovered(layout, truth, edges(pred))
        self.exact += exact
        selected = select_links(decoder, context, threshold, (score, bond))
        decoded = {(*layout.pairs[e].tolist(), k) for e, k, *_ in selected}
        decoded_tp = sum(int(positive[e]) for e, *_ in selected)
        decoded_fp = len(selected) - decoded_tp
        self.decoded_tp += decoded_tp
        self.decoded_fp += decoded_fp
        decoded_exact = not missed and graph_recovered(layout, truth, decoded)
        self.decoded_exact += decoded_exact
        self.graphs += 1
        n_true = int(positive.sum()) + outside
        return dict(true_edges=n_true, candidate_pairs=int(enabled.sum()), covered_positives=int((positive & enabled).sum()),
                    tp=int(((pred > 0) & positive).sum()), fp=int(((pred > 0) & ~positive).sum()),
                    fn=int(((pred == 0) & positive).sum()) + outside, exact=exact, decoded_exact=decoded_exact,
                    decoded_tp=decoded_tp, decoded_fp=decoded_fp, decoded_fn=n_true-decoded_tp)

    def miss_bonds(self, n):
        self.missed += n
        self.positive += n
        self.fn += n

    def without_candidates(self, cut_bonds, *, input_available):
        self.graphs += 1
        exact = input_available and cut_bonds == 0
        self.exact += exact
        self.decoded_exact += exact
        self.miss_bonds(cut_bonds or 0)
        return dict(true_edges=cut_bonds, candidate_pairs=0, covered_positives=0, tp=0, fp=0, fn=cut_bonds,
                    decoded_tp=0, decoded_fp=0, decoded_fn=cut_bonds,
                    exact=exact, decoded_exact=exact)

    def report(self):
        y, scores = np.asarray(self.y), np.asarray(self.scores)
        auc, ap, _ = precision_recall_curve(y, scores, self.missed)
        candidate_auc, candidate_ap, _ = precision_recall_curve(y, scores)
        covered = self.positive - self.missed
        def counts(tp, fp):
            return dict(tp=tp, fp=fp, fn=self.positive-tp, precision=tp / (tp+fp) if tp+fp else None,
                        recall=tp / self.positive if self.positive else None, candidate_recall=tp / covered if covered else None)
        raw, decoded = counts(self.tp, self.fp), counts(self.decoded_tp, self.decoded_fp)
        return dict(complexes=self.graphs, candidate_pairs=len(self.y), positives=self.positive, tp=self.tp,
                    fp=self.fp, fn=self.fn, precision=raw["precision"], recall=raw["recall"],
                    raw_threshold=raw, decoded=decoded, covered_positives=covered,
                    candidate_average_precision=candidate_ap, candidate_pr_auc=candidate_auc,
                    pr_auc=auc, average_precision=ap,
                    positive_bond_type_accuracy=self.types / self.positive if self.positive else None,
                    typed_recall=self.detected_correct_type / self.positive if self.positive else None,
                    template_accuracy=self.templates / self.positive if self.positive and not self.soft else None,
                    **({"template_soft_ce": float(np.mean(self.soft_ce)) if self.soft_ce else None} if self.soft else {}),
                    conditional_template_accuracy=self.templates / self.scorable_templates if self.scorable_templates and not self.soft else None,
                    true_edges_outside_candidates=self.missed, scorable_template_edges=self.scorable_templates,
                    multiple_template_edges=self.ambiguous,
                    multiple_template_accuracy=self.ambiguous_correct / self.ambiguous if self.ambiguous and not self.soft else None,
                    exact_graphs=self.exact, symmetry_graph_recovery=self.exact / self.graphs if self.graphs else None,
                    decoded_exact_graphs=self.decoded_exact,
                    decoded_symmetry_graph_recovery=self.decoded_exact / self.graphs if self.graphs else None)


NOISE_LEVELS = (("low", .01, 1/3), ("medium", 1/3, 2/3), ("high", 2/3, 1.))


@torch.no_grad()
def validate(dataset, indices, encoder, decoder, layouts, *, batch_size, seed, threshold):
    if not indices:
        raise ValueError("No validation complexes in this split")
    decoder.eval()
    report, ys, scores = {}, [], []
    for level, (name, low, high) in enumerate(NOISE_LEVELS):
        metrics = Metrics()
        seed_all(seed + 1009 * level)
        times = low + (high - low) * torch.rand(len(indices))
        for start in range(0, len(indices), batch_size):
            rows = [dataset[k] for k in indices[start:start + batch_size]]
            observations = build_connection_inputs([r["inputs"] for r in rows], dataset, layouts, encoder.native.diffuser,
                                                   times[start:start + len(rows)])
            for c, row in zip(decoder(observations, encoder(observations)), rows, strict=True):
                metrics.add(decoder, c, row["targets"], threshold)
        report[name] = dict(t_range=[low, high], **metrics.report())
        ys.extend(metrics.y)
        scores.extend(metrics.scores)
    _, _, suggested = precision_recall_curve(np.asarray(ys), np.asarray(scores))
    return dict(threshold=threshold, validation_f1_threshold=suggested, seed=seed, bins=report)


def _single_reference(row, dataset):
    if "targets" in row:
        targets = row["targets"]
        if targets.get("method") == METHOD:
            return row
        return dict(row, targets=dict(bonds=[b for b in targets["bonds"] if b["bond"] == 1],
                    unreachable=[b for b in targets["unreachable"] if b["bond"] == "SINGLE"]))
    types = row.get("cut_bond_types")
    if types is None and row.get("cut_bonds"):
        # Re-read the release partition only for older rejected rows with an untyped total.
        from sigmadesign.joint.release_graphs import read_observation
        from sigmadesign.joint.release_templates import load
        from sigmadesign.joint.runtime import paths
        library = load(paths()["library"])
        if library.release_manifest["release_key"] != dataset.manifest["release_key"]:
            raise ValueError("Cannot recover historical cut types from a different release")
        source = read_observation(library, dataset.root / row["ligand"])
        types = [b[2] for b in source.rep.bonds if b[-1]]
    if types is not None and len(types) != row["cut_bonds"]:
        raise ValueError("Reference cut count and typed partition disagree")
    return dict(row, cut_bonds=types.count("SINGLE")) if types is not None else row


@torch.no_grad()
def test_official(dataset, encoder, decoder, layouts, *, seed, threshold, single_only=False):
    if dataset.manifest.get("official_split") != "test" or dataset.manifest["attempted"] != 100:
        raise ValueError("Official evaluation requires the complete named 100-complex test split")
    decoder.eval()
    single_only = single_only or dataset.soft
    supported = set(dataset.splits["test"])
    rows = [dataset[i] for i in range(100)]
    if single_only:
        rows = [_single_reference(row, dataset) for row in rows]
    complexes, reports = [], {}
    for row in rows:
        i = row["id"]
        if i in supported:
            fragments = len(row["inputs"]["fragments"])
            ligand = row["source"]["ligand"]
            pocket = row["inputs"]["pocket"]
            ncuts = len(row["targets"]["bonds"]) + len(row["targets"]["unreachable"])
        else:
            fragments, ncuts = row.get("fragments"), row.get("cut_bonds")
            pocket, ligand = row["pocket"], row["ligand"]
        complexes.append(dict(id=i, pocket=pocket, ligand=ligand, supported=i in supported,
                              fragments=fragments, true_edges=ncuts, reason=row.get("reason"), bins={}))
    for level, (name, low, high) in enumerate(NOISE_LEVELS):
        metrics = Metrics(single_only=single_only)
        for row, entry in zip(rows, complexes, strict=True):
            i = row["id"]
            # Each named test example has identical noise at every checkpoint, independent of coverage.
            seed_all(seed + 1009 * level + 10007 * i)
            t = low + (high-low) * torch.rand(1)
            if i in supported:
                inputs = row["inputs"]
                layout = layouts.get(tuple(f["body"] for f in inputs["fragments"]))
            if i in supported and len(layout.pairs):
                obs = build_connection_inputs([inputs], dataset, layouts, encoder.native.diffuser, t)
                context, = decoder(obs, encoder(obs))
                result = metrics.add(decoder, context, row["targets"], threshold)
            else:
                result = metrics.without_candidates(entry["true_edges"], input_available=i in supported)
            entry["bins"][name] = dict(t=float(t.item()), **result)
        nontrivial = [entry["bins"][name] for entry in complexes if (entry["true_edges"] or 0) > 0]
        exact_nontrivial = sum(result["decoded_exact"] for result in nontrivial)
        reports[name] = dict(t_range=[low, high], **metrics.report(), complexes_with_true_edges=len(nontrivial),
                             decoded_exact_nontrivial_graphs=exact_nontrivial,
                             nontrivial_decoded_recovery=exact_nontrivial / len(nontrivial) if nontrivial else None)
    return dict(threshold=threshold, seed=seed, official_split_sha256=dataset.manifest["split_sha256"],
                reference_scope="single_only" if single_only else "all_cuts",
                edge_metric_scope="micro, raw threshold unless explicitly decoded; average_precision uses all reference cuts",
                requested_complexes=len(rows), supported_complexes=len(supported),
                complexes_with_candidates=sum(row["bins"]["low"]["candidate_pairs"] > 0 for row in complexes),
                single_fragment_complexes=sum(row["fragments"] == 1 for row in complexes),
                unknown_reference_complexes=sum(row["true_edges"] is None for row in complexes),
                bins=reports, complexes=complexes)
