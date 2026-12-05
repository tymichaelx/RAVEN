"""Shared pieces for the hypothesis analyses (evaluation/h1h2.py, evaluation/h3.py).

Predictions become arrays (rows = test sentences, columns = the 40 in-scope techniques), so a
metric can be recomputed under any sentence weighting. The weighting is how the cluster
bootstrap works: resample the test reports with replacement, and give each sentence the number
of times its report was drawn. Sentences of one report are not independent, so reports, not
sentences, are the unit that is resampled.
"""
import numpy as np


class Split:
    """Gold labels of a split as arrays. `group`: the column indices a metric is computed over."""

    def __init__(self, gold, labels, group):
        self.keys = sorted(gold)
        self.labels = labels
        col = {t: j for j, t in enumerate(labels)}
        self.group = np.array([col[t] for t in group])
        self.docs = sorted({d for d, _ in self.keys})
        doc_index = {d: i for i, d in enumerate(self.docs)}
        self.sent_doc = np.array([doc_index[d] for d, _ in self.keys])
        self.G = np.zeros((len(self.keys), len(labels)), dtype=bool)
        for i, key in enumerate(self.keys):
            for t in gold[key]:
                if t in col:
                    self.G[i, col[t]] = True


class Scored:
    """One predictions file as arrays: final predictions P, scores S (-inf = unscored), ranks."""

    def __init__(self, split, preds):
        n, m = len(split.keys), len(split.labels)
        self.P = np.zeros((n, m), dtype=bool)
        self.S = np.full((n, m), -np.inf)
        col = {t: j for j, t in enumerate(split.labels)}
        for i, key in enumerate(split.keys):
            p = preds[key]
            for t in p["predicted"]:
                if t in col:
                    self.P[i, col[t]] = True
            for t, s in (p["scores"] or {}).items():
                if t in col:
                    self.S[i, col[t]] = s
        self.rank = ranks(self.S)

    @classmethod
    def from_arrays(cls, P, S):
        obj = cls.__new__(cls)
        obj.P, obj.S, obj.rank = P, S, ranks(S)
        return obj


def ranks(S):
    """0-based rank of each technique per sentence, best first; ties broken by column (= technique id,
    as evaluate.recall_at_k does). Unscored techniques (-inf) get rank m: never in any top k."""
    order = np.lexsort((np.broadcast_to(np.arange(S.shape[1]), S.shape), -S), axis=1)
    rank = np.empty_like(order)
    rank[np.arange(S.shape[0])[:, None], order] = np.arange(S.shape[1])
    rank[~np.isfinite(S)] = S.shape[1]
    return rank


def weighted_ap(y, s, w):
    """Average precision (as sklearn's average_precision_score) with sample weights; tied scores
    share one threshold."""
    keep = w > 0
    y, s, w = y[keep], s[keep], w[keep]
    if not (w * y).sum():
        return 0.0
    order = np.argsort(-s, kind="stable")
    y, s, w = y[order], s[order], w[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last index of each distinct score
    tp = np.cumsum(w * y)[last]
    fp = np.cumsum(w * (1 - y))[last]
    precision = tp / (tp + fp)
    recall_step = np.diff(np.r_[0.0, tp]) / tp[-1]
    return float((recall_step * precision).sum())


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def prf_counts(P, G, w):
    """Micro and macro precision, recall, F1 of prediction matrix P against G, rows weighted by w."""
    wc = w[:, None]
    tp, fp, fn = (wc * (P & G)).sum(0), (wc * (P & ~G)).sum(0), (wc * (~P & G)).sum(0)

    def prf(tp, fp, fn):
        p, r = ratio(tp, tp + fp), ratio(tp, tp + fn)
        return p, r, ratio(2 * p * r, p + r)

    mp, mr, mf = prf(np.array(tp.sum()), np.array(fp.sum()), np.array(fn.sum()))
    cp, cr, cf = prf(tp, fp, fn)
    return {"micro_precision": float(mp), "micro_recall": float(mr), "micro_f1": float(mf),
            "macro_precision": float(cp.mean()), "macro_recall": float(cr.mean()), "macro_f1": float(cf.mean())}


def f1_from_counts(tp, fp, fn):
    p, r = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return ratio(2 * p * r, p + r)


def resample_weights(split, rng):
    """Sentence weights for one bootstrap resample of the split's reports."""
    n = len(split.docs)
    doc_w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    return doc_w[split.sent_doc]


def one_sided(diff):
    """Summary of bootstrap draws of a difference whose claimed sign is positive."""
    diff = np.asarray(diff)
    return {"mean_diff": float(diff.mean()),
            "ci95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))],
            "p_one_sided": float(((diff <= 0).sum() + 1) / (len(diff) + 1))}
