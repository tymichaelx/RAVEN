"""Hypothesis 3: on techniques withheld from training, do the systems beat random ranking?

Proposal: "For techniques withheld entirely from training, both systems score significantly
above a random-ranking baseline, using only the techniques' ATT&CK descriptions." It also
expects them to score clearly below the same techniques when trained on, and transfer to be
better for techniques whose descriptions share concrete vocabulary with report text.

Everything here is scored on the 10 withheld techniques of the test split (data/holdout.json):

  withheld   runs/withheld/<model>/seed*/test.jsonl   trained without the 10 (the H3 condition)
  trained    runs/full/<model>/seed*/test.jsonl       the same 10, trained on (the ceiling)
  llm        runs/llm/<model>/test.jsonl              never trained at all (reference, if present)

Metrics on the withheld group: recall@1/3/5/10 (rank of each gold withheld technique among all
40; random = k/40), average precision, and sentence-level micro and macro F1 of the final
predictions.

Significance: a cluster bootstrap over test reports (sentences of one report are not
independent). Each resample draws the 22 reports with replacement; in that resample every
system is scored (metrics averaged over its seeds) and so is a fresh random ranking (top 5
predicted, like `make random-baseline`). One-sided p-values:
  above random:      share of resamples where system - random <= 0
  below trained-on:  share of resamples where trained - withheld <= 0
Seed spread is reported separately; the test treats the seed mean as the system's score.

Usage:
  python -m evaluation.h3 [--boot 2000] [--out evaluation/results/h3.json]
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from evaluation.evaluate import in_scope_labels, load_gold, load_predictions
from src.holdout import load_hidden

RUNS = Path("runs")
MODELS = {"retriever": "single-stage (retriever)", "verifier": "two-stage (retriever + verifier)"}
KS = (1, 3, 5, 10)
RANDOM_K = 5
METRICS = [f"recall@{k}" for k in KS] + ["average_precision", "micro_f1", "macro_f1"]
LEXICAL = Path("eda_results/lexical_overlap_pairs.csv")


# ---------------------------------------------------------------- data as arrays

class Split:
    """Gold labels of the test split as arrays. Rows are sentences, columns the 40 in-scope labels."""

    def __init__(self, gold, labels, group):
        self.keys = sorted(gold)
        self.labels = labels
        col = {t: j for j, t in enumerate(labels)}
        self.group = np.array([col[t] for t in group])
        docs = sorted({d for d, _ in self.keys})
        self.docs = docs
        doc_index = {d: i for i, d in enumerate(docs)}
        self.sent_doc = np.array([doc_index[d] for d, _ in self.keys])
        self.G = np.zeros((len(self.keys), len(labels)), dtype=bool)
        for i, key in enumerate(self.keys):
            for t in gold[key]:
                if t in col:
                    self.G[i, col[t]] = True


class Scored:
    """One predictions file as arrays: final predictions P and ranks of every technique."""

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


def ranks(S):
    """0-based rank of each technique per sentence, best first; ties broken by column (= technique id,
    as evaluate.recall_at_k does). Unscored techniques (-inf) get rank m: never in any top k."""
    order = np.lexsort((np.broadcast_to(np.arange(S.shape[1]), S.shape), -S), axis=1)
    rank = np.empty_like(order)
    rank[np.arange(S.shape[0])[:, None], order] = np.arange(S.shape[1])
    rank[~np.isfinite(S)] = S.shape[1]
    return rank


def random_scored(split, rng):
    """A random ranking per sentence with the top RANDOM_K predicted: the chance baseline."""
    S = rng.random((len(split.keys), len(split.labels)))
    r = Scored.__new__(Scored)
    r.S, r.rank = S, ranks(S)
    r.P = r.rank < RANDOM_K
    return r


# ---------------------------------------------------------------- weighted metrics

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


def f1_from_counts(tp, fp, fn):
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)


def metrics(split, scored, w):
    """Every H3 metric for one system on the withheld group, sentences weighted by w."""
    g = split.group
    G, P, R, S = split.G[:, g], scored.P[:, g], scored.rank[:, g], scored.S[:, g]
    wc = w[:, None]
    gold_w = (wc * G).sum()
    out = {f"recall@{k}": float((wc * (G & (R < k))).sum() / gold_w) if gold_w else 0.0 for k in KS}
    finite = S[np.isfinite(S)]
    lowest = (finite.min() if finite.size else 0.0) - 1
    out["average_precision"] = weighted_ap(G.ravel().astype(float), np.where(np.isfinite(S), S, lowest).ravel(),
                                           np.repeat(w, len(g)))
    tp = (wc * (P & G)).sum(0)
    fp = (wc * (P & ~G)).sum(0)
    fn = (wc * (~P & G)).sum(0)
    out["micro_f1"] = float(f1_from_counts(np.array([tp.sum()]), np.array([fp.sum()]), np.array([fn.sum()]))[0])
    out["macro_f1"] = float(f1_from_counts(tp, fp, fn).mean())
    return out


def mean_over(systems, split, w):
    """Metric dict averaged over a system's seeds."""
    per_seed = [metrics(split, s, w) for s in systems]
    return {m: float(np.mean([p[m] for p in per_seed])) for m in METRICS}


# ---------------------------------------------------------------- per technique and vocabulary

def per_technique(split, systems):
    """{technique: {condition: {recall@5, f1}}} averaged over seeds, unweighted."""
    out = {}
    for j in split.group:
        t = split.labels[j]
        G = split.G[:, j]
        row = {"test_sentences": int(G.sum())}
        for name, runs in systems.items():
            r5 = [float((s.rank[G, j] < 5).mean()) if G.any() else 0.0 for s in runs]
            f1 = [float(f1_from_counts(np.array([(s.P[:, j] & G).sum()], float),
                                       np.array([(s.P[:, j] & ~G).sum()], float),
                                       np.array([(~s.P[:, j] & G).sum()], float))[0]) for s in runs]
            row[name] = {"recall@5": float(np.mean(r5)), "f1": float(np.mean(f1))}
        out[t] = row
    return out


def lexical_overlap(group):
    """Median Jaccard between a technique's training sentences and its description (from `make eda`)."""
    if not LEXICAL.exists():
        return {}
    values = {}
    with open(LEXICAL) as f:
        for r in csv.DictReader(f):
            if r["technique"] in group:
                values.setdefault(r["technique"], []).append(float(r["jaccard_gold"]))
    return {t: median(v) for t, v in values.items()}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 else float("nan")


# ---------------------------------------------------------------- main

def load_runs(split, pattern):
    paths = sorted(RUNS.glob(pattern))
    return paths, [Scored(split, load_predictions(p)) for p in paths]


def bootstrap(split, systems, comparisons, boot, seed):
    """Per resample: each system's seed-mean metrics and a fresh random ranking's metrics."""
    rng = np.random.default_rng(seed)
    n_docs = len(split.docs)
    draws = {name: {m: [] for m in METRICS} for name in [*systems, "random"]}
    for _ in range(boot):
        doc_w = np.bincount(rng.integers(0, n_docs, n_docs), minlength=n_docs).astype(float)
        w = doc_w[split.sent_doc]
        for name, runs in systems.items():
            for m, v in mean_over(runs, split, w).items():
                draws[name][m].append(v)
        for m, v in metrics(split, random_scored(split, rng), w).items():
            draws["random"][m].append(v)
    draws = {name: {m: np.array(v) for m, v in d.items()} for name, d in draws.items()}

    tests = {}
    for label, (a, b) in comparisons.items():
        tests[label] = {}
        for m in METRICS:
            diff = draws[a][m] - draws[b][m]
            tests[label][m] = {"mean_diff": float(diff.mean()),
                               "ci95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))],
                               "p_one_sided": float(((diff <= 0).sum() + 1) / (len(diff) + 1))}
    return tests


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples of test reports")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("evaluation/results/h3.json"))
    args = ap.parse_args()

    labels, hidden = in_scope_labels(), load_hidden()
    group = sorted(set(labels) & hidden)
    split = Split(load_gold("test"), labels, group)

    systems, sources, comparisons = {}, {}, {}
    for model in MODELS:
        for cond, run in (("withheld", "withheld"), ("trained", "full")):
            paths, scored = load_runs(split, f"{run}/{model}/seed*/test.jsonl")
            if scored:
                systems[f"{model}_{cond}"], sources[f"{model}_{cond}"] = scored, [str(p) for p in paths]
        if f"{model}_withheld" not in systems:
            raise SystemExit(f"no runs/withheld/{model}/seed*/test.jsonl: train the withheld run first")
        comparisons[f"{model}: withheld > random"] = (f"{model}_withheld", "random")
        if f"{model}_trained" in systems:
            comparisons[f"{model}: trained > withheld"] = (f"{model}_trained", f"{model}_withheld")
    paths, scored = load_runs(split, "llm/*/test.jsonl")
    if scored:
        systems["llm"], sources["llm"] = scored, [str(p) for p in paths]
        comparisons["llm: > random"] = ("llm", "random")

    ones = np.ones(len(split.keys))
    rng = np.random.default_rng(args.seed)
    random_points = [metrics(split, random_scored(split, rng), ones) for _ in range(200)]
    point = {"random": {m: {"mean": float(np.mean([r[m] for r in random_points])),
                            "std": float(np.std([r[m] for r in random_points]))} for m in METRICS}}
    for name, runs in systems.items():
        per_seed = [metrics(split, s, ones) for s in runs]
        point[name] = {m: {"mean": float(np.mean([p[m] for p in per_seed])),
                           "std": float(np.std([p[m] for p in per_seed])),
                           "per_seed": [p[m] for p in per_seed]} for m in METRICS}

    print(f"H3 on {len(group)} withheld techniques | {int(split.G[:, split.group].sum())} gold test pairs | "
          f"{len(split.docs)} test reports | {args.boot} bootstrap resamples")
    tests = bootstrap(split, systems, comparisons, args.boot, args.seed)

    names = ["random", *systems]
    print(f"\n{'mean (std over seeds)':<22}" + "".join(f"{n:>22}" for n in names))
    for m in METRICS:
        print(f"{m:<22}" + "".join(f"{point[n][m]['mean']:>14.3f} ({point[n][m]['std']:.3f})" for n in names))
    for label, t in tests.items():
        print(f"\n{label}")
        for m in METRICS:
            r = t[m]
            print(f"  {m:<20} diff {r['mean_diff']:+.3f}  95% CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
                  f"  p = {r['p_one_sided']:.4f}")

    techniques = per_technique(split, systems)
    overlap = lexical_overlap(group)
    vocabulary = {}
    if overlap:
        ids = [t for t in group if t in overlap]
        for name in systems:
            if name.endswith("_withheld"):
                vocabulary[name] = spearman([overlap[t] for t in ids], [techniques[t][name]["recall@5"] for t in ids])
        print(f"\nPer withheld technique (seed mean)  median Jaccard = sentence/description word overlap")
        cols = [n for n in systems if n != "llm"]
        print(f"  {'id':<7}{'test':>5}{'jaccard':>9}" + "".join(f"{n + ' R@5':>24}" for n in cols))
        for t in sorted(group, key=lambda t: -overlap.get(t, 0)):
            print(f"  {t:<7}{techniques[t]['test_sentences']:>5}{overlap.get(t, float('nan')):>9.3f}"
                  + "".join(f"{techniques[t][n]['recall@5']:>24.3f}" for n in cols))
        for name, rho in vocabulary.items():
            print(f"  Spearman(jaccard, withheld recall@5) {name}: {rho:+.2f}  (n = {len(ids)}; descriptive only)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "withheld_techniques": group, "test_reports": len(split.docs),
        "gold_pairs": int(split.G[:, split.group].sum()), "bootstrap": args.boot, "random_k": RANDOM_K,
        "sources": sources, "point_estimates": point, "tests": tests, "per_technique": techniques,
        "median_jaccard": overlap, "spearman_jaccard_vs_withheld_recall5": vocabulary}, indent=2) + "\n")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
