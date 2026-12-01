"""Hypotheses 1 and 2: does the verifier improve on the retriever, and how?

H1  F1(two-stage) > F1(single-stage).
    single-stage: the retriever alone, top-k techniques with score >= theta (k, theta tuned on dev)
    two-stage:    the retriever's top-k candidates, kept when the verifier's p >= theta_v

H2  "Stage 1 achieves high recall at low precision, and the verifier raises precision by more
    than it lowers the recall":  Delta precision > |Delta recall|.
    Stage 1 here is the candidate set the verifier actually reads: the retriever's top k_v
    techniques for every sentence, at each seed's own k_v (the k picked on dev for the
    pipeline, runs/full/verifier/seed<N>/thresholds.json). The proposal's candidate set also
    has a similarity floor theta_r; the pipeline does not apply one, so theta_r = -inf here.
    Delta = verifier output - candidate set, on the same sentences.

Both are scored on the full run's test split, all 40 in-scope techniques, micro (primary) and
macro. Significance: cluster bootstrap over test reports, as in evaluation/h3.py; in each
resample a system's score is the mean over its seeds. One-sided p-values:
  H1  share of resamples with F1_two - F1_single <= 0
  H2  share of resamples with Delta P - |Delta R| <= 0

Precision-recall curves (the proposal's "two-stage curve above the single-stage curve across
most thresholds"): micro precision and recall on test as the threshold sweeps, with k fixed
at the value tuned on dev; one panel per seed. `above_share` is the share of the recall range
both curves reach where the two-stage curve has the higher precision.

Usage:
  python -m evaluation.h1h2 [--boot 2000]
Writes evaluation/results/h1h2.json and evaluation/results/pr_curves.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from evaluation.evaluate import in_scope_labels, load_gold, load_predictions
from evaluation.stats import Scored, Split, one_sided, prf_counts, resample_weights

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = Path("runs/full")
KS = (3, 5, 10)
METRICS = ("micro_precision", "micro_recall", "micro_f1", "macro_precision", "macro_recall", "macro_f1")

# Same roles and colors as evaluation/curves.py. Single-stage blue, two-stage orange.
SINGLE, TWO = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#2b2b29", "#6b6a63", "#e4e3dd", "#fcfcfb"


# ---------------------------------------------------------------- loading

def seeds():
    found = sorted(p.parent.name for p in RUNS.glob("verifier/seed*/test.jsonl")
                   if (RUNS / "retriever" / p.parent.name / "test.jsonl").exists())
    if not found:
        raise SystemExit("no runs/full/{retriever,verifier}/seed*/test.jsonl: train the full run first")
    return found


def load_seed(split, seed):
    """The three systems of one seed as Scored arrays, and the k values they use."""
    single = Scored(split, load_predictions(RUNS / "retriever" / seed / "test.jsonl"))
    two = Scored(split, load_predictions(RUNS / "verifier" / seed / "test.jsonl"))
    k_single = json.loads((RUNS / "retriever" / seed / "thresholds.json").read_text())["k"]
    k_two = json.loads((RUNS / "verifier" / seed / "thresholds.json").read_text())["k"]
    candidates = {k: Scored.from_arrays(single.rank < k, single.S) for k in KS}
    # The verifier only keeps candidates: its predictions must sit inside the top k_v.
    outside = (two.P & ~candidates[k_two].P).sum()
    if outside:
        raise SystemExit(f"{seed}: {outside} verifier predictions are outside the retriever's top {k_two}")
    return {"single": single, "two": two, "candidates": candidates, "k_single": k_single, "k_two": k_two}


def stage1(run):
    return run["candidates"][run["k_two"]]


# ---------------------------------------------------------------- statistics

def scores(split, runs, w):
    """Seed-mean metrics of single-stage, stage 1 (candidate set at k_v) and two-stage."""
    out = {}
    for name, get in (("single", lambda r: r["single"]), ("stage1", stage1), ("two", lambda r: r["two"])):
        per_seed = [prf_counts(get(r).P, split.G, w) for r in runs]
        out[name] = {m: float(np.mean([p[m] for p in per_seed])) for m in METRICS}
    return out


def h2_stat(s, avg):
    d_p = s["two"][f"{avg}_precision"] - s["stage1"][f"{avg}_precision"]
    d_r = s["two"][f"{avg}_recall"] - s["stage1"][f"{avg}_recall"]
    return d_p - abs(d_r)


def bootstrap(split, runs, boot, seed):
    rng = np.random.default_rng(seed)
    h1 = {"micro_f1": [], "macro_f1": []}
    h2 = {"micro": [], "macro": []}
    for _ in range(boot):
        s = scores(split, runs, resample_weights(split, rng))
        for m in h1:
            h1[m].append(s["two"][m] - s["single"][m])
        for avg in h2:
            h2[avg].append(h2_stat(s, avg))
    return ({m: one_sided(v) for m, v in h1.items()},
            {avg: one_sided(v) for avg, v in h2.items()})


# ---------------------------------------------------------------- precision-recall curves

def pr_curve(S, G, k):
    """Micro precision and recall at every threshold over the top-k scores (k=None: all scored).
    Gold pairs outside the top k still count as misses, so recall tops out below 1."""
    keep = np.isfinite(S) if k is None else (np.argsort(np.argsort(-S, axis=1, kind="stable"), axis=1) < k) & np.isfinite(S)
    s, g = S[keep], G[keep]
    order = np.argsort(-s, kind="stable")
    s, g = s[order], g[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(g)[last]
    precision = tp / (last + 1)
    recall = tp / G.sum()
    return recall, precision


def above_share(curve_a, curve_b, points=200):
    """Share of the shared recall range where curve a has higher precision than curve b."""
    (ra, pa), (rb, pb) = curve_a, curve_b
    lo, hi = max(ra.min(), rb.min()), min(ra.max(), rb.max())
    if hi <= lo:
        return float("nan")
    grid = np.linspace(lo, hi, points)

    def envelope(r, p):  # best precision reachable at recall >= x (interpolated PR curve)
        best = np.maximum.accumulate(p[::-1])[::-1]
        return best[np.minimum(np.searchsorted(r, grid, side="left"), len(r) - 1)]

    return float((envelope(ra, pa) > envelope(rb, pb)).mean())


def curves(split, runs, names):
    out = {}
    for seed, r in zip(names, runs):
        single = pr_curve(r["single"].S, split.G, r["k_single"])
        two = pr_curve(np.where(stage1(r).P, r["two"].S, -np.inf), split.G, None)
        out[seed] = {"single": single, "two": two, "above_share": above_share(two, single)}
    return out


def plot(curve_data, points, path):
    seeds_ = list(curve_data)
    fig, axes = plt.subplots(1, len(seeds_), figsize=(4.2 * len(seeds_), 4), facecolor=SURFACE, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, seed in zip(axes, seeds_):
        ax.set_facecolor(SURFACE)
        c, p = curve_data[seed], points[seed]
        ax.plot(*c["single"], color=SINGLE, linewidth=2, label=f"single-stage (k={p['k_single']})")
        ax.plot(*c["two"], color=TWO, linewidth=2, label=f"two-stage (k={p['k_two']})")
        # Operating points picked on dev, and the stage 1 candidate set the verifier starts from.
        ax.plot(p["single"]["micro_recall"], p["single"]["micro_precision"], "o", ms=8, color=SINGLE,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.plot(p["two"]["micro_recall"], p["two"]["micro_precision"], "o", ms=8, color=TWO,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.plot(p["stage1"]["micro_recall"], p["stage1"]["micro_precision"], "s", ms=8, color=MUTED,
                markeredgecolor=SURFACE, markeredgewidth=2, label=f"stage 1 candidates (top {p['k_two']})")
        ax.set_title(f"{seed}: two-stage higher on {c['above_share']:.0%} of recall range",
                     loc="left", fontsize=10, color=INK)
        ax.set_xlabel("micro recall", color=MUTED)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")  # k differs per seed
    axes[0].set_ylabel("micro precision", color=MUTED)
    fig.suptitle("Precision-recall on test, full run (dots: operating points tuned on dev)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples of test reports")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("evaluation/results/h1h2.json"))
    ap.add_argument("--figure", type=Path, default=Path("evaluation/results/pr_curves.png"))
    args = ap.parse_args()

    labels = in_scope_labels()
    split = Split(load_gold("test"), labels, labels)
    names = seeds()
    runs = [load_seed(split, s) for s in names]
    ones = np.ones(len(split.keys))

    per_seed = {}
    for name, r in zip(names, runs):
        row = {"k_single": r["k_single"], "k_two": r["k_two"],
               "single": prf_counts(r["single"].P, split.G, ones),
               "stage1": prf_counts(stage1(r).P, split.G, ones),
               "two": prf_counts(r["two"].P, split.G, ones),
               "candidates_by_k": {k: prf_counts(c.P, split.G, ones) for k, c in r["candidates"].items()}}
        for avg in ("micro", "macro"):
            row[f"{avg}_delta_precision"] = row["two"][f"{avg}_precision"] - row["stage1"][f"{avg}_precision"]
            row[f"{avg}_delta_recall"] = row["two"][f"{avg}_recall"] - row["stage1"][f"{avg}_recall"]
        per_seed[name] = row
    mean = scores(split, runs, ones)

    print(f"H1/H2 on the full run | {len(names)} seeds | {len(split.docs)} test reports | {args.boot} resamples")
    print(f"\n{'seed':<7}{'system':<24}{'k':>3}  {'micro P':>8}{'micro R':>8}{'micro F1':>9}"
          f"  {'macro P':>8}{'macro R':>8}{'macro F1':>9}")
    for name, row in per_seed.items():
        for key, label, k in (("single", "single-stage", row["k_single"]), ("stage1", "stage 1 candidates", row["k_two"]),
                              ("two", "two-stage", row["k_two"])):
            s = row[key]
            print(f"{name:<7}{label:<24}{k:>3}  " + "".join(f"{s[m]:>8.3f} " for m in METRICS[:3])
                  + " " + "".join(f"{s[m]:>8.3f} " for m in METRICS[3:]))
    for avg in ("micro", "macro"):
        dps = [r[f"{avg}_delta_precision"] for r in per_seed.values()]
        drs = [r[f"{avg}_delta_recall"] for r in per_seed.values()]
        print(f"\nH2 {avg}: Delta precision " + ", ".join(f"{v:+.3f}" for v in dps)
              + " | Delta recall " + ", ".join(f"{v:+.3f}" for v in drs))

    h1, h2 = bootstrap(split, runs, args.boot, args.seed)
    print("\nH1  two-stage F1 - single-stage F1")
    for m, t in h1.items():
        print(f"  {m:<10} {t['mean_diff']:+.3f}  95% CI [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]  p = {t['p_one_sided']:.4f}")
    print("H2  Delta precision - |Delta recall|")
    for avg, t in h2.items():
        print(f"  {avg:<10} {t['mean_diff']:+.3f}  95% CI [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]  p = {t['p_one_sided']:.4f}")

    curve_data = curves(split, runs, names)
    plot(curve_data, per_seed, args.figure)
    print("\nPR curves: two-stage precision higher on " + ", ".join(
        f"{s} {c['above_share']:.0%}" for s, c in curve_data.items()) + " of the shared recall range")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "seeds": names, "test_reports": len(split.docs), "bootstrap": args.boot,
        "stage1_definition": "retriever top k_v per sentence (k_v = verifier's dev-tuned k), no theta_r",
        "per_seed": per_seed, "seed_mean": mean, "h1": h1, "h2": h2,
        "pr_above_share": {s: c["above_share"] for s, c in curve_data.items()},
        "pr_curves": {s: {name: {"recall": c[name][0][::max(1, len(c[name][0]) // 300)].tolist(),
                                 "precision": c[name][1][::max(1, len(c[name][1]) // 300)].tolist()}
                          for name in ("single", "two")} for s, c in curve_data.items()},
    }, indent=2) + "\n")
    print(f"-> {args.out}, {args.figure}")


if __name__ == "__main__":
    main()
