"""Snapshot the results the final report needs from runs/ (gitignored) into evaluation/results/.

runs/ holds checkpoints and predictions and is not committed, so the report notebook reads
only this snapshot. Rerun after any retraining:

  make results     (also reruns h1h2 and h3)

Writes:
  evaluation/results/summary.json        per run, model and seed: sentence- and document-level
                                         micro/macro scores per technique group, ranking metrics,
                                         per-technique scores, tuned thresholds, training verdicts;
                                         the LLM reference; an error analysis of the two-stage system
  evaluation/results/curves/<run>_<model>.png   training curves (from `make curves`)
"""
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation.evaluate import in_scope_labels, load_jsonl, load_predictions

RUNS = Path("runs")
OUT = Path("evaluation/results")
DATA = Path("data/extracted")
LENGTH_BINS = (0, 10, 20, 30, 50, 10_000)  # words per sentence


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def condensed(metrics):
    """metrics_test.json without the bulk; per-technique kept for the 'all' group only."""
    out = {"sentence_level": {}, "document_level": metrics["document_level"], "ranking": metrics.get("ranking", {})}
    for group, s in metrics["sentence_level"].items():
        out["sentence_level"][group] = {"micro": s["micro"], "macro": s["macro"]}
    out["per_technique"] = metrics["sentence_level"]["all"]["per_technique"]
    return out


def collect_models():
    models = {}
    for run in ("full", "withheld"):
        for model in ("retriever", "verifier"):
            folder = RUNS / run / model
            verdicts = read(folder / "curves.json") or {}
            seeds = {}
            for seed_dir in sorted(folder.glob("seed*")):
                name = "metrics_test.json"
                metrics = read(seed_dir / name)
                if metrics is None:
                    continue
                thresholds = read(seed_dir / "thresholds.json") or {}
                seeds[seed_dir.name] = {
                    **condensed(metrics),
                    "thresholds": {k: thresholds.get(k) for k in ("k", "theta", "metric")},
                    "training": verdicts.get(seed_dir.name),
                    "mining": read(RUNS / run / "verifier" / seed_dir.name / "mining.json") if model == "verifier" else None,
                }
            if seeds:
                models.setdefault(run, {})[model] = seeds
            if (folder / "curves.png").exists():
                (OUT / "curves").mkdir(parents=True, exist_ok=True)
                shutil.copy(folder / "curves.png", OUT / "curves" / f"{run}_{model}.png")
    return models


def collect_llm():
    llm = {}
    for folder in sorted((RUNS / "llm").glob("*")):
        if folder.name == "smoke" or not (folder / "metrics_test.json").exists():
            continue
        llm[folder.name] = {
            "tuned": condensed(read(folder / "metrics_test.json")),
            "untuned": condensed(read(folder / "metrics_test_untuned.json")) if (folder / "metrics_test_untuned.json").exists() else None,
            "withheld_groups": condensed(read(folder / "metrics_test_withheld.json"))["sentence_level"]
            if (folder / "metrics_test_withheld.json").exists() else None,
            "thresholds": read(folder / "thresholds.json"),
        }
    return llm


def error_analysis(run="full", model="verifier"):
    """Where the two-stage system goes wrong, pooled over seeds, test split, 40 in-scope techniques."""
    labels = set(in_scope_labels())
    rows = {(r["doc_id"], r["sent_idx"]): r for r in load_jsonl(DATA / "test.jsonl")}
    names = {t: v["name"] for t, v in json.load(open("data/techniques.json"))["techniques"].items()}
    by_length = {i: Counter() for i in range(len(LENGTH_BINS) - 1)}
    confusions, fp_where = Counter(), Counter()
    missed, seeds, alarms = Counter(), 0, []
    for path in sorted((RUNS / run / model).glob("seed*/test.jsonl")):
        seeds += 1
        for key, p in load_predictions(path).items():
            gold = set(rows[key]["labels"]) & labels
            pred = p["predicted"] & labels
            words = len(re.findall(r"\S+", rows[key]["text"]))
            b = int(np.searchsorted(LENGTH_BINS, words, side="right") - 1)
            by_length[b].update(tp=len(pred & gold), fp=len(pred - gold), fn=len(gold - pred), sentences=1,
                                labeled=bool(gold))
            if seeds == 1 and not gold:
                alarms += [(p["scores"][t], key, t) for t in pred if p["scores"]]
            for t in pred - gold:
                fp_where["unlabeled sentence" if not gold else "labeled sentence, other technique"] += 1
                for g in gold - pred:
                    confusions[(g, t)] += 1
            for t in gold - pred:
                missed[t] += 1

    def f1(c):
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}

    return {
        "run": run, "model": model, "seeds": seeds,
        "by_sentence_length": [{"words": f"{LENGTH_BINS[i]}-{LENGTH_BINS[i + 1] - 1}" if i < len(LENGTH_BINS) - 2
                                else f"{LENGTH_BINS[i]}+",
                                "sentences": c["sentences"] // max(seeds, 1), "labeled": c["labeled"] // max(seeds, 1),
                                **f1(c)} for i, c in by_length.items()],
        "false_positives_by_sentence": {k: v / max(seeds, 1) for k, v in fp_where.items()},
        "top_confusions": [{"gold": g, "gold_name": names.get(g), "predicted": t, "predicted_name": names.get(t),
                            "per_seed": n / seeds} for (g, t), n in confusions.most_common(15)],
        # Highest-confidence predictions on sentences TRAM leaves unlabeled (seed 0): read these to
        # judge how many are model errors and how many are labels TRAM missed.
        "confident_false_alarms": [{"doc_id": k[0], "sent_idx": k[1], "predicted": t, "predicted_name": names.get(t),
                                    "verifier_p": round(score, 3), "text": rows[k]["text"][:400]}
                                   for score, k, t in sorted(alarms, reverse=True)[:12]],
        "most_missed": [{"technique": t, "name": names.get(t), "per_seed": n / seeds} for t, n in missed.most_common(10)],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "note": "Snapshot of runs/ for the report notebook. Regenerate with `make results`.",
        "models": collect_models(),
        "llm": collect_llm(),
        "error_analysis": error_analysis(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    counts = {run: {m: len(s) for m, s in models.items()} for run, models in summary["models"].items()}
    print(f"seeds collected: {counts} | llm: {list(summary['llm'])} -> {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
