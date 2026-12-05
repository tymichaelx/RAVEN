"""Checks evaluation/h3.py against sklearn and evaluate.py. Run with: make test"""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from evaluation.evaluate import recall_at_k
from evaluation.h3 import metrics
from evaluation.stats import Scored, Split, weighted_ap


def test_weighted_ap_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.2).astype(float)
    s = rng.integers(0, 15, 300).astype(float)  # many ties
    w = rng.integers(0, 4, 300).astype(float)   # bootstrap-style weights, some zero
    assert weighted_ap(y, s, w) == pytest.approx(average_precision_score(y, s, sample_weight=w))


def test_recall_at_k_matches_evaluate():
    labels = ["A", "B", "C", "D"]
    gold = {("d1", 0): {"C"}, ("d1", 1): {"A", "C"}, ("d2", 0): set(), ("d2", 1): {"C"}}
    scores = {("d1", 0): {"A": 0.9, "C": 0.9, "B": 0.1},          # tie with A: A first by id
              ("d1", 1): {"C": 0.8, "A": 0.5},
              ("d2", 0): {"B": 0.4},
              ("d2", 1): {"A": 0.3}}                                # C unscored: never found
    preds = {k: {"predicted": set(), "scores": v} for k, v in scores.items()}
    split = Split(gold, labels, ["C"])
    got = metrics(split, Scored(split, preds), np.ones(len(split.keys)))
    want, _ = recall_at_k({k: v & {"C"} for k, v in gold.items()}, scores, labels, ks=(1, 3, 5, 10))
    for k, v in want.items():
        assert got[k] == pytest.approx(v)


def test_document_weights_duplicate_sentences():
    labels = ["A", "B"]
    gold = {("d1", 0): {"A"}, ("d2", 0): {"A"}}
    preds = {("d1", 0): {"predicted": {"A"}, "scores": {"A": 1.0}},
             ("d2", 0): {"predicted": set(), "scores": {"B": 1.0, "A": 0.0}}}
    split = Split(gold, labels, ["A"])
    s = Scored(split, preds)
    assert metrics(split, s, np.array([1.0, 1.0]))["recall@1"] == pytest.approx(0.5)
    assert metrics(split, s, np.array([2.0, 1.0]))["recall@1"] == pytest.approx(2 / 3)
    assert metrics(split, s, np.array([0.0, 1.0]))["micro_f1"] == 0.0


# ---------------------------------------------------------------- evaluation/h1h2.py

from evaluation.h1h2 import above_share, h2_stat, pr_curve  # noqa: E402


def test_pr_curve_by_hand():
    S = np.array([[0.9, 0.1], [0.8, 0.7]])
    G = np.array([[True, False], [False, True]])
    r, p = pr_curve(S, G, None)       # thresholds 0.9, 0.8, 0.7, 0.1
    assert r.tolist() == pytest.approx([0.5, 0.5, 1.0, 1.0])
    assert p.tolist() == pytest.approx([1.0, 0.5, 2 / 3, 0.5])
    r, p = pr_curve(S, G, 1)          # top 1 per sentence: 0.9 (hit), 0.8 (miss)
    assert r.tolist() == pytest.approx([0.5, 0.5])
    assert p.tolist() == pytest.approx([1.0, 0.5])


def test_above_share_and_h2_stat():
    r = np.linspace(0, 1, 11)
    assert above_share((r, np.full(11, 0.8)), (r, np.full(11, 0.5))) == 1.0
    assert above_share((r, np.full(11, 0.5)), (r, np.full(11, 0.8))) == 0.0
    s = {"stage1": {"micro_precision": 0.05, "micro_recall": 0.95},
         "two": {"micro_precision": 0.55, "micro_recall": 0.60}}
    assert h2_stat(s, "micro") == pytest.approx(0.50 - 0.35)
