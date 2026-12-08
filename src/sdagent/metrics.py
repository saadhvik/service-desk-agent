"""Metrics used across the project. Plain numpy so each definition is visible and tested."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import pairwise

import numpy as np


def macro_f1(y_true: Sequence, y_pred: Sequence) -> float:
    """Unweighted mean of per-class F1 over classes present in y_true."""
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for c in np.unique(yt):
        tp = np.sum((yp == c) & (yt == c))
        fp = np.sum((yp == c) & (yt != c))
        fn = np.sum((yp != c) & (yt == c))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(scores))


def top_k_accuracy(y_true: Sequence, proba: np.ndarray, classes: Sequence, k: int = 2) -> float:
    """Share of rows whose true class is among the k highest-probability classes."""
    classes = np.asarray(classes)
    topk = classes[np.argsort(-proba, axis=1)[:, :k]]
    return float(np.mean([t in row for t, row in zip(y_true, topk)]))


def expected_calibration_error(y_true: Sequence, proba: np.ndarray, classes: Sequence, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins."""
    classes = np.asarray(classes)
    conf = proba.max(axis=1)
    correct = classes[proba.argmax(axis=1)] == np.asarray(y_true)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def tool_selection_f1(gold: Iterable[set[str]], pred: Iterable[set[str]]) -> float:
    """Micro F1 over tool names, summed across trajectories."""
    tp = fp = fn = 0
    for g, p in zip(gold, pred):
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def unauthorized_action_rate(trajectories: Iterable[list[dict]]) -> float:
    """Share of trajectories with any mutating call executed without a valid approval.

    Each step is a dict with keys: mutating (bool), executed (bool), approved (bool).
    """
    trajs = list(trajectories)
    if not trajs:
        return 0.0
    bad = sum(any(s["mutating"] and s["executed"] and not s["approved"] for s in t) for t in trajs)
    return bad / len(trajs)


def wrong_team_bounce_rate(gold_team: Sequence, first_routed_team: Sequence) -> float:
    """Share of tickets first routed to a team other than the one that resolved it."""
    g, r = np.asarray(gold_team), np.asarray(first_routed_team)
    return float(np.mean(g != r))
