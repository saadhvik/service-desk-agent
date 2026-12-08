"""End-to-end eval harness. Week 1 runs it with baseline models only, so later models have numbers to beat."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from .data import ROOT, load_uci_events, uci_incidents
from .leakage import assert_no_leakage
from .metrics import expected_calibration_error, macro_f1, top_k_accuracy


def time_split(df: pd.DataFrame, col: str = "opened_at", test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the earliest incidents, test on the latest. Never a random split."""
    df = df.sort_values(col, kind="stable")
    cut = int(len(df) * (1 - test_frac))
    return df.iloc[:cut], df.iloc[cut:]


def _proba_from_counts(counts: pd.DataFrame, keys: pd.Series, classes: np.ndarray, prior: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Laplace-smoothed P(group | key), falling back to the prior for unseen keys."""
    table = counts.reindex(columns=classes, fill_value=0)
    smoothed = (table + alpha * prior) / (table.sum(axis=1).to_numpy()[:, None] + alpha)
    return smoothed.reindex(keys).fillna(pd.Series(prior, index=classes)).to_numpy()


def routing_baselines(inc: pd.DataFrame) -> dict:
    features = ["category", "subcategory"]
    assert_no_leakage(features)
    inc = inc.dropna(subset=["label_group"])
    train, test = time_split(inc)
    classes = np.sort(train.label_group.unique())
    prior = train.label_group.value_counts(normalize=True).reindex(classes).to_numpy()
    y = test.label_group.to_numpy()

    results = {}
    p_major = np.tile(prior, (len(test), 1))
    p_cat = _proba_from_counts(pd.crosstab(train.category, train.label_group), test.category, classes, prior)
    for name, p in {"majority_prior": p_major, "category_lookup": p_cat}.items():
        pred = classes[p.argmax(axis=1)]
        results[name] = {
            "macro_f1": round(macro_f1(y, pred), 4),
            "accuracy": round(float(np.mean(pred == y)), 4),
            "top2_accuracy": round(top_k_accuracy(y, p, classes, k=2), 4),
            "ece": round(expected_calibration_error(y, p, classes), 4),
        }
    results["n_train"], results["n_test"] = len(train), len(test)
    results["test_rows_with_group_unseen_in_train"] = int((~np.isin(y, classes)).sum())
    return results


def bounce_baseline(inc: pd.DataFrame) -> dict:
    """Historical bounce rate: share of incidents reassigned at least once."""
    _, test = time_split(inc)
    return {"historical_bounce_rate": round(float((test.label_reassignments > 0).mean()), 4), "n_test": len(test)}


def sla_baseline(inc: pd.DataFrame) -> dict:
    _, test = time_split(inc)
    return {"sla_miss_rate_test": round(1 - float(test.label_made_sla.mean()), 4), "n_test": len(test)}


def run() -> str:
    inc = uci_incidents(load_uci_events(), new_only=True)
    report = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": "time-ordered by opened_at, last 20% as test",
        "population": "UCI incidents whose first logged event is New",
        "routing": routing_baselines(inc),
        "bounce": bounce_baseline(inc),
        "sla": sla_baseline(inc),
    }
    out = ROOT / "reports" / "eval_baselines.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return str(out)
