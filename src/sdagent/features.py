"""Creation-time features for UCI incidents.

Everything here must be knowable at the moment a ticket is opened:
- the ticket's own creation fields (allow-list in data.py);
- calendar features of opened_at;
- queue depth: incidents opened before t and not resolved before t;
- the caller's number of earlier incidents.
Encoders are fitted on the training split only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import UCI_CREATION_FEATURES
from .leakage import assert_no_leakage

CAT_COLS = [
    "contact_type", "location", "category", "subcategory", "u_symptom", "impact",
    "urgency", "priority", "knowledge", "notify", "opened_by", "caller_id",
]
NUM_COLS = ["hour", "dow", "is_weekend", "queue_depth_log", "caller_prior_log"]


def queue_depth(events: pd.DataFrame, times: pd.Series) -> np.ndarray:
    """Open incidents at each time t, counted over every incident in the log.

    Open at t means opened_at < t and (not resolved, or resolved_at >= t).
    Only uses resolution times earlier than t, which are known at t.
    """
    g = events.groupby("number")
    opened = np.sort(g.opened_at.first().dropna().to_numpy())
    resolved = np.sort(g.resolved_at.last().dropna().to_numpy())
    t = times.to_numpy()
    return np.searchsorted(opened, t, side="left") - np.searchsorted(resolved, t, side="left")


def add_features(inc: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    assert_no_leakage([c for c in CAT_COLS if c in UCI_CREATION_FEATURES] + ["opened_at"])
    df = inc.copy()
    df["hour"] = df.opened_at.dt.hour
    df["dow"] = df.opened_at.dt.dayofweek
    df["is_weekend"] = (df.dow >= 5).astype(int)
    df["queue_depth_log"] = np.log1p(np.clip(queue_depth(events, df.opened_at), 0, None))
    df = df.sort_values("opened_at", kind="stable")
    # Unknown callers have no history to count.
    df["caller_prior_log"] = np.log1p(df.groupby("caller_id").cumcount()).fillna(0.0)
    return df


@dataclass
class CatEncoder:
    """Maps categories to ints fitted on train. Values seen fewer than min_count times, or unseen, map to 0."""

    min_count: int = 5
    vocab: dict[str, dict] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> CatEncoder:
        for c in CAT_COLS:
            counts = df[c].fillna("__missing__").value_counts()
            keep = counts[counts >= self.min_count].index
            self.vocab[c] = {v: i + 1 for i, v in enumerate(keep)}
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cols = [df[c].fillna("__missing__").map(self.vocab[c]).fillna(0).astype(int).to_numpy() for c in CAT_COLS]
        return np.stack(cols, axis=1)

    def cardinalities(self) -> list[int]:
        return [len(self.vocab[c]) + 1 for c in CAT_COLS]


@dataclass
class NumScaler:
    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> NumScaler:
        x = df[NUM_COLS].to_numpy(dtype=float)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-6
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return (df[NUM_COLS].to_numpy(dtype=float) - self.mean) / self.std


def three_way_split(df: pd.DataFrame, test_frac: float = 0.2, val_frac: float = 0.15):
    """Time-ordered train / validation / test. Validation is the tail of the training period."""
    df = df.sort_values("opened_at", kind="stable")
    n = len(df)
    test_start = int(n * (1 - test_frac))
    val_start = int(test_start * (1 - val_frac))
    return df.iloc[:val_start], df.iloc[val_start:test_start], df.iloc[test_start:]
