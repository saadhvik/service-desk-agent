"""Leakage checks for creation-time features.

A field is suspect if it is already filled on the first event and never changes
afterwards, while describing something that only happens later (closure,
resolution). Those are back-filled outcomes.
"""

from __future__ import annotations

import pandas as pd

from .data import UCI_CREATION_FEATURES, UCI_OUTCOME_FIELDS


def change_profile(events: pd.DataFrame) -> pd.DataFrame:
    """Per column: share of incidents whose value differs first vs last event, and null rate at first event."""
    g = events.groupby("number", sort=True)
    first, last = g.first(), g.last()
    rows = []
    for c in events.columns:
        if c == "number":
            continue
        a, b = first[c], last[c]
        same = (a == b) | (a.isna() & b.isna())
        rows.append({"column": c, "changes_after_first_event": float((~same).mean()),
                     "filled_at_first_event": float(a.notna().mean())})
    return pd.DataFrame(rows).set_index("column")


def check_feature_list(features: list[str]) -> list[str]:
    """Return any requested features that are known outcomes or post-creation fields."""
    return [f for f in features if f in UCI_OUTCOME_FIELDS]


def assert_no_leakage(features: list[str]) -> None:
    bad = check_feature_list(features)
    if bad:
        raise ValueError(f"Post-creation fields used as features: {bad}")
    unknown = [f for f in features if f not in UCI_CREATION_FEATURES]
    if unknown:
        raise ValueError(f"Features not on the creation-time allow-list: {unknown}")
