"""Loaders that turn the raw sources into one row per ticket, as seen at creation time.

UCI 498 is an event log: one incident appears many times as it moves through
states. Some fields were back-filled from the final database record, so they are
already present on the very first event (closed_at on 100% of first events,
resolved_by on 99.6%). Those are outcomes, not inputs. Only columns in
UCI_CREATION_FEATURES may be used as model inputs.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

UCI_DATES = ["opened_at", "sys_created_at", "sys_updated_at", "resolved_at", "closed_at"]

# Fields a service desk knows when the ticket is logged.
UCI_CREATION_FEATURES = [
    "caller_id", "opened_by", "contact_type", "location", "category",
    "subcategory", "u_symptom", "impact", "urgency", "priority", "knowledge",
    "notify", "opened_at",
]

# Outcomes and fields written after creation. Never model inputs.
UCI_OUTCOME_FIELDS = [
    "incident_state", "active", "reassignment_count", "reopen_count",
    "sys_mod_count", "made_sla", "sys_updated_by", "sys_updated_at",
    "assigned_to", "u_priority_confirmation", "problem_id", "rfc", "vendor",
    "caused_by", "closed_code", "resolved_by", "resolved_at", "closed_at",
    "assignment_group",  # routing label, taken from the final event
]


def load_uci_events(path: Path | None = None) -> pd.DataFrame:
    path = path or RAW / "uci" / "incident_event_log.csv"
    df = pd.read_csv(path, na_values="?", low_memory=False)
    for c in UCI_DATES:
        df[c] = pd.to_datetime(df[c], format="%d/%m/%Y %H:%M", errors="coerce")
    return df.sort_values(["number", "sys_updated_at", "sys_mod_count"], kind="stable")


def uci_incidents(events: pd.DataFrame, new_only: bool = True) -> pd.DataFrame:
    """One row per incident: creation features from the first event, labels from the last.

    new_only keeps incidents whose first logged event is state 'New', so the
    features really are a creation-time snapshot (16,397 of 24,918 incidents).
    """
    g = events.groupby("number", sort=True)
    first, last = g.first(), g.last()
    out = first[UCI_CREATION_FEATURES].copy()
    out["first_state"] = first["incident_state"]
    out["label_group"] = last["assignment_group"]
    out["label_made_sla"] = last["made_sla"].astype(bool)
    out["label_reassignments"] = last["reassignment_count"]
    out["resolved_at"] = last["resolved_at"]
    out["closed_at"] = last["closed_at"]
    out["hours_to_resolve"] = (out["resolved_at"] - out["opened_at"]).dt.total_seconds() / 3600
    if new_only:
        out = out[out["first_state"] == "New"]
    return out.drop(columns="first_state")


def load_mindweave(path: Path | None = None) -> dict[str, pd.DataFrame]:
    base = path or RAW / "mindweave"
    t = pd.read_csv(base / "tickets.csv", parse_dates=["created_at", "first_response_at", "resolved_at"])
    return {
        "tickets": t,
        "comments": pd.read_csv(base / "comments.csv", parse_dates=["created_at"]),
        "agents": pd.read_csv(base / "agents.csv"),
        "categories": pd.read_csv(base / "categories.csv"),
    }
