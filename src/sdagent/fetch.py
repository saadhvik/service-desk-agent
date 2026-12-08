"""Download the raw datasets into data/raw. Raw data is not committed."""

from __future__ import annotations

import urllib.request
import zipfile

from .data import RAW

UCI_ZIP = "https://archive.ics.uci.edu/static/public/498/incident+management+process+enriched+event+log.zip"
MW_BASE = "https://huggingface.co/datasets/mindweave/help-desk-tickets/resolve/main/data/"
MW_TABLES = ["tickets", "comments", "agents", "categories"]


def fetch() -> None:
    (RAW / "uci").mkdir(parents=True, exist_ok=True)
    (RAW / "mindweave").mkdir(parents=True, exist_ok=True)
    z = RAW / "uci" / "incident_event_log.zip"
    if not (RAW / "uci" / "incident_event_log.csv").exists():
        urllib.request.urlretrieve(UCI_ZIP, z)
        with zipfile.ZipFile(z) as f:
            f.extract("incident_event_log.csv", RAW / "uci")
    for t in MW_TABLES:
        out = RAW / "mindweave" / f"{t}.csv"
        if not out.exists():
            urllib.request.urlretrieve(MW_BASE + f"{t}.csv", out)
