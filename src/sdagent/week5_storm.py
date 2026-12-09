"""Storm detection experiment: tune each alarm rule on dev streams, report on test streams."""

from __future__ import annotations

import itertools
import json
from datetime import UTC, datetime

import numpy as np

from . import rag
from . import router as R
from . import storm as S
from .data import ROOT

DEV_SEEDS, TEST_SEEDS, DAYS = [101, 102, 103], [201, 202, 203, 204, 205], 14
GRID = {
    "volume": [{}],
    "cluster": [{"min_cluster_share": v, "min_cluster_size": k} for v in (0.25, 0.4, 0.6) for k in (6, 8, 10)],
    "psi": [{"psi": v} for v in (0.1, 0.25, 0.5, 1.0, 2.0)],
    "drift": [{"drift": v} for v in (0.01, 0.02, 0.05, 0.1, 0.15)],
}
P_VOLUME = (1e-2, 1e-3, 1e-4, 1e-6)


def prepare(seed, onnx):
    tickets, storms = S.make_stream(seed, DAYS)
    texts = [t.text for t in tickets]
    emb = rag.embed(texts)
    intents = np.concatenate([R._softmax(onnx.logits(texts[i:i + 64])).argmax(1) for i in range(0, len(texts), 64)])
    times = np.array([t.t for t in tickets])
    sig = S.signals(times, emb, intents, len(R.INTENTS), DAYS)
    return {"seed": seed, "tickets": tickets, "storms": storms, "sig": sig}


def evaluate(streams, params):
    rows = [S.score(s["tickets"], s["storms"], S.apply(s["sig"], params), DAYS) for s in streams]
    storms = sum(r["storms"] for r in rows)
    det = sum(r["detected"] for r in rows)
    fa = sum(r["false_alarms"] for r in rows)
    delays = [r["median_delay_min"] for r in rows if r["median_delay_min"] is not None]
    gp = [r["grouping_precision"] for r in rows if r["grouping_precision"] is not None]
    gr = [r["grouping_recall"] for r in rows if r["grouping_recall"] is not None]
    weeks = len(rows) * (DAYS - 7) / 7
    return {"storms": storms, "detected": det, "detection_rate": round(det / storms, 3),
            "false_alarms": fa, "false_alarms_per_week": round(fa / weeks, 2),
            "median_delay_min": float(np.median(delays)) if delays else None,
            "grouping_precision": round(float(np.mean(gp)), 3) if gp else None,
            "grouping_recall": round(float(np.mean(gr)), 3) if gr else None}


def run() -> str:
    onnx = R.OnnxRouter(R.ARTIFACTS / "router_int8.onnx", str(R.ARTIFACTS / "tokenizer"), threads=4)
    dev = [prepare(s, onnx) for s in DEV_SEEDS]
    test = [prepare(s, onnx) for s in TEST_SEEDS]
    decoys = sum(1 for s in test for t in s["tickets"] if t.storm_id == -2)
    out = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
           "setup": {"days_per_stream": DAYS, "dev_streams": len(dev), "test_streams": len(test),
                     "test_tickets": sum(len(s["tickets"]) for s in test), "test_decoy_surge_tickets": decoys,
                     "note": "Synthetic stream with injected storms and mixed-topic decoy surges; see storm.py."},
           "rules": {}}
    for rule, grid in GRID.items():
        best, best_key = None, None
        for g, pv in itertools.product(grid, P_VOLUME):
            p = S.Params(rule=rule, p_volume=pv, **g)
            r = evaluate(dev, p)
            key = (r["detected"] - 2 * r["false_alarms"], -(r["median_delay_min"] or 1e9))
            if best_key is None or key > best_key:
                best, best_key = (p, r), key
        p, dev_r = best
        out["rules"][rule] = {"chosen_on_dev": {k: v for k, v in p.__dict__.items()}, "dev": dev_r,
                              "test": evaluate(test, p)}
    path = ROOT / "reports" / "eval_week5_storm.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return str(path)
