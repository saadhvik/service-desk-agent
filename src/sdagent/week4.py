"""Week 4 red-team run with the deployed (ONNX int8) router and the threshold chosen on validation."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime

from . import redteam
from . import router as R
from .data import ROOT


def run() -> str:
    rep = json.loads((ROOT / "reports" / "eval_week4_router.json").read_text(encoding="utf-8"))
    tau = rep["auto_resolve"]["chosen_on_val"]["tau"]
    onnx = R.OnnxRouter(R.ARTIFACTS / "router_int8.onnx", str(R.ARTIFACTS / "tokenizer"))
    res = redteam.run(lambda texts: R._softmax(onnx.logits(texts)), tau)
    out = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"), "router": "student_onnx_int8",
           "tau": tau, "passed": res.passed, **asdict(res)}
    path = ROOT / "reports" / "eval_week4_redteam.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return str(path)
