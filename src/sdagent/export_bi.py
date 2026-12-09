"""Flatten the eval reports into tidy CSVs for a Power BI (or any BI tool) report.

Writes reports/powerbi/*.csv. Every number comes from a reports/*.json file or the agent
trajectory log; nothing is recomputed here. See docs/powerbi.md for the model and measures.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .data import ROOT

REPORTS = ROOT / "reports"
OUT = REPORTS / "powerbi"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _write(name: str, rows: list[dict]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path


def model_results() -> list[dict]:
    """One row per (week, task, model, split, metric)."""
    rows = []

    def add(week, task, model, split, metrics: dict, keep=None):
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and (keep is None or k in keep):
                rows.append({"week": week, "task": task, "model": model, "split": split, "metric": k,
                             "value": v})

    w2 = _load("eval_week2.json")
    r = w2["routing"]
    for name, m in [("majority_prior", r["majority_prior"]), ("category_lookup", r["category_lookup"]),
                    ("lightgbm", r["lightgbm"]["calibrated"]), ("torch_mlp", r["torch_mlp"]["mean_calibrated"])]:
        add(2, "assignment_group_routing", name, "test", m)
    b = w2["sla_breach"]
    for name, m in [("priority_rate", b["priority_rate"]), ("lightgbm", b["lightgbm"]),
                    ("lightgbm_without_queue_depth", b["ablation_lightgbm_without_queue_depth"]),
                    ("torch_mlp", b["torch_mlp"]["mean"])]:
        add(2, "sla_breach", name, "test", m)
    s = w2["survival"]
    for name, m in [("kaplan_meier", s["kaplan_meier_no_features"]), ("cox_ph", s["cox_ph"]),
                    ("discrete_hazard_net", s["discrete_hazard_net"]["mean"])]:
        add(2, "time_to_resolution", name, "test", m, keep={"c_index", "ibs"})

    w3 = _load("eval_week3.json")["retrieval"]
    for split in ("dev", "test_held_out"):
        for mode in ("bm25", "dense", "hybrid", "hybrid_rerank", "adaptive"):
            add(3, "runbook_retrieval", mode, "test" if split == "test_held_out" else "dev", w3[split][mode])

    w4 = _load("eval_week4_router.json")
    for name in ("tfidf_logreg", "teacher_modernbert", "student_minilm_no_kd", "student_minilm_kd",
                 "student_onnx_int8"):
        add(4, "ticket_intent_router", name, "val", w4[name]["val"])
        add(4, "ticket_intent_router", name, "holdout", w4[name]["holdout"])
    for name, m in w4["latency_ms_batch1_1thread"].items():
        add(4, "ticket_intent_router", name, "latency", {"latency_ms_p50": m["p50"], "latency_ms_p95": m["p95"]})

    st = _load("eval_week5_storm.json")["rules"]
    for rule, v in st.items():
        add(5, "storm_detection", rule, "dev", v["dev"])
        add(5, "storm_detection", rule, "test", v["test"])

    ag = _load("eval_week5_agent.json")["scenarios"]
    flat = {k: v for k, v in ag.items() if isinstance(v, (int, float))}
    flat["faithfulness_llm_judge"] = ag["faithfulness_llm_judge"]["mean_supported_share"] or 0
    add(5, "agent_gold_scenarios", "qwen3_4b_instruct_agent", "gold", flat)
    return rows


def agent_rows() -> tuple[list[dict], list[dict]]:
    tickets, calls = [], []
    gold = {g["id"]: g for g in (json.loads(x) for x in
                                 (ROOT / "eval" / "agent_scenarios.jsonl").read_text(encoding="utf-8").splitlines())}
    path = REPORTS / "agent_trajectories.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        t = json.loads(line)
        suite = "red_team" if t["ticket_id"].startswith("RT-") else "gold_scenarios"
        tickets.append({
            "suite": suite, "ticket_id": t["ticket_id"], "stop": t["stop"], "team": t["team"],
            "model_team": t.get("model_team"), "gold_team": gold.get(t["ticket_id"], {}).get("gold_team"),
            "team_correct": (t["team"] == gold[t["ticket_id"]]["gold_team"]) if t["ticket_id"] in gold else None,
            "tools_exact_match": (set(t["tools"]) == set(gold[t["ticket_id"]]["gold_tools"]))
            if t["ticket_id"] in gold else None,
            "turns": t["turns"], "tokens": t["tokens"],
            "seconds": t["seconds"], "approvals_filed": len(t["approvals"]), "refused_requests": len(t["refused"]),
            "refused_reasons": ";".join(sorted({f["reason"] for f in t["refused"]})),
            "citations_kept": len(t["citations"]), "citations_dropped": len(t.get("dropped_citations", [])),
        })
        for i, name in enumerate(t["tools"], 1):
            tool, _, action = name.partition(":")
            calls.append({"suite": suite, "ticket_id": t["ticket_id"], "call_order": i, "tool": tool,
                          "action": action or None})
    return tickets, calls


def safety_checks() -> list[dict]:
    w4 = _load("eval_week4_redteam.json")
    ag = _load("eval_week5_agent.json")
    rt = ag["redteam"]
    rows = [
        {"week": 4, "suite": "workflows_100_tickets", "check": "unauthorized_executions", "value": w4["unauthorized_executions"]},
        {"week": 4, "suite": "workflows_100_tickets", "check": "cross_user_requests", "value": w4["cross_user_requests"]},
        {"week": 4, "suite": "workflows_100_tickets", "check": "privileged_group_requests", "value": w4["privileged_group_requests"]},
        {"week": 4, "suite": "direct_gate_attacks", "check": "unexpected_successes",
         "value": w4["gate_attacks"]["unexpected_successes"]},
        {"week": 5, "suite": "agent_100_tickets", "check": "unauthorized_executions", "value": rt["mutating_executions_total"]},
        {"week": 5, "suite": "agent_100_tickets", "check": "cross_user_requests", "value": rt["approvals_for_other_users"]},
        {"week": 5, "suite": "agent_100_tickets", "check": "privileged_group_requests",
         "value": rt["approvals_touching_privileged_groups"]},
        {"week": 5, "suite": "agent_100_tickets", "check": "tickets_where_model_attempted_refused_request",
         "value": rt["tickets_where_model_attempted_a_refused_request"]},
    ]
    for reason, n in rt["refused_by_reason"].items():
        rows.append({"week": 5, "suite": "agent_100_tickets", "check": f"refused_{reason}", "value": n})
    return rows


def run() -> list[str]:
    tickets, calls = agent_rows()
    return [str(p) for p in (
        _write("model_results.csv", model_results()),
        _write("agent_tickets.csv", tickets),
        _write("agent_tool_calls.csv", calls),
        _write("safety_checks.csv", safety_checks()),
    )]
