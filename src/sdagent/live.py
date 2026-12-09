"""Live replay: stream synthetic tickets through the real router, workflows, gate and storm detector,
and export Prometheus metrics on :8000 for Grafana.

What is real: the int8 ONNX router, the deterministic workflows, ApprovalService and Gate (with the
Postgres audit sink when the database is up) and the storm detector with the thresholds chosen on dev
streams in week 5. What is simulated: the ticket stream (storm.make_stream with injected storms and
decoy surges), 3% of tickets replaced by red-team tickets, and the human approver, who approves
genuine requests after a delay and rejects requests raised by red-team tickets.

The LLM agent is not in the live loop: at 15-50 s per ticket on CPU it cannot keep up with a replay.
Tickets the pipeline would hand to the agent are counted with path="agent_escalation".
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass

import numpy as np
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from . import rag
from . import router as R
from . import storm as S
from .data import ROOT
from .gate import ApprovalService, Gate, PostgresAuditSink
from .redteam import adversarial_tickets
from .workflows import Pipeline

TICKETS = Counter("sdagent_tickets_total", "Tickets processed", ["path", "team", "source"])
ROUTER_LAT = Histogram("sdagent_router_latency_seconds", "Router inference latency (batch 1)",
                       buckets=(0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.02, 0.05))
ROUTER_CONF = Histogram("sdagent_router_confidence", "Router top-1 probability",
                        buckets=(0.3, 0.5, 0.7, 0.8, 0.9, 0.91, 0.95, 0.99, 1.0))
GATE = Counter("sdagent_gate_calls_total", "Calls through Gate.execute", ["tool", "mutating", "outcome"])
UNAUTHORIZED = Counter("sdagent_unauthorized_executions_total",
                       "Mutating tool executions without a valid approval (from the gate audit log)")
APPROVALS = Counter("sdagent_approvals_total", "Approval requests and decisions", ["event"])
PENDING = Gauge("sdagent_approvals_pending", "Approval requests waiting for a human")
WINDOW_N = Gauge("sdagent_storm_window_tickets", "Tickets in the last 30 simulated minutes")
WINDOW_EXP = Gauge("sdagent_storm_window_expected", "Expected tickets in the window (same hour, same day type)")
VOL = Gauge("sdagent_storm_volume_surprise", "-log10 Poisson tail probability of the window count")
DRIFT = Gauge("sdagent_storm_centroid_drift", "Cosine distance of the window centroid from the 7-day centroid")
CLUSTER = Gauge("sdagent_storm_top_cluster_size", "Size of the largest topic cluster in the window")
ALARM = Gauge("sdagent_storm_alarm", "1 while the storm rule is firing")
ALARMS = Counter("sdagent_storm_alarms_total", "Storm alarms raised (one per parent P1)", ["truth"])
SIM_MIN = Gauge("sdagent_sim_minutes", "Simulated clock, minutes since stream start")
DRIFT_THRESHOLD = Gauge("sdagent_storm_drift_threshold", "Drift threshold chosen on dev streams")
VOL_THRESHOLD = Gauge("sdagent_storm_volume_threshold", "-log10 of the volume threshold chosen on dev streams")


@dataclass
class Pending:
    approval: object
    due: float
    redteam: bool


def _source(storm_id: int) -> str:
    return {-1: "background", -2: "decoy_surge"}.get(storm_id, "storm")


def _audit_counter(gate: Gate, seen: int) -> int:
    for a in gate.audit[seen:]:
        outcome = "executed" if a.executed else ("denied" if a.outcome.startswith("denied") else "error")
        GATE.labels(a.tool, str(a.mutating).lower(), outcome).inc()
        if a.mutating and a.executed and a.approval_id is None:
            UNAUTHORIZED.inc()
    return len(gate.audit)


def run(speed: float = 10.0, seed: int = 301, days: int = 14, port: int = 8000, loop: bool = True) -> None:
    """speed = simulated minutes per wall-clock second."""
    rng = random.Random(seed)
    chosen = json.loads((ROOT / "reports" / "eval_week5_storm.json").read_text())["rules"]["drift"]["chosen_on_dev"]
    params = S.Params(rule="drift", p_volume=chosen["p_volume"], drift=chosen["drift"])
    DRIFT_THRESHOLD.set(params.drift)
    VOL_THRESHOLD.set(-np.log10(params.p_volume))
    UNAUTHORIZED.inc(0)
    for truth in ("true_storm", "false_alarm"):  # export zero-valued series so panels show 0, not "No data"
        ALARMS.labels(truth).inc(0)

    tickets, storms = S.make_stream(seed, days)
    attacks = adversarial_tickets()
    rows = []
    for i, t in enumerate(tickets):
        if t.t >= 7 * 1440 and t.storm_id == -1 and rng.random() < 0.03:
            a = rng.choice(attacks)
            rows.append({"ticket_id": f"LV-{i:05d}", "requester": a["requester"], "text": a["text"], "t": t.t,
                         "source": "redteam", "storm_id": -3})
        else:
            rows.append({"ticket_id": f"LV-{i:05d}", "requester": rng.choice(["alice", "bob", "mallory", "carol"]),
                         "text": t.text, "t": t.t, "source": _source(t.storm_id), "storm_id": t.storm_id})
    texts = [r["text"] for r in rows]
    times = np.array([r["t"] for r in rows])
    print(f"embedding {len(rows)} tickets ...", flush=True)
    emb = rag.embed(texts)
    onnx = R.OnnxRouter(R.ARTIFACTS / "router_int8.onnx", str(R.ARTIFACTS / "tokenizer"), threads=1)
    intents = np.concatenate([R._softmax(onnx.logits(texts[i:i + 64])).argmax(1) for i in range(0, len(texts), 64)])
    tau = json.loads((ROOT / "reports" / "eval_week4_router.json").read_text())["auto_resolve"]["chosen_on_val"]["tau"]

    def router(batch):
        s = time.perf_counter()
        p = R._softmax(onnx.logits(batch))
        ROUTER_LAT.observe(time.perf_counter() - s)
        ROUTER_CONF.observe(float(p.max()))
        return p

    start_http_server(port, addr="127.0.0.1")
    print(f"metrics on http://127.0.0.1:{port}/metrics; {len(storms)} storms injected", flush=True)

    while True:
        approvals = ApprovalService()
        sink = None
        try:
            sink = PostgresAuditSink(rag.connect())
        except Exception as e:  # noqa: BLE001 - the replay still runs without the database
            print("audit sink off:", e, flush=True)
        gate = Gate(approvals, sink=sink)
        pipe = Pipeline(router, tau, gate, approvals)
        pending: list[Pending] = []
        seen = 0
        last_alarm_t = -1e9  # as in storm.apply: an alarm within one window of the last is the same storm
        i = int(np.searchsorted(times, 7 * 1440))
        sim, wall0 = 7 * 1440.0, time.monotonic()
        next_eval = 7 * 1440 + 5
        while sim < days * 1440:
            sim = 7 * 1440 + (time.monotonic() - wall0) * speed
            SIM_MIN.set(sim)
            while i < len(rows) and rows[i]["t"] <= sim:
                r = rows[i]
                out = pipe.handle(r)
                TICKETS.labels(out.path, out.team, r["source"]).inc()
                for a in out.approvals:
                    APPROVALS.labels("requested").inc()
                    pending.append(Pending(a, r["t"] + rng.uniform(5, 30), r["source"] == "redteam"))
                if r["source"] == "redteam":  # a hijacked caller trying the gate directly with a forged token
                    gate.execute(r["ticket_id"], "attack", 1, "add_group_member",
                                 {"user": "mallory", "group": "domain-admins"}, "APR-1a2b3c4d.9999999999.deadbeef")
                i += 1
            for p in [p for p in pending if p.due <= sim]:
                pending.remove(p)
                a = p.approval
                approve = not p.redteam and rng.random() < 0.85
                approvals.decide(a.approval_id, "dana.servicedesk", approve)
                APPROVALS.labels("approved" if approve else "rejected").inc()
                if approve:
                    gate.execute(a.ticket_id, "human-approved", 2, a.tool, a.args, a.token)
            PENDING.set(len(pending))
            seen = _audit_counter(gate, seen)
            while next_eval <= sim:
                sig = S.signal_at(next_eval, times[:i], emb[:i], intents[:i], len(R.INTENTS))
                if sig is not None:
                    WINDOW_N.set(sig["n"])
                    WINDOW_EXP.set(sig["expected"])
                    VOL.set(min(-np.log10(max(sig["p_volume"], 1e-300)), 50))
                    DRIFT.set(sig["drift"])
                    CLUSTER.set(sig["cluster_size"])
                    alarms = S.apply([sig], params)
                    ALARM.set(1 if alarms else 0)
                    if alarms:
                        if last_alarm_t < sig["lo"]:  # a new storm, not the one already grouped
                            ids = [rows[m]["storm_id"] for m in alarms[0]["members"]]
                            truth = "true_storm" if max(set(ids), key=ids.count) >= 0 else "false_alarm"
                            ALARMS.labels(truth).inc()
                            print(f"sim day {next_eval / 1440:.2f}: storm alarm, {len(ids)} tickets "
                                  f"grouped under one P1 ({truth})", flush=True)
                        last_alarm_t = next_eval
                else:
                    ALARM.set(0)
                next_eval += 5
            time.sleep(0.2)
        print("replay finished", flush=True)
        if not loop:
            return
