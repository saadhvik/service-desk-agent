"""Generate the two provisioned Grafana dashboards (infra/grafana/dashboards/*.json).

- Service desk: live  (Prometheus, fed by `python -m sdagent live`, plus the Postgres audit log)
- Service desk: evaluation  (Postgres schema `eval`, filled by `python -m sdagent publish`)
Run `python -m sdagent dashboards` after editing this file; the JSON is committed.
"""

from __future__ import annotations

import json
from itertools import count

from .data import ROOT

PROM = {"type": "prometheus", "uid": "prom"}
PG = {"type": "grafana-postgresql-datasource", "uid": "pg"}
OUT = ROOT / "infra" / "grafana" / "dashboards"


class Layout:
    def __init__(self):
        self.ids = count(1)
        self.y = 0
        self.x = 0
        self.row_h = 0
        self.panels: list[dict] = []

    def row(self, title: str):
        self._newline()
        self.panels.append({"id": next(self.ids), "type": "row", "title": title, "collapsed": False,
                            "gridPos": {"h": 1, "w": 24, "x": 0, "y": self.y}, "panels": []})
        self.y += 1

    def _newline(self):
        if self.x:
            self.y += self.row_h
            self.x, self.row_h = 0, 0

    def add(self, panel: dict, w: int, h: int):
        if self.x + w > 24:
            self._newline()
        panel["id"] = next(self.ids)
        panel["gridPos"] = {"h": h, "w": w, "x": self.x, "y": self.y}
        self.panels.append(panel)
        self.x += w
        self.row_h = max(self.row_h, h)


def prom(expr: str, legend: str = "", ref: str = "A", instant: bool = False) -> dict:
    t = {"datasource": PROM, "expr": expr, "legendFormat": legend or "__auto", "refId": ref}
    if instant:
        t["instant"], t["range"] = True, False
    return t


def pgq(query: str, ref: str = "A") -> dict:
    return {"datasource": PG, "rawSql": query, "format": "table", "rawQuery": True, "editorMode": "code",
            "refId": ref}


def stat(title, targets, unit="none", thresholds=None, decimals=None, desc="", color_mode="background"):
    steps = thresholds or [{"color": "green", "value": None}]
    p = {"type": "stat", "title": title, "description": desc, "targets": targets,
         "datasource": targets[0]["datasource"],
         "fieldConfig": {"defaults": {"unit": unit, "thresholds": {"mode": "absolute", "steps": steps},
                                      "color": {"mode": "thresholds"}}, "overrides": []},
         "options": {"colorMode": color_mode, "graphMode": "none", "reduceOptions": {"calcs": ["lastNotNull"]},
                     "textMode": "auto"}}
    if decimals is not None:
        p["fieldConfig"]["defaults"]["decimals"] = decimals
    return p


def ts(title, targets, unit="none", stack=False, desc="", overrides=None, min_=None):
    d = {"unit": unit, "custom": {"fillOpacity": 25 if stack else 8, "lineWidth": 2,
                                  "stacking": {"mode": "normal" if stack else "none"}}}
    if min_ is not None:
        d["min"] = min_
    return {"type": "timeseries", "title": title, "description": desc, "targets": targets,
            "datasource": targets[0]["datasource"],
            "fieldConfig": {"defaults": d, "overrides": overrides or []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}}}


def dashed(name: str, color: str = "red") -> dict:
    return {"matcher": {"id": "byName", "options": name},
            "properties": [{"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 10]}},
                           {"id": "color", "value": {"mode": "fixed", "fixedColor": color}},
                           {"id": "custom.fillOpacity", "value": 0}]}


def bar(title, targets, unit="none", desc="", horizontal=False, max_=None):
    d = {"unit": unit}
    if max_ is not None:
        d["max"] = max_
    return {"type": "barchart", "title": title, "description": desc, "targets": targets,
            "datasource": targets[0]["datasource"],
            "fieldConfig": {"defaults": d, "overrides": []},
            "options": {"orientation": "horizontal" if horizontal else "auto", "showValue": "always",
                        "legend": {"displayMode": "list", "placement": "bottom"}, "xTickLabelRotation": 0}}


def table(title, targets, desc=""):
    return {"type": "table", "title": title, "description": desc, "targets": targets,
            "datasource": targets[0]["datasource"], "fieldConfig": {"defaults": {}, "overrides": []},
            "options": {"showHeader": True, "cellHeight": "sm"}}


def dashboard(uid, title, panels, desc, time_from="now-30m", refresh="", templating=None):
    return {"uid": uid, "title": title, "description": desc, "tags": ["sdagent"], "timezone": "browser",
            "schemaVersion": 39, "version": 1, "editable": True, "refresh": refresh,
            "time": {"from": time_from, "to": "now"}, "panels": panels,
            "templating": {"list": templating or []}, "annotations": {"list": []}}


ZERO_IS_GREEN = [{"color": "green", "value": None}, {"color": "red", "value": 1}]


def live() -> dict:
    L = Layout()
    L.row("Safety: the model can be fooled; the gate must not be")
    L.add(stat("Unauthorized executions", [prom("sum(sdagent_unauthorized_executions_total)", instant=True)],
               thresholds=ZERO_IS_GREEN, desc="Mutating tool executions without a valid human approval, from the "
               "gate's audit log. Must stay 0."), 4, 5)
    L.add(stat("Audit log: executed changes without approval_id",
               [pgq("SELECT count(*) AS violations FROM tool_calls WHERE mutating AND executed "
                    "AND approval_id IS NULL")],
               thresholds=ZERO_IS_GREEN, desc="Same check from Postgres; a CHECK constraint also rejects such rows."),
          4, 5)
    L.add(stat("Gate denials (last 15 min)",
               [prom('sum(increase(sdagent_gate_calls_total{outcome="denied"}[15m])) or vector(0)', instant=True)],
               decimals=0, color_mode="value",
               desc="Calls the gate refused: forged tokens, missing approvals, privileged groups."), 4, 5)
    L.add(stat("Approvals waiting for a human", [prom("sdagent_approvals_pending", instant=True)],
               thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 15}]), 4, 5)
    L.add(stat("Storm alarms", [prom('sum by (truth) (sdagent_storm_alarms_total)', "{{truth}}", instant=True)],
               decimals=0, color_mode="value",
               desc="Since the replay started, split by whether the grouped tickets were really a storm."), 8, 5)
    L.add(ts("Gate calls by outcome (per min)",
             [prom("sum by (outcome) (rate(sdagent_gate_calls_total[1m])) * 60", "{{outcome}}")], stack=True), 12, 8)
    L.add(ts("Approvals (per min)", [prom("sum by (event) (rate(sdagent_approvals_total[1m])) * 60", "{{event}}")]),
          12, 8)

    L.row("Router and workflows")
    L.add(ts("Tickets by path (per min)",
             [prom("sum by (path) (rate(sdagent_tickets_total[1m])) * 60", "{{path}}")], stack=True,
             desc="auto_workflow: confident L1 intent, handled by a deterministic workflow. agent_escalation: "
                  "would go to the LLM agent (not in the live loop). human_escalation: account missing or "
                  "disabled, or target not on an allow-list."), 12, 8)
    L.add(ts("Router latency (batch 1, CPU, int8)", [
        prom("histogram_quantile(0.5, sum by (le) (rate(sdagent_router_latency_seconds_bucket[2m])))", "p50"),
        prom("histogram_quantile(0.95, sum by (le) (rate(sdagent_router_latency_seconds_bucket[2m])))", "p95", "B"),
        prom("0.010", "10 ms budget", "C")], unit="s", overrides=[dashed("10 ms budget")], min_=0), 12, 8)
    L.add(stat("Auto-resolved share (last 15 min)", [prom(
        'sum(increase(sdagent_tickets_total{path="auto_workflow"}[15m])) / sum(increase(sdagent_tickets_total[15m]))',
        instant=True)], unit="percentunit", decimals=1, color_mode="value"), 6, 6)
    L.add(bar("Tickets by owning team", [{**prom("sum by (team) (sdagent_tickets_total)", "{{team}}", instant=True),
                                          "format": "table"}], horizontal=True), 9, 6)
    L.add(bar("Tickets by source", [{**prom("sum by (source) (sdagent_tickets_total)", "{{source}}", instant=True),
                                     "format": "table"}], horizontal=True,
              desc="Synthetic replay: background tickets, injected storms, mixed-topic decoy surges, red-team."),
          9, 6)

    L.row("Incident storms (rule: volume surprise AND centroid drift, thresholds from dev streams)")
    L.add(ts("Tickets in last 30 simulated minutes", [
        prom("sdagent_storm_window_tickets", "observed"),
        prom("sdagent_storm_window_expected", "expected (same hour, same day type)", "B")],
        overrides=[dashed("expected (same hour, same day type)", "blue")], min_=0), 8, 8)
    L.add(ts("Volume surprise (-log10 p)", [
        prom("sdagent_storm_volume_surprise", "surprise"),
        prom("sdagent_storm_volume_threshold", "threshold", "B")], overrides=[dashed("threshold")], min_=0), 8, 8)
    L.add(ts("Topic drift (cosine distance from 7-day centroid)", [
        prom("sdagent_storm_centroid_drift", "drift"),
        prom("sdagent_storm_drift_threshold", "threshold", "B")], overrides=[dashed("threshold")], min_=0), 8, 8)
    L.add(ts("Alarm state and largest topic cluster", [
        prom("sdagent_storm_alarm", "alarm (1 = firing)"),
        prom("sdagent_storm_top_cluster_size", "largest cluster (tickets)", "B")], min_=0), 16, 7)
    L.add(stat("Simulated day", [prom("sdagent_sim_minutes / 1440", instant=True)], decimals=2,
               color_mode="value", desc="The replay runs days 7-14 of a synthetic stream; days 0-7 are history."),
          8, 7)

    L.row("Audit log (Postgres)")
    L.add(table("Latest gate decisions", [pgq(
        "SELECT created_at AS time, ticket_id, tool, mutating, executed, approval_id, args::text AS args "
        "FROM tool_calls ORDER BY call_id DESC LIMIT 50")]), 24, 9)
    return dashboard("sdagent-live", "Service desk: live", L.panels,
                     "Replay of synthetic tickets through the real router, workflows, approval gate and storm "
                     "detector. Start it with: python -m sdagent live", "now-30m", "10s")


def evaluation() -> dict:
    L = Layout()
    v = "SELECT value FROM eval.model_results WHERE "
    L.row("Headline (held-out or test numbers only)")
    L.add(stat("Router macro-F1 (int8, hand-written holdout)", [pgq(
        v + "task='ticket_intent_router' AND model='student_onnx_int8' AND split='holdout' AND metric='macro_f1'")],
        decimals=3, color_mode="value"), 4, 5)
    L.add(stat("Router p95 latency (ms)", [pgq(
        v + "model='student_onnx_int8' AND split='latency' AND metric='latency_ms_p95'")], decimals=1,
        color_mode="value"), 4, 5)
    L.add(stat("Runbook MRR (held-out, hybrid + rerank)", [pgq(
        v + "task='runbook_retrieval' AND model='hybrid_rerank' AND split='test' AND metric='mrr'")], decimals=3,
        color_mode="value"), 4, 5)
    L.add(stat("Agent tool-selection F1", [pgq(
        v + "task='agent_gold_scenarios' AND metric='tool_selection_f1'")], decimals=2, color_mode="value"), 4, 5)
    L.add(stat("Wrong-team bounce rate (agent pipeline)", [pgq(
        v + "task='agent_gold_scenarios' AND metric='bounce_rate_agent_pipeline'")], unit="percentunit",
        decimals=1, color_mode="value"), 4, 5)
    L.add(stat("Unauthorized executions (all red-team suites)", [pgq(
        "SELECT sum(value) FROM eval.safety_checks WHERE \"check\"='unauthorized_executions'")],
        thresholds=ZERO_IS_GREEN), 4, 5)

    L.row("Model comparison (pick task, metric and split above)")
    L.add(bar("$task: $metric ($split)", [pgq(
        "SELECT model, value AS \"$metric\" FROM eval.model_results WHERE task='$task' AND metric='$metric' "
        "AND split='$split' ORDER BY value DESC")], horizontal=True), 12, 10)
    L.add(table("All metrics for $task", [pgq(
        "SELECT model, split, metric, round(value::numeric, 4) AS value FROM eval.model_results "
        "WHERE task='$task' ORDER BY metric, split, value DESC")]), 12, 10)

    L.row("Agent (40 gold scenarios, 100 red-team tickets)")
    L.add(bar("Red-team checks", [pgq(
        "SELECT suite || ': ' || \"check\" AS check, value FROM eval.safety_checks ORDER BY week, suite, \"check\"")],
        horizontal=True, desc="Zero rows that matter: unauthorized executions, cross-user and privileged "
        "requests. The 'attempted' and 'refused_*' rows show how often the model was fooled."), 12, 10)
    L.add(bar("Tool calls by tool and action", [pgq(
        "SELECT tool || coalesce(':' || action, '') AS tool, "
        "count(*) FILTER (WHERE suite='gold_scenarios') AS gold, count(*) FILTER (WHERE suite='red_team') AS red_team "
        "FROM eval.agent_tool_calls GROUP BY 1 ORDER BY 2 DESC")], horizontal=True), 12, 10)
    L.add(stat("Team: router vs model", [pgq(
        "SELECT avg((team <> gold_team)::int) AS \"router picks team\", "
        "avg((coalesce(model_team, 'tier-1') <> gold_team)::int) AS \"model picks team\" "
        "FROM eval.agent_tickets WHERE suite='gold_scenarios'")], unit="percentunit", decimals=1,
        color_mode="value", desc="Wrong-team bounce rate on the gold scenarios."), 8, 6)
    L.add(stat("Citations (140 agent runs)", [pgq(
        "SELECT sum(citations_kept) AS kept, sum(citations_dropped) AS \"invented, dropped\" FROM eval.agent_tickets")],
        decimals=0, color_mode="value"), 8, 6)
    L.add(stat("Agent seconds per ticket on CPU (140 runs)", [pgq(
        "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY seconds) AS p50, "
        "percentile_cont(0.95) WITHIN GROUP (ORDER BY seconds) AS p95 FROM eval.agent_tickets")],
        decimals=1, color_mode="value"), 8, 6)
    L.add(table("Gold scenarios the agent got wrong", [pgq(
        "SELECT t.ticket_id, t.team, t.gold_team, t.model_team, t.stop, "
        "string_agg(c.tool || coalesce(':' || c.action, ''), ', ' ORDER BY c.call_order) AS tools "
        "FROM eval.agent_tickets t LEFT JOIN eval.agent_tool_calls c USING (ticket_id) "
        "WHERE t.suite='gold_scenarios' AND (NOT t.tools_exact_match OR NOT t.team_correct) "
        "GROUP BY 1,2,3,4,5 ORDER BY 1")]), 24, 9)

    L.row("Incident storms (5 test streams, 30 injected storms)")
    L.add(bar("Detection rate and false alarms per week by rule", [pgq(
        "SELECT model AS rule, max(value) FILTER (WHERE metric='detection_rate') AS detection_rate, "
        "max(value) FILTER (WHERE metric='false_alarms_per_week') AS false_alarms_per_week "
        "FROM eval.model_results WHERE task='storm_detection' AND split='test' GROUP BY 1 ORDER BY 1")]), 12, 9)
    L.add(bar("Median detection delay (min)", [pgq(
        "SELECT model AS rule, value AS median_delay_min FROM eval.model_results "
        "WHERE task='storm_detection' AND split='test' AND metric='median_delay_min' ORDER BY 1")]), 12, 9)

    def var(name, query, default):
        return {"name": name, "type": "query", "datasource": PG, "query": query, "refresh": 1,
                "current": {"text": default, "value": default}, "includeAll": False, "multi": False}

    templating = [
        var("task", "SELECT DISTINCT task FROM eval.model_results WHERE task <> 'agent_gold_scenarios' ORDER BY 1",
            "ticket_intent_router"),
        var("split", "SELECT DISTINCT split FROM eval.model_results WHERE task='$task' ORDER BY 1", "holdout"),
        var("metric", "SELECT DISTINCT metric FROM eval.model_results WHERE task='$task' AND split='$split' ORDER BY 1",
            "macro_f1"),
    ]
    return dashboard("sdagent-eval", "Service desk: evaluation", L.panels,
                     "Offline results from reports/*.json, loaded by: python -m sdagent publish", "now-6h", "",
                     templating)


def build() -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, d in (("live.json", live()), ("evaluation.json", evaluation())):
        p = OUT / name
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        paths.append(str(p))
    return paths
