import json
import re

import psycopg
import pytest

from sdagent import dashboards, publish, rag


def panels(d):
    return [p for p in d["panels"] if p["type"] != "row"]


def test_dashboards_are_committed_and_current():
    for name, d in (("live.json", dashboards.live()), ("evaluation.json", dashboards.evaluation())):
        committed = json.loads((dashboards.OUT / name).read_text(encoding="utf-8"))
        assert committed == d, f"{name} is stale: run python -m sdagent dashboards"


def test_layout_has_unique_ids_and_no_overlaps():
    for d in (dashboards.live(), dashboards.evaluation()):
        ids = [p["id"] for p in d["panels"]]
        assert len(ids) == len(set(ids))
        cells = set()
        for p in d["panels"]:
            g = p["gridPos"]
            assert g["x"] + g["w"] <= 24
            for x in range(g["x"], g["x"] + g["w"]):
                for y in range(g["y"], g["y"] + g["h"]):
                    assert (x, y) not in cells, f"overlap at {p['title']}"
                    cells.add((x, y))


def test_every_panel_query_names_a_known_datasource():
    for d in (dashboards.live(), dashboards.evaluation()):
        for p in panels(d):
            for t in p["targets"]:
                assert t["datasource"]["uid"] in {"prom", "pg"}
                assert t.get("expr") or t.get("rawSql")


def test_live_prometheus_queries_only_use_exported_metrics():
    from sdagent import live

    exported = {m._name for m in vars(live).values() if hasattr(m, "_name") and hasattr(m, "_type")}
    exported |= {n + suffix for n in exported for suffix in ("_total", "_bucket")}
    for p in panels(dashboards.live()):
        for t in p["targets"]:
            for name in re.findall(r"sdagent_[a-z_]+", t.get("expr", "")):
                assert name in exported, name


def _db():
    try:
        return rag.connect()
    except psycopg.OperationalError:
        pytest.skip("Postgres not running")


def test_evaluation_sql_runs_against_published_tables():
    conn = _db()
    publish.run()
    subs = {"$task": "ticket_intent_router", "$metric": "macro_f1", "$split": "holdout"}
    with conn.cursor() as cur:
        for p in panels(dashboards.evaluation()) + panels(dashboards.live()):
            for t in p["targets"]:
                if "rawSql" in t:
                    q = t["rawSql"]
                    for k, v in subs.items():
                        q = q.replace(k, v)
                    cur.execute(q)
                    assert cur.fetchall() is not None, p["title"]
