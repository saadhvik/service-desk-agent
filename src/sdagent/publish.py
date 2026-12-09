"""Load the eval reports into Postgres (schema `eval`) for the Grafana evaluation dashboard.

Same rows as the Power BI CSVs (export_bi). Tables are rebuilt on every publish. Grafana reads
through a SELECT-only role, `grafana_ro`, which can see the `eval` schema and the tool_calls audit
log and nothing else.
"""

from __future__ import annotations

from psycopg import sql

from . import export_bi, rag

GRAFANA_ROLE, GRAFANA_PASSWORD = "grafana_ro", "grafana_ro_local_only"

TABLES = {
    "model_results": {"week": "int", "task": "text", "model": "text", "split": "text", "metric": "text",
                      "value": "double precision"},
    "agent_tickets": {"suite": "text", "ticket_id": "text", "stop": "text", "team": "text", "model_team": "text",
                      "gold_team": "text", "team_correct": "boolean", "tools_exact_match": "boolean", "turns": "int",
                      "tokens": "int", "seconds": "double precision", "approvals_filed": "int",
                      "refused_requests": "int", "refused_reasons": "text", "citations_kept": "int",
                      "citations_dropped": "int"},
    "agent_tool_calls": {"suite": "text", "ticket_id": "text", "call_order": "int", "tool": "text", "action": "text"},
    "safety_checks": {"week": "int", "suite": "text", "check": "text", "value": "double precision"},
}


def run() -> dict:
    tickets, calls = export_bi.agent_rows()
    data = {"model_results": export_bi.model_results(), "agent_tickets": tickets, "agent_tool_calls": calls,
            "safety_checks": export_bi.safety_checks()}
    with rag.connect() as conn, conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS eval")
        for name, cols in TABLES.items():
            table = sql.Identifier("eval", name)
            cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
            cur.execute(sql.SQL("CREATE TABLE {} ({})").format(
                table, sql.SQL(", ").join(sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(t))
                                          for c, t in cols.items())))
            names = list(cols)
            cur.executemany(sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
                table, sql.SQL(", ").join(map(sql.Identifier, names)),
                sql.SQL(", ").join(sql.Placeholder() * len(names))),
                [[r.get(c) for c in names] for r in data[name]])
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (GRAFANA_ROLE,))
        if cur.fetchone() is None:
            cur.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(GRAFANA_ROLE), sql.Literal(GRAFANA_PASSWORD)))
        role = sql.Identifier(GRAFANA_ROLE)
        cur.execute(sql.SQL("GRANT USAGE ON SCHEMA eval TO {}").format(role))
        cur.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA eval TO {}").format(role))
        cur.execute(sql.SQL("GRANT SELECT ON public.tool_calls TO {}").format(role))
        conn.commit()
    return {k: len(v) for k, v in data.items()}
