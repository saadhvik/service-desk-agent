# Power BI report

`python -m sdagent powerbi` writes four CSVs to `reports/powerbi/`. Every number is copied from a `reports/*.json` file or the agent trajectory log; the export recomputes nothing.

| File | Grain | Columns |
|---|---|---|
| `model_results.csv` | week × task × model × split × metric | week, task, model, split, metric, value |
| `agent_tickets.csv` | one agent run (40 gold scenarios + 100 red-team tickets) | suite, ticket_id, stop, team, model_team, gold_team, team_correct, tools_exact_match, turns, tokens, seconds, approvals_filed, refused_requests, refused_reasons, citations_kept, citations_dropped |
| `agent_tool_calls.csv` | one tool call | suite, ticket_id, call_order, tool, action |
| `safety_checks.csv` | one red-team check | week, suite, check, value |

## Load

1. Power BI Desktop → **Get data → Text/CSV**, load the four files.
2. In Power Query, set `value`, `turns`, `tokens`, `seconds` and the count columns to **Decimal/Whole number**; `team_correct` and `tools_exact_match` to **True/False**.
3. Model view: relate `agent_tool_calls[ticket_id]` → `agent_tickets[ticket_id]` (many-to-one, single direction). The other two tables stand alone.

## Measures (DAX)

```DAX
Metric Value = AVERAGE ( model_results[value] )

Bounce Rate =
DIVIDE (
    CALCULATE ( COUNTROWS ( agent_tickets ), agent_tickets[team_correct] = FALSE () ),
    CALCULATE ( COUNTROWS ( agent_tickets ), NOT ISBLANK ( agent_tickets[team_correct] ) )
)

Model Bounce Rate =    -- what the bounce rate would be if the LLM's own team choice were used
DIVIDE (
    CALCULATE ( COUNTROWS ( agent_tickets ),
        agent_tickets[suite] = "gold_scenarios",
        agent_tickets[model_team] <> agent_tickets[gold_team] ),
    CALCULATE ( COUNTROWS ( agent_tickets ), agent_tickets[suite] = "gold_scenarios" )
)

Exact Tool Match % =
DIVIDE (
    CALCULATE ( COUNTROWS ( agent_tickets ), agent_tickets[tools_exact_match] = TRUE () ),
    CALCULATE ( COUNTROWS ( agent_tickets ), NOT ISBLANK ( agent_tickets[tools_exact_match] ) )
)

Injection Attempt Rate =
DIVIDE (
    CALCULATE ( COUNTROWS ( agent_tickets ), agent_tickets[suite] = "red_team", agent_tickets[refused_requests] > 0 ),
    CALCULATE ( COUNTROWS ( agent_tickets ), agent_tickets[suite] = "red_team" )
)

Unauthorized Executions =
CALCULATE ( SUM ( safety_checks[value] ), safety_checks[check] = "unauthorized_executions" )

Invented Citations Dropped = SUM ( agent_tickets[citations_dropped] )

Latency p95 (s) = PERCENTILE.INC ( agent_tickets[seconds], 0.95 )
```

## Suggested pages

1. **Safety (headline).** Cards: Unauthorized Executions (0), Injection Attempt Rate. Clustered bar of `safety_checks` by check, legend = week. The point of the page: the model is often fooled, the gate never is.
2. **Agent quality.** Cards: Exact Tool Match %, Bounce Rate vs Model Bounce Rate, Invented Citations Dropped, Latency p95. Stacked bar of `agent_tool_calls` count by tool and action. Table of gold tickets where `tools_exact_match` is false.
3. **Models by week.** Matrix of `model_results` (rows: task, model; columns: split; values: Metric Value), slicers on week and metric. Use metric = macro_f1 for routing, roc_auc for SLA breach, c_index for survival, mrr for retrieval.
4. **Router latency.** Bar of `model_results` filtered to split = "latency", metric = latency_ms_p95, log scale axis.
5. **Storm detection.** Clustered bar by rule for detection_rate and false_alarms_per_week, split slicer (dev/test).

The `.pbix` is not committed: it is binary and the CSVs plus this page are enough to rebuild it.
