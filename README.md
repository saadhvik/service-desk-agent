# Service Desk Agent

An IT service desk system with four parts:
- it predicts SLA breaches at ticket creation;
- it routes tickets to the right team;
- it detects incident storms;
- it resolves routine tickets with tools, under human approval for anything that changes state.

Status: **week 1 of 6**. Data audit, leakage checks, infrastructure and baseline evals are done. No learned models yet.

## What the data allows (and doesn't)

The full audit is in [docs/data_cards.md](docs/data_cards.md), generated from the data.

**UCI incident log** (real ServiceNow audit log, CC BY 4.0):
- **No ticket text.** Routing and SLA models trained on it use categorical process fields only.
- **Leakage found.** `closed_at`, `resolved_by` and `closed_code` are filled on the very first event, back-filled from the final record. They are excluded from features.
- **Population.** Only the 16,397 incidents whose first logged event is `New` are used, because only those give a true creation-time snapshot.

**mindweave help-desk sample** (synthetic, CC-BY-NC-4.0):
- 1,000 tickets, but only 56 distinct summary texts.
- It contains no outage tickets.
- It is not used to train or score the text router.

## Baselines to beat

Source: `reports/eval_baselines.json`. Time-ordered split: train on the first 80% of incidents by open date, test on the last 20%.

| Routing model (71 groups) | Macro-F1 | Accuracy | Top-2 | ECE |
|---|---|---|---|---|
| Majority prior | 0.008 | 0.384 | 0.437 | 0.024 |
| Category lookup | 0.063 | 0.419 | 0.568 | 0.044 |

Two more baselines on the same test period:
- **Historical bounce rate:** 47.4% of incidents were reassigned at least once.
- **SLA miss rate:** 28.8%.

## Run it

```powershell
uv sync
uv run python -m sdagent all        # download data, write data cards, run baseline evals
uv run pytest -q
docker compose -f infra/docker-compose.yml up -d   # Postgres+pgvector, Redis, Prometheus, Grafana
```

## Safety design

Every tool call is written to `tool_calls`. A database `CHECK` constraint rejects any executed mutating call without an `approval_id`. Approvals are therefore enforced by the database, not by the prompt. Ticket text is treated as untrusted input.

## Plan

| Week | Deliverable |
|---|---|
| 1 | Data cards, leakage checks, infrastructure, baseline evals (done) |
| 2 | SLA survival model (vs Cox baseline) and tabular routing (vs baselines above) |
| 3 | Versioned runbook RAG with hybrid search and a tombstone test |
| 4 | Text router (distilled, ONNX), deterministic tools, approval queue, red-team CI |
| 5 | LangGraph agent with step and token budgets; storm detection on injected storms |
| 6 | Grafana dashboard, write-up |

## Data licences

- UCI 498: CC BY 4.0.
- mindweave sample: CC-BY-NC-4.0, so this repo is non-commercial.

Raw data is downloaded by `python -m sdagent fetch` and is not committed.
