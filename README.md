# Service Desk Agent

An IT service desk system with four parts:
- it predicts SLA breaches at ticket creation;
- it routes tickets to the right team;
- it detects incident storms;
- it resolves routine tickets with tools, under human approval for anything that changes state.

Status: **week 3 of 6**. Data audit, SLA-breach and survival models, tabular routing, and versioned runbook retrieval are done. The router, tools, agent and storm detection come next.

## Week 3: change-aware runbook retrieval

Source: `reports/eval_week3.json`. Code: `src/sdagent/rag.py`.

### Corpus

176 documents, 440 chunks, each fetched at a pinned commit and stored with its source URL and SHA:

| Source | Docs | Licence |
|---|---|---|
| prometheus-operator/runbooks (Kubernetes alert runbooks) | 108 | Apache-2.0 |
| kubernetes/website, `docs/tasks/debug` | 17 | CC BY 4.0 |
| PostgreSQL `errcodes.txt`, one doc per SQLSTATE class | 43 | PostgreSQL License |
| Service desk SOPs in `docs/sops/` | 8 | Written for this project; no public source exists |

AWS docs were left out: the `awsdocs` repos were archived in June 2023. Indexing stale docs is exactly the failure this system exists to prevent.

### Versioning

Every document has a content hash.
- **Unchanged:** re-ingesting an unchanged corpus writes nothing (176 unchanged, 0 written).
- **Changed:** a changed document gets a new version in one transaction. The old chunks are closed with `valid_to = now()` and kept for audit; the new chunks are inserted.
- **Removed:** a document that disappears from its source is closed.
- **Enforcement:** retrieval reads only open rows, and a partial unique index allows one live version per chunk.

`tests/test_rag.py` runs against the real database. It updates a runbook, then checks that **every** retrieval mode never returns the old text.

### Retrieval quality

The query sets were written by me, the builder, not taken from real users.
- **Dev set:** 60 queries, committed before the first run.
- **Held-out set:** 30 queries, committed before it was ever scored.

Queries come in three kinds:
- exact error codes (SQLSTATE, browser certificate errors);
- paraphrased tickets that avoid the runbook's wording;
- alert names.

Metrics are document-level. Embeddings are bge-small-en-v1.5; the re-ranker is ms-marco-MiniLM-L6-v2.

| Mode | Dev MRR | Held-out MRR | Held-out Recall@10 | Held-out nDCG@10 | p50 latency |
|---|---|---|---|---|---|
| BM25 | 0.599 | 0.656 | 0.800 | 0.689 | 9 ms |
| Dense | 0.786 | 0.750 | 0.900 | 0.787 | 27 ms |
| Hybrid (BM25 + dense + exact codes, RRF) | 0.742 | 0.797 | 0.867 | 0.814 | 35 ms |
| Hybrid + cross-encoder re-rank | 0.765 | **0.850** | 0.900 | **0.863** | 714 ms |
| Adaptive: hybrid if the query has an error code, else dense | **0.828** | 0.779 | 0.900 | 0.809 | 28 ms |

What this shows, plainly:
- **Exact codes need the keyword side.** Every fused mode reaches MRR 1.0 on error-code queries in both sets. Dense alone reaches 0.83–0.91.
- **Fusion dilutes dense on paraphrased tickets.** On dev, paraphrase MRR falls from 0.714 to 0.547. That is why the adaptive mode was chosen.
- **The dev choice did not win on the held-out set.** There, the re-ranked hybrid was best. With 30 queries, a gap of 0.05–0.07 MRR comes down to a few queries, so no mode is clearly best yet. A larger held-out set will decide the default.
- **The re-ranker costs about 25 times the latency.** That is affordable inside the agent loop, where an LLM call takes seconds, but not for the sub-10 ms router.
- **Known failure:** queries that are only an alert name (e.g. `KubeletTooManyPods`) sometimes miss in dense mode. CamelCase identifiers are not treated as codes yet, and that change will be tested on new queries.

## Week 2 results

Source: `reports/eval_week2.json`.

**Setup:**
- UCI incidents whose first event is `New`, split by open date: train 11,149, validation 1,968, test 3,280 (2016-05-12 to 2017-02-15).
- Validation is used only for early stopping, temperature scaling and the one LightGBM setting choice described below.
- Neural results are the mean of 3 seeds.

**Features**, all known when the ticket is opened:
- the ticket's own fields;
- hour and day of week;
- queue depth (incidents open at that moment);
- how many incidents the caller raised before.

### Routing to assignment group (64 groups seen in training)

| Model | Macro-F1 | Accuracy | Top-2 | ECE |
|---|---|---|---|---|
| Majority prior | 0.008 | 0.384 | 0.436 | 0.021 |
| Category lookup | 0.056 | 0.416 | 0.554 | 0.046 |
| LightGBM | 0.215 | 0.553 | 0.718 | 0.039 |
| PyTorch embedding MLP | **0.253** | 0.550 | **0.724** | 0.035 |

**Temperature scaling made calibration slightly worse on the test period:**
- LightGBM ECE went from 0.039 to 0.063.
- The MLP went from 0.035 to 0.039.

The temperature is fitted on the validation period, and the group mix drifts over time, so it doesn't carry over. Calibration has to be re-fitted on recent data in production. The uncalibrated numbers are reported above.

**LightGBM needed regularization.** With default settings it stopped after 2 trees, because high-cardinality IDs (caller, opener) overfit at once. The regularized setting was picked from 3 candidates by validation log loss.

### SLA breach at creation (test breach rate 28.8%)

| Model | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| Breach rate by priority | 0.536 | 0.330 | 0.233 | 0.189 |
| LightGBM | **0.718** | 0.455 | 0.194 | 0.044 |
| LightGBM without queue depth | 0.710 | **0.501** | **0.185** | **0.016** |
| PyTorch embedding MLP | 0.693 | 0.473 | 0.189 | 0.029 |

**Queue depth didn't hold up.** It carries 51% of LightGBM's split gain, but on its own it scores 0.482 AUC on the test period, and removing it improves PR-AUC, Brier and calibration. It most likely stands in for a time trend in the training period: the miss rate falls from 41.9% overall to 28.8% in the test period. I found this on the test set, so the full model stays as the headline row, and from now on feature choices are made on validation only.

### Time to resolution (survival; 0.3% of test tickets still open)

| Model | C-index | Integrated Brier (4, 24, 96, 336 h) |
|---|---|---|
| Kaplan-Meier, no features | 0.500 | 0.209 |
| Cox PH (low-cardinality fields) | 0.633 | 0.194 |
| PyTorch discrete-time hazard net | **0.652** | **0.177** |

The hazard net's P(still open at 96 h) scores 0.671 AUC as a breach predictor, even though it was never trained on the SLA label.

**Why breach and survival are separate models.** `made_sla` is not a fixed deadline: for Moderate priority, the best single resolution-time cut-off (91 h) matches it only 90.2% of the time.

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
uv run python -m sdagent all        # download data, data cards, baselines, week-2 models (~1 min on CPU)
uv run pytest -q
docker compose -f infra/docker-compose.yml up -d   # Postgres+pgvector, Redis, Prometheus, Grafana
uv run python -m sdagent week3      # fetch runbooks at pinned commits, ingest, run retrieval evals
```

## Safety design

Every tool call is written to `tool_calls`. A database `CHECK` constraint rejects any executed mutating call without an `approval_id`. Approvals are therefore enforced by the database, not by the prompt. Ticket text is treated as untrusted input.

## Plan

| Week | Deliverable |
|---|---|
| 1 | Data cards, leakage checks, infrastructure, baseline evals (done) |
| 2 | SLA breach, survival and tabular routing models (done) |
| 3 | Versioned runbook RAG with hybrid search and a tombstone test (done) |
| 4 | Text router (distilled, ONNX), deterministic tools, approval queue, red-team CI |
| 5 | LangGraph agent with step and token budgets; storm detection on injected storms |
| 6 | Grafana dashboard, write-up |

## Data licences

- UCI 498: CC BY 4.0.
- mindweave sample: CC-BY-NC-4.0, so this repo is non-commercial.

Raw data is downloaded by `python -m sdagent fetch` and is not committed.
