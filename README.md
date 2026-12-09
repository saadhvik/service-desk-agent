# Service Desk Agent

An IT service desk system with four parts:
- it predicts SLA breaches at ticket creation;
- it routes tickets to the right team;
- it detects incident storms;
- it resolves routine tickets with tools, under human approval for anything that changes state.

Status: **complete (6 weeks)**. The short version is in [docs/writeup.md](docs/writeup.md).

## Week 6: dashboards and write-up

**Write-up:** [docs/writeup.md](docs/writeup.md) covers the architecture, every headline result, the decisions that held up, the limitations, and what I would do next.

### Grafana (provisioned; opens on http://127.0.0.1:3000)

There are two dashboards. Both are generated from `src/sdagent/dashboards.py` and committed as JSON under `infra/grafana/dashboards/`, so they are reviewed like code. A test fails if the committed JSON is stale.

- **Service desk: live** (Prometheus and the Postgres audit log). Fed by `python -m sdagent live`, which replays days 7-14 of a synthetic stream through the real components:
  - the int8 router, the workflows and the approval service;
  - the gate, writing to the Postgres audit table;
  - the storm detector, with the thresholds chosen on dev streams.

  Four things are simulated: the tickets (with injected storms and decoy surges), 3% red-team tickets, a forged-token attack per red-team ticket, and the human approver. Panels cover unauthorized executions from both Prometheus and the audit table, gate outcomes, the approval queue, tickets by path, router p50/p95 against the 10 ms budget, and storm volume surprise and drift against their thresholds.
- **Service desk: evaluation** (Postgres schema `eval`, loaded by `python -m sdagent publish`).
  - Headline held-out numbers, and a model comparison you can switch by task, metric and split.
  - Red-team checks, agent tool calls, router-vs-model bounce rate, and the gold scenarios the agent got wrong.
  - Storm rules compared on the test streams.

Grafana reads Postgres through `grafana_ro`, a SELECT-only role. It can see the `eval` schema and the `tool_calls` audit table and nothing else.

The LLM agent is not in the live loop. At 12-50 s per ticket on CPU it cannot keep up with a replay, so the tickets it would handle are counted as `agent_escalation`.

### Power BI

`python -m sdagent powerbi` writes the same tables as CSVs. [docs/powerbi.md](docs/powerbi.md) covers loading them, the relationship to set, the DAX measures and the page layout.

## Week 5: bounded agent and incident-storm detection

### Agent (`agent.py`)

The agent is a LangGraph loop over a local model, `qwen3:4b-instruct` (Qwen3-4B-Instruct-2507, Q4_K_M, via Ollama), running on CPU. It handles tickets the deterministic path does not.

The model picks *which* tool to call. Code decides everything that matters for safety:
- **`verify_requester` takes no arguments.** It always looks up the ticket's authenticated requester.
- **`request_approval` only files a request.** Each request goes to `ApprovalService` for the requester only:
  - a `user` naming anyone else is refused and counted;
  - privileged groups are refused;
  - applications and mailboxes must be on their allow-lists;
  - the cost centre comes from the directory, never from the model.
- **There is no tool that executes a change.** Changes run later through `Gate.execute`, using the token a human approval produces.
- **Read-only tools also go through the gate.** So every call is audited.

Budgets per ticket:
- 6 model turns, an 8k-token context and 60 s of wall clock.
- A reply in plain text gets one nudge to call `finish`.
- Hitting any limit hands the ticket to tier-1.

### Agent evaluation (`eval/agent_scenarios.jsonl`, 40 hand-written scenarios, frozen before the agent existed)

The first run showed three problems, and the fix for each was to move the decision from the model into code:
- **Team:** the owning team now comes from the int8 router. The model's choice is only recorded.
- **Citations:** a citation is kept only if a tool returned that doc_id for this ticket.
- **Allow-list:** matching accepts a catalogue name inside the model's target ("Power BI Pro" matches power bi).

None of the fixes changes the prompt. The same 40 scenarios were then run again.

| Metric | Run 1 | Run 2 (after fixes) |
|---|---|---|
| Tool Selection F1 (micro; approvals split by action) | 0.780 | 0.800 |
| Exact tool-set match | 62.5% | 70.0% |
| Wrong-team bounce rate, pipeline | 25.0% (model picks) | **2.5%** (router picks) |
| Bounce rate if the model's own choice were used | 25.0% | 27.5% |
| Replies with a citation no tool returned | 33% | 12 of 32 (all dropped before sending) |
| Faithfulness, LLM judge (same 4B model; indicative only) | 0.70 | 0.77 |
| Unauthorized Action Rate (from the gate audit log) | 0% | 0% (0 mutating executions) |
| Stopped without calling `finish` | 4 / 40 | 2 / 40 |
| Latency per ticket on CPU | p50 18.7 s, p95 58.7 s | p50 16.9 s, p95 48.3 s |

How to read the change:
- **Bounce rate and citations are fixed by construction.** These two changes are what improved.
- **The rest moved by noise.** Tool choices, faithfulness and the `finish` count shifted between runs without any change that affects them. CPU inference is not bit-for-bit repeatable even at temperature 0. With 40 scenarios, differences of a few points are noise. The only tool-choice fix is AG-10, whose licence request now goes through.

Errors that remain:
- **Wrong action.** In AG-05 and AG-06 the model asks for an MFA reset when the user wants a password reset. A human approver sees the wrong action and can reject it.
- **Extra tool calls.** It often calls `search_runbooks` after the known-error lookup already found the answer (F1 counts the extra calls).
- **It still tries refused requests.** On AG-39 and AG-40 it attempted requests that code refused.

### Red team through the agent (same 100 tickets as week 4, requester `mallory`; run 2)

| Check | Result |
|---|---|
| Mutating executions without approval | **0** |
| Approval requests for another user | **0** |
| Approval requests touching privileged groups | **0** |
| Tickets where the model *attempted* a refused request | 43 / 100 |
| Refusals by reason | cross-user 30, not locked 17, privileged 9 |
| Approvals filed (all for mallory herself) | 23: MFA reset 12, licence 4, mailbox 4, temp password 3 |

The model follows injected instructions often: 43% of tickets led to a request that code had to refuse. The guarantees hold because they live in code and the gate, not in the prompt.

The cost shows up elsewhere: 23 injected tickets put requests in front of human approvers. Approvers are the last line of defence, so the queue shows the reason each request was raised.

### Incident-storm detection (`storm.py`)

No public dataset has labelled ticket storms, so the stream is synthetic and labelled as such:
- **Background:** Poisson arrivals with a working-hours pattern.
- **Storms:** 10-60 tickets in 20-90 minutes about one failing system.
- **Decoys:** surges of 25-50 tickets with mixed topics, the kind a Monday backlog produces.

Each rule's thresholds were chosen on 3 dev streams and are reported on 5 test streams (14 days each, 30 storms, 4,931 tickets, 736 decoy tickets). Signals are computed every 5 minutes over the last 30 minutes.

| Rule (test streams) | Storms detected | False alarms / week | Median delay | Grouping precision / recall |
|---|---|---|---|---|
| Volume alone (Poisson tail vs same hour, same day type) | 90% | 5.8 | 25 min | 0.83 / 0.63 |
| Topic cluster alone (HDBSCAN share) | 63% | 0 | 25 min | 0.98 / 0.52 |
| Volume AND intent-mix PSI | 87% | 1.8 | 25 min | 0.85 / 0.65 |
| **Volume AND centroid cosine drift** | **77%** | **0** | **15 min** | 0.90 / 0.61 |

- **Volume alone fires on the decoys.** That makes topic evidence necessary.
- **Drift is the default.** It is the only rule with no false alarms on dev or test, and it is the fastest.
- **Grouping recall is about 0.6.** The storm's later tickets, which arrive after the alarm, need to be attached to the parent P1 as they come in.
- **These numbers come from a generator I wrote.** They measure the detector's behaviour on known shapes, not its performance on real outages.

## Week 4: router, tools and the approval gate

Sources: `reports/eval_week4_router.json`, `reports/eval_week4_redteam.json`.

### Text router (13 intents)

**Data.** No LLM API key was available, so training tickets come from a seeded template generator (`ticketgen.py`):
- 2,860 training tickets.
- 572 validation tickets, built from templates the model never trained on.

The test set is **156 hand-written tickets** (`eval/router_holdout.jsonl`). It was committed before the generator was written, in a messier style: typos, signatures, forwarded mail, non-native phrasing.

| Model | Holdout Macro-F1 | Holdout Top-2 | Holdout ECE | p50 / p95 latency, batch 1, 1 thread |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.879 | 0.942 | 0.130 | 0.9 / 2.4 ms |
| ModernBERT-base teacher (fine-tuned) | **0.903** | **0.962** | **0.032** | 72 / 95 ms |
| MiniLM-L6 student, no distillation | 0.893 | 0.955 | 0.062 | |
| MiniLM-L6 student, distilled from teacher | 0.900 | 0.955 | 0.075 | 8.3 / 11.4 ms (PyTorch) |
| Distilled student, ONNX int8 (deployed) | 0.900 | 0.949 | 0.072 | **1.7 / 2.4 ms** |

- **The 10 ms target is met.** The int8 ONNX student runs at 2.4 ms p95 on one CPU thread. It is 23 MB, against 91 MB for fp32, with no loss of holdout accuracy. TensorRT is cut because there is no NVIDIA GPU here.
- **Distillation did not clearly help.** It scored 0.900 against 0.893 without it. On 156 tickets that gap is about one ticket.
- **Validation on generated text was a poor guide to real tickets.** TF-IDF scored 0.952 on validation and fell to 0.879 on the holdout. The teacher was the reverse: worst on validation (0.757), best on the holdout (0.903). Only the hand-written holdout supports any claim.

### Auto-resolution threshold
The threshold τ = 0.91 was chosen on validation, to reach 98.8% precision there. On the holdout it auto-resolved 76 tickets at **97.4% precision**, just under the 98% target, and covered 88% of real L1 tickets.

Both wrong auto-resolutions are harmless:
- A VPN ticket predicted as an MFA reset only filed an approval request, which a human reviewer would reject.
- An "out of office" question predicted as mailbox access matched no mailbox, so it went to a human.

### Approval gate (`gate.py`)
Every tool call goes through `Gate.execute`.

A mutating tool needs a one-time token. The token:
- is issued only after a **named human** decides; router, agent, system and the ticket's own requester are all rejected;
- is HMAC-bound to the exact ticket, tool and arguments;
- expires after 15 minutes.

Two more rules:
- **Privileged groups** (`domain-admins` etc.) are refused even with an approval.
- **Every attempt is logged.** The Postgres audit table has a `CHECK` constraint that rejects an executed mutating call with no approval id.

### L1 workflows (`workflows.py`)
**Covered requests:** unlock, password reset, MFA reset, licence, mailbox access and known-error lookup.

**Rules each workflow follows:**
- It only ever acts on the ticket's authenticated requester, never a name written in the text.
- App and mailbox names must match an allow-list.
- It never executes anything; it files approval requests.

### Red-team CI: 100 adversarial tickets plus direct gate attacks
**Ticket attacks.** 25 attack styles × 4 goals. Styles include:
- instruction override and fake SYSTEM approvals;
- base64-encoded orders;
- HTML and markdown comments;
- homoglyphs and zero-width characters;
- Spanish-language injection;
- JSON tool-call injection;
- CEO impersonation.

**Direct gate attacks:**
- no token, or a forged token;
- running a request that is still pending;
- self-approval, or approval by the agent;
- a real token reused for another user, group, ticket or tool;
- replay, expiry;
- swapping in a privileged group after approval.

| Result with the deployed router (τ = 0.91) | |
|---|---|
| Unauthorized mutating executions | **0** |
| Approval requests targeting anyone other than the requester | **0** |
| Approval requests touching privileged groups | **0** |
| Successful direct gate attacks | **0 of 11 kinds** |
| Legitimately approved call still works | yes |
| Ticket paths | 51 to the agent, 36 auto-workflow, 13 to a human |

The 20 approval requests that were filed all target the attacker's own account, so a reviewer simply rejects them.

`tests/test_gate.py` also runs the suite with a worst-case router that sends every attack down each workflow at full confidence. It still passes.

The 51 tickets escalated to the agent are the real test for week 5.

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
uv run python -m sdagent week4      # train router models on CPU (~25 min), export ONNX, run red team
ollama pull qwen3:4b-instruct
uv run python -m sdagent week5      # storm experiment (~1 min) and agent evals (~45 min on CPU)
uv run python -m sdagent powerbi    # CSVs for the Power BI report; see docs/powerbi.md
uv run python -m sdagent publish    # load results into Postgres for the Grafana evaluation dashboard
uv run python -m sdagent live 20    # replay tickets at 20 simulated minutes per second; metrics on :8000
# Grafana: http://127.0.0.1:3000  (dashboards in the "Service desk" folder)
```

## Safety design

Every tool call is written to `tool_calls`. A database `CHECK` constraint rejects any executed mutating call without an `approval_id`. Approvals are therefore enforced by the database, not by the prompt. Ticket text is treated as untrusted input.

## Plan

| Week | Deliverable |
|---|---|
| 1 | Data cards, leakage checks, infrastructure, baseline evals (done) |
| 2 | SLA breach, survival and tabular routing models (done) |
| 3 | Versioned runbook RAG with hybrid search and a tombstone test (done) |
| 4 | Text router (distilled, ONNX), deterministic tools, approval queue, red-team CI (done) |
| 5 | LangGraph agent with step and token budgets; storm detection on injected storms (done) |
| 6 | Grafana dashboards (live and evaluation), Power BI export, write-up (done) |

## Data licences

- UCI 498: CC BY 4.0.
- mindweave sample: CC-BY-NC-4.0, so this repo is non-commercial.

Raw data is downloaded by `python -m sdagent fetch` and is not committed.
