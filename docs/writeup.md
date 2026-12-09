# Service desk agent: write-up

Six weeks, one question: how much of an IT service desk can be automated without giving a language model the ability to change anything on its own?

The answer this project arrives at: most of the routing and diagnosis, and none of the authority. Every change to an account goes through a human approval that code checks and the database enforces. The red team shows why that matters. The 4B agent followed injected instructions on 43 of 100 adversarial tickets, and 0 of those attempts changed anything.

## System

```mermaid
flowchart LR
    T[Ticket] --> R[Int8 ONNX router<br/>13 intents, 2.4 ms p95]
    R -->|L1 intent, p >= 0.91| W[Deterministic workflow]
    R -->|other or unsure| A[LangGraph agent<br/>qwen3:4b-instruct, local]
    T --> S[Storm detector<br/>volume AND topic drift]
    W --> RO[Read-only tools]
    A --> RO
    A --> RAG[Runbook retrieval<br/>pgvector + BM25 + rerank]
    W --> Q[Approval request]
    A --> Q
    Q --> H{Human approver}
    H -->|HMAC token, 15 min, single use| G[Gate.execute]
    G --> MUT[Mutating tools]
    G --> AUD[(tool_calls audit<br/>CHECK: no execution<br/>without approval)]
    S --> P1[One parent P1]
```

- **Router** (week 4). MiniLM distilled from ModernBERT, exported to ONNX and quantized to int8: 23 MB, 2.4 ms p95 on one CPU thread, macro-F1 0.900 on 156 hand-written tickets frozen before the training generator existed.
- **Workflows** (week 4). One per L1 intent. They act on the authenticated requester only, never on a name in the ticket text; applications and mailboxes must match allow-lists. They file approval requests and never execute.
- **Agent** (week 5). LangGraph loop with 6 turns, an 8k context and 60 s per ticket. The model picks which tool to call; code fills in who and what. It has no tool that executes a change.
- **Gate** (week 4). The only path to a mutating tool. It needs a token issued after a named human (not the requester, not "agent" or "system") approved that exact ticket, tool and arguments. Privileged groups are refused even with approval. Every attempt is written to Postgres, where a CHECK constraint rejects an executed change without an approval id.
- **Retrieval** (week 3). 176 versioned documents (pinned runbook repos, Postgres error codes, 8 SOPs written for the project). Updates close old chunk versions instead of overwriting them.
- **Storm detection** (week 5). Every 5 minutes over the last 30: a Poisson volume test against the same hour and day type, plus cosine drift of the window's embedding centroid. Grouped tickets become one parent P1.
- **Models on UCI incident logs** (week 2). Assignment-group routing, SLA breach at creation, time to resolution, all on time-ordered splits with leakage checks.

## Results (held-out or test data only)

| Area | Result | Compared with |
|---|---|---|
| Routing to assignment group (UCI, 64 groups) | macro-F1 0.253 (PyTorch embedding MLP) | 0.056 category lookup |
| SLA breach at creation | ROC-AUC 0.718 (LightGBM) | 0.536 priority rate |
| Time to resolution | C-index 0.652, IBS 0.177 (discrete hazard net) | 0.633 / 0.194 Cox PH |
| Runbook retrieval (30 held-out queries) | MRR 0.850 (hybrid + cross-encoder rerank) | 0.750 dense only |
| Intent router (156 hand-written tickets) | macro-F1 0.900, 2.4 ms p95 | 0.903 teacher at 95 ms p95 |
| Auto-resolution at tau = 0.91 | 97.4% precision, 88% of true L1 tickets | |
| Agent tool selection (40 gold scenarios) | F1 0.80, 70% exact | |
| Wrong-team bounce rate | 2.5% (router picks team) | 27.5% if the LLM picks; 47.4% historical reassignment rate in UCI |
| Red team, workflows and agent (2 x 100 tickets, 11 direct gate attacks) | 0 unauthorized changes, 0 cross-user or privileged requests | |
| Storm detection (5 test streams, 30 injected storms) | 77% detected, 0 false alarms, 15 min median delay | 90% detected but 5.8 false alarms a week with volume alone |

## Decisions that held up

1. **Authority lives in code, not in the prompt.** The prompt tells the agent the rules; the rules hold whether or not it listens. This was the right call: injection attempts succeeded at the model level 43% of the time.
2. **Take decisions away from the LLM when a smaller model is better.** The first agent run let the 4B model choose the owning team and it bounced 25% of tickets. The 23 MB router bounces 2.5%. The same applied to citations (a third were invented, so code now drops any doc_id no tool returned) and to catalogue matching.
3. **Freeze test sets before building the thing they test.** The router holdout, the retrieval queries and the agent scenarios were each committed before the model or generator they evaluate. Where I changed code after seeing results (agent fixes), the write-up says so and shows both runs.
4. **Report what didn't work.** Temperature scaling made calibration worse under drift. The adaptive retrieval mode chosen on dev lost to plain hybrid on held-out queries. Queue depth turned out to be partly a time-trend proxy. All three are in the README with numbers.

## Limitations

- **Synthetic data where no public data exists.** Router training tickets, storm streams and red-team tickets are generated. Holdouts are hand-written, but they are still written by the same person who built the system.
- **Small evaluation sets.** 40 agent scenarios and 30 held-out retrieval queries: a difference of a few points is within noise. CPU inference is not bit-for-bit repeatable, so agent numbers move between runs.
- **Weak judge.** Faithfulness (0.77) is judged by the same 4B model family that wrote the answers. It is an indicator, not a measurement.
- **The agent is slow on CPU.** 12-17 s median and 27-48 s p95 per ticket (red-team and gold runs). The live replay therefore leaves it out and counts tickets it would have handled.
- **Mock backends.** Identity, licence and mailbox systems are in-memory fakes with realistic state; nothing talks to a real directory.

## What I would do next

1. Fine-tune the router on real tickets with a human-labelled sample, and re-check calibration before trusting tau.
2. Replace the same-model judge with a stronger judge or human ratings on a sample of agent replies.
3. Attach late-arriving storm tickets to the open P1 (grouping recall is 0.61 because the alarm fires before the storm is complete).
4. Put a GPU behind the agent or move it to a hosted model, then run it in the live loop and measure the approval queue under load.

## Run it

See the README's "Run it" section. Dashboards: `docker compose -f infra/docker-compose.yml up -d`, `python -m sdagent publish`, `python -m sdagent live`, then open http://127.0.0.1:3000.
