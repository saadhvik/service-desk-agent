"""Week 3: ingest the runbook corpus and evaluate retrieval against a labelled query set."""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime

import numpy as np

from . import rag
from .corpus import load_corpus
from .data import ROOT

QUERY_SETS = {"dev": ROOT / "eval" / "retrieval_queries_dev.jsonl", "test": ROOT / "eval" / "retrieval_queries_test.jsonl"}
MODES = ["bm25", "dense", "hybrid", "hybrid_rerank", "adaptive"]


def ingest_all() -> dict:
    conn = rag.connect()
    rag.migrate(conn)
    t = time.perf_counter()
    stats = rag.ingest(conn, load_corpus(), retire_missing=True, scope_prefix=None)
    with conn.cursor() as cur:
        cur.execute("SELECT count(DISTINCT doc_id), count(*) FROM runbook_chunks WHERE valid_to IS NULL")
        docs, chunks = cur.fetchone()
    conn.close()
    return {**stats.__dict__, "live_docs": docs, "live_chunks": chunks, "seconds": round(time.perf_counter() - t, 1)}


def load_queries(name: str) -> list[dict]:
    return [json.loads(line) for line in QUERY_SETS[name].read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics_for(ranked: list[str], gold: set[str], k: int = 10) -> dict:
    top = ranked[:k]
    recall = len(gold & set(top)) / len(gold)
    rr = next((1 / (i + 1) for i, d in enumerate(ranked) if d in gold), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(top) if d in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return {"recall@10": recall, "mrr": rr, "ndcg@10": dcg / idcg, "hit@1": float(bool(top) and top[0] in gold)}


def evaluate(name: str) -> dict:
    conn = rag.connect()
    r = rag.Retriever(conn)
    qs = load_queries(name)
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT doc_id FROM runbook_chunks WHERE valid_to IS NULL")
        live = {row[0] for row in cur.fetchall()}
    missing = sorted({g for q in qs for g in q["relevant"]} - live)
    if missing:
        raise ValueError(f"gold documents not in the index: {missing}")
    r.search("warm up", mode="hybrid_rerank")  # load models before timing
    out: dict = {"n_queries": len(qs), "by_type_n": {}}
    per_query = []
    for mode in MODES:
        rows, lat = [], []
        for q in qs:
            t = time.perf_counter()
            hits = r.search(q["query"], mode=mode, k=10)
            lat.append(time.perf_counter() - t)
            m = metrics_for(rag.doc_ranking(hits), set(q["relevant"]))
            rows.append({**m, "type": q["type"]})
            if mode == "adaptive":
                per_query.append({"id": q["id"], "type": q["type"], "top3": rag.doc_ranking(hits)[:3],
                                  "relevant": q["relevant"], **{k: round(v, 3) for k, v in m.items()}})
        res = {k: round(float(np.mean([x[k] for x in rows])), 4) for k in ("recall@10", "mrr", "ndcg@10", "hit@1")}
        res["by_type"] = {}
        for t in sorted({x["type"] for x in rows}):
            sub = [x for x in rows if x["type"] == t]
            out["by_type_n"][t] = len(sub)
            res["by_type"][t] = {k: round(float(np.mean([x[k] for x in sub])), 4) for k in ("recall@10", "mrr")}
        res["latency_ms_p50"] = round(1000 * float(np.median(lat)), 1)
        res["latency_ms_p95"] = round(1000 * float(np.percentile(lat, 95)), 1)
        out[mode] = res
    out["misses_adaptive"] = [p for p in per_query if p["mrr"] < 0.5]
    conn.close()
    return out


def run() -> str:
    report = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
              "embedding_model": rag.EMBED_MODEL, "reranker": rag.RERANK_MODEL,
              "chunk_chars": rag.CHUNK_CHARS, "overlap": rag.OVERLAP,
              "ingest": ingest_all(),
              "retrieval": {"dev": evaluate("dev"), "test_held_out": evaluate("test")}}
    out = ROOT / "reports" / "eval_week3.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return str(out)
