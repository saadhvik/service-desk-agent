"""Change-aware runbook retrieval.

Ingestion
- Documents are chunked on markdown headings, then packed to ~CHUNK_CHARS with overlap.
- Each document has a content hash. Re-ingesting an unchanged document does nothing.
- A changed document gets version + 1: in one transaction the old chunks are closed
  (valid_to = now()) and the new chunks inserted. A document missing from the source
  is closed too. Retrieval only ever reads rows with valid_to IS NULL.

Retrieval (hybrid)
- dense: pgvector cosine over bge-small-en-v1.5 embeddings;
- BM25: rank_bm25 over the live chunks (Postgres ts_rank is not BM25);
- exact codes: error codes found in the query matched against each chunk's code list;
- fused with Reciprocal Rank Fusion, then optionally re-ranked by a cross-encoder.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from functools import cache

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from rank_bm25 import BM25Okapi

from .corpus import Doc
from .data import ROOT

DSN = os.environ.get("SDAGENT_DSN", "postgresql://sdagent:sdagent_local_only@127.0.0.1:5432/sdagent")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_CHARS, OVERLAP = 1000, 150
RRF_K = 60

CODE_PATTERNS = [
    r"\b(?:NET::)?ERR_[A-Z_]+\b",            # browser errors
    r"\bSQLSTATE\s+([0-9A-Z]{5})\b",          # postgres codes
    r"\b[A-Z][A-Z0-9]+(?:_[A-Z0-9]+){1,}\b",  # SCREAMING_SNAKE error identifiers
]


def extract_codes(text: str) -> list[str]:
    codes = set()
    for p in CODE_PATTERNS:
        for m in re.finditer(p, text):
            codes.add((m.group(1) if m.groups() else m.group(0)).removeprefix("NET::").upper())
    return sorted(codes)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# ---------------------------------------------------------------- chunking

def chunk(doc: Doc) -> list[str]:
    """Split on headings, pack sections up to CHUNK_CHARS, hard-split long sections with overlap.

    Every chunk starts with the document title so it stays meaningful on its own.
    """
    sections = re.split(r"\n(?=#{1,4} )", doc.body)
    pieces: list[str] = []
    for s in sections:
        s = s.strip()
        while len(s) > CHUNK_CHARS:
            cut = s.rfind("\n", 0, CHUNK_CHARS)
            cut = cut if cut > CHUNK_CHARS // 2 else CHUNK_CHARS
            pieces.append(s[:cut])
            s = s[max(cut - OVERLAP, 0):]
        if s:
            pieces.append(s)
    packed, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) + 2 > CHUNK_CHARS:
            packed.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        packed.append(cur)
    return [f"{doc.title}\n\n{c}" for c in packed]


def doc_hash(doc: Doc) -> str:
    return hashlib.sha256(f"{doc.title}\n{doc.body}".encode()).hexdigest()


# ---------------------------------------------------------------- models

@cache
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


@cache
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="cpu")


def embed(texts: list[str], query: bool = False) -> np.ndarray:
    if query:
        texts = [QUERY_PREFIX + t for t in texts]
    return embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)


# ---------------------------------------------------------------- store

def connect() -> psycopg.Connection:
    conn = psycopg.connect(DSN, autocommit=False)
    register_vector(conn)
    return conn


def migrate(conn: psycopg.Connection) -> None:
    conn.execute((ROOT / "infra" / "sql" / "002_runbooks_v2.sql").read_text(encoding="utf-8"))
    conn.commit()


@dataclass
class IngestStats:
    unchanged: int = 0
    new: int = 0
    updated: int = 0
    retired: int = 0
    chunks_written: int = 0


def _write_version(cur, doc: Doc, h: str, version: int) -> int:
    texts = chunk(doc)
    vecs = embed(texts)
    doc_codes = extract_codes(doc.body)
    for i, (t, v) in enumerate(zip(texts, vecs, strict=True)):
        codes = sorted(set(extract_codes(t)) | (set(doc_codes) if i == 0 else set()))
        cur.execute(
            """INSERT INTO runbook_chunks (doc_id, version, source_url, source_sha, section, body, error_codes,
                                           embedding, title, licence, doc_hash, chunk_no)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (doc.doc_id, version, doc.source_url, doc.source_sha, None, t, codes, v, doc.title, doc.licence, h, i),
        )
    return len(texts)


def ingest(conn: psycopg.Connection, docs: list[Doc], retire_missing: bool = True,
           scope_prefix: str | None = None) -> IngestStats:
    """Upsert documents as versions. scope_prefix limits which live docs may be retired."""
    stats = IngestStats()
    with conn.cursor() as cur:
        cur.execute("SELECT doc_id, max(doc_hash), max(version) FROM runbook_chunks WHERE valid_to IS NULL GROUP BY doc_id")
        live = {d: (h, v) for d, h, v in cur.fetchall()}
        cur.execute("SELECT doc_id, max(version) FROM runbook_chunks GROUP BY doc_id")
        last_version = dict(cur.fetchall())
    seen = set()
    for doc in docs:
        seen.add(doc.doc_id)
        h = doc_hash(doc)
        if doc.doc_id in live and live[doc.doc_id][0] == h:
            stats.unchanged += 1
            continue
        with conn.transaction(), conn.cursor() as cur:
            if doc.doc_id in live:
                cur.execute("UPDATE runbook_chunks SET valid_to = now() WHERE doc_id = %s AND valid_to IS NULL",
                            (doc.doc_id,))
                stats.updated += 1
            else:
                stats.new += 1
            stats.chunks_written += _write_version(cur, doc, h, last_version.get(doc.doc_id, 0) + 1)
    if retire_missing:
        gone = [d for d in live if d not in seen and (scope_prefix is None or d.startswith(scope_prefix))]
        with conn.transaction(), conn.cursor() as cur:
            for d in gone:
                cur.execute("UPDATE runbook_chunks SET valid_to = now() WHERE doc_id = %s AND valid_to IS NULL", (d,))
        stats.retired = len(gone)
    conn.commit()
    return stats


# ---------------------------------------------------------------- retrieval

@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    version: int
    title: str
    body: str
    source_url: str
    score: float


class Retriever:
    def __init__(self, conn: psycopg.Connection):
        self.conn = conn
        self._bm25_key = None

    def _live_generation(self):
        with self.conn.cursor() as cur:
            cur.execute("SELECT count(*), max(chunk_id), max(valid_to) FROM runbook_chunks")
            gen = cur.fetchone()
        self.conn.commit()
        return gen

    def _bm25(self):
        gen = self._live_generation()
        if gen != self._bm25_key:  # rebuild whenever any row is added or closed
            with self.conn.cursor() as cur:
                cur.execute("SELECT chunk_id, body FROM runbook_chunks WHERE valid_to IS NULL ORDER BY chunk_id")
                rows = cur.fetchall()
            self.conn.commit()
            self._bm25_ids = np.array([r[0] for r in rows])
            self._bm25_index = BM25Okapi([tokenize(r[1]) for r in rows])
            self._bm25_key = gen
        return self._bm25_index, self._bm25_ids

    def bm25(self, query: str, k: int = 50) -> list[int]:
        bm, ids = self._bm25()
        scores = bm.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [int(ids[i]) for i in order if scores[i] > 0]

    def dense(self, query: str, k: int = 50) -> list[int]:
        q = embed([query], query=True)[0]
        with self.conn.cursor() as cur:
            cur.execute("""SELECT chunk_id FROM runbook_chunks WHERE valid_to IS NULL
                           ORDER BY embedding <=> %s LIMIT %s""", (q, k))
            out = [r[0] for r in cur.fetchall()]
        self.conn.commit()
        return out

    def codes(self, query: str, k: int = 50) -> list[int]:
        codes = extract_codes(query)
        if not codes:
            return []
        with self.conn.cursor() as cur:
            cur.execute("""SELECT chunk_id, cardinality(ARRAY(SELECT unnest(error_codes) INTERSECT SELECT unnest(%s::text[]))) AS n
                           FROM runbook_chunks WHERE valid_to IS NULL AND error_codes && %s::text[]
                           ORDER BY n DESC, chunk_id LIMIT %s""", (codes, codes, k))
            out = [r[0] for r in cur.fetchall()]
        self.conn.commit()
        return out

    def fetch(self, ids: list[int]) -> dict[int, Hit]:
        if not ids:
            return {}
        with self.conn.cursor() as cur:
            cur.execute("""SELECT chunk_id, doc_id, version, title, body, source_url FROM runbook_chunks
                           WHERE chunk_id = ANY(%s) AND valid_to IS NULL""", (ids,))
            rows = cur.fetchall()
        self.conn.commit()
        return {r[0]: Hit(*r, score=0.0) for r in rows}

    def search(self, query: str, mode: str = "adaptive", k: int = 10, pool: int = 20) -> list[Hit]:
        """mode: bm25 | dense | hybrid | hybrid_rerank | adaptive.

        adaptive (chosen on the dev query set, then checked once on the held-out set):
        fuse BM25 + dense + exact codes when the query contains an error code, else dense only.
        On dev, fusion won on error codes but diluted dense on paraphrased tickets.
        """
        if mode == "adaptive":
            mode = "hybrid" if extract_codes(query) else "dense"
        if mode == "bm25":
            ranked = self.bm25(query)
        elif mode == "dense":
            ranked = self.dense(query)
        else:
            fused: dict[int, float] = {}
            for lst in (self.bm25(query), self.dense(query), self.codes(query)):
                for r, cid in enumerate(lst):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
            ranked = sorted(fused, key=fused.get, reverse=True)
        if mode == "hybrid_rerank":
            cand = ranked[:pool]
            hits = self.fetch(cand)
            cand = [c for c in cand if c in hits]
            scores = reranker().predict([(query, hits[c].body) for c in cand], show_progress_bar=False)
            order = np.argsort(-np.asarray(scores))
            out = []
            for i in order[:k]:
                h = hits[cand[i]]
                h.score = float(scores[i])
                out.append(h)
            return out
        hits = self.fetch(ranked[:k])
        return [hits[c] for c in ranked[:k] if c in hits]


def doc_ranking(hits: list[Hit]) -> list[str]:
    """Collapse chunk hits to unique documents in rank order."""
    seen, out = set(), []
    for h in hits:
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            out.append(h.doc_id)
    return out
