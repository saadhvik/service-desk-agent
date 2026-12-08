"""Chunking and code extraction (unit) plus versioning/tombstoning against the real Postgres (integration).

Integration tests skip when the Docker database is not running.
"""

import psycopg
import pytest

from sdagent import rag
from sdagent.corpus import Doc


def _doc(doc_id: str, body: str, title: str = "Test runbook") -> Doc:
    return Doc(doc_id, title, body, "test://", "sha", "test")


def test_extract_codes():
    q = "Chrome NET::ERR_CERT_AUTHORITY_INVALID and db SQLSTATE 53300, client said LICENSE_SEAT_UNAVAILABLE"
    assert rag.extract_codes(q) == ["53300", "ERR_CERT_AUTHORITY_INVALID", "LICENSE_SEAT_UNAVAILABLE"]
    assert rag.extract_codes("my laptop is slow") == []


def test_chunks_carry_title_and_respect_size():
    body = "# Intro\n" + ("word " * 400) + "\n## Steps\n" + ("step " * 50)
    chunks = rag.chunk(_doc("x", body, title="My Title"))
    assert all(c.startswith("My Title\n\n") for c in chunks)
    assert all(len(c) <= rag.CHUNK_CHARS + len("My Title\n\n") for c in chunks)
    assert len(chunks) >= 2


@pytest.fixture
def conn():
    try:
        c = rag.connect()
    except psycopg.OperationalError:
        pytest.skip("Postgres not running (docker compose -f infra/docker-compose.yml up -d)")
    rag.migrate(c)
    c.execute("DELETE FROM runbook_chunks WHERE doc_id LIKE 'test:%'")
    c.commit()
    yield c
    c.execute("DELETE FROM runbook_chunks WHERE doc_id LIKE 'test:%'")
    c.commit()
    c.close()


OLD = "To fix the zebracorn gateway, restart the flux capacitor service with code ZEBRA_OLD_FIX."
NEW = "To fix the zebracorn gateway, rotate the gateway certificate with code ZEBRA_NEW_FIX."


def _live(conn, doc_id):
    with conn.cursor() as cur:
        cur.execute("SELECT version, valid_to IS NULL FROM runbook_chunks WHERE doc_id = %s ORDER BY version", (doc_id,))
        rows = cur.fetchall()
    conn.commit()
    return rows


def test_update_tombstones_old_version_for_every_retrieval_mode(conn):
    s1 = rag.ingest(conn, [_doc("test:zebra", OLD)], retire_missing=False)
    assert (s1.new, s1.updated) == (1, 0)
    r = rag.Retriever(conn)
    assert any(h.doc_id == "test:zebra" for h in r.search("restart flux capacitor ZEBRA_OLD_FIX", mode="hybrid"))

    s2 = rag.ingest(conn, [_doc("test:zebra", NEW)], retire_missing=False)
    assert (s2.new, s2.updated) == (0, 1)
    rows = _live(conn, "test:zebra")
    assert [v for v, live in rows if live] == [2]          # exactly one live version
    assert all(not live for v, live in rows if v == 1)      # v1 closed, kept for audit

    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank", "adaptive"):
        hits = r.search("restart the flux capacitor ZEBRA_OLD_FIX", mode=mode, k=20)
        stale = [h for h in hits if h.doc_id == "test:zebra" and ("flux capacitor" in h.body or h.version == 1)]
        assert stale == [], f"{mode} returned a superseded chunk"
    assert any(h.doc_id == "test:zebra" and h.version == 2
               for h in r.search("rotate gateway certificate ZEBRA_NEW_FIX", mode="hybrid"))


def test_unchanged_reingest_is_a_no_op_and_missing_docs_are_retired(conn):
    rag.ingest(conn, [_doc("test:a", OLD), _doc("test:b", NEW)], retire_missing=False)
    again = rag.ingest(conn, [_doc("test:a", OLD), _doc("test:b", NEW)], retire_missing=True, scope_prefix="test:")
    assert (again.unchanged, again.new, again.updated, again.retired) == (2, 0, 0, 0)
    gone = rag.ingest(conn, [_doc("test:a", OLD)], retire_missing=True, scope_prefix="test:")
    assert gone.retired == 1
    assert all(not live for _, live in _live(conn, "test:b"))
    assert not any(h.doc_id == "test:b" for h in rag.Retriever(conn).search("gateway certificate ZEBRA_NEW_FIX", mode="hybrid"))
