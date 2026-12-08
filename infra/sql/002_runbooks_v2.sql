-- Week 3: runbook chunks use a 384-dim embedding (bge-small-en-v1.5) and carry
-- provenance. Safe to run more than once.
ALTER TABLE runbook_chunks ALTER COLUMN embedding TYPE vector(384);
ALTER TABLE runbook_chunks ADD COLUMN IF NOT EXISTS title text;
ALTER TABLE runbook_chunks ADD COLUMN IF NOT EXISTS licence text;
ALTER TABLE runbook_chunks ADD COLUMN IF NOT EXISTS doc_hash text;
ALTER TABLE runbook_chunks ADD COLUMN IF NOT EXISTS chunk_no int;
CREATE INDEX IF NOT EXISTS runbook_embedding_idx ON runbook_chunks USING hnsw (embedding vector_cosine_ops);
-- At most one live version per document.
CREATE UNIQUE INDEX IF NOT EXISTS runbook_one_live_version
    ON runbook_chunks (doc_id, chunk_no) WHERE valid_to IS NULL;
