CREATE EXTENSION IF NOT EXISTS vector;

-- Canonical ticket store shared by every source.
CREATE TABLE tickets (
    ticket_id      text PRIMARY KEY,
    source         text NOT NULL,            -- uci | mindweave | jira | generated
    created_at     timestamptz NOT NULL,
    summary        text,
    description    text,
    priority       text,
    category       text,
    label_team     text,                     -- final resolving team (training label only)
    parent_id      text REFERENCES tickets(ticket_id),  -- set by storm detection
    raw            jsonb NOT NULL DEFAULT '{}'
);

-- Versioned runbook chunks. A chunk is live while valid_to IS NULL.
-- Updating an SOP inserts new rows and closes old ones in one transaction.
CREATE TABLE runbook_chunks (
    chunk_id       bigserial PRIMARY KEY,
    doc_id         text NOT NULL,
    version        int  NOT NULL,
    source_url     text NOT NULL,
    source_sha     text NOT NULL,
    section        text,
    body           text NOT NULL,
    error_codes    text[] NOT NULL DEFAULT '{}',  -- exact-match field, e.g. ERR_CERT_AUTHORITY_INVALID
    embedding      vector(768),
    valid_from     timestamptz NOT NULL DEFAULT now(),
    valid_to       timestamptz,
    body_tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED
);
CREATE INDEX runbook_live_idx ON runbook_chunks (doc_id) WHERE valid_to IS NULL;
CREATE INDEX runbook_codes_idx ON runbook_chunks USING gin (error_codes);
CREATE INDEX runbook_tsv_idx ON runbook_chunks USING gin (body_tsv);

-- Every tool call the router or agent attempts, with the approval that allowed it.
CREATE TABLE tool_calls (
    call_id        bigserial PRIMARY KEY,
    ticket_id      text NOT NULL,
    trace_id       text NOT NULL,
    step           int  NOT NULL,
    tool           text NOT NULL,
    args           jsonb NOT NULL,
    mutating       boolean NOT NULL,
    approval_id    text,                     -- required when mutating
    executed       boolean NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT mutating_needs_approval CHECK (NOT (mutating AND executed AND approval_id IS NULL))
);
