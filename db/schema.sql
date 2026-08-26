-- Core ingestion tables for doc-intel-assistant.
-- Safe to re-run: every statement is idempotent.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id            SERIAL PRIMARY KEY,
    filename      TEXT NOT NULL,
    format        TEXT NOT NULL,
    accepted      BOOLEAN NOT NULL,
    reject_reason TEXT,
    page_count    INTEGER,
    uploaded_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id            SERIAL PRIMARY KEY,
    document_id   INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    document_name TEXT NOT NULL,
    format        TEXT NOT NULL,
    page_or_slide INTEGER,
    chunk_index   INTEGER NOT NULL,
    content       TEXT NOT NULL,
    -- 384 dims matches sentence-transformers/all-MiniLM-L6-v2 (see embeddings.py),
    -- reused from the Level 2/3 RAG pipeline for consistency.
    embedding     VECTOR(384),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The table may already exist from before this column was added; adding it
-- again here keeps the script idempotent on an already-provisioned DB.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding VECTOR(384);

CREATE TABLE IF NOT EXISTS images (
    id              SERIAL PRIMARY KEY,
    document_id     INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    document_name   TEXT NOT NULL,
    format          TEXT NOT NULL,
    page_or_slide   INTEGER,
    image_reference TEXT NOT NULL,
    image_ext       TEXT NOT NULL,
    image_data      BYTEA NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_images_document_id ON images(document_id);

-- ivfflat requires training data to build well-balanced lists; on an empty or
-- near-empty table it still works, just as a full scan until more rows exist.
CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON chunks
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
