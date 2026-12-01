-- Run as: psql -h 127.0.0.1 -U densemem -d ragapp -f schema.sql
-- Drop and recreate the database from scratch (no migration needed)

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE documents (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename     TEXT NOT NULL,
    file_type    TEXT NOT NULL,
    uploaded_at  TIMESTAMPTZ DEFAULT now(),
    content_hash TEXT,                     -- SHA-256 of file bytes / normalised URL for duplicate detection
    metadata     JSONB DEFAULT '{}'
);

CREATE UNIQUE INDEX ON documents(content_hash) WHERE content_hash IS NOT NULL;

CREATE TABLE chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID REFERENCES documents(id) ON DELETE CASCADE,
    content         TEXT NOT NULL,
    content_type    TEXT NOT NULL,         -- 'text' | 'table' | 'summary'
    chunk_index     INTEGER NOT NULL,
    section_heading TEXT,
    page_number     INTEGER,
    embedding       vector(768),
    ts_vector       tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED
);

CREATE INDEX ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX ON chunks USING GIN (ts_vector);

CREATE TABLE entities (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  UUID REFERENCES documents(id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    entity_type  TEXT NOT NULL,
    aliases      TEXT[] DEFAULT '{}',
    metadata     JSONB DEFAULT '{}'
);

CREATE UNIQUE INDEX ON entities (document_id, lower(name));

CREATE TABLE relationships (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
    subject_id  UUID REFERENCES entities(id) ON DELETE CASCADE,
    predicate   TEXT NOT NULL,
    object_id   UUID REFERENCES entities(id) ON DELETE CASCADE,
    chunk_id    UUID REFERENCES chunks(id),
    confidence  REAL DEFAULT 1.0           -- LLM-rated certainty (0.0-1.0); edges < 0.3 excluded from BFS
);

CREATE INDEX ON relationships (subject_id);
CREATE INDEX ON relationships (object_id);

CREATE TABLE conversations (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID REFERENCES documents(id) ON DELETE SET NULL,
    title       TEXT,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE messages (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX ON messages (conversation_id, created_at);

CREATE TABLE feedback (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id UUID REFERENCES messages(id) ON DELETE CASCADE,
    value      SMALLINT NOT NULL CHECK (value IN (-1, 1)),  -- 1 = thumbs up, -1 = thumbs down
    created_at TIMESTAMPTZ DEFAULT now(),
    UNIQUE (message_id)
);

-- Semantic query cache: near-identical questions (cosine > 0.95) are served from cache
-- document_id NULL = "all documents" scope; ON DELETE CASCADE cleans document-scoped entries
CREATE TABLE query_cache (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_text      TEXT NOT NULL,
    query_embedding vector(768) NOT NULL,
    document_id     UUID REFERENCES documents(id) ON DELETE CASCADE,
    answer_text     TEXT NOT NULL,
    result_meta     JSONB NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX ON query_cache USING ivfflat (query_embedding vector_cosine_ops) WITH (lists = 50);
