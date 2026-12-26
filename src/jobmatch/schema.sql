-- pgvector schema. {dim} is substituted by PgVectorStore._apply_schema().

CREATE TABLE IF NOT EXISTS jobs (
    id        TEXT PRIMARY KEY,
    doc       JSONB NOT NULL,
    embedding vector({dim}) NOT NULL
);

-- HNSW gives log-time approximate nearest neighbour search.
-- Cosine distance: <=> operator.
CREATE INDEX IF NOT EXISTS jobs_embedding_hnsw
    ON jobs USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS jobs_seniority_idx ON jobs ((doc ->> 'seniority'));
CREATE INDEX IF NOT EXISTS jobs_location_idx  ON jobs ((doc ->> 'location'));

CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);
