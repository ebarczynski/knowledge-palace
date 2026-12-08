-- Migration 005: Track embedding provenance on each chunk
--
-- Records which model + task-prefix mode produced each chunk's vector (for
-- example "nomic-ai/nomic-embed-text-v1.5|prefixed"). Existing rows default to
-- NULL so `kp doctor` can report unversioned chunks and `kp reindex-embeddings`
-- can resume automatically without manual OFFSET tracking.
--
-- Idempotent and metadata-only in PostgreSQL 11+: adding a nullable column does
-- not rewrite the table.

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS embedding_version TEXT;

CREATE INDEX IF NOT EXISTS ix_chunks_embedding_version
    ON chunks (embedding_version);
