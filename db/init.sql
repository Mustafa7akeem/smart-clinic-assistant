-- PostgreSQL 17 + pgvector. Application tables are created by SQLAlchemy
-- on startup; this enables the vector extension and documents the native
-- vector column + HNSW index used when embeddings move fully into Postgres:
--   ALTER TABLE chunks ADD COLUMN embedding_vector vector(384);
--   CREATE INDEX ON chunks USING hnsw (embedding_vector vector_cosine_ops);
CREATE EXTENSION IF NOT EXISTS vector;
