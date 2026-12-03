CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS questions (
  id         bigint PRIMARY KEY,   -- Stack Overflow post id
  title      text NOT NULL,
  body       text NOT NULL,
  tags       text[] NOT NULL DEFAULT '{}',
  score      int NOT NULL DEFAULT 0,
  created_at timestamptz,
  embedding  vector(384) NOT NULL,
  fts        tsvector GENERATED ALWAYS AS (
               to_tsvector('english', title || ' ' || body)
             ) STORED
);

-- Indexes (HNSW, GIN) are created after the bulk load, not here.
