# so-vector-search

A demo of semantic search over Stack Overflow questions using Postgres and pgvector.

**Status:** nothing is implemented yet. This README is the spec.

## Goals

- `docker compose up` starts Postgres (with pgvector) and a search API.
- An ingest job loads questions, embeds them locally and indexes them.
- Users can compare vector, keyword and hybrid search.
- Runs on a laptop with no API keys.

Non-goals for now: answers and comments, auth, production deployment.

## Stack

- Python, FastAPI, psycopg 3, `pgvector` Python package
- `sentence-transformers` with `all-MiniLM-L6-v2` (384 dimensions, CPU)
- `pgvector/pgvector:pg17` Docker image

## Services

| Service | Role |
|---|---|
| `db` | Postgres with a persistent volume and a healthcheck |
| `ingest` | One-off job, run with `docker compose run --rm ingest` |
| `api` | FastAPI on port 8000 |

## Suggested layout

```
docker-compose.yml
.env.example
db/init.sql
app/Dockerfile
app/requirements.txt
app/embed.py      # shared by ingest and API
app/ingest.py
app/api.py
tests/
```

## Schema

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE questions (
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
```

Indexes, created after the bulk load:

```sql
CREATE INDEX IF NOT EXISTS questions_embedding_idx
  ON questions USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS questions_fts_idx ON questions USING gin (fts);
CREATE INDEX IF NOT EXISTS questions_tags_idx ON questions USING gin (tags);
```

## Data

Source options:

- ClickHouse's Parquet copy (posts up to April 2024): https://clickhouse.com/docs/get-started/sample-datasets/stackoverflow
- Community data dumps (XML) on archive.org, for example https://archive.org/details/stackexchange_20251231

Verify the file format, column names and download size before writing the loader. Keep only questions. Do not commit data files.

Content is licensed CC BY-SA. Show a link to the original question and credit the author in anything public. Add author fields to the schema if the source provides them.

## Ingest

- `INGEST_LIMIT` sets the row count (default 10000; later 100k to 1M).
- Stream the source; don't load it all into memory.
- Strip HTML from bodies. Embed the title plus the start of the body (the model truncates long input).
- Normalize embeddings. Embed in batches.
- Load with `COPY` into a staging table, then insert with `ON CONFLICT DO NOTHING`.
- Resumable: skip ids already stored, before embedding them.
- Log progress and rows per second.

## API

`GET /search`

| Param | Default | Notes |
|---|---|---|
| `q` | required | Search text |
| `mode` | `vector` | `vector`, `keyword` or `hybrid` |
| `tag` | none | Filter by tag |
| `limit` | 10 | Max 50 |
| `ef_search` | 40 | HNSW recall/speed knob |
| `exact` | false | Bypass the vector index, for recall comparison |

Return id, title, tags, score, URL, rank score and query time in ms.

- Vector: order by `embedding <=> query`.
- Keyword: `websearch_to_tsquery` with `ts_rank_cd`.
- Hybrid: reciprocal rank fusion of the top 50 from each, k = 60.
- With a tag filter, enable `hnsw.iterative_scan` (pgvector 0.8.0+).
- Set per-query options with `SET LOCAL` inside a transaction.

Also provide `GET /health`.

## Milestones

- [ ] 1. Compose file and schema; `db` is healthy and the extension loads
- [ ] 2. Ingest 10k rows
- [ ] 3. Vector search endpoint
- [ ] 4. HNSW index; scale to 100k; confirm with `EXPLAIN ANALYZE` that it's used
- [ ] 5. Keyword and hybrid modes, tag filter
- [ ] 6. Recall and latency script (HNSW vs. exact)
- [ ] 7. Minimal web UI

## Working notes for Claude Code

- Work one milestone at a time, and verify it runs before moving on.
- Add tests for HTML stripping, rank fusion and the API parameters.
- Check current library and image versions, then pin them.
- Keep this README updated with real setup and usage commands.
