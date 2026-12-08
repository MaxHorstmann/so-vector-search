# so-vector-search

A demo of semantic search over Stack Overflow questions using Postgres and pgvector.

**Status:** milestones 1-7 implemented; see [Milestones](#milestones) and [Results](#results).

## Quick start

```bash
cp .env.example .env            # optional; defaults work
docker compose up -d --build    # db (waits for healthy) + api on :8000
docker compose run --rm ingest  # downloads ~320 MB parquet, embeds, indexes
# open http://localhost:8000      # web UI (compare vector / keyword / hybrid)
curl "localhost:8000/search?q=read+csv+file&mode=hybrid&tag=python&limit=5"
curl localhost:8000/health
```

- `INGEST_LIMIT` (default 10000) is the total row count to reach; re-running resumes and skips stored ids.
  For 100k set `INGEST_LIMIT=100000` in `.env`. The 2024 file holds a limited number of questions; add more
  files with `SOURCE_URLS` (comma-separated) to go further.
- The first run downloads the embedding model (~90 MB) from Hugging Face into the `hf_cache` volume; no API keys needed.
- Ingest drops the HNSW index while loading and rebuilds it (plus the GIN indexes) at the end.
- Reset everything: `docker compose down -v`.
- `No space left on device` during the index build means Docker Desktop's virtual disk is full, not your
  Mac's. Check with `docker system df`, free space with `docker builder prune`, or raise Settings →
  Resources → Disk image size. Ingest is resumable: re-running skips the load and just builds the indexes.
- Tests: `pip install -r requirements-dev.txt && pytest` (run from the repo root).
- Recall/latency: `docker compose run --rm ingest python bench.py` (env `BENCH_QUERIES`, `BENCH_K`).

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
app/search.py     # vector/keyword/hybrid SQL, rank fusion
app/bench.py      # recall + latency, HNSW vs. exact
app/static/index.html  # web UI
tests/
```

## Schema

The canonical definition is [`db/init.sql`](db/init.sql), which Compose runs when the database volume is
first created (after editing it, `docker compose down -v` to re-create the volume).

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE questions (
  id         bigint PRIMARY KEY,   -- Stack Overflow post id
  title      text NOT NULL,
  body       text NOT NULL,        -- HTML stripped
  tags       text[] NOT NULL DEFAULT '{}',
  score      int NOT NULL DEFAULT 0,
  created_at timestamptz,
  owner_id   bigint,               -- author, for CC BY-SA attribution
  owner_name text,
  embedding  vector(384) NOT NULL,
  fts        tsvector GENERATED ALWAYS AS (
               to_tsvector('english', title || ' ' || body)
             ) STORED
);
```

Indexes are not in `init.sql`. The ingest job creates them (`INDEXES` in `app/ingest.py`) after the bulk load:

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

### HTTP caching

`/search` responses carry a weak `ETag` and `Cache-Control: public, max-age=60` (env `SEARCH_CACHE_MAX_AGE`).
The ETag hashes the query, mode and results, not the timing fields. A request with a matching
`If-None-Match` (a list, `*` and weak comparison are supported) gets `304 Not Modified` with no body.
The search still runs on the server, so a 304 saves bandwidth, not compute.

## How it works

**Embedding.** `app/embed.py` turns text into a vector: 384 `float32` numbers from
`all-MiniLM-L6-v2`, L2-normalised to length 1. Texts with similar meaning get vectors that point in similar
directions. Ingest embeds the title plus the first 1000 characters of the stripped body
(`app/ingest.py`, `process_chunk`); the API embeds the user's query with the same function and model.
Queries and documents must come from the same model, or the distances mean nothing.

**Storage.** The vector is one column, `embedding vector(384)`, next to the title, body and tags. pgvector
only stores it and compares vectors; it doesn't know how to embed text. The embedding step lives in Python.

**Vector search** (`app/search.py`, `vector_search`). The query vector is computed in Python and sent as a
parameter:

```sql
SELECT id, title, tags, score, owner_id, owner_name,
       1 - (embedding <=> $1) AS rank_score
FROM questions
WHERE tags @> ARRAY['python']::text[]   -- only when ?tag= is given
ORDER BY embedding <=> $1               -- ascending cosine distance
LIMIT 10;
```

- `<=>` is pgvector's cosine distance: 0 for the same direction, about 1 for unrelated text, up to 2 for
  opposite. It is an ordinary `ORDER BY` on a computed number; the nearest row comes first.
- `rank_score = 1 - distance` is only for display, so that bigger means better. Scores are not
  probabilities. Short queries against questions rarely score above ~0.5, so rely on the ordering.
- The HNSW index (`questions_embedding_idx`) finds close candidates by walking a graph instead of computing
  the distance for every row. It trades a little recall for speed (see [Results](#results)).
  `exact=true` turns index scans off for the transaction, so Postgres computes every distance.
- `ef_search` is the HNSW search width (default 40). With a `tag` filter, `hnsw.iterative_scan` keeps the
  index scan going until enough rows pass the filter.

Try it in `psql` (`docker compose exec db psql -U so -d so`), using a stored question as the query:

```sql
WITH q AS (SELECT embedding AS v FROM questions WHERE title ILIKE 'Merge query to upsert data%' LIMIT 1)
SELECT id, left(title, 60) AS title, embedding <=> q.v AS distance, 1 - (embedding <=> q.v) AS rank_score
FROM questions, q
ORDER BY embedding <=> q.v
LIMIT 5;
```

**Keyword search** uses the generated `fts` column (`to_tsvector('english', title || ' ' || body)`:
lowercased, stop words dropped, words stemmed) with `websearch_to_tsquery`, ranked by `ts_rank_cd` and
served by a GIN index. It matches words, not meaning, and the query terms are ANDed, so every term has to
appear.

**Hybrid** takes the top 50 from vector and keyword search and merges the two rankings with reciprocal rank
fusion: each result scores the sum of `1 / (60 + rank)` over the lists it appears in (`rrf` in
`app/search.py`).

**Where vectors win, and where they don't.** On a 10k-row instance, "prevent the same record being inserted
twice" returns nothing from keyword search, since no question contains all four words. Vector search returns
questions about upserts, unique constraints and duplicate rows, which is the idea behind the query. In the
other direction, exact tokens such as an error code (`EXC_BAD_ACCESS`) are better served by keyword search,
which is why hybrid mode exists.

The web UI keeps its form state in the URL, so you can share a link such as
`http://localhost:8000/?q=prevent+the+same+record+being+inserted+twice` (add `&mode=vector` to show a single
mode).

## Results

Measured on a 4-core CPU box, 100,000 questions (2024 Parquet file), `all-MiniLM-L6-v2`:

- Ingest: ~42-45 rows/s on CPU (10k in ~4 min, 100k in ~33 min); HNSW build on 100k rows: ~20 s.
- `EXPLAIN ANALYZE` (milestone 4): the vector query uses `Index Scan using questions_embedding_idx`
  (~4.7 ms) vs. `Parallel Seq Scan` + top-N sort with `exact=true` (~156 ms). With a `tag` filter the
  HNSW index is still used, with `hnsw.iterative_scan = strict_order`.
- Recall/latency (`app/bench.py`, 200 random queries, k = 10, queries are stored embeddings):

| setting | recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| exact (no index) | 1.000 | 145.94 | 175.06 |
| hnsw ef_search=10 | 0.975 | 1.17 | 1.67 |
| hnsw ef_search=20 | 0.982 | 1.46 | 1.93 |
| hnsw ef_search=40 (default) | 0.989 | 2.19 | 3.07 |
| hnsw ef_search=80 | 0.993 | 3.22 | 4.87 |
| hnsw ef_search=160 | 0.996 | 5.25 | 7.33 |
| hnsw ef_search=320 | 0.999 | 8.53 | 11.90 |

Behaviour notes:

- HNSW returns at most `ef_search` rows, so the API uses `max(ef_search, limit)`.
- `exact=true` disables index and bitmap scans for that transaction (`set_config(..., true)`).
- Results include author name/link and the CC BY-SA licence; the UI footer credits the source.
- The numbers above were measured natively against the compose db in a Linux sandbox. On a Mac laptop
  (Docker Desktop, 10k rows) `docker compose up --build` and `docker compose run --rm ingest` also ran
  cleanly from the committed Dockerfile, at ~13 rows/s (10k in ~12 min).
- Not run: 1M rows (needs more source files via `SOURCE_URLS`).

## Milestones

- [x] 1. Compose file and schema; `db` is healthy and the extension loads
- [x] 2. Ingest 10k rows
- [x] 3. Vector search endpoint
- [x] 4. HNSW index; scale to 100k; confirm with `EXPLAIN ANALYZE` that it's used
- [x] 5. Keyword and hybrid modes, tag filter
- [x] 6. Recall and latency script (HNSW vs. exact)
- [x] 7. Minimal web UI

## Working notes for Claude Code

- Work one milestone at a time, and verify it runs before moving on.
- Add tests for HTML stripping, rank fusion and the API parameters.
- Check current library and image versions, then pin them.
- Keep this README updated with real setup and usage commands.
