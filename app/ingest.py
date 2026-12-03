"""Ingest Stack Overflow questions: stream parquet -> clean -> embed -> COPY -> index."""
import logging
import os
import sys
import time
from pathlib import Path

import psycopg
import pyarrow.parquet as pq
import requests
from pgvector.psycopg import register_vector

import embed

log = logging.getLogger("ingest")

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://so:so@localhost:5432/so")
LIMIT = int(os.environ.get("INGEST_LIMIT", "10000"))  # target total rows in the table
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
SOURCE_URLS = [
    u.strip()
    for u in os.environ.get(
        "SOURCE_URLS",
        "https://datasets-documentation.s3.eu-west-3.amazonaws.com/stackoverflow/parquet/posts/2024.parquet",
    ).split(",")
    if u.strip()
]
CHUNK = int(os.environ.get("INGEST_CHUNK", "1024"))  # rows embedded + committed together
SKIP_INDEXES = os.environ.get("SKIP_INDEXES") == "1"

COLUMNS = ["Id", "PostTypeId", "Title", "Body", "Tags", "Score", "CreationDate",
           "OwnerUserId", "OwnerDisplayName"]

INDEXES = [
    "CREATE INDEX IF NOT EXISTS questions_embedding_idx ON questions USING hnsw (embedding vector_cosine_ops)",
    "CREATE INDEX IF NOT EXISTS questions_fts_idx ON questions USING gin (fts)",
    "CREATE INDEX IF NOT EXISTS questions_tags_idx ON questions USING gin (tags)",
]


def download(url: str) -> Path:
    """Download (resumable) into DATA_DIR and return the local path."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / url.rsplit("/", 1)[-1]
    head = requests.head(url, allow_redirects=True, timeout=60)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    have = dest.stat().st_size if dest.exists() else 0
    if have == total:
        return dest
    if have > total:
        dest.unlink()
        have = 0
    log.info("downloading %s (%d MB, resuming at %d MB)", url, total >> 20, have >> 20)
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "ab" if have else "wb") as f:
            for part in r.iter_content(1 << 20):
                f.write(part)
    if dest.stat().st_size != total:
        raise RuntimeError(f"incomplete download of {url}")
    return dest


def _s(v) -> str:
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else (v or "")


def parse_tags(raw: str) -> list[str]:
    """'|python|pandas|' -> ['python', 'pandas']"""
    return [t for t in raw.split("|") if t]


def iter_questions(path: Path):
    """Stream question rows from a parquet file without loading it all."""
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=4096, columns=COLUMNS):
        d = batch.to_pydict()
        for i in range(batch.num_rows):
            if d["PostTypeId"][i] != 1:
                continue
            owner_id = d["OwnerUserId"][i] or None  # 0 -> unknown
            yield {
                "id": d["Id"][i],
                "title": _s(d["Title"][i]),
                "body": _s(d["Body"][i]),
                "tags": parse_tags(_s(d["Tags"][i])),
                "score": d["Score"][i],
                "created_at": d["CreationDate"][i],
                "owner_id": owner_id,
                "owner_name": _s(d["OwnerDisplayName"][i]) or None,
            }


def process_chunk(conn, rows: list[dict], room: int) -> int:
    """Embed + store rows not already in the table. Returns rows inserted."""
    ids = [r["id"] for r in rows]
    existing = {x[0] for x in conn.execute("SELECT id FROM questions WHERE id = ANY(%s)", (ids,))}
    rows = [r for r in rows if r["id"] not in existing and r["title"].strip()][:room]
    if not rows:
        return 0
    for r in rows:
        r["body"] = embed.strip_html(r["body"])
    vecs = embed.embed([embed.embed_text(r["title"], r["body"]) for r in rows])
    with conn.transaction():
        conn.execute(
            "CREATE TEMP TABLE IF NOT EXISTS staging (id bigint, title text, body text, tags text[], "
            "score int, created_at timestamptz, owner_id bigint, owner_name text, embedding vector(384))"
        )
        conn.execute("TRUNCATE staging")
        with conn.cursor() as cur, cur.copy(
            "COPY staging (id,title,body,tags,score,created_at,owner_id,owner_name,embedding) "
            "FROM STDIN (FORMAT BINARY)"
        ) as cp:
            cp.set_types(["int8", "text", "text", "text[]", "int4", "timestamptz", "int8", "text", "vector"])
            for r, v in zip(rows, vecs):
                cp.write_row((r["id"], r["title"], r["body"], r["tags"], r["score"],
                              r["created_at"], r["owner_id"], r["owner_name"], v))
        cur = conn.execute(
            "INSERT INTO questions (id,title,body,tags,score,created_at,owner_id,owner_name,embedding) "
            "SELECT id,title,body,tags,score,created_at,owner_id,owner_name,embedding FROM staging "
            "ON CONFLICT (id) DO NOTHING"
        )
        return cur.rowcount


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        register_vector(conn)
        have = conn.execute("SELECT count(*) FROM questions").fetchone()[0]
        log.info("table has %d rows; target %d", have, LIMIT)
        start_have, t0, last_log = have, time.time(), 0.0
        if have < LIMIT:
            embed.get_model()
            # Bulk-load without the HNSW index; it is rebuilt below.
            conn.execute("DROP INDEX IF EXISTS questions_embedding_idx")
            buf: list[dict] = []
            done = False
            for url in SOURCE_URLS:
                if done:
                    break
                for q in iter_questions(download(url)):
                    buf.append(q)
                    if len(buf) >= CHUNK:
                        have += process_chunk(conn, buf, LIMIT - have)
                        buf = []
                        now = time.time()
                        if now - last_log > 5:
                            last_log = now
                            log.info("%d/%d rows, %.1f rows/s", have, LIMIT, (have - start_have) / (now - t0))
                        if have >= LIMIT:
                            done = True
                            break
            if buf and have < LIMIT:
                have += process_chunk(conn, buf, LIMIT - have)
            el = time.time() - t0
            log.info("loaded %d new rows in %.0fs (%.1f rows/s); total %d",
                     have - start_have, el, (have - start_have) / max(el, 1e-9), have)
        if not SKIP_INDEXES:
            conn.execute("SET maintenance_work_mem = '512MB'")
            for stmt in INDEXES:
                t = time.time()
                conn.execute(stmt)
                log.info("%s (%.1fs)", stmt.split(" ON ")[0], time.time() - t)
        conn.execute("ANALYZE questions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
