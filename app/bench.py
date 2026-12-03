"""Recall and latency: HNSW (various ef_search) vs. exact scan.

Usage: python bench.py   (env: DATABASE_URL, BENCH_QUERIES=100, BENCH_K=10)
Queries are the stored embeddings of randomly sampled questions (the query row itself is
excluded from both result sets), so no model is needed.
"""
import os
import statistics
import time

import psycopg
from pgvector.psycopg import register_vector

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://so:so@localhost:5432/so")
N = int(os.environ.get("BENCH_QUERIES", "100"))
K = int(os.environ.get("BENCH_K", "10"))
EF_VALUES = [10, 20, 40, 80, 160, 320]

SQL = "SELECT id FROM questions WHERE id <> %s ORDER BY embedding <=> %s LIMIT %s"


def run(conn, qid, qvec, ef, exact):
    with conn.transaction():
        conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(ef, K + 1)),))
        if exact:
            conn.execute("SELECT set_config('enable_indexscan', 'off', true)")
            conn.execute("SELECT set_config('enable_bitmapscan', 'off', true)")
        t = time.perf_counter()
        ids = [r[0] for r in conn.execute(SQL, (qid, qvec, K))]
        return ids, (time.perf_counter() - t) * 1000


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def main():
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        register_vector(conn)
        total = conn.execute("SELECT count(*) FROM questions").fetchone()[0]
        has_idx = conn.execute(
            "SELECT count(*) FROM pg_indexes WHERE indexname='questions_embedding_idx'").fetchone()[0]
        queries = conn.execute(
            "SELECT id, embedding FROM questions ORDER BY random() LIMIT %s", (N,)).fetchall()
        exact = {}
        lat = []
        for qid, v in queries:
            exact[qid], ms = run(conn, qid, v, 0, True)
            lat.append(ms)
        print(f"rows={total} hnsw_index={'yes' if has_idx else 'NO'} queries={len(queries)} k={K}\n")
        print("| setting | recall@%d | p50 ms | p95 ms |" % K)
        print("|---|---|---|---|")
        print(f"| exact (no index) | 1.000 | {statistics.median(lat):.2f} | {pct(lat, .95):.2f} |")
        for ef in EF_VALUES:
            rec, lat = [], []
            for qid, v in queries:
                ids, ms = run(conn, qid, v, ef, False)
                rec.append(len(set(ids) & set(exact[qid])) / K)
                lat.append(ms)
            print(f"| hnsw ef_search={ef} | {statistics.mean(rec):.3f} | "
                  f"{statistics.median(lat):.2f} | {pct(lat, .95):.2f} |")


if __name__ == "__main__":
    main()
