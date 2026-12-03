"""Search queries (vector / keyword / hybrid) and rank fusion."""
from typing import Iterable

FUSION_DEPTH = 50  # top-N taken from each ranking for hybrid
RRF_K = 60

COLS = "id, title, tags, score, owner_id, owner_name"


def rrf(rankings: Iterable[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion. Each ranking is a list of ids, best first.

    Returns (id, fused_score) sorted by score desc, ties broken by id for determinism.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for pos, id_ in enumerate(ranking, start=1):
            scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + pos)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def _tag_clause(tag):
    return ("AND tags @> ARRAY[%s]::text[]", [tag]) if tag else ("", [])


def vector_search(conn, qvec, tag, limit, ef_search, exact):
    """Cosine-distance search. Per-query settings via set_config(..., is_local=true)."""
    tag_sql, tag_args = _tag_clause(tag)
    with conn.transaction():
        # hnsw returns at most ef_search rows, so never use less than the limit.
        conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(ef_search, limit)),))
        if tag:
            conn.execute("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
        if exact:
            conn.execute("SELECT set_config('enable_indexscan', 'off', true)")
            conn.execute("SELECT set_config('enable_bitmapscan', 'off', true)")
        rows = conn.execute(
            f"SELECT {COLS}, 1 - (embedding <=> %s) AS rank_score FROM questions "
            f"WHERE true {tag_sql} ORDER BY embedding <=> %s LIMIT %s",
            [qvec, *tag_args, qvec, limit],
        ).fetchall()
    return rows


def keyword_search(conn, q, tag, limit):
    tag_sql, tag_args = _tag_clause(tag)
    with conn.transaction():
        return conn.execute(
            f"SELECT {COLS}, ts_rank_cd(fts, query) AS rank_score "
            f"FROM questions, websearch_to_tsquery('english', %s) AS query "
            f"WHERE fts @@ query {tag_sql} ORDER BY rank_score DESC, id LIMIT %s",
            [q, *tag_args, limit],
        ).fetchall()


def hybrid_search(conn, q, qvec, tag, limit, ef_search, exact):
    v = vector_search(conn, qvec, tag, FUSION_DEPTH, ef_search, exact)
    k = keyword_search(conn, q, tag, FUSION_DEPTH)
    by_id = {r[0]: r for r in (*k, *v)}
    fused = rrf([[r[0] for r in v], [r[0] for r in k]])[:limit]
    # replace the per-ranking score with the fused score
    return [(*by_id[i][:6], score) for i, score in fused]
