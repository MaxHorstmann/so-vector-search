"""FastAPI search service."""
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse

import search

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://so:so@localhost:5432/so")
STATIC = Path(__file__).parent / "static"
LICENSE = "CC BY-SA 4.0"
# Seconds a cache may reuse a /search response without revalidating (0 = always revalidate).
SEARCH_MAX_AGE = int(os.environ.get("SEARCH_CACHE_MAX_AGE", "60"))


def _configure(conn):
    from pgvector.psycopg import register_vector
    register_vector(conn)


def _result(row) -> dict:
    id_, title, tags, score, owner_id, owner_name, rank = row
    return {
        "id": id_,
        "title": title,
        "tags": tags,
        "score": score,
        "url": f"https://stackoverflow.com/q/{id_}",
        "author": owner_name or (f"user {owner_id}" if owner_id else None),
        "author_url": f"https://stackoverflow.com/users/{owner_id}" if owner_id else None,
        "license": LICENSE,
        "rank_score": round(float(rank), 6),
    }


def _etag(query: str, mode: str, results: list) -> str:
    """Weak ETag over the semantic content of a response (timings excluded)."""
    payload = json.dumps([query, mode, results], sort_keys=True, separators=(",", ":"))
    return 'W/"%s"' % hashlib.sha256(payload.encode()).hexdigest()[:32]


def _etag_matches(header: Optional[str], etag: str) -> bool:
    """If-None-Match check using weak comparison (RFC 9110 section 13.1.2)."""
    if not header:
        return False
    if header.strip() == "*":
        return True
    opaque = etag.removeprefix("W/")
    return any(c.strip().removeprefix("W/") == opaque for c in header.split(","))


def create_app(pool=None, embed_fn: Optional[Callable] = None) -> FastAPI:
    """pool / embed_fn can be injected (tests); otherwise created at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if pool is None:
            from psycopg_pool import ConnectionPool
            app.state.pool = ConnectionPool(DATABASE_URL, min_size=1, max_size=8,
                                            configure=_configure, open=True,
                                            check=ConnectionPool.check_connection)
        else:
            app.state.pool = pool
        if embed_fn is None:
            import embed
            embed.get_model()  # load once at startup
            app.state.embed = lambda text: embed.embed([text])[0]
        else:
            app.state.embed = embed_fn
        yield
        if pool is None:
            app.state.pool.close()

    app = FastAPI(title="so-vector-search", lifespan=lifespan)

    @app.get("/health")
    def health():
        try:
            with app.state.pool.connection() as conn:
                n = conn.execute("SELECT count(*) FROM questions").fetchone()[0]
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, f"database unavailable: {e.__class__.__name__}")
        return {"status": "ok", "questions": n}

    @app.get("/search")
    def do_search(
        request: Request,
        q: str = Query(..., min_length=1, max_length=500),
        mode: Literal["vector", "keyword", "hybrid"] = "vector",
        tag: Optional[str] = Query(None, min_length=1, max_length=64),
        limit: int = Query(10, ge=1, le=50),
        ef_search: int = Query(40, ge=1, le=1000),
        exact: bool = False,
    ):
        if not q.strip():
            raise HTTPException(422, "q must not be blank")
        tag = tag.strip().lower() if tag else None
        t0 = time.perf_counter()
        qvec = None
        if mode != "keyword":
            qvec = app.state.embed(q)
        t1 = time.perf_counter()
        with app.state.pool.connection() as conn:
            if mode == "vector":
                rows = search.vector_search(conn, qvec, tag, limit, ef_search, exact)
            elif mode == "keyword":
                rows = search.keyword_search(conn, q, tag, limit)
            else:
                rows = search.hybrid_search(conn, q, qvec, tag, limit, ef_search, exact)
        t2 = time.perf_counter()
        results = [_result(r) for r in rows]
        etag = _etag(q, mode, results)
        headers = {"ETag": etag, "Cache-Control": f"public, max-age={SEARCH_MAX_AGE}"}
        if _etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)
        return JSONResponse({
            "query": q,
            "mode": mode,
            "query_ms": round((t2 - t0) * 1000, 2),
            "embed_ms": round((t1 - t0) * 1000, 2),
            "db_ms": round((t2 - t1) * 1000, 2),
            "results": results,
        }, headers=headers)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
