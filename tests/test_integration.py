"""Runs against a loaded database (DATABASE_URL); skipped if unavailable or empty."""
import os

import psycopg
import pytest
from pgvector.psycopg import register_vector

import search

URL = os.environ.get("DATABASE_URL", "postgresql://so:so@localhost:5432/so")


@pytest.fixture(scope="module")
def conn():
    try:
        c = psycopg.connect(URL, autocommit=True, connect_timeout=3)
        register_vector(c)
        n = c.execute("SELECT count(*) FROM questions").fetchone()[0]
    except Exception:
        pytest.skip("database not available")
    if n < 100:
        pytest.skip("database not loaded")
    yield c
    c.close()


@pytest.fixture(scope="module")
def sample(conn):
    return conn.execute("SELECT id, title, embedding, tags[1] FROM questions ORDER BY id LIMIT 1 OFFSET 50").fetchone()


def test_vector_finds_itself_and_exact_agrees(conn, sample):
    id_, _, vec, _ = sample
    ann = search.vector_search(conn, vec, None, 10, 40, False)
    exact = search.vector_search(conn, vec, None, 10, 40, True)
    assert ann[0][0] == id_ and exact[0][0] == id_
    assert abs(ann[0][-1] - 1.0) < 1e-3
    assert len({r[0] for r in ann} & {r[0] for r in exact}) >= 8


def test_limit_above_ef_search_still_returns_limit(conn, sample):
    assert len(search.vector_search(conn, sample[2], None, 50, 10, False)) == 50


def test_tag_filter(conn, sample):
    _, _, vec, tag = sample
    for rows in (search.vector_search(conn, vec, tag, 20, 40, False),
                 search.keyword_search(conn, sample[1], tag, 20)):
        assert rows and all(tag in r[2] for r in rows)


def test_keyword_and_hybrid(conn, sample):
    id_, title, vec, _ = sample
    kw = search.keyword_search(conn, title, None, 10)
    assert id_ in [r[0] for r in kw]
    hy = search.hybrid_search(conn, title, vec, None, 10, 40, False)
    assert hy[0][0] == id_
    assert len(hy) == len({r[0] for r in hy}) <= 10


def test_keyword_no_match(conn):
    assert search.keyword_search(conn, "zzqxjvkw", None, 10) == []
