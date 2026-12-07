import pytest
from fastapi.testclient import TestClient

import api
import search


class FakeConn:
    def execute(self, *a, **k):
        class C:
            def fetchone(self):
                return (42,)
        return C()


class FakePool:
    def connection(self):
        pool = self

        class Ctx:
            def __enter__(self):
                return FakeConn()

            def __exit__(self, *a):
                return False
        return Ctx()


ROW = (1, "Title", ["python"], 5, 99, "Alice", 0.5)


@pytest.fixture
def client(monkeypatch):
    calls = {}

    def vec(conn, qvec, tag, limit, ef, exact):
        calls["vector"] = dict(tag=tag, limit=limit, ef=ef, exact=exact)
        return [ROW]

    def kw(conn, q, tag, limit):
        calls["keyword"] = dict(q=q, tag=tag, limit=limit)
        return [ROW]

    monkeypatch.setattr(search, "vector_search", vec)
    monkeypatch.setattr(search, "keyword_search", kw)
    app = api.create_app(pool=FakePool(), embed_fn=lambda t: [0.0] * 384)
    with TestClient(app) as c:
        c.calls = calls
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["questions"] == 42


def test_defaults(client):
    r = client.get("/search", params={"q": "hello"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "vector"
    assert client.calls["vector"] == dict(tag=None, limit=10, ef=40, exact=False)
    res = body["results"][0]
    assert res["url"] == "https://stackoverflow.com/q/1"
    assert res["author"] == "Alice" and res["author_url"].endswith("/users/99")
    assert {"query_ms", "rank_score", "tags", "score", "title", "id"} <= body.keys() | res.keys()


def test_keyword_mode_skips_embedding(client):
    r = client.get("/search", params={"q": "x", "mode": "keyword", "tag": " Python "})
    assert r.status_code == 200
    assert client.calls["keyword"]["tag"] == "python"
    assert "vector" not in client.calls


def test_hybrid_fuses(client):
    r = client.get("/search", params={"q": "x", "mode": "hybrid"})
    assert r.status_code == 200
    assert [x["id"] for x in r.json()["results"]] == [1]
    assert r.json()["results"][0]["rank_score"] == pytest.approx(2 / 61, abs=1e-6)


@pytest.mark.parametrize("params", [
    {},                                  # q required
    {"q": ""},
    {"q": "   "},
    {"q": "x", "mode": "fuzzy"},
    {"q": "x", "limit": 51},
    {"q": "x", "limit": 0},
    {"q": "x", "ef_search": 0},
    {"q": "x", "ef_search": 1001},
])
def test_invalid_params(client, params):
    assert client.get("/search", params=params).status_code == 422


def test_limit_50_ok_and_exact_flag(client):
    r = client.get("/search", params={"q": "x", "limit": 50, "exact": "true", "ef_search": 100})
    assert r.status_code == 200
    assert client.calls["vector"] == dict(tag=None, limit=50, ef=100, exact=True)
