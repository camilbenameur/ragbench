import pytest
from fastapi.testclient import TestClient

from ragbench.answer import AskConfig
from ragbench.api import create_app
from ragbench.embed import HashEmbedder
from ragbench.llm import BudgetExceeded, StubLLM
from ragbench.obslog import StructuredLog
from ragbench.retrieve import Retriever


@pytest.fixture
def client(indexed_conn, tmp_path):
    r = Retriever(indexed_conn, HashEmbedder())
    app = create_app(
        r, StubLLM(), AskConfig(min_evidence=-1.0), StructuredLog(tmp_path / "l.jsonl")
    )
    return TestClient(app)


def test_healthz(client):
    body = client.get("/healthz").json()
    assert body["status"] == "ok" and body["passages"] == 5 and body["llm"] == "stub"


def test_search_modes(client):
    for mode in ("lexical", "vector", "hybrid", "bm25", "hybrid-bm25"):
        r = client.get("/search", params={"q": "durée légale du travail", "mode": mode, "limit": 3})
        assert r.status_code == 200
        res = r.json()["results"]
        assert 1 <= len(res) <= 3 and {"article_id", "text", "score"} <= res[0].keys()
    top = client.get("/search", params={"q": "durée légale du travail", "mode": "lexical"}).json()
    assert top["results"][0]["article_id"] == "A1"


def test_search_validation(client):
    assert client.get("/search", params={"q": "x"}).status_code == 422
    assert client.get("/search", params={"q": "heures", "mode": "nope"}).status_code == 422
    assert client.get("/search", params={"q": "heures", "limit": 500}).status_code == 422


def test_ask_returns_a_checked_citation(client):
    r = client.post("/ask", json={"question": "durée légale du travail effectif"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered" and body["citations"]
    ids = {p["article_id"] for p in body["passages"]}
    assert all(c["article_id"] in ids for c in body["citations"])
    assert body["request_id"]


def test_ask_validation(client):
    assert client.post("/ask", json={"question": "ab"}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 2000}).status_code == 422


def test_ask_gate_refusal_over_http(indexed_conn):
    app = create_app(
        Retriever(indexed_conn, HashEmbedder()), StubLLM(), AskConfig(min_evidence=2.0)
    )
    body = TestClient(app).post("/ask", json={"question": "durée légale du travail"}).json()
    assert body["status"] == "refused_no_evidence" and body["answer"] is None


def test_healthz_reports_database_failure():
    class DeadConn:
        def execute(self, *a):
            raise RuntimeError("down")

    class R:
        conn = DeadConn()

    app = create_app(R(), StubLLM())
    assert TestClient(app).get("/healthz").status_code == 503


def test_lexical_only_deployment_serves_lexical_and_answers_503_otherwise(indexed_conn):
    app = create_app(Retriever(indexed_conn, None), StubLLM(), AskConfig(min_evidence=-1.0))
    c = TestClient(app)
    for mode in ("lexical", "bm25"):
        ok = c.get("/search", params={"q": "durée légale du travail", "mode": mode})
        assert ok.status_code == 200 and ok.json()["results"][0]["article_id"] == "A1"
    for mode in ("vector", "hybrid", "hybrid-bm25"):
        r = c.get("/search", params={"q": "durée légale", "mode": mode})
        assert r.status_code == 503 and "no embedding model" in r.json()["detail"]
    assert c.post("/ask", json={"question": "Quelle est la durée légale ?"}).status_code == 503


def test_an_index_without_bm25_statistics_answers_503_to_the_bm25_modes(indexed_conn):
    retriever = Retriever(indexed_conn, HashEmbedder())
    search = TestClient(create_app(retriever, StubLLM()))
    ask = TestClient(create_app(retriever, StubLLM(), AskConfig(mode="bm25")))
    indexed_conn.execute("COMMENT ON TABLE passages IS NULL")
    try:
        for r in (
            search.get("/search", params={"q": "durée légale", "mode": "bm25"}),
            search.get("/search", params={"q": "durée légale", "mode": "hybrid-bm25"}),
            ask.post("/ask", json={"question": "Quelle est la durée légale ?"}),
        ):
            assert r.status_code == 503 and "BM25" in r.json()["detail"]
    finally:
        indexed_conn.execute("COMMENT ON TABLE passages IS 'bm25'")


def test_a_deployment_without_a_reranker_answers_503_to_the_rerank_modes(indexed_conn):
    retriever = Retriever(indexed_conn, HashEmbedder())
    search = TestClient(create_app(retriever, StubLLM()))
    ask = TestClient(create_app(retriever, StubLLM(), AskConfig(mode="hybrid-rerank")))
    for r in (
        search.get("/search", params={"q": "durée légale", "mode": "vector-rerank"}),
        search.get("/search", params={"q": "durée légale", "mode": "hybrid-bm25-rerank"}),
        ask.post("/ask", json={"question": "Quelle est la durée légale ?"}),
    ):
        assert r.status_code == 503 and "no reranker" in r.json()["detail"]


def test_ask_answers_429_when_the_spending_cap_is_reached(indexed_conn):
    class OverBudget:
        name = "over-budget"

        def complete(self, *a):
            raise BudgetExceeded("cap 0.0100 USD reached")

    app = create_app(
        Retriever(indexed_conn, HashEmbedder()), OverBudget(), AskConfig(min_evidence=-1.0)
    )
    r = TestClient(app).post("/ask", json={"question": "durée légale du travail"})
    assert r.status_code == 429 and "cap" in r.json()["detail"]
