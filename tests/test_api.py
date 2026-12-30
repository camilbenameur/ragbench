import json
import threading
import time
import tomllib
from pathlib import Path

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo

import ragbench
from ragbench import api, cli, db
from ragbench.answer import AskConfig
from ragbench.api import create_app
from ragbench.embed import HashEmbedder
from ragbench.llm import (
    BudgetExceeded,
    CostGuard,
    GuardedLLM,
    LLMResult,
    OpenAICompatLLM,
    Pricing,
    StubLLM,
    Usage,
)
from ragbench.obslog import StructuredLog
from ragbench.rerank import OverlapReranker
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
        db.build_bm25(indexed_conn)  # the database is shared with the other tests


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


def test_before_the_index_is_built_the_api_answers_503_and_says_what_to_run(fresh_db):
    conn = db.connect(Path("unused"), url=fresh_db)
    try:
        client = TestClient(create_app(Retriever(conn, HashEmbedder()), StubLLM()))
        replies = [
            client.get("/search", params={"q": "durée légale", "mode": mode})
            for mode in ("lexical", "vector", "hybrid", "bm25")
        ]
        replies.append(client.post("/ask", json={"question": "Quelle est la durée légale ?"}))
        replies.append(client.get("/healthz"))
        for r in replies:
            assert r.status_code == 503
            assert r.json() == {"detail": "no `passages` table here: run `ragbench index`"}
    finally:
        conn.close()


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


def test_concurrent_asks_cannot_overspend_the_cap(indexed_conn):
    class Slow:
        name = "slow"

        def complete(self, system, user, max_tokens):
            time.sleep(0.5)  # long enough for the other requests to arrive
            return LLMResult("{}", Usage(1, max_tokens), self.name)

    # output tokens only are priced, so a call costs 0.7 USD: one fits under 1.0, two do not
    guard = CostGuard(1.0, Pricing(0.0, 1000.0))
    app = create_app(
        Retriever(indexed_conn, HashEmbedder()),
        GuardedLLM(Slow(), guard),
        AskConfig(min_evidence=-1.0, max_tokens=700),
    )
    client = TestClient(app)
    codes: list[int] = []

    def post():
        r = client.post("/ask", json={"question": "durée légale du travail"})
        codes.append(r.status_code)

    threads = [threading.Thread(target=post) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(codes) == [200, 429, 429, 429]
    assert guard.spent == pytest.approx(0.7)


def _connector(conn):
    url = make_conninfo(conn.info.dsn, password=conn.info.password)
    return lambda: db.connect(Path("unused"), url=url)


def _kill(admin, conn):
    """What a database restart does to a session."""
    admin.execute("SELECT pg_terminate_backend(%s, 5000)", (conn.info.backend_pid,))


@pytest.mark.parametrize("first", ["/healthz", "/search?q=heures&mode=lexical"])
def test_the_api_reconnects_after_losing_its_database_connection(indexed_conn, first):
    connect = _connector(indexed_conn)
    r = Retriever(connect(), HashEmbedder())
    app = create_app(r, StubLLM(), AskConfig(min_evidence=-1.0), connect=connect)
    c = TestClient(app, raise_server_exceptions=False)
    lost = r.conn
    _kill(indexed_conn, lost)
    c.get(first)  # this request may be the one that finds the connection dead
    assert c.get("/healthz").status_code == 200
    assert c.get("/search", params={"q": "heures", "mode": "hybrid"}).status_code == 200
    assert c.post("/ask", json={"question": "durée légale du travail"}).status_code == 200
    assert r.conn is not lost
    r.conn.close()


@pytest.mark.parametrize(
    "mode", ["bm25", "hybrid-bm25", "bm25-rerank", "hybrid-rerank", "hybrid-bm25-rerank"]
)
def test_the_new_modes_answer_503_on_a_cut_connection_then_use_the_new_one(indexed_conn, mode):
    connect = _connector(indexed_conn)
    r = Retriever(connect(), HashEmbedder(), reranker=OverlapReranker())
    cfg = AskConfig(mode=mode, min_evidence=-1.0)
    c = TestClient(create_app(r, StubLLM(), cfg, connect=connect), raise_server_exceptions=False)
    requests = [
        lambda: c.get("/search", params={"q": "durée légale du travail", "mode": mode}),
        lambda: c.post("/ask", json={"question": "durée légale du travail"}),
    ]
    try:
        for send in requests:
            _kill(indexed_conn, r.conn)
            failed = send()
            assert failed.status_code == 503 and "database unavailable" in failed.json()["detail"]
            assert send().status_code == 200
    finally:
        r.conn.close()


def test_the_api_keeps_trying_while_the_database_is_down(indexed_conn):
    connect = _connector(indexed_conn)
    down = [True]

    def flaky():
        if down.pop() if down else False:
            raise psycopg.OperationalError("still starting")
        return connect()

    r = Retriever(connect(), HashEmbedder())
    r.conn.close()
    c = TestClient(create_app(r, StubLLM(), connect=flaky))
    assert c.get("/healthz").status_code == 503
    assert c.get("/healthz").status_code == 200
    r.conn.close()


def test_serve_gives_the_api_a_way_to_reconnect(monkeypatch):
    import uvicorn

    seen = {}
    monkeypatch.setattr(cli, "_retriever", lambda args, modes: "retriever")
    monkeypatch.setattr(db, "connect", lambda data_dir: f"connection to {data_dir}")
    monkeypatch.setattr(api, "create_app", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    cli.main(["--data", "somewhere", "serve"])
    assert seen["connect"]() == "connection to somewhere"


def test_a_cut_database_connection_answers_503_then_is_reopened(indexed_conn, tmp_path):
    url = make_conninfo(indexed_conn.info.dsn, password=indexed_conn.info.password)

    def connect():
        return db.connect(tmp_path, url=url)

    r = Retriever(connect(), HashEmbedder())
    app = create_app(r, StubLLM(), AskConfig(min_evidence=-1.0), connect=connect)
    c = TestClient(app, raise_server_exceptions=False)

    def cut():
        pid = r.conn.info.backend_pid
        # wait up to 5 s for the backend to be gone
        indexed_conn.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,))

    requests = [
        lambda: c.get("/search", params={"q": "durée légale du travail"}),
        lambda: c.post("/ask", json={"question": "durée légale du travail"}),
        lambda: c.get("/healthz"),
    ]
    try:
        for send in requests:
            cut()
            failed = send()
            assert failed.status_code == 503 and "database unavailable" in failed.json()["detail"]
            assert send().status_code == 200
    finally:
        r.conn.close()


def test_the_package_and_the_api_report_the_released_version():
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    released = tomllib.loads(pyproject.read_text())["project"]["version"]
    assert ragbench.__version__ == released
    assert create_app(None, StubLLM()).version == released


@pytest.mark.parametrize("log_text", [False, True])
def test_search_logs_the_fingerprint_and_the_text_only_on_request(indexed_conn, tmp_path, log_text):
    path = tmp_path / "s.jsonl"
    sink = StructuredLog(path, log_text=log_text)
    c = TestClient(create_app(Retriever(indexed_conn, None), StubLLM(), sink=sink))
    assert c.get("/search", params={"q": "durée légale", "mode": "lexical"}).status_code == 200
    assert c.get("/search", params={"q": "durée légale", "mode": "vector"}).status_code == 503
    ok, failed = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for line in (ok, failed):
        assert line["question_len"] == 12 and len(line["question_sha256"]) == 12
        assert line.get("question") == ("durée légale" if log_text else None)
    assert "error" not in ok and failed["error"] == "NoEmbedder"


def test_a_slow_log_mirror_does_not_hold_the_request_lock():
    writing, release = threading.Event(), threading.Event()

    class SlowMirror:
        def write(self, _record):
            writing.set()
            release.wait(30)

    class Conn:
        def execute(self, *a):
            return self

        def fetchone(self):
            return (1,)

    class NoHits:
        conn = Conn()

        def search(self, q, mode, limit):
            return []

    client = TestClient(
        create_app(NoHits(), StubLLM(), sink=StructuredLog(None, mirrors=[SlowMirror()]))
    )
    search = threading.Thread(target=client.get, args=("/search?q=heures",))
    health: list[int] = []
    probe = threading.Thread(target=lambda: health.append(client.get("/healthz").status_code))
    search.start()
    try:
        assert writing.wait(5)
        probe.start()
        probe.join(5)
        assert health == [200]  # answered while the mirror was still writing
    finally:
        release.set()
        search.join()
        if probe.ident:
            probe.join()


def _refused(request):
    raise httpx.ConnectError("connection refused", request=request)


def _too_slow(request):
    raise httpx.ReadTimeout("timed out", request=request)


@pytest.mark.parametrize(
    "server",
    [
        _refused,
        _too_slow,
        lambda request: httpx.Response(503, text="secret-body: loading the model"),
        lambda request: httpx.Response(200, text="<html>secret-body</html>"),
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": [1]}}]}),
    ],
    ids=["unreachable", "timeout", "http-503", "html-200", "content-not-text"],
)
def test_ask_answers_502_when_the_model_server_fails(indexed_conn, server, caplog):
    model = OpenAICompatLLM(
        "http://model.internal:8080/v1",
        "m",
        client=httpx.Client(transport=httpx.MockTransport(server)),
        retry_delays=(),
    )
    app = create_app(Retriever(indexed_conn, HashEmbedder()), model, AskConfig(min_evidence=-1.0))
    r = TestClient(app).post("/ask", json={"question": "durée légale du travail"})
    assert r.status_code == 502 and r.json() == {"detail": "the model server failed to answer"}
    assert "model.internal" in caplog.text
