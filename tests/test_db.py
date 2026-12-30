import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psycopg
import pytest

from ragbench import db, retrieve
from ragbench.embed import HashEmbedder
from ragbench.rerank import OverlapReranker


def _connect(url):
    return db.connect(Path("unused"), url=url)


def _count(conn):
    return conn.execute("SELECT count(*) FROM passages").fetchone()[0]


@pytest.fixture
def built(fresh_db, passages):
    """A database holding the fixture index, plus the embeddings it was built from."""
    conn = _connect(fresh_db)
    emb = HashEmbedder().embed_passages([p["embed_text"] for p in passages])
    db.build_index(conn, passages, emb)
    yield conn, emb
    conn.close()


def test_a_failed_rebuild_keeps_the_previous_index(built, passages):
    conn, emb = built
    bad = [*passages[:-1], {**passages[-1], "text": None}]
    with pytest.raises(psycopg.errors.NotNullViolation):
        db.build_index(conn, bad, emb)
    assert _count(conn) == 5


def test_readers_see_the_previous_index_while_the_new_one_loads(built, fresh_db, passages):
    conn, emb = built
    reader = _connect(fresh_db)
    reader.execute("SET statement_timeout = '5s'")  # a reader that is locked out fails here
    seen = []

    class Probed(list):
        def __iter__(self):
            for i, p in enumerate(list.__iter__(self)):
                if i == 1:
                    seen.append(_count(reader))
                yield p

    db.build_index(conn, Probed(passages[:3]), emb[:3])
    assert seen == [5]
    assert _count(reader) == 3
    reader.close()


def test_a_rebuilt_index_keeps_the_same_index_names(built, passages):
    conn, emb = built
    db.build_index(conn, passages, emb)
    names = conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'passages'")
    assert {r[0] for r in names} == {
        "passages_pkey",
        "passages_embedding_hnsw",
        "passages_tsv_gin",
        "passages_article_idx",
        "passages_display_num_idx",
    }


def test_bm25_readers_see_the_previous_index_while_the_new_one_loads(built, fresh_db, passages):
    conn, emb = built
    reader = _connect(fresh_db)
    reader.execute("SET statement_timeout = '5s'")  # a reader that is locked out fails here
    query = "salarié cadres santé"  # A4 and A5 are in the old index only
    before = retrieve.bm25(reader, query)
    seen = []

    class Probed(list):
        def __iter__(self):
            for i, p in enumerate(list.__iter__(self)):
                if i == 1:
                    seen.append(retrieve.bm25(reader, query))
                yield p

    db.build_index(conn, Probed(passages[:3]), emb[:3])
    assert seen == [before] and {"A4#0", "A5#0"} <= {h.passage_id for h in before}
    after = retrieve.bm25(reader, query)
    assert {h.passage_id for h in after} == {"A1#0", "A2#0", "A3#0"}
    reader.close()


def test_the_mark_of_the_table_is_read_in_one_snapshot_while_a_rebuild_commits(
    built, fresh_db, passages
):
    conn, emb = built
    provenance = {"model": "m", "revision": "r", "passages_sha256": "s"}
    db.build_index(conn, passages, emb, provenance)
    reader = _connect(fresh_db)
    with reader.transaction():
        # a snapshot older than the swap, while names resolve to the new table: what a search
        # gets when a rebuild commits between the start of its statement and the name lookup
        reader.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        reader.execute("SELECT 1")
        db.build_index(conn, passages, emb, provenance)
        assert db.passages_notes(reader) == {**provenance, "bm25": True}
    reader.close()


@pytest.mark.parametrize("held", ["passages", "bm25_terms"])
@pytest.mark.parametrize("prepare_threshold", [None, 0], ids=["parsed", "prepared"])
def test_a_bm25_search_locks_the_tables_in_the_order_the_rebuild_drops_them(
    built, fresh_db, prepare_threshold, held
):
    conn, _ = built
    reader = _connect(fresh_db)
    # psycopg prepares a query it has run a few times, and PostgreSQL then locks in another order
    reader.prepare_threshold = prepare_threshold
    hits = retrieve.bm25(reader, "salarié")
    pid = reader.info.backend_pid
    search = threading.Thread(target=lambda: seen.append(retrieve.bm25(reader, "salarié")))
    seen = []
    locks = {}
    with conn.transaction():
        conn.execute(f"LOCK TABLE {held} IN ACCESS EXCLUSIVE MODE")
        search.start()
        for _ in range(500):
            query = (
                "SELECT c.relname, l.granted FROM pg_locks l JOIN pg_class c ON c.oid = l.relation"
                " WHERE l.pid = %s AND c.relname IN ('passages', 'bm25_terms', 'bm25_postings')"
            )
            locks = dict(conn.execute(query, (pid,)).fetchall())
            if False in locks.values():
                break
            time.sleep(0.01)
    search.join()
    reader.close()
    # waiting for `passages`, it holds nothing; waiting for a BM25 table, it already holds it
    waiting = {"passages": False} if held == "passages" else {"passages": True, held: False}
    assert locks == waiting
    assert seen == [hits]


def test_a_rebuild_that_fails_on_bm25_keeps_the_previous_index(built, passages, monkeypatch):
    conn, emb = built
    provenance = {"model": "m", "revision": "r", "passages_sha256": "s"}
    db.build_index(conn, passages, emb, provenance)
    before = retrieve.bm25(conn, "salarié travail")
    monkeypatch.setattr(db, "BM25", db.BM25 + "SELECT 1 / 0;")
    with pytest.raises(psycopg.errors.DivisionByZero):
        db.build_index(conn, passages[:3], emb[:3])
    assert _count(conn) == 5 and db.index_provenance(conn) == provenance
    assert retrieve.bm25(conn, "salarié travail") == before


def test_reranking_drops_the_passages_that_a_rebuild_removed_meanwhile(built, passages):
    conn, emb = built
    r = retrieve.Retriever(conn, reranker=OverlapReranker())
    query = "salarié cadres santé"
    rankings = {"bm25": r.rank(query, "bm25")}
    assert {"A4#0", "A5#0"} <= {h.passage_id for h in rankings["bm25"]}
    db.build_index(conn, passages[:3], emb[:3])
    hits = r.combine(query, retrieve.mode_spec("bm25-rerank"), rankings, 10)
    assert {h.passage_id for h in hits} == {"A1#0", "A2#0", "A3#0"}


def test_rebuilding_the_bm25_tables_keeps_their_index_names_and_the_provenance(built):
    conn, _ = built
    provenance = {"model": "m", "revision": "r", "passages_sha256": "s"}
    conn.execute(f"COMMENT ON TABLE passages IS '{json.dumps(provenance)}'")  # no BM25 mark
    assert db.index_provenance(conn) == provenance
    with pytest.raises(retrieve.NoBM25, match="--bm25-only"):
        retrieve.bm25(conn, "salarié")
    db.build_bm25(conn)
    db.build_bm25(conn)  # a second swap would fail on an index that kept its temporary name
    assert db.index_provenance(conn) == provenance and retrieve.bm25(conn, "salarié")
    names = conn.execute("SELECT indexname FROM pg_indexes WHERE tablename LIKE 'bm25%'")
    assert {r[0] for r in names} == {"bm25_postings_lexeme_idx", "bm25_terms_pkey"}


@pytest.mark.parametrize("comment", ["bm25", "[1]", "not JSON"])
def test_a_comment_that_this_version_did_not_write_is_no_mark_and_no_provenance(built, comment):
    conn, _ = built
    conn.execute(f"COMMENT ON TABLE passages IS '{comment}'")
    assert db.index_provenance(conn) is None
    with pytest.raises(retrieve.NoBM25, match="--bm25-only"):
        retrieve.bm25(conn, "salarié")


def test_a_failed_copy_keeps_the_previous_index(indexed_conn, passages):
    good = HashEmbedder().embed_passages([p["embed_text"] for p in passages])
    bad = good.copy()
    bad[-1, 0] = np.nan  # pgvector refuses NaN, so the COPY fails
    with pytest.raises(psycopg.DataError):
        db.build_index(indexed_conn, passages, bad)
    (n,) = indexed_conn.execute("SELECT count(*) FROM passages").fetchone()
    assert n == len(passages)


def test_the_embedded_server_stops_with_the_process_that_started_it(tmp_path):
    pgserver = pytest.importorskip("pgserver")
    code = "import sys; from ragbench import db; db.embedded_url(sys.argv[1])"
    pgdata = tmp_path / "pgdata"
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, timeout=300)
    try:
        assert (pgdata / "PG_VERSION").exists()  # the server was really set up there
        assert not (pgdata / "postmaster.pid").exists()
    finally:
        if (pgdata / "postmaster.pid").exists():
            pgserver.get_server(pgdata).cleanup()


@pytest.mark.parametrize(
    "folder, error, message",
    [
        ("my data", RuntimeError, "space in that path: move the clone, give `--data`"),
        ("data", subprocess.CalledProcessError, "pg_ctl"),
    ],
)
def test_a_start_that_fails_in_a_path_with_a_space_says_why(
    tmp_path, monkeypatch, folder, error, message
):
    pgserver = pytest.importorskip("pgserver")

    def fails(*_a, **_k):
        raise subprocess.CalledProcessError(1, "pg_ctl")

    monkeypatch.setattr(db, "_server", None)
    monkeypatch.setattr(pgserver, "get_server", fails)
    with pytest.raises(error, match=message):
        db.embedded_url(tmp_path / folder)
