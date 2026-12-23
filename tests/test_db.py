import subprocess
import sys
from pathlib import Path

import numpy as np
import psycopg
import pytest

from ragbench import db
from ragbench.embed import HashEmbedder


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
