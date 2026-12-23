from pathlib import Path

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
