import numpy as np
import psycopg
import pytest

from ragbench import db
from ragbench.embed import HashEmbedder


def test_a_failed_rebuild_keeps_the_previous_index(indexed_conn, passages):
    good = HashEmbedder().embed_passages([p["embed_text"] for p in passages])
    bad = good.copy()
    bad[-1, 0] = np.nan  # pgvector refuses NaN, so the COPY fails
    with pytest.raises(psycopg.DataError):
        db.build_index(indexed_conn, passages, bad)
    (n,) = indexed_conn.execute("SELECT count(*) FROM passages").fetchone()
    assert n == len(passages)
