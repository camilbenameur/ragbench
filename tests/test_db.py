import subprocess
import sys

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
