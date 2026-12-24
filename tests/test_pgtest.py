import subprocess
import sys
from pathlib import Path

import psycopg
import pytest
from pgvector.psycopg import register_vector
from psycopg.conninfo import make_conninfo

from pgtest import ForeignTable, open_test_db, refuse_foreign_passages
from ragbench import db
from ragbench.embed import HashEmbedder


def _other_database(conn, name):
    conn.execute(f"DROP DATABASE IF EXISTS {name}")
    conn.execute(f"CREATE DATABASE {name}")
    return psycopg.connect(
        make_conninfo(conn.info.dsn, dbname=name, password=conn.info.password), autocommit=True
    )


def test_ambient_database_url_is_never_used(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@127.0.0.1:1/real-index")
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    conn = open_test_db(tmp_path)  # would raise if it tried the unreachable DATABASE_URL
    assert conn.execute("SELECT 1").fetchone() == (1,)
    conn.close()


def test_unreachable_test_database_url_fails_instead_of_skipping(tmp_path):
    env = {"TEST_DATABASE_URL": "postgresql://nobody@127.0.0.1:1/x", "CI": ""}
    with pytest.raises(psycopg.OperationalError):
        open_test_db(tmp_path, env)


def test_a_real_looking_passages_table_is_refused(indexed_conn, passages):
    other = _other_database(indexed_conn, "guard_real_index")
    try:
        other.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(other)
        real = [{**p, "passage_id": "REAL-" + p["passage_id"]} for p in passages]
        emb = HashEmbedder().embed_passages([p["embed_text"] for p in real])
        db.build_index(other, real, emb)
        own = {p["passage_id"] for p in passages}
        with pytest.raises(ForeignTable):
            refuse_foreign_passages(other, own)
        db.build_index(other, passages, emb)  # the fixture's own rows: a rerun is fine
        refuse_foreign_passages(other, own)
    finally:
        other.close()
        indexed_conn.execute("DROP DATABASE IF EXISTS guard_real_index")


def test_an_empty_database_is_accepted(indexed_conn):
    other = _other_database(indexed_conn, "guard_empty")
    try:
        refuse_foreign_passages(other, {"A1#0"})
    finally:
        other.close()
        indexed_conn.execute("DROP DATABASE IF EXISTS guard_empty")


def test_the_embedded_test_server_stops_with_the_process(tmp_path):
    pytest.importorskip("pgserver")
    code = (
        "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
        "from pgtest import open_test_db; open_test_db(Path(sys.argv[2]), {}).close()"
    )
    tests = str(Path(__file__).parent)
    subprocess.run([sys.executable, "-c", code, tests, str(tmp_path)], check=True, timeout=300)
    assert (tmp_path / "pgdata" / "PG_VERSION").exists()
    assert not (tmp_path / "pgdata" / "postmaster.pid").exists()
