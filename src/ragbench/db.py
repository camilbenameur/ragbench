"""PostgreSQL + pgvector: connection, schema and bulk load.

`DATABASE_URL` selects a normal Postgres (with the `vector` extension available). Without it, an
embedded Postgres from the `pgserver` package is started in `data/pgdata` (dev and tests).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from .embed import DIM

SCHEMA = f"""
CREATE TABLE passages_new (
    passage_id  text CONSTRAINT passages_new_pkey PRIMARY KEY,
    article_id  text NOT NULL,
    cid         text NOT NULL,
    source      text NOT NULL,
    num         text,
    display_num text,
    path        text[] NOT NULL,
    text        text NOT NULL,
    embed_text  text NOT NULL,
    part        int  NOT NULL,
    n_parts     int  NOT NULL,
    url         text,
    embedding   vector({DIM}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('french', embed_text)) STORED
);
"""

INDEXES = """
CREATE INDEX passages_new_embedding_hnsw ON passages_new
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX passages_new_tsv_gin ON passages_new USING gin (tsv);
CREATE INDEX passages_new_article_idx ON passages_new (article_id);
CREATE INDEX passages_new_display_num_idx ON passages_new (display_num);
"""

# BM25 statistics, derived from the lexemes that lexical search already uses (`passages.tsv`):
# one row per (lexeme, passage) with its frequency and the passage length, one row per lexeme with
# its idf. Stop words are left out, so they count neither in a score nor in a length.
# `{source}` is the passages table they are computed from.
BM25 = """
CREATE TABLE bm25_postings_new AS
    SELECT u.lexeme, p.passage_id, cardinality(u.positions)::real AS tf,
           sum(cardinality(u.positions)) OVER (PARTITION BY p.passage_id)::real AS dl
    FROM {source} p, unnest(p.tsv) AS u
    WHERE ts_lexize('french_stem', u.lexeme) IS DISTINCT FROM '{}';
CREATE INDEX bm25_postings_new_lexeme_idx ON bm25_postings_new (lexeme)
    INCLUDE (passage_id, tf, dl);
CREATE TABLE bm25_terms_new AS
    SELECT lexeme, ln(1 + (n - df + 0.5) / (df + 0.5))::float8 AS idf, avgdl
    FROM (SELECT lexeme, count(*) AS df FROM bm25_postings_new GROUP BY lexeme) AS t,
         (SELECT count(*) AS n, avg(dl) AS avgdl
          FROM (SELECT DISTINCT passage_id, dl FROM bm25_postings_new) AS d) AS s;
ALTER TABLE bm25_terms_new ADD CONSTRAINT bm25_terms_new_pkey PRIMARY KEY (lexeme);
ANALYZE bm25_postings_new;
ANALYZE bm25_terms_new;
"""

# Readers are locked out from the DROP to the commit only, not while the new tables load. The old
# tables are dropped in the order in which `retrieve.bm25` locks them, so the two cannot deadlock.
SWAP = """
DROP TABLE IF EXISTS passages, bm25_terms, bm25_postings;
ALTER TABLE passages_new RENAME TO passages;
ALTER INDEX passages_new_pkey RENAME TO passages_pkey;
ALTER INDEX passages_new_embedding_hnsw RENAME TO passages_embedding_hnsw;
ALTER INDEX passages_new_tsv_gin RENAME TO passages_tsv_gin;
ALTER INDEX passages_new_article_idx RENAME TO passages_article_idx;
ALTER INDEX passages_new_display_num_idx RENAME TO passages_display_num_idx;
"""

BM25_DROP = """
DROP TABLE IF EXISTS bm25_terms, bm25_postings;
"""

BM25_RENAME = """
ALTER TABLE bm25_postings_new RENAME TO bm25_postings;
ALTER INDEX bm25_postings_new_lexeme_idx RENAME TO bm25_postings_lexeme_idx;
ALTER TABLE bm25_terms_new RENAME TO bm25_terms;
ALTER INDEX bm25_terms_new_pkey RENAME TO bm25_terms_pkey;
"""

_server = None  # keeps the embedded server alive until the process exits


def database_url(data_dir: Path) -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    return embedded_url(data_dir)


def embedded_url(data_dir: Path) -> str:
    """URI of the embedded Postgres in `data_dir/pgdata`, whatever `DATABASE_URL` says."""
    global _server
    if _server is None:
        try:
            import pgserver
        except ImportError as e:
            raise RuntimeError(
                "the embedded Postgres (`pgserver`) is not installed here; "
                "set DATABASE_URL to a Postgres with the `vector` extension"
            ) from e

        try:
            _server = pgserver.get_server(Path(data_dir) / "pgdata", cleanup_mode="stop")
        except subprocess.CalledProcessError as e:
            # pgserver does not quote the socket directory: a short path with a space fails
            path = Path(data_dir).resolve()
            if not any(c.isspace() for c in str(path)):
                raise
            raise RuntimeError(
                f"the embedded Postgres did not start in {str(path)!r}, probably because of the "
                "space in that path: move the clone, give `--data` a path without one, or set "
                "DATABASE_URL"
            ) from e
    return _server.get_uri()


def connect(data_dir: Path, url: str | None = None) -> psycopg.Connection:
    url = url or database_url(data_dir)
    conn = psycopg.connect(url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


COLUMNS = [
    "passage_id",
    "article_id",
    "cid",
    "source",
    "num",
    "display_num",
    "path",
    "text",
    "embed_text",
    "part",
    "n_parts",
    "url",
]


def build_index(
    conn: psycopg.Connection,
    passages: list[dict],
    embeddings: np.ndarray,
    provenance: dict | None = None,
) -> None:
    """Load new tables (passages and BM25 statistics) beside the current ones and swap them in,
    in one transaction: a failure leaves the previous index as it was, and readers keep using it
    while the new one is built.

    `provenance` (what the embeddings were computed from) is kept in the comment of the table."""
    if len(passages) != len(embeddings):
        raise ValueError(f"{len(passages)} passages but {len(embeddings)} embeddings")
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cols = ", ".join([*COLUMNS, "embedding"])
    with conn.transaction():
        conn.execute(SCHEMA)
        with conn.cursor() as cur, cur.copy(f"COPY passages_new ({cols}) FROM STDIN") as cp:
            for p, v in zip(passages, embeddings, strict=True):
                cp.write_row([*(p[c] for c in COLUMNS), v])
        conn.execute(INDEXES)
        conn.execute("ANALYZE passages_new")
        conn.execute(BM25.replace("{source}", "passages_new"))
        _write_notes(conn, "passages_new", {**(provenance or {}), "bm25": True})
        conn.execute(SWAP)
        conn.execute(BM25_RENAME)
    conn.execute("VACUUM bm25_postings")  # the visibility map allows index-only scans


def build_bm25(conn: psycopg.Connection) -> None:
    """(Re)build the BM25 tables from the `passages` already loaded; no embeddings needed.

    As for `build_index`, the new tables are built beside the current ones and swapped in."""
    with conn.transaction():
        conn.execute(BM25.replace("{source}", "passages"))
        conn.execute(BM25_DROP)
        conn.execute(BM25_RENAME)
        _write_notes(conn, "passages", {**(passages_notes(conn) or {}), "bm25": True})
    conn.execute("VACUUM bm25_postings")


def _write_notes(conn: psycopg.Connection, table: str, notes: dict) -> None:
    query = sql.SQL("COMMENT ON TABLE {} IS {}")
    conn.execute(query.format(sql.Identifier(table), sql.Literal(json.dumps(notes))))


def passages_notes(conn: psycopg.Connection) -> dict | None:
    """What is recorded about the current `passages` table, in its comment: the provenance of the
    embeddings, and `bm25` when the BM25 tables were built from it. The comment goes when the
    table is dropped, even by a version that does not know the BM25 tables. `None` without a
    table; `{}` for a table with no comment, or with one that this package did not write.

    The table and its comment are read from the catalogs in the snapshot of one statement:
    `to_regclass` can already see the table of a rebuild that just committed, whose comment the
    statement cannot see yet, and the index would look stale."""
    row = conn.execute(
        "SELECT d.description FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "LEFT JOIN pg_description d ON d.objoid = c.oid "
        "AND d.classoid = 'pg_class'::regclass AND d.objsubid = 0 "
        "WHERE c.relname = 'passages' AND n.nspname = ANY(current_schemas(true)) "
        "ORDER BY array_position(current_schemas(true), n.nspname) LIMIT 1"
    ).fetchone()
    if row is None:
        return None
    try:
        notes = json.loads(row[0] or "{}")
    except json.JSONDecodeError:
        return {}
    return notes if isinstance(notes, dict) else {}


def index_provenance(conn: psycopg.Connection) -> dict | None:
    """What `build_index` recorded about the embeddings of the current table, if anything."""
    notes = passages_notes(conn) or {}
    return {k: v for k, v in notes.items() if k != "bm25"} or None
