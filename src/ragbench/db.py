"""PostgreSQL + pgvector: connection, schema and bulk load.

`DATABASE_URL` selects a normal Postgres (with the `vector` extension available). Without it, an
embedded Postgres from the `pgserver` package is started in `data/pgdata` (dev and tests).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .embed import DIM

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS passages, bm25_postings, bm25_terms;
CREATE TABLE passages (
    passage_id  text PRIMARY KEY,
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
CREATE INDEX passages_embedding_hnsw ON passages
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX passages_tsv_gin ON passages USING gin (tsv);
CREATE INDEX passages_article_idx ON passages (article_id);
CREATE INDEX passages_display_num_idx ON passages (display_num);
"""

# BM25 statistics, derived from the lexemes that lexical search already uses (`passages.tsv`):
# one row per (lexeme, passage) with its frequency and the passage length, one row per lexeme with
# its idf. Stop words are left out, so they count neither in a score nor in a length.
BM25 = """
DROP TABLE IF EXISTS bm25_postings, bm25_terms;
CREATE TABLE bm25_postings AS
    SELECT u.lexeme, p.passage_id, cardinality(u.positions)::real AS tf,
           sum(cardinality(u.positions)) OVER (PARTITION BY p.passage_id)::real AS dl
    FROM passages p, unnest(p.tsv) AS u
    WHERE ts_lexize('french_stem', u.lexeme) IS DISTINCT FROM '{}';
CREATE INDEX bm25_postings_lexeme_idx ON bm25_postings (lexeme) INCLUDE (passage_id, tf, dl);
CREATE TABLE bm25_terms AS
    SELECT lexeme, ln(1 + (n - df + 0.5) / (df + 0.5))::float8 AS idf, avgdl
    FROM (SELECT lexeme, count(*) AS df FROM bm25_postings GROUP BY lexeme) AS t,
         (SELECT count(*) AS n, avg(dl) AS avgdl
          FROM (SELECT DISTINCT passage_id, dl FROM bm25_postings) AS d) AS s;
ALTER TABLE bm25_terms ADD PRIMARY KEY (lexeme);
-- Marks the statistics as built from this `passages` table: the comment goes when the table is
-- dropped, even by a version that does not know the BM25 tables.
COMMENT ON TABLE passages IS 'bm25';
"""

_server = None  # keeps the embedded server alive for the life of the process


def database_url(data_dir: Path) -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    return embedded_url(data_dir)


def embedded_url(data_dir: Path) -> str:
    """URI of the embedded Postgres in `data_dir/pgdata`, whatever `DATABASE_URL` says."""
    global _server
    if _server is None:
        import pgserver

        _server = pgserver.get_server(Path(data_dir) / "pgdata", cleanup_mode=None)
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


def build_index(conn: psycopg.Connection, passages: list[dict], embeddings: np.ndarray) -> None:
    if len(passages) != len(embeddings):
        raise ValueError(f"{len(passages)} passages but {len(embeddings)} embeddings")
    conn.execute(SCHEMA)
    cols = ", ".join([*COLUMNS, "embedding"])
    with conn.cursor() as cur, cur.copy(f"COPY passages ({cols}) FROM STDIN") as cp:
        for p, v in zip(passages, embeddings, strict=True):
            cp.write_row([*(p[c] for c in COLUMNS), v])
    conn.execute(INDEXES)
    conn.execute("ANALYZE passages")
    build_bm25(conn)


def build_bm25(conn: psycopg.Connection) -> None:
    """(Re)build the BM25 tables from the `passages` already loaded; no embeddings needed."""
    with conn.transaction():  # a failure leaves the previous tables in place
        conn.execute(BM25)
    conn.execute("VACUUM ANALYZE bm25_postings")  # the visibility map allows index-only scans
    conn.execute("ANALYZE bm25_terms")
