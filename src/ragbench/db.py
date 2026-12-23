"""PostgreSQL + pgvector: connection, schema and bulk load.

`DATABASE_URL` selects a normal Postgres (with the `vector` extension available). Without it, an
embedded Postgres from the `pgserver` package is started in `data/pgdata` (dev and tests).
"""

from __future__ import annotations

import json
import os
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

# Readers are locked out from the DROP to the commit only, not while the new table loads.
SWAP = """
DROP TABLE IF EXISTS passages;
ALTER TABLE passages_new RENAME TO passages;
ALTER INDEX passages_new_pkey RENAME TO passages_pkey;
ALTER INDEX passages_new_embedding_hnsw RENAME TO passages_embedding_hnsw;
ALTER INDEX passages_new_tsv_gin RENAME TO passages_tsv_gin;
ALTER INDEX passages_new_article_idx RENAME TO passages_article_idx;
ALTER INDEX passages_new_display_num_idx RENAME TO passages_display_num_idx;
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

        _server = pgserver.get_server(Path(data_dir) / "pgdata", cleanup_mode="stop")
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
    """Load a new table beside `passages` and swap it in, in one transaction: a failure leaves
    the previous index as it was, and readers keep using it while the new one is built.

    `provenance` (what the embeddings were computed from) is kept as the comment of the table."""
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
        if provenance:
            comment = sql.Literal(json.dumps(provenance))
            conn.execute(sql.SQL("COMMENT ON TABLE passages_new IS {}").format(comment))
        conn.execute("ANALYZE passages_new")
        conn.execute(SWAP)


def index_provenance(conn: psycopg.Connection) -> dict | None:
    """What `build_index` recorded about the current table, if anything."""
    query = "SELECT obj_description(to_regclass('passages'), 'pg_class')"
    (comment,) = conn.execute(query).fetchone()
    return json.loads(comment) if comment else None
