"""Three retrieval modes over the same passages table: lexical, vector, hybrid (RRF).

Every mode returns passages ranked best first. `to_articles` collapses passages to articles
(first, i.e. best, passage per article wins), because questions are annotated with article ids.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import psycopg

from .embed import Embedder

MODES = ("lexical", "vector", "hybrid")
DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 100  # passages taken from each ranker before fusion

_SELECT = "passage_id, article_id, source, display_num, text, path"


class NoEmbedder(RuntimeError):
    """A vector or hybrid search was asked of a retriever built without an embedding model."""


@dataclass
class Hit:
    passage_id: str
    article_id: str
    source: str
    display_num: str | None
    text: str
    path: list[str]
    score: float


def _hit(row, score: float) -> Hit:
    return Hit(*row, score=float(score))


def lexical(conn: psycopg.Connection, query: str, limit: int = DEFAULT_CANDIDATES) -> list[Hit]:
    """Full-text search, 'french' configuration, any query word may match (OR), ts_rank order.

    The OR query is built from the lexemes of `to_tsvector('french', query)` so that stemming
    is exactly that of the index. It is cast to `tsquery` as it is: `to_tsquery('french', ...)`
    would stem the lexemes a second time. A lexeme that is itself a stop word ("le", which is
    what "les" gives) is left out.
    """
    row = conn.execute(
        "SELECT string_agg(quote_literal(lexeme), ' | ') FROM unnest(to_tsvector('french', %s)) "
        "WHERE length(to_tsvector('french', lexeme)) > 0",
        (query,),
    ).fetchone()
    if not row or not row[0]:
        return []
    sql = (
        f"SELECT {_SELECT}, ts_rank(tsv, q) AS score "
        "FROM passages, (SELECT %s::tsquery) AS t(q) "
        "WHERE tsv @@ q ORDER BY score DESC, passage_id LIMIT %s"
    )
    return [_hit(r[:-1], r[-1]) for r in conn.execute(sql, (row[0], limit)).fetchall()]


def vector(
    conn: psycopg.Connection,
    qvec: np.ndarray,
    limit: int = DEFAULT_CANDIDATES,
    ef_search: int = 100,
) -> list[Hit]:
    """Cosine nearest neighbours through the HNSW index (score = cosine similarity)."""
    conn.execute(f"SET hnsw.ef_search = {int(max(ef_search, limit))}")
    # The index serves ORDER BY distance only: PostgreSQL 16 scans the whole table if the tie-break
    # is in the same ORDER BY, so it is applied to the rows the index returned.
    sql = (
        f"SELECT * FROM (SELECT {_SELECT}, 1 - (embedding <=> %s) AS score "
        "FROM passages ORDER BY embedding <=> %s LIMIT %s) AS nearest "
        "ORDER BY score DESC, passage_id"
    )
    return [_hit(r[:-1], r[-1]) for r in conn.execute(sql, (qvec, qvec, limit)).fetchall()]


def rrf(rankings: Iterable[list[Hit]], k: int = DEFAULT_RRF_K) -> list[Hit]:
    """Reciprocal rank fusion: score(d) = sum over rankers of 1 / (k + rank(d)), rank from 1."""
    scores: dict[str, float] = {}
    first: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, h in enumerate(ranking, start=1):
            scores[h.passage_id] = scores.get(h.passage_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(h.passage_id, h)
    fused = sorted(scores, key=lambda pid: (-scores[pid], pid))
    return [Hit(**{**first[pid].__dict__, "score": scores[pid]}) for pid in fused]


class Retriever:
    def __init__(
        self,
        conn: psycopg.Connection,
        embedder: Embedder | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        candidates: int = DEFAULT_CANDIDATES,
    ):
        self.conn = conn
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.candidates = candidates

    def _qvec(self, query: str) -> np.ndarray:
        if self.embedder is None:
            raise NoEmbedder("this mode needs an embedder")
        return self.embedder.embed_queries([query])[0]

    def search(self, query: str, mode: str, limit: int = 10) -> list[Hit]:
        if mode == "lexical":
            return lexical(self.conn, query, self.candidates)[:limit]
        if mode == "vector":
            return vector(self.conn, self._qvec(query), self.candidates)[:limit]
        if mode == "hybrid":
            a = lexical(self.conn, query, self.candidates)
            b = vector(self.conn, self._qvec(query), self.candidates)
            return rrf([a, b], self.rrf_k)[:limit]
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")


def to_articles(hits: list[Hit]) -> list[str]:
    """Article ids in rank order, each article once (rank of its best passage)."""
    seen: dict[str, None] = {}
    for h in hits:
        seen.setdefault(h.article_id, None)
    return list(seen)
