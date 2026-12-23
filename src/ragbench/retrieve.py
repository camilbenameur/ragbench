"""Retrieval modes over the same passages table.

A mode is one first-stage ranker (`lexical` = ts_rank, `bm25`, `vector`), or two of them fused with
RRF (`hybrid`, `hybrid-bm25`).

Every mode returns passages ranked best first. `to_articles` collapses passages to articles
(first, i.e. best, passage per article wins), because questions are annotated with article ids.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import psycopg

from .embed import Embedder

DEFAULT_BM25_K1 = 1.2
DEFAULT_BM25_B = 0.75
DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 100  # passages taken from each ranker before fusion

_SELECT = "passage_id, article_id, source, display_num, text, path"


class NoEmbedder(RuntimeError):
    """A vector or hybrid search was asked of a retriever built without an embedding model."""


class NoBM25(RuntimeError):
    """The BM25 tables are absent, or older than the `passages` table."""


@dataclass(frozen=True)
class Mode:
    """The first-stage rankers of a retrieval mode; two of them are fused with RRF."""

    rankers: tuple[str, ...]


# `lexical`, `vector` and `hybrid` are the modes of the published 2026-12-07 report. A mode name has
# no `+`: a query string would turn it into a space.
MODES = {
    "lexical": Mode(("lexical",)),
    "vector": Mode(("vector",)),
    "hybrid": Mode(("lexical", "vector")),
    "bm25": Mode(("bm25",)),
    "hybrid-bm25": Mode(("bm25", "vector")),
}


def mode_spec(mode: str) -> Mode:
    try:
        return MODES[mode]
    except KeyError:
        raise ValueError(f"unknown mode {mode!r}; expected one of {tuple(MODES)}") from None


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

    The OR query is built from the lexemes of `to_tsvector('french', query)` and cast to
    `tsquery` as they are, so that stemming is exactly that of the index: `to_tsquery` would stem
    them a second time. Lexemes that are stop words themselves (`le`) are dropped.
    """
    row = conn.execute(
        "SELECT string_agg(quote_literal(lexeme), ' | ') FROM unnest(to_tsvector('french', %s)) "
        "WHERE ts_lexize('french_stem', lexeme) IS DISTINCT FROM '{}'",
        (query,),
    ).fetchone()
    if not row or not row[0]:
        return []
    sql = (
        f"SELECT {_SELECT}, ts_rank(tsv, q) AS score "
        "FROM passages, (SELECT %s::tsquery AS q) AS t "
        "WHERE tsv @@ q ORDER BY score DESC, passage_id LIMIT %s"
    )
    return [_hit(r[:-1], r[-1]) for r in conn.execute(sql, (row[0], limit)).fetchall()]


def bm25(
    conn: psycopg.Connection,
    query: str,
    limit: int = DEFAULT_CANDIDATES,
    k1: float = DEFAULT_BM25_K1,
    b: float = DEFAULT_BM25_B,
) -> list[Hit]:
    """Okapi BM25 over the lexemes of `tsv` (same stemming and stop words as `lexical`).

    Each distinct query word counts once. The idf is ln(1 + (n - df + 0.5) / (df + 0.5)), which
    is never negative; idf and average passage length are computed by `ragbench index`.
    """
    built = conn.execute("SELECT obj_description(to_regclass('passages'), 'pg_class')").fetchone()
    if built[0] != "bm25":
        raise NoBM25("BM25 tables missing or stale: run `ragbench index --bm25-only`")
    sql = (
        "WITH top AS ("
        " SELECT x.passage_id, sum(t.idf * x.tf * (%(k1)s + 1)"
        "   / (x.tf + %(k1)s * (1 - %(b)s + %(b)s * x.dl / t.avgdl))) AS score"
        " FROM bm25_terms t JOIN bm25_postings x USING (lexeme)"
        " WHERE t.lexeme = ANY(tsvector_to_array(to_tsvector('french', %(q)s)))"
        " GROUP BY x.passage_id ORDER BY score DESC, x.passage_id LIMIT %(limit)s) "
        f"SELECT {_SELECT}, score FROM top JOIN passages USING (passage_id) "
        "ORDER BY score DESC, passage_id"
    )
    params = {"q": query, "k1": k1, "b": b, "limit": limit}
    return [_hit(r[:-1], r[-1]) for r in conn.execute(sql, params).fetchall()]


def vector(
    conn: psycopg.Connection,
    qvec: np.ndarray,
    limit: int = DEFAULT_CANDIDATES,
    ef_search: int = 100,
) -> list[Hit]:
    """Cosine nearest neighbours through the HNSW index (score = cosine similarity)."""
    conn.execute(f"SET hnsw.ef_search = {int(max(ef_search, limit))}")
    sql = (
        f"SELECT {_SELECT}, 1 - (embedding <=> %s) AS score "
        "FROM passages ORDER BY embedding <=> %s, passage_id LIMIT %s"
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
        bm25_k1: float = DEFAULT_BM25_K1,
        bm25_b: float = DEFAULT_BM25_B,
    ):
        self.conn = conn
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

    def _qvec(self, query: str) -> np.ndarray:
        if self.embedder is None:
            raise NoEmbedder("this mode needs an embedder")
        return self.embedder.embed_queries([query])[0]

    def rank(self, query: str, ranker: str) -> list[Hit]:
        """One first-stage ranking of `candidates` passages."""
        if ranker == "lexical":
            return lexical(self.conn, query, self.candidates)
        if ranker == "bm25":
            return bm25(self.conn, query, self.candidates, self.bm25_k1, self.bm25_b)
        if ranker == "vector":
            return vector(self.conn, self._qvec(query), self.candidates)
        raise ValueError(f"unknown ranker {ranker!r}")

    def combine(self, spec: Mode, rankings: dict[str, list[Hit]], limit: int) -> list[Hit]:
        """The best `limit` passages of rankings that are already computed, fused if two."""
        lists = [rankings[r] for r in spec.rankers]
        return (lists[0] if len(lists) == 1 else rrf(lists, self.rrf_k))[:limit]

    def search(self, query: str, mode: str, limit: int = 10) -> list[Hit]:
        spec = mode_spec(mode)
        return self.combine(spec, {r: self.rank(query, r) for r in spec.rankers}, limit)


def to_articles(hits: list[Hit]) -> list[str]:
    """Article ids in rank order, each article once (rank of its best passage)."""
    seen: dict[str, None] = {}
    for h in hits:
        seen.setdefault(h.article_id, None)
    return list(seen)
