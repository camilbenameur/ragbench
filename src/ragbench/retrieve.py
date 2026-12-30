"""Retrieval modes over the same passages table.

A mode is one first-stage ranker (`lexical` = ts_rank, `bm25`, `vector`), or two of them fused with
RRF (`hybrid`, `hybrid-bm25`). With `-rerank` after its name, a cross-encoder then reorders the best
`rerank_depth` passages of that first stage and the others are dropped.

Every mode returns passages ranked best first. `to_articles` collapses passages to articles
(first, i.e. best, passage per article wins), because questions are annotated with article ids.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
import psycopg

from .db import index_provenance, passages_notes
from .embed import Embedder
from .rerank import Reranker

DEFAULT_BM25_K1 = 1.2
DEFAULT_BM25_B = 0.75
DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 100  # passages taken from each ranker before fusion
DEFAULT_RERANK_DEPTH = 30  # passages read by the cross-encoder
MAX_VECTOR_CANDIDATES = 1000  # the vector query sets hnsw.ef_search to it: pgvector's limit

_SELECT = "passage_id, article_id, source, display_num, text, path"
# An article of the Code as users type it: "L.3121-27", "l3121-27", "R*1422-1".
_ARTICLE_REF = re.compile(r"\b([LRD])\.?\s*(\*?\d{1,4}(?:-\d+)+)", re.IGNORECASE)


class NoEmbedder(RuntimeError):
    """A vector or hybrid search was asked of a retriever built without an embedding model."""


class NoBM25(RuntimeError):
    """The BM25 tables are absent, or older than the `passages` table."""


class NoReranker(RuntimeError):
    """A rerank mode was asked of a retriever built without a cross-encoder."""


@dataclass(frozen=True)
class Mode:
    """The first-stage rankers of a retrieval mode (two are fused with RRF), then reranking."""

    rankers: tuple[str, ...]
    rerank: bool = False


# `lexical`, `vector` and `hybrid` are the modes of the published 2026-12-07 report. A mode name has
# no `+`: a query string would turn it into a space.
_FIRST_STAGES = {
    "lexical": ("lexical",),
    "vector": ("vector",),
    "hybrid": ("lexical", "vector"),
    "bm25": ("bm25",),
    "hybrid-bm25": ("bm25", "vector"),
}
MODES = {name: Mode(rankers) for name, rankers in _FIRST_STAGES.items()} | {
    f"{name}-rerank": Mode(rankers, rerank=True) for name, rankers in _FIRST_STAGES.items()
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


def _with_spaced_refs(query: str) -> str:
    """The query for the word rankers, with "L. 3121-27" added for each article typed otherwise.

    PostgreSQL reads "L.3121-27" as one word, which the article numbered "L. 3121-27" does not
    hold. What was typed stays: some texts write it that way. A query already spelled like the
    index comes back unchanged.
    """
    refs = [(m[0], f"{m[1].upper()}. {m[2]}") for m in _ARTICLE_REF.finditer(query)]
    return " ".join([query, *(spaced for typed, spaced in refs if typed != spaced)])


def lexical(conn: psycopg.Connection, query: str, limit: int = DEFAULT_CANDIDATES) -> list[Hit]:
    """Full-text search, 'french' configuration, any query word may match (OR), ts_rank order.

    The OR query is built from the lexemes of `to_tsvector('french', query)` and cast to
    `tsquery` as they are, so that stemming is exactly that of the index: `to_tsquery` would stem
    them a second time. Lexemes that are stop words themselves (`le`) are dropped.
    """
    row = conn.execute(
        "SELECT string_agg(quote_literal(lexeme), ' | ') FROM unnest(to_tsvector('french', %s)) "
        "WHERE ts_lexize('french_stem', lexeme) IS DISTINCT FROM '{}'",
        (_with_spaced_refs(query),),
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
    notes = passages_notes(conn)
    if notes is None:
        raise NoBM25("no `passages` table here: run `ragbench index`")
    if not notes.get("bm25"):
        raise NoBM25("BM25 tables missing or stale: run `ragbench index --bm25-only`")
    # `passages` comes first in FROM so that every run of the query, prepared or not, locks it
    # first, as `db.SWAP` does: in another order a search can deadlock with a rebuild.
    sql = (
        f"SELECT {_SELECT}, score FROM passages JOIN ("
        " SELECT x.passage_id, sum(t.idf * x.tf * (%(k1)s + 1)"
        "   / (x.tf + %(k1)s * (1 - %(b)s + %(b)s * x.dl / t.avgdl))) AS score"
        " FROM bm25_terms t JOIN bm25_postings x USING (lexeme)"
        " WHERE t.lexeme = ANY(tsvector_to_array(to_tsvector('french', %(q)s)))"
        " GROUP BY x.passage_id ORDER BY score DESC, x.passage_id LIMIT %(limit)s) AS top "
        "USING (passage_id) ORDER BY score DESC, passage_id"
    )
    params = {"q": _with_spaced_refs(query), "k1": k1, "b": b, "limit": limit}
    return [_hit(r[:-1], r[-1]) for r in conn.execute(sql, params).fetchall()]


def vector(
    conn: psycopg.Connection,
    qvec: np.ndarray,
    limit: int = DEFAULT_CANDIDATES,
    ef_search: int = 100,
) -> list[Hit]:
    """Nearest neighbours by cosine distance, ties by id (score = cosine similarity).

    Whether the HNSW index is used depends on the server (seen with `EXPLAIN`): on PostgreSQL 16.2
    the `passage_id` tie-break keeps the planner off it and the search is exact; 17.12 uses it and
    sorts the ties afterwards, so the search is approximate.
    """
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
        reranker: Reranker | None = None,
        rerank_depth: int = DEFAULT_RERANK_DEPTH,
    ):
        self.conn = conn
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.reranker = reranker
        self.rerank_depth = rerank_depth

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

    def combine(
        self, query: str, spec: Mode, rankings: dict[str, list[Hit]], limit: int
    ) -> list[Hit]:
        """The best `limit` passages of rankings that are already computed: fusion, then reranking."""
        lists = [rankings[r] for r in spec.rankers]
        hits = lists[0] if len(lists) == 1 else rrf(lists, self.rrf_k)
        return (self._rerank(query, hits) if spec.rerank else hits)[:limit]

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        """Cross-encoder order of the first `rerank_depth` hits; the others are dropped.

        The model reads `embed_text` (section titles and article number, then the text), like the
        first-stage rankers: `text` alone does not say which article it is.
        """
        if self.reranker is None:
            raise NoReranker("this mode needs a reranker")
        head = hits[: self.rerank_depth]
        if not head:
            return []
        texts = dict(
            self.conn.execute(
                "SELECT passage_id, embed_text FROM passages WHERE passage_id = ANY(%s)",
                ([h.passage_id for h in head],),
            ).fetchall()
        )
        head = [h for h in head if h.passage_id in texts]  # a rebuild may have removed some
        scores = self.reranker.score(query, [texts[h.passage_id] for h in head])
        order = sorted(range(len(head)), key=lambda i: (-scores[i], i))  # ties keep their order
        return [replace(head[i], score=float(scores[i])) for i in order]

    def settings(self, mode: str) -> dict:
        """What chooses the passages in `mode`, to be stored with the answers made from them."""
        spec = mode_spec(mode)
        used: dict = {"mode": mode, "candidates": self.candidates, "rrf_k": self.rrf_k}
        if "bm25" in spec.rankers:
            used |= {"bm25_k1": self.bm25_k1, "bm25_b": self.bm25_b}
        if spec.rerank:
            used |= {
                "reranker": self.reranker.name,
                "reranker_revision": getattr(self.reranker, "revision", None),
                "rerank_depth": self.rerank_depth,
            }
        return used | {"index": index_provenance(self.conn)}

    def search(self, query: str, mode: str, limit: int = 10) -> list[Hit]:
        """The best `limit` passages in `mode` (at most `rerank_depth` in a rerank mode)."""
        spec = mode_spec(mode)
        return self.combine(query, spec, {r: self.rank(query, r) for r in spec.rankers}, limit)


def to_articles(hits: list[Hit]) -> list[str]:
    """Article ids in rank order, each article once (rank of its best passage)."""
    seen: dict[str, None] = {}
    for h in hits:
        seen.setdefault(h.article_id, None)
    return list(seen)
