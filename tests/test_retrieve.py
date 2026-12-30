import math
from collections import Counter
from itertools import combinations

import numpy as np
import psycopg
import pytest

from conftest import make_passages
from ragbench import db, evaluate, retrieve
from ragbench.embed import HashEmbedder
from ragbench.questions import Question
from ragbench.rerank import OverlapReranker
from ragbench.retrieve import Hit, Mode, NoReranker, Retriever, rrf, to_articles


def h(pid, art=None):
    return Hit(pid, art or pid, "s", None, "", [], 0.0)


def test_rrf_scores_and_order():
    a = [h("x"), h("y"), h("z")]
    b = [h("y"), h("w")]
    fused = rrf([a, b], k=60)
    assert [x.passage_id for x in fused][:2] == ["y", "x"]  # y: 1/62 + 1/61 beats x: 1/61
    assert abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-12
    assert {x.passage_id for x in fused} == {"x", "y", "z", "w"}


def test_rrf_k_changes_the_weight_of_rank():
    a, b = [h("x"), h("y")], [h("y"), h("z"), h("x")]
    s_small = {x.passage_id: x.score for x in rrf([a, b], k=1)}
    s_big = {x.passage_id: x.score for x in rrf([a, b], k=1000)}
    assert s_small["y"] > s_small["x"]  # y is 2nd and 1st, x is 1st and 3rd
    assert abs(s_small["x"] - (1 / 2 + 1 / 4)) < 1e-12
    assert abs(s_big["x"] - (1 / 1001 + 1 / 1003)) < 1e-12


def test_to_articles_dedupes_keeping_best_rank():
    hits = [h("a#1", "A"), h("b#0", "B"), h("a#0", "A"), h("c#0", "C")]
    assert to_articles(hits) == ["A", "B", "C"]


def test_lexical_finds_the_article(indexed_conn):
    hits = retrieve.lexical(indexed_conn, "préavis de licenciement et ancienneté")
    assert hits[0].article_id == "A3"
    assert retrieve.lexical(indexed_conn, "") == []
    assert retrieve.lexical(indexed_conn, "le la les") == []  # only stop words


def test_lexical_stems_the_query_only_once(indexed_conn):
    # stemmed a second time, "licenci" becomes "licenc" and matches nothing in the index
    assert [h.article_id for h in retrieve.lexical(indexed_conn, "licenciement")] == ["A3"]
    assert "A1" in [h.article_id for h in retrieve.lexical(indexed_conn, "salariés")]


def test_lexical_handles_punctuation_and_quotes(indexed_conn):
    assert retrieve.lexical(indexed_conn, "l'employeur: sécurité & santé ; 'x' | !") != []


def test_lexical_does_not_stem_the_query_twice(indexed_conn):
    # "salarié" is indexed as 'salari'; stemming that lexeme again gives 'salar', which matches nothing.
    hits = retrieve.lexical(indexed_conn, "salarié")
    assert {h.article_id for h in hits} == {"A1", "A2", "A3"}


def test_lexical_keeps_odd_lexemes_as_they_are(indexed_conn):
    query = "L. 3121-27, sous-section, l'employeur \\ O'Brien http://a.fr/x?y=1 & | ! ( ) :* <->"
    assert retrieve.lexical(indexed_conn, query)[0].article_id == "A1"


def test_vector_returns_cosine_similarity_order(indexed_conn):
    e = HashEmbedder()
    q = e.embed_queries(["durée légale de travail effectif trente-cinq heures"])[0]
    hits = retrieve.vector(indexed_conn, q, limit=5)
    assert hits[0].article_id == "A1"
    assert [x.score for x in hits] == sorted((x.score for x in hits), reverse=True)


def test_the_published_modes_keep_their_meaning():
    assert retrieve.MODES["lexical"] == Mode(("lexical",))
    assert retrieve.MODES["vector"] == Mode(("vector",))
    assert retrieve.MODES["hybrid"] == Mode(("lexical", "vector"))


def test_every_first_stage_has_a_rerank_mode():
    first_stages = {name: m for name, m in retrieve.MODES.items() if not m.rerank}
    assert set(first_stages) == {"lexical", "vector", "hybrid", "bm25", "hybrid-bm25"}
    for name, m in first_stages.items():
        assert retrieve.MODES[f"{name}-rerank"] == Mode(m.rankers, rerank=True)
    assert len(retrieve.MODES) == 2 * len(first_stages)
    assert not any("+" in name for name in retrieve.MODES)  # a query string turns it into a space


def _python_bm25(conn, query, k1, b):
    """Okapi BM25 computed here from the stored lexemes, without the statistics tables."""
    tf, dl = {}, Counter()
    for pid, lexeme, n in conn.execute(
        "SELECT passage_id, lexeme, cardinality(positions) FROM passages, unnest(tsv) "
        "WHERE ts_lexize('french_stem', lexeme) IS DISTINCT FROM '{}'"
    ):
        tf.setdefault(lexeme, {})[pid] = n
        dl[pid] += n
    avgdl = sum(dl.values()) / len(dl)
    (words,) = conn.execute(
        "SELECT tsvector_to_array(to_tsvector('french', %s))", (query,)
    ).fetchone()
    scores = Counter()
    for w in words:
        df = len(tf.get(w, {}))
        for pid, f in tf.get(w, {}).items():
            idf = math.log(1 + (len(dl) - df + 0.5) / (df + 0.5))
            scores[pid] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl[pid] / avgdl))
    return dict(scores)


@pytest.mark.parametrize("k1, b", [(1.2, 0.75), (2.0, 0.0)])
def test_bm25_scores_match_the_formula(indexed_conn, k1, b):
    query = "le salarié a droit à un congé, un préavis et une durée de travail"
    hits = retrieve.bm25(indexed_conn, query, k1=k1, b=b)
    expected = _python_bm25(indexed_conn, query, k1, b)
    assert len(expected) >= 3
    assert {h.passage_id: h.score for h in hits} == pytest.approx(expected)
    assert [h.score for h in hits] == pytest.approx(sorted(expected.values(), reverse=True))


def test_bm25_handles_empty_stop_word_and_quoted_queries(indexed_conn):
    assert retrieve.bm25(indexed_conn, "") == []
    assert retrieve.bm25(indexed_conn, "le la les") == []
    assert retrieve.bm25(indexed_conn, "zyzzyva") == []
    assert retrieve.bm25(indexed_conn, "l'employeur: sécurité & santé ; 'x' \\ | !") != []
    assert len(retrieve.bm25(indexed_conn, "salarié travail droit durée", limit=2)) == 2


def test_indexing_again_replaces_the_bm25_statistics(indexed_conn):
    passages = make_passages()
    emb = HashEmbedder().embed_passages([p["embed_text"] for p in passages])
    count = "SELECT (SELECT count(*) FROM bm25_postings), (SELECT count(*) FROM bm25_terms)"
    before = indexed_conn.execute(count).fetchone()
    try:
        db.build_index(indexed_conn, passages[:2], emb[:2])
        ids = {r[0] for r in indexed_conn.execute("SELECT passage_id FROM bm25_postings")}
        assert ids == {"A1#0", "A2#0"}
    finally:
        db.build_index(indexed_conn, passages, emb)
    assert indexed_conn.execute(count).fetchone() == before


def test_bm25_can_be_added_to_an_index_built_without_it(indexed_conn):
    query = "congé du salarié"
    before = retrieve.bm25(indexed_conn, query)
    # what an index built by an older version looks like
    indexed_conn.execute("DROP TABLE bm25_postings, bm25_terms")
    indexed_conn.execute("COMMENT ON TABLE passages IS NULL")
    try:
        with pytest.raises(retrieve.NoBM25):
            retrieve.bm25(indexed_conn, query)
    finally:
        db.build_bm25(indexed_conn)  # the database is shared with the other tests
    assert retrieve.bm25(indexed_conn, query) == before != []
    db.build_bm25(indexed_conn)  # and rebuilt in place
    assert retrieve.bm25(indexed_conn, query) == before


def test_bm25_refuses_statistics_older_than_the_passages(indexed_conn):
    with indexed_conn.transaction(force_rollback=True):
        indexed_conn.execute("COMMENT ON TABLE passages IS NULL")  # what a re-created table has
        with pytest.raises(retrieve.NoBM25, match="ragbench index --bm25-only"):
            retrieve.bm25(indexed_conn, "préavis")
    assert retrieve.bm25(indexed_conn, "préavis")


def test_bm25_modes_use_the_bm25_ranking_and_its_parameters(indexed_conn):
    q = "ingénieurs cadres coefficient congé"
    r = Retriever(indexed_conn, None, bm25_k1=2.0, bm25_b=0.0)
    assert r.search(q, "bm25") == retrieve.bm25(indexed_conn, q, k1=2.0, b=0.0)[:10]
    assert r.search(q, "bm25") != retrieve.bm25(indexed_conn, q)[:10]


def test_hybrid_bm25_fuses_bm25_with_the_vector_ranking(indexed_conn):
    r = Retriever(
        indexed_conn, _OtherTextEmbedder("sécurité santé employeur mesures nécessaires congé")
    )
    q = "ingénieurs cadres coefficient congé"
    expected = rrf([retrieve.bm25(indexed_conn, q), r.rank(q, "vector")])
    assert r.search(q, "hybrid-bm25") == expected[:10]
    assert [h.passage_id for h in expected] != [h.passage_id for h in r.rank(q, "vector")]


class _Reversing:
    """Scores the passages in the reverse of the order it receives, and records what it read."""

    name = "reversing"

    def score(self, query, texts):
        self.query, self.texts = query, texts
        return np.arange(len(texts), dtype=np.float32)


def _ids(hits):
    return [h.passage_id for h in hits]


@pytest.mark.parametrize("mode", ["vector", "hybrid", "hybrid-bm25"])
def test_rerank_reorders_the_best_passages_and_drops_the_others(indexed_conn, mode):
    rr = _Reversing()
    r = Retriever(indexed_conn, HashEmbedder(), reranker=rr, rerank_depth=3)
    q = "durée du travail du salarié"
    head = r.search(q, mode)[:3]
    hits = r.search(q, f"{mode}-rerank")
    assert _ids(hits) == _ids(head)[::-1]
    assert [h.score for h in hits] == [2.0, 1.0, 0.0]
    assert rr.query == q
    # the model reads the indexed text, which carries the article number
    by_id = {p["passage_id"]: p["embed_text"] for p in make_passages()}
    assert rr.texts == [by_id[pid] for pid in _ids(head)]
    assert _ids(r.search(q, f"{mode}-rerank", limit=1)) == _ids(head)[::-1][:1]


def test_rerank_keeps_the_first_stage_order_on_ties(indexed_conn):
    class Flat:
        name = "flat"

        def score(self, query, texts):
            return np.zeros(len(texts))

    q = "durée du travail du salarié"
    r = Retriever(indexed_conn, HashEmbedder(), reranker=Flat())
    assert _ids(r.search(q, "vector-rerank")) == _ids(r.search(q, "vector"))


def test_rerank_of_an_empty_first_stage_does_not_call_the_model(indexed_conn):
    r = Retriever(indexed_conn, None, reranker=object())
    assert r.search("zyzzyva", "lexical-rerank") == []


def test_a_rerank_mode_needs_a_reranker(indexed_conn):
    with pytest.raises(NoReranker):
        Retriever(indexed_conn, HashEmbedder()).search("durée du travail", "vector-rerank")


def test_hybrid_and_modes(indexed_conn):
    r = Retriever(indexed_conn, HashEmbedder(), reranker=OverlapReranker())
    for mode in retrieve.MODES:
        assert to_articles(r.search("congé annuel deux jours et demi par mois", mode))[0] == "A2"
    try:
        r.search("x", "magic")
    except ValueError as e:
        assert "unknown mode" in str(e)
    else:
        raise AssertionError("expected ValueError")


class _OtherTextEmbedder:
    """Embeds a fixed text whatever the query, so the vector ranker can disagree with the lexical one."""

    name = "other-text"
    dim = HashEmbedder.dim

    def __init__(self, text):
        self.text = text
        self.inner = HashEmbedder()

    def embed_queries(self, texts):
        return self.inner.embed_queries([self.text] * len(texts))

    embed_passages = HashEmbedder.embed_passages


def test_hybrid_fuses_two_rankings_that_disagree(indexed_conn):
    lexical_query = "ingénieurs cadres coefficient congé"
    r = Retriever(
        indexed_conn,
        _OtherTextEmbedder("sécurité santé employeur mesures nécessaires congé ouvrables mois"),
    )
    lex = [h.article_id for h in r.search(lexical_query, "lexical", 5)]
    vec = [h.article_id for h in r.search(lexical_query, "vector", 5)]
    hyb = r.search(lexical_query, "hybrid", 5)
    assert lex[:2] == ["A4", "A2"] and vec[:2] == ["A5", "A2"] and vec.index("A4") == 4
    # A2 is second for both rankers and first for neither; fusion puts it first.
    assert hyb[0].article_id == "A2"
    assert hyb[0].score == pytest.approx(2 / 62)
    assert [h.article_id for h in hyb] != lex and [h.article_id for h in hyb] != vec


def test_evaluation_report_end_to_end(indexed_conn, tmp_path):
    r = Retriever(indexed_conn, HashEmbedder(), reranker=OverlapReranker())
    qs = [
        Question("d1", "durée légale du travail effectif", ["A1"], True, "draft-dev", "dev"),
        Question("d2", "préavis licenciement ancienneté", ["A3"], True, "draft-dev", "dev"),
        Question("d3", "recette de la tarte aux pommes", [], False, "draft-dev", "dev"),
    ]
    per_mode = {m: evaluate.run_mode(r, qs, m) for m in retrieve.MODES}
    assert all(len(v) == 2 for v in per_mode.values())  # the unanswerable one is not scored
    rep = evaluate.build_report(
        qs, per_mode, {"embedding_model": "hash", "rrf_k": 60, "candidates": 100}, n_boot=200
    )
    assert rep["publishable"] is False and rep["n_unanswerable_excluded"] == 1
    pairs = {(p["a"], p["b"]) for p in rep["paired_differences"]}
    assert pairs == set(combinations(retrieve.MODES, 2))  # no mode is left out
    j, m = evaluate.write_report(rep, tmp_path, "t")
    assert j.exists() and "NOT PUBLISHABLE" in m.read_text()


def test_run_mode_scores_the_expected_article(indexed_conn):
    qs = [
        Question("d1", "durée légale du travail effectif", ["A1"], True, "human", "test"),
        Question("d2", "préavis licenciement ancienneté", ["A3"], True, "human", "test"),
        Question("d3", "préavis licenciement ancienneté", ["ZZ"], True, "human", "test"),
    ]
    r = Retriever(indexed_conn, HashEmbedder(), reranker=OverlapReranker())
    for mode in retrieve.MODES:
        rows = evaluate.run_mode(r, qs, mode)
        assert [x["top10"][0] for x in rows] == ["A1", "A3", "A3"], mode
        assert [x["recall@1"] for x in rows] == [1.0, 1.0, 0.0], mode
        assert [x["mrr@10"] for x in rows] == [1.0, 1.0, 0.0], mode


def test_a_failed_bm25_build_keeps_the_previous_tables(monkeypatch, indexed_conn):
    before = retrieve.bm25(indexed_conn, "préavis de licenciement")
    monkeypatch.setattr(db, "BM25", db.BM25 + "SELECT 1 / 0;")
    with pytest.raises(psycopg.errors.DivisionByZero):
        db.build_bm25(indexed_conn)
    assert retrieve.bm25(indexed_conn, "préavis de licenciement") == before != []


@pytest.mark.parametrize("ranker", [retrieve.lexical, retrieve.bm25])
@pytest.mark.parametrize("typed", ["L.3121-27", "L3121-27", "l 3121-27", "l.3121-27"])
def test_an_article_number_is_found_however_it_is_typed(indexed_conn, ranker, typed):
    wanted = [h.article_id for h in ranker(indexed_conn, "L. 3121-27")]
    assert wanted == ["A1"]
    assert [h.article_id for h in ranker(indexed_conn, typed)] == wanted


@pytest.mark.parametrize("ranker", [retrieve.lexical, retrieve.bm25])
def test_the_typed_number_and_the_spaced_one_are_both_searched(fresh_db, passages, ranker):
    def passage(aid, num, text):
        fields = {"passage_id": f"{aid}#0", "article_id": aid, "display_num": num}
        return {**passages[0], **fields, "text": text, "embed_text": text}

    # B1 writes the number without a space; A0 shares only the "-27" and sorts first on a tie
    passages.append(passage("B1", "Article 9", "Voir l'article L.3121-27."))
    passages.append(passage("A0", "L. 1111-27", "L. 1111-27 Texte sans rapport."))
    conn = db.connect(None, url=fresh_db)
    vectors = HashEmbedder().embed_passages([p["embed_text"] for p in passages])
    db.build_index(conn, passages, vectors)
    assert {"A1", "B1"} <= {h.article_id for h in ranker(conn, "L.3121-27")}
    assert ranker(conn, "L3121-27")[0].article_id == "A1"
    conn.close()


def test_a_query_already_spelled_like_the_index_is_left_alone():
    query = "Que dit l'article L. 3121-27-1, ou R. *1422-1, d'ici 2027 ?"
    assert retrieve._with_spaced_refs(query) == query
    assert retrieve._with_spaced_refs("D.3121-18-1") == "D.3121-18-1 D. 3121-18-1"
