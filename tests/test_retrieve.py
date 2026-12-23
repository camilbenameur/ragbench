import pytest

from ragbench import evaluate, retrieve
from ragbench.embed import HashEmbedder
from ragbench.questions import Question
from ragbench.retrieve import Hit, Retriever, rrf, to_articles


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


def test_vector_returns_cosine_similarity_order(indexed_conn):
    e = HashEmbedder()
    q = e.embed_queries(["durée légale de travail effectif trente-cinq heures"])[0]
    hits = retrieve.vector(indexed_conn, q, limit=5)
    assert hits[0].article_id == "A1"
    assert [x.score for x in hits] == sorted((x.score for x in hits), reverse=True)


def test_vector_search_can_use_the_hnsw_index(indexed_conn):
    # the fixture table is too small for the planner to pick the index by itself; with sequential
    # scans off it must still find a plan that uses it, which the query's shape can prevent
    class Spy:
        def execute(self, sql, params=None):
            if sql.startswith("SELECT"):
                self.query = (sql, params)
            return indexed_conn.execute(sql, params)

    spy = Spy()
    retrieve.vector(spy, HashEmbedder().embed_queries(["durée légale"])[0], 5)
    indexed_conn.execute("SET enable_seqscan = off")
    try:
        sql, params = spy.query
        plan = "\n".join(r[0] for r in indexed_conn.execute("EXPLAIN " + sql, params))
    finally:
        indexed_conn.execute("RESET enable_seqscan")
    assert "passages_embedding_hnsw" in plan, plan


def test_hybrid_and_modes(indexed_conn):
    r = Retriever(indexed_conn, HashEmbedder())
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
    r = Retriever(indexed_conn, HashEmbedder())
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
    assert len(rep["paired_differences"]) == 3 * len(evaluate.METRIC_NAMES)
    j, m = evaluate.write_report(rep, tmp_path, "t")
    assert j.exists() and "NOT PUBLISHABLE" in m.read_text()


def test_run_mode_scores_the_expected_article(indexed_conn):
    qs = [
        Question("d1", "durée légale du travail effectif", ["A1"], True, "human", "test"),
        Question("d2", "préavis licenciement ancienneté", ["A3"], True, "human", "test"),
        Question("d3", "préavis licenciement ancienneté", ["ZZ"], True, "human", "test"),
    ]
    r = Retriever(indexed_conn, HashEmbedder())
    for mode in retrieve.MODES:
        rows = evaluate.run_mode(r, qs, mode)
        assert [x["top10"][0] for x in rows] == ["A1", "A3", "A3"], mode
        assert [x["recall@1"] for x in rows] == [1.0, 1.0, 0.0], mode
        assert [x["mrr@10"] for x in rows] == [1.0, 1.0, 0.0], mode
