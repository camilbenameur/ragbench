import pytest

from ragbench.chunk import approx_tokens, chunk_all, chunk_article, context_prefix, split_text
from ragbench.parse import Article


def art(text, **kw):
    base = dict(
        id="LEGIARTI1",
        cid="C1",
        source="code-du-travail",
        source_label="Code du travail",
        num="L3121-27",
        display_num="L. 3121-27",
        path=["A", "B", "C", "D"],
        text=text,
        state="VIGUEUR",
        url="u",
    )
    base.update(kw)
    return Article(**base)


def test_short_article_is_one_passage_with_metadata():
    (p,) = chunk_article(art("Court."))
    assert p.passage_id == "LEGIARTI1#0"
    assert (p.part, p.n_parts) == (0, 1)
    assert p.display_num == "L. 3121-27"
    assert p.embed_text == "Code du travail > B > C > D > art. L. 3121-27\nCourt."
    assert p.text == "Court."


def test_context_prefix_keeps_last_three_levels():
    assert context_prefix(art("x")).count(">") == 4


def paras(n, size=120):
    return "\n".join(f"Alinea {i} " + "mot " * size for i in range(n))


def test_long_article_is_split_under_budget_with_overlap():
    text = paras(6, size=80)
    chunks = split_text(text, max_tokens=400)
    assert len(chunks) > 1
    assert all(approx_tokens(c) <= 400 for c in chunks)
    # overlap: the last paragraph of a chunk reappears at the start of the next one
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.split("\n")[-1] in b.split("\n")[0:2]
    # nothing is lost
    for i in range(6):
        assert any(f"Alinea {i} " in c for c in chunks)


def test_list_items_get_their_chapeau_back():
    items = "\n".join(f"{i}° " + "element " * 60 for i in range(1, 8))
    text = "Le chapeau introductif :\n" + items
    chunks = split_text(text, max_tokens=400, overlap=False)
    assert len(chunks) > 1
    assert all(c.startswith("Le chapeau introductif :") for c in chunks)


def test_table_rows_that_open_a_passage_get_the_introducing_sentence_back():
    intro = "Dans les entreprises de moins de onze salariés, les minima sont les suivants :"
    rows = [f"Ancienneté : {i} ; Indemnité : {i} mois " + "mot " * 20 for i in range(12)]
    text = "\n".join(["Autre alinea " + "mot " * 40, intro, *rows])
    a = art(text, table_lines=list(range(2, 2 + len(rows))))
    parts = [p.text for p in chunk_article(a, max_tokens=120)]
    assert len(parts) > 2
    assert all(intro in p for p in parts if "Ancienneté" in p)


@pytest.mark.parametrize(
    "text",
    [
        ". ".join(f"Phrase {i} " + "x " * 50 for i in range(30)) + ".",
        " ".join(f"mot{i}" for i in range(900)),  # one sentence longer than the budget
    ],
    ids=["sentences", "one-sentence"],
)
def test_oversized_paragraph_is_cut_on_sentences(text):
    chunks = split_text(text, max_tokens=400, overlap=False)
    assert len(chunks) > 1
    assert all(approx_tokens(c) <= 400 for c in chunks)
    assert " ".join(chunks).split() == text.split()  # nothing is lost


def test_chunk_all_numbers_parts():
    ps = chunk_all([art(paras(6))])
    assert [p.part for p in ps] == list(range(len(ps)))
    assert {p.n_parts for p in ps} == {len(ps)}
