import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from ragbench.htmltext import html_to_lines, html_to_text, render_table
from ragbench.parse import display_number, parse_kali, parse_legi

FIX = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_display_number():
    assert display_number("L3121-27") == "L. 3121-27"
    assert display_number("R4312-1") == "R. 4312-1"
    assert display_number("D1221-1") == "D. 1221-1"
    assert display_number("Annexe I a l'article R4312-1") == "Annexe I a l'article R4312-1"
    assert display_number("2.2") == "2.2"
    assert display_number(None) == ""


def test_legi_keeps_only_in_force_nonempty_articles():
    arts = parse_legi(load("legi_excerpt.json"))
    # L3121-28 is still in force on the date of the text (repeal scheduled later);
    # L3121-29 has ended and L3121-30 has not started
    assert [a.num for a in arts] == ["L3121-27", "L3121-28", "R4312-1"]
    assert (arts[1].state, arts[1].date_end) == ("ABROGE_DIFF", "2027-01-01")
    assert arts[0].date_end is None
    a = arts[0]
    assert a.id == "LEGIARTI000033020376"
    assert a.display_num == "L. 3121-27"
    assert a.path == ["Partie legislative", "Section 3 : Duree legale et heures supplementaires."]
    assert a.date_start == "2016-08-10"
    assert a.url.endswith("/LEGIARTI000033020376")
    assert arts[2].text.split("\n")[1] == "1° premier point ;"


def test_legi_structure_is_read_from_the_html_field():
    html = (
        "<p>Les montants sont les suivants :</p><ul><li>1° premier ;</li><li>2° second.</li></ul>"
        "<table><tr><th>Ancienneté</th><th>Indemnité</th></tr><tr><td>1</td><td>2 mois</td></tr></table>"
    )
    data = {"id": "LEGIARTI1", "num": "L1", "etat": "VIGUEUR", "texte": "flat", "texteHtml": html}
    root = {"type": "code", "data": {}, "children": [{"type": "article", "data": data}]}
    (art,) = parse_legi(root)
    assert art.text.split("\n") == [
        "Les montants sont les suivants :",
        "1° premier ;",
        "2° second.",
        "Ancienneté : 1 ; Indemnité : 2 mois",
    ]
    assert art.table_lines == [3]
    (flat,) = parse_legi(
        {**root, "children": [{"type": "article", "data": {**data, "texteHtml": ""}}]}
    )
    assert flat.text == "flat"


def test_kali_parses_html_and_filters_state():
    arts = parse_kali(load("kali_excerpt.json"))
    ids = [a.id for a in arts]
    assert ids == ["KALIARTI000005851696", "KALIARTI000000000010"]
    assert arts[1].text == "Premier alinea.\nSecond alinea\napres saut."
    assert arts[1].num == "2.2"
    assert arts[0].extra["has_table"] is True
    assert arts[0].path[0] == "Textes Attachés"


def test_classification_grid_lines_carry_position_and_coefficient():
    (grid, _) = parse_kali(load("kali_excerpt.json"))
    lines = grid.text.split("\n")
    assert (
        "Secretaire confirmee : Position 2.3, Coefficient 355; Position 3.1, Coefficient 400"
        in lines
    )
    tech = next(line for line in lines if line.startswith("Technicien"))
    assert "Position 3.1, Coefficient 400" in tech
    assert "Position 3.2, Coefficient 450" in tech
    assert "Position 2.3" not in tech


def test_plain_table_uses_header_names():
    html = (
        "<table><tr><th>Niveau</th><th>Salaire</th></tr><tr><td>A</td><td>1 000</td></tr></table>"
    )
    assert html_to_text(html) == "Niveau : A ; Salaire : 1 000"


def test_rowspan_keeps_values_under_their_own_header():
    # reduced from KALIARTI000047551139 (health insurance contributions)
    html = (
        "<table><tr><th></th><th>Garanties</th><th>Salarié + enfant (s)</th><th>Conjoint</th></tr>"
        '<tr><td rowspan="2">Régime général</td><td>Base</td><td>52,00 €</td><td>45,50 €</td></tr>'
        "<tr><td>Option 1</td><td>12,50 €</td><td>11,00 €</td></tr>"
        '<tr><td rowspan="2">Régime local</td><td>Base</td><td>34,50 €</td><td>30,00 €</td></tr>'
        "<tr><td>Option 1</td><td>12,50 €</td><td>11,00 €</td></tr></table>"
    )
    assert html_to_text(html).split("\n")[1] == (
        "Régime général ; Garanties : Option 1 ; Salarié + enfant (s) : 12,50 € ; Conjoint : 11,00 €"
    )
    assert html_to_text(html).split("\n")[3].startswith("Régime local ; Garanties : Option 1 ;")


def test_rowspan_in_a_later_column_is_carried_to_the_next_row():
    html = (
        "<table><tr><th>A</th><th>B</th></tr>"
        '<tr><td>a1</td><td rowspan="2">commun</td></tr><tr><td>a2</td></tr></table>'
    )
    assert html_to_text(html) == "A : a1 ; B : commun\nA : a2 ; B : commun"


def test_header_row_is_kept_when_no_later_row_uses_it():
    # one column, or only full-width rows below: nothing would repeat the first row
    assert render_table([["a"], ["b"]]) == ["a", "b"]
    assert render_table([["Psychologie", "100 % BRSS [1]"], ["[1] note", "[1] note"]]) == [
        "Psychologie | 100 % BRSS [1]",
        "[1] note",
    ]


def test_grid_keeps_text_cells_unmarked_rows_and_footnotes():
    rows = [
        ["Filière", "Emploi", "2.3", "3.1"],
        ["Juridique", "Juriste junior", "X", ""],
        ["Juridique", "Juriste", "", "X"],
        ["Presse", "Chargé de presse", "", ""],
        ["Autre", "", "X", ""],
        ["Voir note", "Voir note", "Voir note", "Voir note"],
    ]
    assert render_table(rows) == [
        "Filière | Emploi | 2.3 | 3.1",  # "Emploi" labels no mark, so the header is kept
        "Juridique : Filière 2.3; Juriste junior",
        "Juridique : Filière 3.1; Juriste",
        "Presse : Chargé de presse",
        "Autre : Filière 2.3",
        "Voir note",
    ]


def test_a_row_stays_on_one_line_when_the_html_source_wraps():
    html = (
        "<table><tr><th>Facteur\n de risque</th><th>Seuil</th></tr>"
        "<tr><td>Travail\n\t de nuit</td><td>\n 100 nuits\n par an</td></tr></table>"
    )
    lines, table_lines = html_to_lines(html)
    assert lines == ["Facteur de risque : Travail de nuit ; Seuil : 100 nuits par an"]
    assert table_lines == [0]


def test_a_section_heading_is_not_taken_for_the_column_header():
    # reduced from R. 2312-9: two columns, sections introduced by full-width rows
    rows = [
        ["1° Investissements :", "1° Investissements :"],
        ["A-Investissement social :", "a) Effectifs ;"],
        ["2° Egalité professionnelle :", "2° Egalité professionnelle :"],
        ["A-Conditions d'emploi :", "a) Durée du travail ;"],
    ]
    assert render_table(rows) == [
        "1° Investissements :",
        "A-Investissement social : | a) Effectifs ;",
        "2° Egalité professionnelle :",
        "A-Conditions d'emploi : | a) Durée du travail ;",
    ]


def test_an_empty_column_does_not_turn_the_first_item_into_a_header():
    # reduced from R. 3132-1: a one-column list indented by an empty first column
    rows = [["", "Ameublement."], ["", "Appareils orthopédiques."], ["", "Bonneterie fine."]]
    assert render_table(rows) == ["Ameublement.", "Appareils orthopédiques.", "Bonneterie fine."]


def test_a_grid_whose_first_column_holds_marks_has_no_row_label():
    # reduced from the quality criteria annex: four kinds of action, then the indicator
    header = ["L. 6313-1-1°", "L. 6313-1-2°", "Indicateur"]
    rows = [
        header,
        ["x", "", "1) Le prestataire informe."],
        ["", "x", "2) Le prestataire évalue."],
        header,  # repeated under the next criterion
        ["x", "x", "3) Le prestataire adapte."],
        ["", "x", "4) Le prestataire mesure."],
    ]
    assert render_table(rows) == [
        "L. 6313-1-1° | L. 6313-1-2° | Indicateur",
        "L. 6313-1-1°; 1) Le prestataire informe.",
        "L. 6313-1-2°; 2) Le prestataire évalue.",
        "L. 6313-1-1°; L. 6313-1-2°; 3) Le prestataire adapte.",
        "L. 6313-1-2°; 4) Le prestataire mesure.",
    ]


def test_a_long_cell_that_spans_rows_is_written_once():
    method = "Les salariés sont répartis en groupes. " * 10
    html = (
        "<table><tr><th>Indicateur</th><th>Méthode</th><th>Points</th></tr>"
        f'<tr><td rowspan="2">Ecart</td><td rowspan="2">{method}</td><td>40</td></tr>'
        "<tr><td>39</td></tr></table>"
    )
    assert html_to_text(html).split("\n") == [
        f"Indicateur : Ecart ; Méthode : {method.strip()} ; Points : 40",
        "Indicateur : Ecart ; Points : 39",
    ]


CORPUS = Path(__file__).parent.parent / "data" / "raw"


def _table_words(html: str) -> set[str]:
    """Words of the text inside tables, read without the renderer."""

    class Words(HTMLParser):
        depth = 0
        found: set[str] = set()

        def handle_starttag(self, tag, attrs):
            self.depth += tag == "table"

        def handle_endtag(self, tag):
            self.depth -= tag == "table" and self.depth > 0

        def handle_data(self, data):
            if self.depth:
                self.found |= set(re.findall(r"\w+", data))

    parser = Words(convert_charrefs=True)
    parser.found = set()
    parser.feed(html)
    parser.close()
    return parser.found - {"x", "X"}  # marks are replaced by the headers they point to


def _htmls(node: dict):
    if node["type"] == "article":
        d = node["data"]
        yield d["id"], d.get("content") or d.get("texteHtml") or ""
    for child in node.get("children", []):
        yield from _htmls(child)


@pytest.mark.skipif(not CORPUS.exists(), reason="needs `ragbench fetch` (the corpus)")
def test_no_word_of_a_corpus_table_is_missing_from_its_rendering():
    lost = {}
    for path in CORPUS.glob("*.json"):
        for article_id, html in _htmls(json.loads(path.read_text(encoding="utf-8"))):
            if "<table" not in html.lower():
                continue
            missing = _table_words(html) - set(re.findall(r"\w+", html_to_text(html)))
            if missing:
                lost[article_id] = sorted(missing)[:5]
    assert not lost


def test_render_table_empty_and_header_only():
    assert render_table([]) == []
    assert render_table([["a", "b"]]) == ["a | b"]


def test_malformed_html_does_not_crash():
    assert html_to_text("<p>un<p>deux</td></tr>") == "un\ndeux"


def test_group_rows_become_a_prefix_of_following_lines():
    rows = [
        ["Position", "1.1", "3.1"],
        ["Coefficient", "200", "400"],
        ["Accueil", "Accueil", "Accueil"],
        ["Standardiste", "X", ""],
        ["Cadre", "", "X"],
        ["Autre", "X", ""],
    ]
    assert render_table(rows) == [
        "Accueil / Standardiste : Position 1.1, Coefficient 200",
        "Accueil / Cadre : Position 3.1, Coefficient 400",
        "Accueil / Autre : Position 1.1, Coefficient 200",
    ]
