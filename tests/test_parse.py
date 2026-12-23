import json
from pathlib import Path

from ragbench.htmltext import html_to_text, render_table
from ragbench.parse import display_number, parse_kali, parse_legi

FIX = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text())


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
