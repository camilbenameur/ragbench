"""Parse the LEGI (Code du travail) and KALI (Syntec) JSON trees into in-force articles."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .htmltext import html_to_lines, html_to_text, normalize_space

_LEGI_NUM = re.compile(r"^([LRD])\s*(\d)")
# States of a version that has an end date, possibly still ahead: repeal or amendment scheduled.
_LEGI_SCHEDULED_END = ("ABROGE_DIFF", "MODIFIE")


@dataclass
class Article:
    id: str  # LEGIARTI... / KALIARTI... (the version in force)
    cid: str  # stable identifier across versions
    source: str  # "code-du-travail" | "syntec"
    source_label: str
    num: str  # raw number, e.g. "L3121-27"
    display_num: str  # citation form, e.g. "L. 3121-27"
    path: list[str]  # section titles, outermost first (root title excluded)
    text: str  # cleaned text, paragraphs separated by "\n"
    state: str
    date_start: str | None = None
    date_end: str | None = None  # set when a repeal or an amendment is scheduled
    nota: str = ""
    url: str = ""
    extra: dict = field(default_factory=dict)
    table_lines: list[int] = field(default_factory=list)  # lines of `text` that are table rows

    def to_json(self) -> dict:
        return asdict(self)


def display_number(num: str | None) -> str:
    """`L3121-27` -> `L. 3121-27`; anything else (annexes, KALI numbers) is kept as is."""
    num = normalize_space(num or "")
    m = _LEGI_NUM.match(num)
    if m and not num.startswith("Annexe"):
        return f"{m.group(1)}. {num[m.end(1) :].strip()}"
    return num


def _ms_to_date(ms: int | None) -> str | None:
    if not ms:
        return None
    from datetime import UTC, datetime

    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d")


def _end_date(ms: int | None) -> str | None:
    date = _ms_to_date(ms)
    return None if date == "2999-01-01" else date  # LEGI's "no end"


def _in_force(d: dict, on: str) -> bool:
    """Whether a LEGI article applies on `on` (YYYY-MM-DD), the date of the text in the data."""
    if d.get("etat") == "VIGUEUR":
        return True
    if d.get("etat") not in _LEGI_SCHEDULED_END:
        return False
    start, end = _ms_to_date(d.get("dateDebut")), _ms_to_date(d.get("dateFin"))
    return start is not None and end is not None and start <= on < end


def _walk(node: dict, path: list[str]) -> Iterator[tuple[list[str], dict]]:
    if node["type"] == "article":
        yield path, node["data"]
        return
    title = normalize_space(node["data"].get("title", "")) if node["type"] == "section" else ""
    child_path = path + [title] if title else path
    for child in node.get("children", []):
        yield from _walk(child, child_path)


def parse_legi(root: dict, source_key: str = "code-du-travail") -> list[Article]:
    label = normalize_space(root["data"].get("title", "Code du travail"))
    on = str(root["data"].get("dateModif") or "")[:10]
    out = []
    for path, d in _walk(root, []):
        if not _in_force(d, on):
            continue
        # `texte` is flat: paragraphs, lists and tables only exist in `texteHtml`
        lines, table_lines = html_to_lines(d.get("texteHtml") or "")
        if not lines:
            lines = [x for x in map(normalize_space, (d.get("texte") or "").split("\n")) if x]
        text = "\n".join(lines)
        if not text:
            continue
        num = d.get("num") or ""
        out.append(
            Article(
                id=d["id"],
                cid=d.get("cid", d["id"]),
                source=source_key,
                source_label=label,
                num=num,
                display_num=display_number(num),
                path=path,
                text=text,
                state=d["etat"],
                date_start=_ms_to_date(d.get("dateDebut")),
                date_end=_end_date(d.get("dateFin")),
                nota=normalize_space(d.get("nota") or ""),
                url=f"https://www.legifrance.gouv.fr/codes/article_lc/{d['id']}",
                table_lines=table_lines,
            )
        )
    return out


def parse_kali(root: dict, source_key: str = "syntec") -> list[Article]:
    label = "CCN Syntec (IDCC 1486)"
    out = []
    for path, d in _walk(root, []):
        if not str(d.get("etat", "")).startswith("VIGUEUR"):
            continue
        lines, table_lines = html_to_lines(d.get("content") or "")
        text = "\n".join(lines)
        if not text:
            continue
        num = normalize_space(str(d.get("num") or ""))
        out.append(
            Article(
                id=d["id"],
                cid=d.get("cid", d["id"]),
                source=source_key,
                source_label=label,
                num=num,
                display_num=num,
                path=path,
                text=text,
                state=d["etat"],
                nota=html_to_text(d.get("nota") or "") if d.get("nota") else "",
                url=f"https://www.legifrance.gouv.fr/conv_coll/id/{d['id']}",
                extra={"has_table": "<table" in (d.get("content") or "").lower()},
                table_lines=table_lines,
            )
        )
    return out


def load_articles(data_dir: Path, lock: dict) -> list[Article]:
    articles: list[Article] = []
    for e in lock["sources"]:
        root = json.loads((data_dir / e["json_file"]).read_text(encoding="utf-8"))
        if e["key"] == "code-du-travail":
            articles += parse_legi(root, e["key"])
        else:
            articles += parse_kali(root, e["key"])
    return articles
