"""HTML to readable text, with tables rewritten as self-contained lines.

A classification grid such as the ETAM one is a matrix of "X" marks under column headers
(Position 3.1, Coefficient 400). Flattening it cell by cell loses the link between a position
and its coefficient, so each data row becomes one line that carries both.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

BLOCK_TAGS = {"p", "div", "br", "li", "ul", "ol", "center", "h1", "h2", "h3", "h4", "h5", "h6"}
_WS = re.compile(r"[ \t  ]+")


def normalize_space(text: str) -> str:
    return _WS.sub(" ", text).strip()


class _Table:
    def __init__(self) -> None:
        self.rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.colspan = 1

    def start_row(self) -> None:
        self.end_row()
        self.row = []

    def end_row(self) -> None:
        self.end_cell()
        if self.row is not None:
            if any(c for c in self.row):
                self.rows.append(self.row)
            self.row = None

    def start_cell(self, colspan: int) -> None:
        self.end_cell()
        if self.row is None:
            self.row = []
        self.cell = []
        self.colspan = max(1, min(colspan, 50))

    def end_cell(self) -> None:
        if self.cell is not None and self.row is not None:
            text = normalize_space(" ".join(self.cell))
            self.row.extend([text] * self.colspan)
        self.cell = None


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []  # paragraphs and rendered tables, in order
        self.buf: list[str] = []
        self.tables: list[_Table] = []

    def _flush(self) -> None:
        text = normalize_space("".join(self.buf))
        if text:
            self.out.append(text)
        self.buf = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            if not self.tables:
                self._flush()
            self.tables.append(_Table())
        elif self.tables:
            t = self.tables[-1]
            if len(self.tables) == 1:
                if tag == "tr":
                    t.start_row()
                elif tag in ("td", "th"):
                    try:
                        span = int(a.get("colspan") or 1)
                    except ValueError:
                        span = 1
                    t.start_cell(span)
            if tag == "br" and t.cell is not None:
                t.cell.append(" ")
        elif tag in BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag):
        if tag == "table" and self.tables:
            t = self.tables.pop()
            t.end_row()
            if not self.tables:
                self.out.extend(render_table(t.rows))
        elif self.tables and len(self.tables) == 1:
            if tag == "tr":
                self.tables[-1].end_row()
            elif tag in ("td", "th"):
                self.tables[-1].end_cell()
        elif tag in BLOCK_TAGS and not self.tables:
            self._flush()

    def handle_data(self, data):
        if self.tables:
            t = self.tables[-1]
            if t.cell is not None:
                t.cell.append(data)
        else:
            self.buf.append(data)

    def close(self):
        super().close()
        self._flush()


def _is_mark(cell: str) -> bool:
    return cell.strip().lower() in {"x", "×"}


def _is_group_row(r: list[str], width: int) -> bool:
    filled = [c for c in r if c]
    return len(filled) == width and len(set(filled)) == 1 and not _is_mark(filled[0])


def render_table(rows: list[list[str]]) -> list[str]:
    """Turn table rows into one self-contained text line per data row."""
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    has_marks = sum(_is_mark(c) for r in rows for c in r[1:]) >= 3

    if has_marks:
        first_data = next(i for i, r in enumerate(rows) if any(_is_mark(c) for c in r[1:]))
        header_rows = [r for r in rows[:first_data] if not _is_group_row(r, width)]
        lines = []
        group = ""
        for r in rows:
            if _is_group_row(r, width):
                group = r[0]  # full-width heading: applies to the rows that follow
                continue
            if any(r is h for h in header_rows):
                continue
            descriptors = []
            for j in range(1, width):
                if not _is_mark(r[j]):
                    continue
                parts = []
                for h in header_rows:
                    if h[j]:
                        # "Position | 3.1" -> "Position 3.1"; the row label sits in column 0
                        parts.append(f"{h[0]} {h[j]}".strip() if h[0] else h[j])
                descriptors.append(", ".join(parts))
            label = f"{group} / {r[0]}" if group and r[0] else (r[0] or group)
            line = "; ".join(descriptors)
            if label and line:
                lines.append(f"{label} : {line}")
        return lines

    # Plain table: first row is the header.
    header, body = rows[0], rows[1:]
    if not body:
        return [" | ".join(dict.fromkeys(c for c in header if c))]
    lines = []
    for r in body:
        distinct = list(dict.fromkeys(c for c in r if c))
        if len(distinct) == 1 and sum(1 for c in r if c) == width:
            lines.append(distinct[0])  # full-width row = sub-heading
            continue
        cells = []
        for h, c in zip(header, r, strict=True):
            if not c:
                continue
            cells.append(f"{h} : {c}" if h and h != c else c)
        if cells:
            lines.append(" ; ".join(cells))
    return lines


def html_to_paragraphs(html: str) -> list[str]:
    ex = _Extractor()
    ex.feed(html)
    ex.close()
    return [p for p in ex.out if p]


def html_to_text(html: str) -> str:
    return "\n".join(html_to_paragraphs(html))
