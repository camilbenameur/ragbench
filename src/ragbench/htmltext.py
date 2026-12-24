"""HTML to readable text, with tables rewritten as self-contained lines.

A classification grid such as the ETAM one is a matrix of "X" marks under column headers
(Position 3.1, Coefficient 400). Flattening it cell by cell loses the link between a position
and its coefficient, so each data row becomes one line that carries both.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

BLOCK_TAGS = {"p", "div", "br", "li", "ul", "ol", "center", "h1", "h2", "h3", "h4", "h5", "h6"}
# A cell that spans rows is repeated on each of them, unless it is this long: the gender pay gap
# annexes span 2,800 characters of method over 22 rows. It is then written on its first row only.
MAX_REPEATED_CHARS = 300
_WS = re.compile(r"[ \t  ]+")


def normalize_space(text: str) -> str:
    return _WS.sub(" ", text).strip()


class _Table:
    def __init__(self) -> None:
        self.rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.colspan = 1
        self.rowspan = 1
        self.spans: dict[int, tuple[str, int]] = {}  # column -> (text, rows still to cover)
        self.pending: dict[int, str] = {}  # columns of this row covered by a cell above
        self.own_text = False  # a row made only of cells from above says nothing new

    def start_row(self) -> None:
        self.end_row()
        self.row = []
        self.own_text = False
        self.pending = {j: text for j, (text, _) in self.spans.items()}
        self.spans = {j: (text, n - 1) for j, (text, n) in self.spans.items() if n > 1}

    def end_row(self) -> None:
        self.end_cell()
        if self.row is not None:
            for j in sorted(self.pending):
                if j >= len(self.row):
                    self.row.extend([""] * (j - len(self.row)))
                    self.row.append(self.pending[j])
            if self.own_text:
                self.rows.append(self.row)
            self.row = None

    def _fill_from_above(self) -> None:
        while len(self.row) in self.pending:
            self.row.append(self.pending.pop(len(self.row)))

    def start_cell(self, colspan: int, rowspan: int) -> None:
        self.end_cell()
        if self.row is None:
            self.start_row()
        self.cell = []
        self.colspan = max(1, min(colspan, 50))
        self.rowspan = max(1, min(rowspan, 200))

    def end_cell(self) -> None:
        if self.cell is not None and self.row is not None:
            # newlines of the HTML source are only spaces: a row must stay on one line
            text = " ".join(" ".join(self.cell).split())
            self._fill_from_above()
            if self.rowspan > 1:
                below = text if len(text) <= MAX_REPEATED_CHARS else ""  # still holds the column
                for j in range(len(self.row), len(self.row) + self.colspan):
                    self.spans[j] = (below, self.rowspan - 1)
            self.row.extend([text] * self.colspan)
            self.own_text = self.own_text or bool(text)
        self.cell = None


def _span(value: str | None) -> int:
    try:
        return int(value or 1)
    except ValueError:
        return 1


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []  # paragraphs and rendered tables, in order
        self.buf: list[str] = []
        self.tables: list[_Table] = []
        self.table_rows: set[int] = set()  # indexes of `out` that are rendered table rows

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
                    t.start_cell(_span(a.get("colspan")), _span(a.get("rowspan")))
            if tag == "br" and t.cell is not None:
                t.cell.append(" ")
        elif tag in BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag):
        if tag == "table" and self.tables:
            t = self.tables.pop()
            t.end_row()
            if not self.tables:
                rendered = render_table(t.rows)
                self.table_rows.update(range(len(self.out), len(self.out) + len(rendered)))
                self.out.extend(rendered)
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


def _join(cells: list[str]) -> str:
    return " | ".join(dict.fromkeys(c for c in cells if c))


def render_table(rows: list[list[str]]) -> list[str]:
    """Turn table rows into one self-contained text line per data row."""
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    # a column that is empty in every row only indents the table (R. 3132-1): it is no label
    columns = [j for j in range(width) if any(r[j] for r in rows)]
    rows, width = [[r[j] for j in columns] for r in rows], len(columns)
    has_marks = sum(_is_mark(c) for r in rows for c in r[1:]) >= 3
    return _render_grid(rows, width) if has_marks else _render_plain(rows, width)


def _render_grid(rows: list[list[str]], width: int) -> list[str]:
    """A matrix of marks: each data row carries the headers of the columns it marks."""
    # column 0 names the row, unless it holds marks itself (the Qualiopi criteria, L. 6313-1)
    first = 0 if any(_is_mark(r[0]) for r in rows) else 1
    first_data = next(i for i, r in enumerate(rows) if any(_is_mark(c) for c in r[first:]))
    header_rows = [r for r in rows[:first_data] if not _is_group_row(r, width)]
    used: set[str] = set()  # header cells that some line repeats
    lines = []
    group, group_used = "", True
    for r in rows:
        if _is_group_row(r, width):
            if not group_used:
                lines.append(group)
            group, group_used = r[0], False  # full-width heading: applies to the rows that follow
            continue
        if r in header_rows:  # the header, or the same row repeated further down
            continue
        descriptors = []
        for j in range(first, width):
            if not _is_mark(r[j]):
                continue
            parts = []
            for h in header_rows:
                if h[j]:
                    # "Position | 3.1" -> "Position 3.1"; the row label sits in column 0
                    prefix = h[0] if first else ""
                    parts.append(f"{prefix} {h[j]}".strip())
                    used.update((prefix, h[j]))
            descriptors.append(", ".join(dict.fromkeys(parts)))
        name = r[0] if first else ""
        texts = dict.fromkeys(c for c in r[first:] if c and c != name and not _is_mark(c))
        label = f"{group} / {name}" if group and name else (name or group)
        line = "; ".join([*(d for d in descriptors if d), *texts])
        lines.append(f"{label} : {line}" if label and line else label or line)
        group_used = True
    if not group_used:
        lines.append(group)
    unused = [_join(h) for h in header_rows if any(c and c not in used for c in h)]
    return unused + [line for line in lines if line]


def _render_plain(rows: list[list[str]], width: int) -> list[str]:
    """A plain table: the first row is the header."""
    header, body = rows[0], rows[1:]
    if not body:
        return [_join(header)]
    headings = width > 1 and _is_group_row(header, width)
    if headings and any(_is_group_row(r, width) for r in body):
        # section headings and no column header: the first heading does not name the cells below
        return [_join(r) for r in rows]
    lines = []
    used: set[str] = set()  # header cells that label a value
    for r in body:
        distinct = list(dict.fromkeys(c for c in r if c))
        if len(distinct) == 1 and sum(1 for c in r if c) == width:
            lines.append(distinct[0])  # full-width row = sub-heading
            continue
        cells = []
        for h, c in zip(header, r, strict=True):
            if not c:
                continue
            used.add(h)
            cells.append(f"{h} : {c}" if h and h != c else c)
        if cells:
            lines.append(" ; ".join(cells))
    if any(h and h not in used for h in header):
        lines.insert(0, _join(header))  # no line below says it: keep the row itself
    return lines


def html_to_lines(html: str) -> tuple[list[str], list[int]]:
    """The lines of `html_to_text`, and the indexes of those that come from a table."""
    ex = _Extractor()
    ex.feed(html)
    ex.close()
    lines: list[str] = []
    table_lines: list[int] = []
    for i, paragraph in enumerate(ex.out):
        for line in paragraph.split("\n") if paragraph else []:
            if i in ex.table_rows:
                table_lines.append(len(lines))
            lines.append(line)
    return lines, table_lines


def html_to_text(html: str) -> str:
    return "\n".join(html_to_lines(html)[0])
