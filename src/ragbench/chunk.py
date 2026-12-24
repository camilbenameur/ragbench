"""Split articles into passages: one passage per article, long articles cut near a token budget."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

from .parse import Article

TokenCounter = Callable[[str], int]
_LIST_ITEM = re.compile(r"^(\d+°|[a-z]\)|[ivx]+\)|-|–|•)\s*", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.;:!?])\s+")


def approx_tokens(text: str) -> int:
    """Rough token count (~4 characters per token, in line with the measured XLM-R ratio)."""
    return math.ceil(len(text) / 4)


@dataclass
class Passage:
    passage_id: str  # "<article id>#<k>"
    article_id: str
    cid: str
    source: str
    num: str
    display_num: str
    path: list[str]
    text: str  # displayed and cited
    embed_text: str  # context prefix + text, for indexing
    n_tokens: int
    part: int
    n_parts: int
    url: str

    def to_json(self) -> dict:
        return asdict(self)


def context_prefix(a: Article, depth: int = 3) -> str:
    tail = a.path[-depth:] if a.path else []
    head = a.source_label
    cite = f"art. {a.display_num}" if a.display_num else ""
    return " > ".join(p for p in [head, *tail, cite] if p)


def _split_long(par: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Split one oversized paragraph on sentence boundaries, then on words as a last resort."""
    pieces: list[str] = []
    cur = ""
    for sent in _SENTENCE.split(par):
        if count(sent) > max_tokens:
            words = sent.split(" ")
            for w in words:
                trial = f"{cur} {w}".strip()
                if cur and count(trial) > max_tokens:
                    pieces.append(cur)
                    cur = w
                else:
                    cur = trial
            continue
        trial = f"{cur} {sent}".strip()
        if cur and count(trial) > max_tokens:
            pieces.append(cur)
            cur = sent
        else:
            cur = trial
    if cur:
        pieces.append(cur)
    return pieces


def split_text(
    text: str,
    max_tokens: int = 400,
    count: TokenCounter = approx_tokens,
    overlap: bool = True,
    table_lines: Iterable[int] = (),
) -> list[str]:
    """Group paragraphs up to `max_tokens`; repeat the last paragraph as overlap; list items
    and table rows (`table_lines`, line indexes) that open a chunk get their introductory
    paragraph (chapeau) back in front."""
    if count(text) <= max_tokens:
        return [text]
    units: list[tuple[str, str | None]] = []  # (paragraph, chapeau if list item or table row)
    chapeau: str | None = None
    prose: str | None = None  # last paragraph outside a table: it introduces the next one
    rows = set(table_lines)
    for i, par in enumerate(text.split("\n")):
        for piece in (
            _split_long(par, max_tokens // 2, count) if count(par) > max_tokens // 2 else [par]
        ):
            if i in rows:
                units.append((piece, prose))
                continue
            prose = piece
            if _LIST_ITEM.match(piece) and chapeau is not None:
                units.append((piece, chapeau))
            else:
                units.append((piece, None))
                chapeau = piece if not _LIST_ITEM.match(piece) else chapeau
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_tokens = 0
    for par, chap in units:
        t = count(par)
        if cur and cur_tokens + t > max_tokens:
            chunks.append(cur)
            seed: list[str] = []
            if chap:
                seed.append(chap)
            if overlap and cur[-1] != chap and count(cur[-1]) <= max_tokens // 4:
                seed.append(cur[-1])
            seed_tokens = sum(count(s) for s in seed)
            if seed_tokens + t > max_tokens:  # never let the seed push the chunk over budget
                seed, seed_tokens = [], 0
            cur = seed
            cur_tokens = seed_tokens
        cur.append(par)
        cur_tokens += t
    if cur:
        chunks.append(cur)
    return ["\n".join(c) for c in chunks]


def chunk_article(
    a: Article, max_tokens: int = 400, count: TokenCounter = approx_tokens, overlap: bool = True
) -> list[Passage]:
    parts = split_text(a.text, max_tokens, count, overlap, a.table_lines)
    prefix = context_prefix(a)
    return [
        Passage(
            passage_id=f"{a.id}#{k}",
            article_id=a.id,
            cid=a.cid,
            source=a.source,
            num=a.num,
            display_num=a.display_num,
            path=a.path,
            text=p,
            embed_text=f"{prefix}\n{p}",
            n_tokens=count(p),
            part=k,
            n_parts=len(parts),
            url=a.url,
        )
        for k, p in enumerate(parts)
    ]


def chunk_all(
    articles: Iterable[Article],
    max_tokens: int = 400,
    count: TokenCounter = approx_tokens,
    overlap: bool = True,
) -> list[Passage]:
    return [p for a in articles for p in chunk_article(a, max_tokens, count, overlap)]
