"""Evaluation question set: JSONL format, validation, and helpers for writing questions.

One JSON object per line:

    id            unique string
    question      the question, in French
    expected_ids  article ids (LEGIARTI... / KALIARTI...) that answer it; empty iff not answerable
    answerable    false when the corpus has no answer (the system must abstain)
    author        who wrote it: "human"; "llm-drafted" (drafted by an LLM from a sampled target article; the
                  review that followed was done outside this repository); "draft-dev" for the dev set
    split         "dev" (development, never reported) or "test" (the reported set)
    notes         free text (kind of question, why these articles)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

AUTHORS = ("human", "llm-drafted", "draft-dev")
SPLITS = ("dev", "test")


class QuestionError(ValueError):
    pass


@dataclass
class Question:
    id: str
    question: str
    expected_ids: list[str]
    answerable: bool
    author: str
    split: str
    notes: str = ""
    extra: dict = field(default_factory=dict, repr=False)

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("extra")
        return d


_KEYS = {"id", "question", "expected_ids", "answerable", "author", "split", "notes"}


def validate(q: dict, known_ids: set[str] | None = None) -> Question:
    """Check one decoded line; raise QuestionError with a message naming the problem."""
    missing = _KEYS - {"notes"} - q.keys()
    if missing:
        raise QuestionError(f"missing field(s): {sorted(missing)}")
    unknown = q.keys() - _KEYS
    if unknown:
        raise QuestionError(f"unknown field(s): {sorted(unknown)}")
    qid = q["id"]
    if not isinstance(qid, str) or not qid.strip():
        raise QuestionError("id must be a non-empty string")
    if not isinstance(q["question"], str) or len(q["question"].strip()) < 5:
        raise QuestionError(f"{qid}: question is empty or too short")
    ids = q["expected_ids"]
    if not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids):
        raise QuestionError(f"{qid}: expected_ids must be a list of strings")
    if len(set(ids)) != len(ids):
        raise QuestionError(f"{qid}: duplicate expected_ids")
    if not isinstance(q["answerable"], bool):
        raise QuestionError(f"{qid}: answerable must be true or false")
    if q["answerable"] and not ids:
        raise QuestionError(f"{qid}: an answerable question needs expected_ids")
    if not q["answerable"] and ids:
        raise QuestionError(f"{qid}: an unanswerable question must have empty expected_ids")
    if q["author"] not in AUTHORS:
        raise QuestionError(f"{qid}: author must be one of {AUTHORS}")
    if q["split"] not in SPLITS:
        raise QuestionError(f"{qid}: split must be one of {SPLITS}")
    if q["author"] == "draft-dev" and q["split"] != "dev":
        raise QuestionError(f"{qid}: draft-dev questions must have split 'dev'")
    if known_ids is not None:
        bad = [i for i in ids if i not in known_ids]
        if bad:
            raise QuestionError(f"{qid}: expected_ids not in the corpus: {bad}")
    notes = q.get("notes", "")
    if not isinstance(notes, str):
        raise QuestionError(f"{qid}: notes must be a string")
    return Question(
        qid, q["question"].strip(), ids, q["answerable"], q["author"], q["split"], notes
    )


def load(path: Path, known_ids: set[str] | None = None) -> list[Question]:
    out: list[Question] = []
    seen: set[str] = set()
    # line by line: `splitlines` also cuts at U+2028, U+2029 and U+0085, which JSON leaves as is
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                q = validate(json.loads(line), known_ids)
            except (json.JSONDecodeError, QuestionError) as e:
                raise QuestionError(f"{path}:{n}: {e}") from e
            if q.id in seen:
                raise QuestionError(f"{path}:{n}: duplicate id {q.id!r}")
            seen.add(q.id)
            out.append(q)
    return out


def append(path: Path, q: Question, known_ids: set[str] | None = None) -> None:
    """Validate `q` against the existing file (unique id) and append it."""
    validate(q.to_json(), known_ids)
    path = Path(path)
    if path.exists() and any(e.id == q.id for e in load(path)):
        raise QuestionError(f"id {q.id!r} already exists in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    unterminated = path.exists() and path.read_bytes()[-1:] not in (b"", b"\n")
    with path.open("a", encoding="utf-8") as f:
        if unterminated:  # or the new object would share the last line
            f.write("\n")
        f.write(json.dumps(q.to_json(), ensure_ascii=False) + "\n")


def next_id(path: Path, prefix: str = "q") -> str:
    """One past the highest number used with `prefix`; counting lines would reuse an id."""
    used = [0]
    if Path(path).exists():
        pattern = re.compile(rf"{re.escape(prefix)}(\d+)")
        used += [int(m[1]) for q in load(path) if (m := pattern.fullmatch(q.id))]
    return f"{prefix}{max(used) + 1:03d}"
