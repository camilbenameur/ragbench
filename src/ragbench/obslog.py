"""Structured log: one JSON line per request with its steps, latencies, tokens and estimated cost.

This is a plain structured log, not distributed tracing: no spans propagated between services,
no sampling, no collector. The question text is not written unless `log_text` is set; by default
only its length and a short hash are.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


def question_fingerprint(question: str) -> dict:
    return {
        "question_len": len(question),
        "question_sha256": hashlib.sha256(question.encode()).hexdigest()[:12],
    }


class RequestLog:
    """Collects the steps of one request and writes a single JSONL line when closed."""

    def __init__(self, sink: StructuredLog | None, route: str):
        self.sink = sink
        self.request_id = uuid.uuid4().hex[:16]
        self.record: dict = {"request_id": self.request_id, "route": route, "steps": []}
        self._t0 = time.perf_counter()

    @contextmanager
    def step(self, name: str, **fields):
        t = time.perf_counter()
        info: dict = {"step": name, **fields}
        try:
            yield info
        except Exception as e:
            info["error"] = type(e).__name__
            raise
        finally:
            info["ms"] = round((time.perf_counter() - t) * 1000, 2)
            self.record["steps"].append(info)

    def set(self, **fields) -> None:
        self.record.update(fields)

    def close(self) -> dict:
        self.record["total_ms"] = round((time.perf_counter() - self._t0) * 1000, 2)
        self.record["ts"] = datetime.now(UTC).isoformat(timespec="milliseconds")
        self.record["tokens_in"] = sum(s.get("tokens_in", 0) for s in self.record["steps"])
        self.record["tokens_out"] = sum(s.get("tokens_out", 0) for s in self.record["steps"])
        self.record["cost_usd_est"] = round(
            sum(s.get("cost_usd_est", 0.0) for s in self.record["steps"]), 6
        )
        if self.sink:
            self.sink.write(self.record)
        return self.record


class StructuredLog:
    def __init__(self, path: Path | None, log_text: bool = False, mirrors: list | None = None):
        self.path = Path(path) if path else None
        self.log_text = log_text
        # Other places that receive the same record (e.g. a DynamoDB table). A mirror must have a
        # `write(record)` method; one that raises is reported on stderr and never fails a request.
        self.mirrors = list(mirrors or [])
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def request(self, route: str) -> RequestLog:
        return RequestLog(self, route)

    def write(self, record: dict) -> None:
        if self.path:
            line = json.dumps(record, ensure_ascii=False)
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        for mirror in self.mirrors:
            try:
                mirror.write(record)
            except Exception as e:
                print(f"log mirror failed: {type(e).__name__}: {e}", file=sys.stderr)
