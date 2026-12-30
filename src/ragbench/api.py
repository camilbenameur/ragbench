"""HTTP API: /healthz, /search, /ask.

One database connection and one embedding model are shared by all requests and used under a
lock, so requests are served one at a time. That is enough for a demo and keeps the code simple;
it is not a throughput design. A connection that was lost (the database restarted) is replaced
before the next request that needs it; the request that discovers the loss answers 503.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .answer import AskConfig, ask, hit_to_passage
from .llm import LLM, BudgetExceeded, provider_errors
from .obslog import StructuredLog, question_fingerprint
from .retrieve import MODES, NoBM25, NoEmbedder, NoReranker, Retriever

NO_EMBEDDER_MESSAGE = (
    "this deployment has no embedding model: only mode=lexical and mode=bm25 are available"
)
NO_RERANKER_MESSAGE = "this deployment has no reranker: the *-rerank modes are not available"
NO_INDEX_MESSAGE = "no `passages` table here: run `ragbench index`"
LLM_FAILED_MESSAGE = "the model server failed to answer"


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000)


def create_app(
    retriever: Retriever,
    llm: LLM,
    cfg: AskConfig | None = None,
    sink: StructuredLog | None = None,
    connect: Callable[[], psycopg.Connection] | None = None,
) -> FastAPI:
    cfg = cfg or AskConfig()
    lock = threading.Lock()
    app = FastAPI(title="ragbench", version=__version__)

    def reconnect_if_lost() -> None:
        """Call with the lock held. psycopg marks a connection closed once it has failed."""
        if connect and retriever.conn.closed:
            retriever.conn = connect()

    @app.exception_handler(psycopg.OperationalError)
    def database_error(request, exc):
        detail = f"database unavailable: {type(exc).__name__}"
        return JSONResponse({"detail": detail}, status_code=503)

    @app.exception_handler(psycopg.errors.UndefinedTable)
    def no_index(request, exc):
        return JSONResponse({"detail": NO_INDEX_MESSAGE}, status_code=503)

    @app.get("/healthz")
    def healthz():
        try:
            with lock:
                reconnect_if_lost()
                (n,) = retriever.conn.execute("SELECT count(*) FROM passages").fetchone()
        except psycopg.errors.UndefinedTable as e:
            raise HTTPException(status_code=503, detail=NO_INDEX_MESSAGE) from e
        except Exception as e:
            raise HTTPException(
                status_code=503, detail=f"database unavailable: {type(e).__name__}"
            ) from e
        if n == 0:
            raise HTTPException(status_code=503, detail="index is empty: run `ragbench index`")
        return {"status": "ok", "passages": n, "llm": llm.name}

    @app.get("/search")
    def search(
        q: str = Query(min_length=2, max_length=1000),
        mode: str = Query("hybrid"),
        limit: int = Query(10, ge=1, le=50),
    ):
        if mode not in MODES:
            raise HTTPException(status_code=422, detail=f"mode must be one of {list(MODES)}")
        log = sink.request("search") if sink else None
        if log:
            log.set(**question_fingerprint(q), mode=mode)
            if sink.log_text:
                log.set(question=q)
        try:
            with lock:
                reconnect_if_lost()
                if log:
                    with log.step("retrieve", mode=mode):
                        hits = retriever.search(q, mode, limit=limit)
                    log.set(n_hits=len(hits))
                else:
                    hits = retriever.search(q, mode, limit=limit)
        except Exception as e:
            if log:
                log.set(error=type(e).__name__)
            if isinstance(e, NoEmbedder):
                raise HTTPException(status_code=503, detail=NO_EMBEDDER_MESSAGE) from e
            if isinstance(e, NoBM25):
                raise HTTPException(status_code=503, detail=str(e)) from e
            if isinstance(e, NoReranker):
                raise HTTPException(status_code=503, detail=NO_RERANKER_MESSAGE) from e
            raise
        finally:
            if log:
                log.close()
        return {
            "mode": mode,
            "results": [
                {**hit_to_passage(h), "passage_id": h.passage_id, "score": h.score} for h in hits
            ],
        }

    @app.post("/ask")
    def ask_route(body: AskRequest):
        try:
            # the spending cap relies on this lock: it is checked before the call, charged after
            with lock:
                reconnect_if_lost()
                a = ask(body.question, retriever, llm, cfg, sink)
        except BudgetExceeded as e:
            raise HTTPException(status_code=429, detail=str(e)) from e
        except NoEmbedder as e:
            raise HTTPException(status_code=503, detail=NO_EMBEDDER_MESSAGE) from e
        except NoBM25 as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        except NoReranker as e:
            raise HTTPException(status_code=503, detail=NO_RERANKER_MESSAGE) from e
        except provider_errors() as e:
            # names the server and may quote its reply: for the operator, not the client
            server = getattr(e, "llm_url", llm.name)
            logging.getLogger(__name__).error("%s: %s: %s", server, type(e).__name__, e)
            raise HTTPException(status_code=502, detail=LLM_FAILED_MESSAGE) from e
        return a.to_json()

    return app
