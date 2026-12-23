"""The embedding cache, the index and the retrieval report have to speak of the same inputs."""

import json
from pathlib import Path

import numpy as np
import pytest

from ragbench import cli, db, embed


def _write_passages(path, passages):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in passages))


def _write_cache(data, passages, **meta):
    """A merged cache labelled as the pinned model's (hash vectors: no model is loaded)."""
    cache = data / "embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    vecs = embed.HashEmbedder().embed_passages([p["embed_text"] for p in passages])
    np.save(cache / "embeddings.npy", vecs)
    base = {
        "model": embed.MODEL_NAME,
        "revision": embed.MODEL_REVISION,
        "passages_sha256": embed.file_sha256(data / "processed" / "passages.jsonl"),
    }
    full = {k: v for k, v in {**base, **meta}.items() if v != "absent"}
    (cache / "meta.json").write_text(json.dumps(full))


@pytest.fixture
def data(tmp_path, passages):
    d = tmp_path / "data"
    _write_passages(d / "processed" / "passages.jsonl", passages)
    return d


@pytest.mark.parametrize("over", [{"model": "other/model"}, {"revision": "0" * 40}])
def test_a_cache_from_another_model_or_revision_is_refused(data, passages, over):
    _write_cache(data, passages, **over)
    with pytest.raises(ValueError, match="re-embed"):
        embed.load_cache(data / "processed" / "passages.jsonl", data / "embeddings")


def test_a_cache_without_a_revision_is_loaded_with_a_warning(data, passages):
    _write_cache(data, passages, revision="absent")
    with pytest.warns(UserWarning, match="revision"):
        mat = embed.load_cache(data / "processed" / "passages.jsonl", data / "embeddings")
    assert mat.shape == (5, embed.DIM)


@pytest.fixture
def run(data, passages, fresh_db, tmp_path, monkeypatch):
    """`index` through the command line, then a callable that runs `eval` on that database."""
    monkeypatch.setenv("DATABASE_URL", fresh_db)
    questions = tmp_path / "q.jsonl"
    q = {"id": "q1", "question": "durée légale du travail", "expected_ids": ["A1"]}
    questions.write_text(
        json.dumps({**q, "answerable": True, "author": "human", "split": "test"}) + "\n"
    )

    def evaluate(*extra, modes="lexical"):
        out = tmp_path / "results"
        argv = ["--data", str(data), "--lock", str(tmp_path / "none.json"), "eval", "--questions"]
        argv += [str(questions), "--modes", modes, "--out", str(out), "--bootstrap", "10", *extra]
        code = cli.main(argv)
        reports = sorted(out.glob("*.json"))
        return code, json.loads(reports[-1].read_text()) if reports else None

    def index(**meta):
        _write_cache(data, passages, **meta)
        assert cli.main(["--data", str(data), "index"]) == 0

    return index, evaluate


def test_eval_reports_what_the_index_was_built_from(run, data):
    index, evaluate = run
    index()
    code, report = evaluate()
    assert code == 0
    assert report["index"] == {
        "model": embed.MODEL_NAME,
        "revision": embed.MODEL_REVISION,
        "passages_sha256": embed.file_sha256(data / "processed" / "passages.jsonl"),
    }


def test_eval_refuses_passages_that_were_not_indexed(run, data, passages, capsys):
    index, evaluate = run
    index()
    _write_passages(data / "processed" / "passages.jsonl", passages[:3])
    code, report = evaluate()
    assert code == 1 and report is None
    assert "run `ragbench index`" in capsys.readouterr().err


def test_eval_refuses_to_query_the_index_with_another_model(run, capsys):
    index, evaluate = run
    index()
    code, report = evaluate("--fake-embedder", modes="vector")
    assert code == 1 and report is None
    assert embed.MODEL_NAME in capsys.readouterr().err


def test_eval_warns_about_an_index_without_provenance(run, fresh_db, passages, capsys):
    _, evaluate = run
    conn = db.connect(Path("unused"), url=fresh_db)
    vecs = embed.HashEmbedder().embed_passages([p["embed_text"] for p in passages])
    db.build_index(conn, passages, vecs)
    conn.close()
    code, report = evaluate()
    assert code == 0 and report["index"] is None
    assert "no provenance" in capsys.readouterr().err
