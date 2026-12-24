"""E5Embedder with a stand-in tokenizer and model: prefixes, mask-aware pooling, norm, order."""

import numpy as np
import pytest

from ragbench import embed

torch = pytest.importorskip("torch")

PAD_ID = -1


def vec_of(text):
    """The 'true' embedding of a text: a fixed vector derived from its characters."""
    rng = np.random.default_rng(sum(map(ord, text)))
    return rng.normal(size=embed.DIM).astype(np.float32)


class Tok:
    def __init__(self):
        self.seen = []
        self.registry = {}

    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        assert padding and truncation and max_length == 512 and return_tensors == "pt"
        self.seen.append(list(texts))
        width = max(len(t.split()) for t in texts)
        ids, mask = [], []
        for t in texts:
            self.registry[len(self.registry)] = t
            n = len(t.split())
            ids.append([len(self.registry) - 1] * n + [PAD_ID] * (width - n))
            mask.append([1] * n + [0] * (width - n))
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}


class Model:
    """Every real token carries the text's vector; padding carries a huge value that would leak
    into the mean if the attention mask were ignored."""

    def __init__(self, tok):
        self.tok = tok

    def __call__(self, input_ids, attention_mask):
        h = torch.zeros(*input_ids.shape, embed.DIM)
        for b in range(input_ids.shape[0]):
            for t in range(input_ids.shape[1]):
                i = int(input_ids[b, t])
                h[b, t] = torch.from_numpy(vec_of(self.tok.registry[i])) if i != PAD_ID else 1000.0

        class Out:
            last_hidden_state = h

        return Out()


def make(batch_size=2):
    tok = Tok()
    return embed.E5Embedder(batch_size=batch_size, tokenizer=tok, model=Model(tok)), tok


def unit(v):
    return v / np.linalg.norm(v)


def test_queries_and_passages_get_their_own_prefix():
    e, tok = make()
    e.embed_queries(["durée du travail"])
    e.embed_passages(["article trois"])
    assert tok.seen[0] == ["query: durée du travail"]
    assert tok.seen[1] == ["passage: article trois"]
    assert embed.QUERY_PREFIX != embed.PASSAGE_PREFIX


def test_pooling_ignores_padding_normalises_and_restores_the_order():
    e, _ = make(batch_size=2)
    texts = ["un deux trois quatre cinq", "un", "un deux", "un deux trois", "x"]
    out = e.embed_passages(texts)
    assert out.shape == (5, embed.DIM) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    for row, t in zip(out, texts, strict=True):
        assert np.allclose(row, unit(vec_of(embed.PASSAGE_PREFIX + t)), atol=1e-5)


def test_the_pinned_revision_is_requested_for_the_tokenizer_and_the_model(monkeypatch):
    transformers = pytest.importorskip("transformers")
    calls = {}

    class FakeModel:
        def eval(self):
            return self

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda name, **kw: calls.setdefault("tok", (name, kw)) and object(),
    )
    monkeypatch.setattr(
        transformers.AutoModel,
        "from_pretrained",
        lambda name, **kw: calls.setdefault("model", (name, kw)) and FakeModel(),
    )
    embed.E5Embedder()
    assert calls["tok"] == (embed.MODEL_NAME, {"revision": embed.MODEL_REVISION})
    assert calls["model"] == (embed.MODEL_NAME, {"revision": embed.MODEL_REVISION})
    assert len(embed.MODEL_REVISION) == 40


def test_the_cache_metadata_records_the_model_revision_and_library_versions(tmp_path, passages):
    import json

    p = tmp_path / "passages.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in passages) + "\n")
    cache = tmp_path / "emb"

    class LabelledAsPinned(embed.HashEmbedder):
        name, revision = embed.MODEL_NAME, embed.MODEL_REVISION

    embed.embed_shard(p, cache, 0, 1, LabelledAsPinned())
    embed.merge_shards(p, cache, 1)
    meta = json.loads((cache / "meta.json").read_text())
    assert meta["revision"] == embed.MODEL_REVISION
    assert {"torch", "transformers"} <= meta["libraries"].keys()


def test_passages_longer_than_the_model_input_are_counted_and_reported(
    tmp_path, passages, monkeypatch, capsys
):
    import json

    from ragbench import cli

    class Words:
        def __call__(self, texts, truncation, **kw):
            assert truncation is False
            return {"input_ids": [t.split() for t in texts]}

    e = embed.E5Embedder(max_length=4, tokenizer=Words(), model=object())
    assert e.count_cut(["a b c d", "a b"]) == 1  # the "passage:" prefix takes a place too

    class Fake(embed.HashEmbedder):
        max_length = 20
        name, revision = embed.MODEL_NAME, embed.MODEL_REVISION  # or the merge refuses it

        def __init__(self, threads=None):
            pass

        def count_cut(self, texts):
            return sum(len(t.split()) > self.max_length for t in texts)

    monkeypatch.setattr(embed, "E5Embedder", Fake)
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "passages.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in passages)
    )
    assert cli.main(["--data", str(tmp_path), "embed"]) == 0
    assert "of 5 passages exceed 20 tokens" in capsys.readouterr().err
