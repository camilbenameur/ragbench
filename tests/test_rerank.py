"""CrossEncoderReranker with a stand-in tokenizer and model: pairs, truncation, order, pinning."""

import numpy as np
import pytest

from ragbench import rerank

torch = pytest.importorskip("torch")


class Tok:
    """One token per word."""

    def __init__(self):
        self.batches = []
        self.truncations = []

    def __call__(self, text, text_pair=None, **kw):
        if text_pair is None:  # the question alone, to count its tokens
            assert kw == {"add_special_tokens": False, "verbose": False}
            return {"input_ids": text.split()}
        truncation = kw.pop("truncation")
        assert kw == {"padding": True, "max_length": 512, "return_tensors": "pt"}
        assert len(text) == len(text_pair)
        self.batches.append((list(text), list(text_pair)))
        self.truncations.append(truncation)
        return {"input_ids": torch.tensor([[len(t)] for t in text_pair])}


class Model:
    """The logit of a pair is the length of its passage."""

    def __call__(self, input_ids):
        class Out:
            logits = input_ids.to(torch.float32)

        return Out()


def make(**kw):
    tok = Tok()
    return rerank.CrossEncoderReranker(tokenizer=tok, model=Model(), **kw), tok


def test_scores_come_back_in_the_order_of_the_passages():
    r, tok = make(batch_size=2)
    texts = ["cinq5", "un", "quatre44", "x", "trois"]
    assert r.score("question ?", texts).tolist() == [len(t) for t in texts]
    assert [len(t) for _, t in tok.batches] == [2, 2, 1]
    assert all(q == "question ?" for queries, _ in tok.batches for q in queries)
    assert r.score("question ?", []).shape == (0,)


def test_only_the_passage_is_cut_unless_the_question_takes_half_the_window():
    r, tok = make()
    r.score("mot " * 256, ["passage"])
    r.score("mot " * 257, ["passage"])
    # `only_second` raises when the question alone does not fit
    assert tok.truncations == ["only_second", "longest_first"]


def test_the_pinned_weights_are_requested_and_loaded_on_cpu_in_float32(monkeypatch):
    transformers = pytest.importorskip("transformers")
    calls = {}

    class FakeModel:
        def eval(self):
            calls["eval"] = True
            return self

    def fake(key, value):
        def from_pretrained(name, **kw):
            calls[key] = (name, kw)
            return value

        return from_pretrained

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake("tok", Tok()))
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        fake("model", FakeModel()),
    )
    rerank.CrossEncoderReranker()
    assert len(rerank.MODEL_REVISION) == 40
    assert calls["tok"] == (rerank.MODEL_NAME, {"revision": rerank.MODEL_REVISION})
    assert calls["model"] == (
        rerank.MODEL_NAME,
        {"revision": rerank.MODEL_REVISION, "use_safetensors": True, "dtype": torch.float32},
    )
    assert calls["eval"]


def test_the_test_reranker_prefers_the_passage_that_shares_words():
    s = rerank.OverlapReranker().score("durée du travail", ["la durée du travail", "le congé"])
    assert isinstance(s, np.ndarray) and s[0] == 1.0 and s[1] == 0.0
    assert rerank.OverlapReranker().score("", ["le congé"]).tolist() == [0.0]
