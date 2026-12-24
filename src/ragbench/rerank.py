"""Second-stage ranking: a cross-encoder reads the question and one passage together.

It is slower than the first-stage rankers (one forward pass per passage), so it is meant for the
best passages they return only. It runs on the CPU.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
# Hugging Face commit of the weights and tokenizer, as for the embedding model.
MODEL_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> np.ndarray: ...


class CrossEncoderReranker:
    """mMiniLMv2 cross-encoder trained on mMARCO (French included); score = the raw logit."""

    name = MODEL_NAME
    revision = MODEL_REVISION

    def __init__(
        self,
        threads: int | None = None,
        max_length: int = 512,
        batch_size: int = 16,
        tokenizer=None,
        model=None,
    ):
        """`tokenizer` and `model` replace the downloaded ones (tests pass small stand-ins)."""
        import torch

        if threads:
            torch.set_num_threads(threads)
        self._torch = torch
        if tokenizer is None or model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
            if model is None:
                model = AutoModelForSequenceClassification.from_pretrained(
                    MODEL_NAME,
                    revision=MODEL_REVISION,
                    use_safetensors=True,
                    dtype=torch.float32,
                ).eval()
        self.tok = tokenizer
        self.model = model
        self.max_length = max_length
        self.batch_size = batch_size

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        """One logit per text, in the order of `texts`; higher is more relevant."""
        out = np.zeros(len(texts), dtype=np.float32)
        # the passage is cut to fit, not the question, unless the question is huge
        n_query = len(self.tok(query, add_special_tokens=False, verbose=False)["input_ids"])
        truncation = "only_second" if n_query <= self.max_length // 2 else "longest_first"
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # batches pad little
        with self._torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s : s + self.batch_size]
                enc = self.tok(
                    [query] * len(idx),
                    [texts[i] for i in idx],
                    padding=True,
                    truncation=truncation,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                out[idx] = self.model(**enc).logits[:, 0].numpy()
        return out


class OverlapReranker:
    """Share of the query words found in the text, for tests only (no model, no download)."""

    name = "overlap-test-reranker"

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        words = set(query.lower().split())
        n = max(len(words), 1)
        return np.array([len(words & set(t.lower().split())) / n for t in texts])
