"""Embeddings: multilingual-e5-small on CPU, with an on-disk cache.

The cache is a directory ``data/embeddings`` holding one ``.npy`` file per shard plus a
``meta.json`` that records the model, the hash of the passages file and the shard layout. A
shard is computed independently, so the work can be spread over several processes (see
``ragbench embed --shard i/n``) and merged afterwards. Each shard has a ``.json`` sidecar with
the same provenance, so that a merge never mixes shards of different inputs.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from importlib import metadata
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"
# Hugging Face commit of the weights and tokenizer, so that a rebuilt index uses the same model.
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DIM = 384
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class Embedder(Protocol):
    name: str
    dim: int

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...
    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


class E5Embedder:
    """intfloat/multilingual-e5-small (mean pooling, L2-normalised, 'query: '/'passage: ')."""

    name = MODEL_NAME
    revision = MODEL_REVISION
    dim = DIM

    def __init__(
        self,
        threads: int | None = None,
        max_length: int = 512,
        batch_size: int = 32,
        tokenizer=None,
        model=None,
    ):
        """`tokenizer` and `model` replace the downloaded ones (tests pass small stand-ins)."""
        import torch

        if threads:
            torch.set_num_threads(threads)
        self._torch = torch
        if tokenizer is None or model is None:
            from transformers import AutoModel, AutoTokenizer

            tokenizer = tokenizer or AutoTokenizer.from_pretrained(
                MODEL_NAME, revision=MODEL_REVISION
            )
            model = model or AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION).eval()
        self.tok = tokenizer
        self.model = model
        self.max_length = max_length
        self.batch_size = batch_size

    def _encode(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        # sort by length so batches pad little; restore the order afterwards
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        with torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s : s + self.batch_size]
                enc = self.tok(
                    [texts[i] for i in idx],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                out[idx] = pooled.numpy()
        return out

    def count_cut(self, texts: list[str]) -> int:
        """How many passages are longer than the model reads: their end is not in the vector."""
        ids = self.tok([PASSAGE_PREFIX + t for t in texts], truncation=False, verbose=False)
        return sum(len(x) > self.max_length for x in ids["input_ids"])

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([QUERY_PREFIX + t for t in texts])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([PASSAGE_PREFIX + t for t in texts])


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder, for tests only (no model, no download).

    It is *not* a retrieval model: it only makes texts that share words closer to each other.
    """

    name = "hash-test-embedder"
    dim = DIM

    def count_cut(self, texts: list[str]) -> int:
        return 0  # no model, so no input limit

    def _encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=4).digest(), "big")
                out[i, h % DIM] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out

    embed_queries = _encode
    embed_passages = _encode


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def shard_bounds(n: int, shard: int, n_shards: int) -> tuple[int, int]:
    """Contiguous slice [lo, hi) of `n` items for shard `shard` of `n_shards` (0-based)."""
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} out of range for {n_shards} shards")
    base, extra = divmod(n, n_shards)
    lo = shard * base + min(shard, extra)
    return lo, lo + base + (1 if shard < extra else 0)


def load_passages(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def embed_shard(
    passages_path: Path, cache_dir: Path, shard: int, n_shards: int, embedder: Embedder
) -> Path:
    digest = file_sha256(passages_path)
    passages = load_passages(passages_path)
    lo, hi = shard_bounds(len(passages), shard, n_shards)
    cache_dir.mkdir(parents=True, exist_ok=True)
    vecs = embedder.embed_passages([p["embed_text"] for p in passages[lo:hi]])
    out = cache_dir / f"shard-{shard:03d}-of-{n_shards:03d}.npy"
    sidecar = out.with_suffix(".json")
    sidecar.unlink(missing_ok=True)  # an interrupted run must not leave an older description
    np.save(out, vecs)
    revision = getattr(embedder, "revision", None)
    origin = _shard_origin(digest, embedder.name, revision, lo, hi)
    sidecar.write_text(json.dumps(origin) + "\n", encoding="utf-8")
    return out


def _shard_origin(digest: str, model: str, revision: str | None, lo: int, hi: int) -> dict:
    return {"passages_sha256": digest, "model": model, "revision": revision, "bounds": [lo, hi]}


def library_versions() -> dict[str, str]:
    """Versions of the packages that run the model, for the cache metadata."""
    out = {}
    for pkg in ("torch", "transformers"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            out[pkg] = metadata.version(pkg)
    return out


def merge_shards(
    passages_path: Path,
    cache_dir: Path,
    n_shards: int,
    model_name: str = MODEL_NAME,
    model_revision: str | None = MODEL_REVISION,
) -> Path:
    digest = file_sha256(passages_path)
    passages = load_passages(passages_path)
    digest = file_sha256(passages_path)
    parts = []
    for s in range(n_shards):
        f = cache_dir / f"shard-{s:03d}-of-{n_shards:03d}.npy"
        lo, hi = shard_bounds(len(passages), s, n_shards)
        again = f"run `ragbench embed --shard {s + 1}/{n_shards}` again"
        sidecar = f.with_suffix(".json")
        if not sidecar.exists():
            raise ValueError(f"{sidecar} is missing, the origin of {f.name} is unknown; {again}")
        origin = json.loads(sidecar.read_text(encoding="utf-8"))
        wanted = _shard_origin(digest, model_name, model_revision, lo, hi)
        differs = [k for k, v in wanted.items() if origin.get(k) != v]
        if differs:
            raise ValueError(f"{f.name} is stale ({', '.join(differs)} differ); {again}")
        arr = np.load(f)
        if arr.shape != (hi - lo, DIM):
            raise ValueError(f"{f} has shape {arr.shape}, expected {(hi - lo, DIM)}")
        parts.append(arr)
    mat = np.concatenate(parts)
    np.save(cache_dir / "embeddings.npy", mat)
    meta = {
        "model": model_name,
        "revision": model_revision,
        "libraries": library_versions(),
        "dim": DIM,
        "n": int(mat.shape[0]),
        "passages_sha256": digest,
        "shards": n_shards,
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return cache_dir / "embeddings.npy"


def cache_provenance(cache_dir: Path) -> dict:
    """What the merged embeddings were computed from; `None` for what the cache does not record."""
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    return {k: meta.get(k) for k in ("model", "revision", "passages_sha256")}


def load_cache(
    passages_path: Path,
    cache_dir: Path,
    model_name: str = MODEL_NAME,
    model_revision: str | None = MODEL_REVISION,
) -> np.ndarray:
    """Return the merged embeddings, refusing a cache that belongs to another passages file or
    was made by another model or revision."""
    meta_path = cache_dir / "meta.json"
    if not meta_path.exists():
        hint = "run `ragbench embed`"
        shards = sorted(cache_dir.glob("shard-*-of-*.npy"), key=lambda p: p.stat().st_mtime)
        if shards:
            n = int(shards[-1].stem.rsplit("-", 1)[1])  # the layout of the latest run
            hint = f"once all {n} shards are computed, run `ragbench embed --merge {n}`"
        raise FileNotFoundError(f"no embedding cache in {cache_dir}; {hint}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["passages_sha256"] != file_sha256(passages_path):
        raise ValueError("embedding cache was built from a different passages.jsonl; re-embed")
    if (meta.get("model"), meta.get("revision")) != (model_name, model_revision):
        raise ValueError(
            f"embedding cache was built with {meta.get('model')} at revision "
            f"{meta.get('revision')}, not {model_name} at {model_revision}; re-embed"
        )
    return np.load(cache_dir / "embeddings.npy")
