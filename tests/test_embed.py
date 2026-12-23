import json

import numpy as np
import pytest

from ragbench import cli, embed


def test_shard_bounds_cover_everything_without_overlap():
    n, k = 14389, 4
    spans = [embed.shard_bounds(n, i, k) for i in range(k)]
    assert spans[0][0] == 0 and spans[-1][1] == n
    assert all(spans[i][1] == spans[i + 1][0] for i in range(k - 1))
    assert max(h - lo for lo, h in spans) - min(h - lo for lo, h in spans) <= 1
    with pytest.raises(ValueError):
        embed.shard_bounds(10, 3, 3)


def test_hash_embedder_is_unit_norm_and_shares_words():
    e = embed.HashEmbedder()
    v = e.embed_passages(["congé payé annuel", "congé payé", "licenciement faute grave"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert v[0] @ v[1] > v[0] @ v[2]


def test_shards_merge_and_cache_checks_the_source(tmp_path, passages):
    p = tmp_path / "passages.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in passages) + "\n")
    cache = tmp_path / "emb"
    e = embed.HashEmbedder()
    for s in range(2):
        embed.embed_shard(p, cache, s, 2, e)
    embed.merge_shards(p, cache, 2, model_name=e.name)
    mat = embed.load_cache(p, cache)
    expected = e.embed_passages([x["embed_text"] for x in passages])
    assert np.allclose(mat, expected)
    p.write_text(p.read_text() + "\n")  # passages file changed: cache must be refused
    with pytest.raises(ValueError, match="different passages"):
        embed.load_cache(p, cache)


def _passages_file(data_dir, passages):
    (data_dir / "processed").mkdir()
    p = data_dir / "processed" / "passages.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in passages) + "\n")
    return p


def test_the_default_embed_leaves_a_usable_cache(tmp_path, passages, monkeypatch):
    p = _passages_file(tmp_path, passages)
    monkeypatch.setattr(embed, "E5Embedder", lambda threads=None: embed.HashEmbedder())
    assert cli.main(["--data", str(tmp_path), "embed"]) == 0
    assert embed.load_cache(p, tmp_path / "embeddings").shape[0] == len(passages)


def test_unmerged_shards_are_reported_with_the_merge_command(tmp_path, passages):
    p = _passages_file(tmp_path, passages)
    for s in range(2):
        embed.embed_shard(p, tmp_path / "embeddings", s, 2, embed.HashEmbedder())
    with pytest.raises(FileNotFoundError, match="ragbench embed --merge 2"):
        embed.load_cache(p, tmp_path / "embeddings")
