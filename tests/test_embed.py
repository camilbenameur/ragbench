import numpy as np
import pytest

from ragbench import embed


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
    import json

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


def test_merge_refuses_a_shard_of_another_passages_file(tmp_path, passages):
    import json

    def write(rows):
        p.write_text("".join(json.dumps(x) + "\n" for x in rows))

    p = tmp_path / "passages.jsonl"
    cache = tmp_path / "emb"
    e = embed.HashEmbedder()
    write(passages)
    for s in range(2):
        embed.embed_shard(p, cache, s, 2, e)
    write(passages[::-1])  # same count, so the old shard still has the expected shape
    embed.embed_shard(p, cache, 1, 2, e)
    with pytest.raises(ValueError, match="shard-000-of-002.npy was not computed from"):
        embed.merge_shards(p, cache, 2, model_name=e.name)
    embed.embed_shard(p, cache, 0, 2, e)
    embed.merge_shards(p, cache, 2, model_name=e.name)
    embed.shard_meta_path(cache / "shard-001-of-002.npy").unlink()
    with pytest.raises(ValueError, match="shard-001-of-002.json is missing"):
        embed.merge_shards(p, cache, 2, model_name=e.name)
