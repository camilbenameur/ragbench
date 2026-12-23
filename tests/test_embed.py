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
    embed.merge_shards(p, cache, 2, model_name=e.name, model_revision=None)
    mat = embed.load_cache(p, cache, model_name=e.name, model_revision=None)
    expected = e.embed_passages([x["embed_text"] for x in passages])
    assert np.allclose(mat, expected)
    p.write_text(p.read_text() + "\n")  # passages file changed: cache must be refused
    with pytest.raises(ValueError, match="different passages"):
        embed.load_cache(p, cache, model_name=e.name, model_revision=None)


def test_a_shard_from_an_older_passages_file_is_not_merged(tmp_path, passages):
    import json

    p = tmp_path / "passages.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in passages))
    cache = tmp_path / "emb"
    e = embed.HashEmbedder()
    merge = lambda: embed.merge_shards(p, cache, 2, model_name=e.name, model_revision=None)  # noqa: E731
    for s in range(2):
        embed.embed_shard(p, cache, s, 2, e)
    for x in passages:  # same number of passages, other text: shapes alone cannot tell
        x["embed_text"] += " modifié"
    p.write_text("".join(json.dumps(x) + "\n" for x in passages))
    embed.embed_shard(p, cache, 0, 2, e)
    with pytest.raises(ValueError, match="embed --shard 2/2"):
        merge()
    embed.embed_shard(p, cache, 1, 2, e)
    merge()
    with pytest.raises(ValueError, match="revision None, not intfloat"):
        embed.load_cache(p, cache)


def _passages_file(data_dir, passages):
    (data_dir / "processed").mkdir()
    p = data_dir / "processed" / "passages.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in passages) + "\n")
    return p


def test_the_default_embed_leaves_a_usable_cache(tmp_path, passages, monkeypatch):
    p = _passages_file(tmp_path, passages)

    class Pinned(embed.HashEmbedder):  # the merge only accepts shards of the pinned model
        name, revision = embed.MODEL_NAME, embed.MODEL_REVISION

    monkeypatch.setattr(embed, "E5Embedder", lambda threads=None: Pinned())
    assert cli.main(["--data", str(tmp_path), "embed"]) == 0
    assert embed.load_cache(p, tmp_path / "embeddings").shape[0] == len(passages)


def test_unmerged_shards_are_reported_with_the_merge_command(tmp_path, passages):
    p = _passages_file(tmp_path, passages)
    for s in range(2):
        embed.embed_shard(p, tmp_path / "embeddings", s, 2, embed.HashEmbedder())
    with pytest.raises(FileNotFoundError, match="ragbench embed --merge 2"):
        embed.load_cache(p, tmp_path / "embeddings")


def _two_shards(tmp_path, passages):
    import json

    p = tmp_path / "passages.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in passages))
    cache = tmp_path / "emb"
    e = embed.HashEmbedder()
    for s in range(2):
        embed.embed_shard(p, cache, s, 2, e)
    return p, cache, e


def _merge(p, cache, name, revision=None):
    return embed.merge_shards(p, cache, 2, model_name=name, model_revision=revision)


def test_merge_refuses_a_shard_computed_from_other_passages(tmp_path, passages):
    import json

    p, cache, e = _two_shards(tmp_path, passages)
    changed = [{**x, "embed_text": x["embed_text"] + " modifié"} for x in passages]
    p.write_text("".join(json.dumps(x) + "\n" for x in changed))  # same number of rows
    embed.embed_shard(p, cache, 0, 2, e)  # shard 2 of 2 is not recomputed
    with pytest.raises(ValueError, match="shard-001-of-002.*passages_sha256"):
        _merge(p, cache, e.name)
    assert not (cache / "meta.json").exists()


def test_merge_refuses_a_shard_from_another_model_or_revision(tmp_path, passages):
    p, cache, e = _two_shards(tmp_path, passages)
    with pytest.raises(ValueError, match="model"):
        _merge(p, cache, "other/model")
    with pytest.raises(ValueError, match="revision"):
        _merge(p, cache, e.name, revision="abc")
    _merge(p, cache, e.name)


def test_merge_refuses_a_shard_that_does_not_say_where_it_comes_from(tmp_path, passages):
    p, cache, e = _two_shards(tmp_path, passages)
    (cache / "shard-000-of-002.json").unlink()
    with pytest.raises(ValueError, match="embed --shard 1/2"):
        _merge(p, cache, e.name)


def test_the_queue_worker_uploads_the_shard_with_its_sidecar(tmp_path, passages, monkeypatch):
    import json

    from ragbench import aws

    def pull(cfg, prefix, dest, names=None, s3=None):
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "passages.jsonl").write_text("".join(json.dumps(x) + "\n" for x in passages))

    keys = []
    monkeypatch.setattr(aws, "pull_snapshot", pull)
    monkeypatch.setattr(aws, "put_file", lambda s3, bucket, key, *a, **kw: keys.append(key))
    cfg = aws.AwsConfig.from_env({"AWS_ENDPOINT_URL": "http://127.0.0.1:4566"})
    handler = aws.make_embed_handler(cfg, tmp_path, {"hash": embed.HashEmbedder}, s3=object())
    handler(aws.embed_task("snapshots/x", 0, 2, "hash"))
    assert keys == [
        "snapshots/x/embeddings/hash/shard-000-of-002.npy",
        "snapshots/x/embeddings/hash/shard-000-of-002.json",
    ]
