import hashlib
import io
import json
import tarfile
from dataclasses import replace

import pytest

from ragbench import cli
from ragbench import fetch as F


def make_tgz(member, payload):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(member)
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def pin_for(tgz):
    return replace(F.PINS[0], sha512=F.npm_integrity(tgz))


def test_pins_target_the_right_agreement():
    syntec = next(p for p in F.PINS if p.key == "syntec")
    assert syntec.text_id == "KALICONT000005635173"
    assert syntec.member.endswith("KALICONT000005635173.json")
    assert "KALICONT000005635234" not in syntec.member  # FEHAP, not Syntec


def test_npm_integrity_matches_hashlib():
    import base64

    data = b"abc"
    assert (
        F.npm_integrity(data)
        == "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()
    )


def test_verify_tarball_rejects_tampering():
    tgz = make_tgz("package/data/x.json", b"{}")
    pin = pin_for(tgz)
    F.verify_tarball(tgz, pin)
    with pytest.raises(F.IntegrityError):
        F.verify_tarball(tgz + b"x", pin)


def test_a_tampered_download_is_refused_and_not_cached(tmp_path, monkeypatch):
    root = {"data": {"id": F.PINS[0].text_id}}
    pin = pin_for(make_tgz(F.PINS[0].member, json.dumps(root).encode()))
    # same root id, so only the archive hash can tell the two apart
    tampered = make_tgz(F.PINS[0].member, json.dumps({**root, "added": 1}).encode())
    monkeypatch.setattr(F, "_http_get", lambda url: tampered)
    with pytest.raises(F.IntegrityError, match="sha512 mismatch"):
        F.fetch_one(pin, tmp_path, registry_check=False)
    assert not list((tmp_path / "cache").iterdir()) and not list((tmp_path / "raw").iterdir())


def test_registry_disagreement_is_refused(monkeypatch):
    published = {"dist": {"integrity": F.PINS[0].sha512}}
    monkeypatch.setattr(F, "_http_get", lambda url: json.dumps(published).encode())
    F.check_registry(F.PINS[0])
    published["dist"]["integrity"] = "sha512-other"
    with pytest.raises(F.IntegrityError, match="differs from the pin"):
        F.check_registry(F.PINS[0])


def test_extract_member_reads_only_named_file():
    tgz = make_tgz("package/data/x.json", b'{"a": 1}')
    assert F.extract_member(tgz, "package/data/x.json") == b'{"a": 1}'
    with pytest.raises(F.IntegrityError):
        F.extract_member(tgz, "package/data/missing.json")


def test_fetch_one_with_local_archive(tmp_path, monkeypatch):
    root = {
        "data": {"id": F.PINS[0].text_id, "title": "Code du travail", "dateModif": "2026-12-03"}
    }
    tgz = make_tgz(F.PINS[0].member, json.dumps(root).encode())
    pin = pin_for(tgz)
    monkeypatch.setattr(F, "_http_get", lambda url: tgz)
    entry = F.fetch_one(pin, tmp_path, registry_check=False)
    assert entry["json_sha256"] == hashlib.sha256(json.dumps(root).encode()).hexdigest()
    assert (tmp_path / "raw" / f"{pin.text_id}.json").exists()
    # wrong root id is refused
    bad = make_tgz(F.PINS[0].member, b'{"data": {"id": "OTHER"}}')
    monkeypatch.setattr(F, "_http_get", lambda url: bad)
    with pytest.raises(F.IntegrityError):
        F.fetch_one(pin_for(bad), tmp_path / "b", registry_check=False)


def test_manifest_keeps_fetched_at_when_hashes_are_unchanged(tmp_path):
    lock = tmp_path / "corpus.lock.json"
    entry = {"key": "k", "json_sha256": "aa"}
    F.write_manifest([dict(entry)], lock)
    first = json.loads(lock.read_text())
    first["sources"][0]["fetched_at"] = "2020-01-01"
    lock.write_text(json.dumps(first))
    F.write_manifest([dict(entry)], lock)
    assert json.loads(lock.read_text())["sources"][0]["fetched_at"] == "2020-01-01"
    F.write_manifest([{"key": "k", "json_sha256": "bb"}], lock)
    assert json.loads(lock.read_text())["sources"][0]["fetched_at"] != "2020-01-01"


def test_verify_corpus_detects_drift(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.json").write_text("{}")
    lock = tmp_path / "l.json"
    lock.write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "key": "a",
                        "json_file": "raw/a.json",
                        "json_sha256": hashlib.sha256(b"{}").hexdigest(),
                    },
                    {"key": "b", "json_file": "raw/b.json", "json_sha256": "x"},
                ]
            }
        )
    )
    problems = F.verify_corpus(tmp_path, lock)
    assert len(problems) == 1 and "b:" in problems[0]


def test_verify_corpus_reports_a_modified_file(tmp_path):
    (tmp_path / "a.json").write_text("{}")
    lock = tmp_path / "l.json"
    entry = {"key": "a", "json_file": "a.json", "json_sha256": F.sha256_hex(b"{}")}
    lock.write_text(json.dumps({"sources": [entry]}))
    assert F.verify_corpus(tmp_path, lock) == []
    (tmp_path / "a.json").write_text("{} ")
    (problem,) = F.verify_corpus(tmp_path, lock)
    assert problem.startswith("a:") and "does not match corpus.lock.json" in problem


def archive():
    payload = json.dumps({"data": {"id": F.PINS[0].text_id}}).encode()
    tgz = make_tgz(F.PINS[0].member, payload)
    return tgz, pin_for(tgz), payload


def test_a_tampered_file_in_the_cache_is_downloaded_again(tmp_path, monkeypatch):
    tgz, pin, payload = archive()
    asked = []
    monkeypatch.setattr(F, "_http_get", lambda url: asked.append(url) or tgz)
    F.fetch_one(pin, tmp_path, registry_check=False)
    (cached,) = (tmp_path / "cache").iterdir()
    cached.write_bytes(make_tgz(pin.member, payload + b" "))
    F.fetch_one(pin, tmp_path, registry_check=False)
    assert asked == [pin.tarball_url] * 2 and cached.read_bytes() == tgz
    assert (tmp_path / "raw" / f"{pin.text_id}.json").read_bytes() == payload


def test_a_fetch_checks_the_registry_unless_told_not_to(tmp_path, monkeypatch):
    tgz, pin, _ = archive()
    published = json.dumps({"dist": {"integrity": "sha512-other"}}).encode()
    answers = {pin.metadata_url: published, pin.tarball_url: tgz}
    monkeypatch.setattr(F, "_http_get", answers.__getitem__)
    with pytest.raises(F.IntegrityError, match="differs from the pin"):
        F.fetch_one(pin, tmp_path)


def test_parse_refuses_a_raw_file_that_does_not_match_the_lock(tmp_path, capsys):
    (tmp_path / "raw").mkdir()
    (tmp_path / "processed").mkdir()
    (tmp_path / "raw" / "a.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "processed" / "passages.jsonl"
    out.write_text("from the last parse\n", encoding="utf-8")
    entry = {"key": "code-du-travail", "json_file": "raw/a.json", "json_sha256": "0" * 64}
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"sources": [entry]}), encoding="utf-8")
    assert cli.main(["--data", str(tmp_path), "--lock", str(lock), "parse"]) == 2
    assert "does not match corpus.lock.json" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "from the last parse\n"
