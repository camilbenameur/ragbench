"""Download, verify and extract the pinned corpus; write the versioned manifest.

Source: JSON extracts of the DILA LEGI and KALI open-data bases, published by SocialGouv as
npm packages. npm versions are immutable, so pinning (version + sha512) freezes the corpus.
"""

from __future__ import annotations

import base64
import hashlib
import json
import tarfile
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REGISTRY = "https://registry.npmjs.org"
MAX_MEMBER_BYTES = 400 * 1024 * 1024  # refuse absurd archive members


@dataclass(frozen=True)
class Pin:
    key: str  # "code-du-travail" / "syntec"
    package: str
    version: str
    sha512: str  # npm "integrity" value, "sha512-<base64>"
    member: str  # path of the JSON file inside the tarball
    text_id: str  # LEGITEXT / KALICONT identifier expected at the JSON root
    label: str

    @property
    def tarball_url(self) -> str:
        name = self.package.split("/")[-1]
        return f"{REGISTRY}/{self.package}/-/{name}-{self.version}.tgz"

    @property
    def metadata_url(self) -> str:
        return f"{REGISTRY}/{self.package.replace('/', '%2f')}/{self.version}"


PINS: tuple[Pin, ...] = (
    Pin(
        key="code-du-travail",
        package="@socialgouv/legi-data",
        version="2.583.0",
        sha512=(
            "sha512-ZAhiz877E9iDP96DE8d4T/fDfGbzuzUTtKqUuFozT3BUpyfNwPMCBn0LB+79wP3Yf"
            "ZaWdMD1XGr9ugPJW7f02g=="
        ),
        member="package/data/LEGITEXT000006072050.json",
        text_id="LEGITEXT000006072050",
        label="Code du travail",
    ),
    Pin(
        key="syntec",
        package="@socialgouv/kali-data",
        version="3.538.0",
        sha512=(
            "sha512-l0d3EYpWQ6wx+6VBH9qwRDi8KCJWecV3UYlE0UoGtarGS4HsPUdKxbdg8C1Zr8Bh"
            "sUV6EvvAWQHySXyPBgbmhg=="
        ),
        # IDCC 1486 is ...173. Careful: ...234 is a different agreement (FEHAP).
        member="package/data/KALICONT000005635173.json",
        text_id="KALICONT000005635173",
        label="Convention collective Syntec (IDCC 1486)",
    ),
)

LICENCE_NOTICE = (
    "Contains information published by the DILA on Legifrance (LEGI and KALI open-data "
    "bases) under the Licence Ouverte / Open Licence (Etalab). Redistributed through the "
    "SocialGouv legi-data and kali-data npm packages (Apache-2.0 code, experimental)."
)


class IntegrityError(RuntimeError):
    pass


def npm_integrity(data: bytes) -> str:
    return "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_tarball(data: bytes, pin: Pin) -> None:
    got = npm_integrity(data)
    if got != pin.sha512:
        raise IntegrityError(
            f"{pin.package}@{pin.version}: sha512 mismatch (expected {pin.sha512}, got {got}). "
            "Refusing to use this archive."
        )


def extract_member(tarball: bytes, member: str) -> bytes:
    """Read one named member into memory. Nothing is ever extracted to a path from the archive."""
    import io

    with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as tf:
        try:
            info = tf.getmember(member)
        except KeyError as exc:
            raise IntegrityError(f"member {member!r} not found in archive") from exc
        if not info.isfile() or info.size > MAX_MEMBER_BYTES:
            raise IntegrityError(f"member {member!r} is not a regular file of sane size")
        f = tf.extractfile(info)
        assert f is not None
        return f.read()


def _http_get(url: str, attempts: int = 5) -> bytes:
    """GET with retries (truncated downloads happen); integrity is checked by the caller."""
    import http.client
    import time

    req = urllib.request.Request(url, headers={"User-Agent": "ragbench-fetch"})
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 (pinned https)
                return resp.read()
        except (http.client.IncompleteRead, OSError):
            if i == attempts - 1:
                raise
            time.sleep(2 * (i + 1))
    raise AssertionError("unreachable")


def check_registry(pin: Pin) -> None:
    """Cross-check the pinned sha512 against what the npm registry publishes."""
    meta = json.loads(_http_get(pin.metadata_url))
    published = meta.get("dist", {}).get("integrity")
    if published != pin.sha512:
        raise IntegrityError(
            f"{pin.package}@{pin.version}: registry integrity {published!r} differs from the pin"
        )


def fetch_one(pin: Pin, data_dir: Path, *, registry_check: bool = True) -> dict:
    cache = data_dir / "cache"
    raw = data_dir / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    tgz_path = cache / f"{pin.package.split('/')[-1]}-{pin.version}.tgz"

    if registry_check:
        check_registry(pin)
    tarball: bytes | None = None
    if tgz_path.exists():
        cached = tgz_path.read_bytes()
        try:
            verify_tarball(cached, pin)
            tarball = cached
        except IntegrityError:
            tgz_path.unlink()
    if tarball is None:
        tarball = _http_get(pin.tarball_url)
        verify_tarball(tarball, pin)
        tgz_path.write_bytes(tarball)

    payload = extract_member(tarball, pin.member)
    root = json.loads(payload)
    root_id = root.get("data", {}).get("id")
    if root_id != pin.text_id:
        raise IntegrityError(f"{pin.member}: root id is {root_id!r}, expected {pin.text_id!r}")
    out = raw / f"{pin.text_id}.json"
    out.write_bytes(payload)
    return {
        "key": pin.key,
        "label": pin.label,
        "package": pin.package,
        "version": pin.version,
        "tarball_url": pin.tarball_url,
        "tarball_sha512": pin.sha512,
        "tarball_sha256": sha256_hex(tarball),
        "tarball_bytes": len(tarball),
        "member": pin.member,
        "json_file": f"raw/{pin.text_id}.json",
        "json_sha256": sha256_hex(payload),
        "json_bytes": len(payload),
        "text_id": pin.text_id,
        "upstream_title": root["data"].get("title"),
        "upstream_date_modif": root["data"].get("dateModif"),
    }


def write_manifest(entries: list[dict], lock_path: Path) -> dict:
    """Write corpus.lock.json. fetched_at is kept when the hashes did not change."""
    now = datetime.now(UTC).strftime("%Y-%m-%d")
    previous: dict = {}
    if lock_path.exists():
        previous = json.loads(lock_path.read_text(encoding="utf-8"))
    prev_by_key = {e["key"]: e for e in previous.get("sources", [])}
    for e in entries:
        old = prev_by_key.get(e["key"])
        same = old and old.get("json_sha256") == e["json_sha256"]
        e["fetched_at"] = old["fetched_at"] if same else now
    lock = {
        "schema": 1,
        "licence_notice": LICENCE_NOTICE,
        "sources": entries,
    }
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return lock


def fetch_all(data_dir: Path, lock_path: Path, *, registry_check: bool = True) -> dict:
    entries = [fetch_one(p, data_dir, registry_check=registry_check) for p in PINS]
    return write_manifest(entries, lock_path)


def verify_corpus(data_dir: Path, lock_path: Path) -> list[str]:
    """Return a list of problems (empty when raw files match the lock)."""
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    problems = []
    for e in lock["sources"]:
        path = data_dir / e["json_file"]
        if not path.exists():
            problems.append(f"{e['key']}: {path} missing (run `ragbench fetch`)")
        elif sha256_hex(path.read_bytes()) != e["json_sha256"]:
            problems.append(f"{e['key']}: {path} does not match corpus.lock.json")
    return problems
