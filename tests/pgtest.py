"""Connection to the Postgres that the database tests are allowed to wipe.

`ragbench index` drops and rebuilds the `passages` table, so the tests must never reach the
database that `DATABASE_URL` points at (it may hold a real index). They use `TEST_DATABASE_URL`
when it is set, and an embedded Postgres in a temporary directory otherwise.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import pytest

from ragbench import db


class ForeignTable(RuntimeError):
    """The target database already holds a `passages` table that is not ours."""


def refuse_foreign_passages(conn, own_ids: set[str]) -> None:
    """Raise if `passages` exists and holds a row that is not one of the fixture passages."""
    if conn.execute("SELECT to_regclass('passages')").fetchone()[0] is None:
        return
    found = {r[0] for r in conn.execute("SELECT passage_id FROM passages LIMIT 1000")}
    if found - own_ids:
        raise ForeignTable(
            "the test database already has a `passages` table with other rows; the tests would "
            "drop it. Point TEST_DATABASE_URL at an empty database."
        )


def open_test_db(data_dir: Path, env: Mapping[str, str] = os.environ):
    """A connection to a database the tests may overwrite. `DATABASE_URL` is never used.

    With `TEST_DATABASE_URL` set, a connection failure is an error: a misconfigured service must
    not turn the database tests into skips. Without it, the tests skip only when the embedded
    Postgres cannot run here, and never when `CI` is set.
    """
    url = env.get("TEST_DATABASE_URL")
    if url:
        return db.connect(data_dir, url=url)
    in_ci = bool(env.get("CI"))
    try:
        import pgserver  # noqa: F401
    except ImportError:
        if in_ci:
            raise
        pytest.skip("pgserver is not installed and TEST_DATABASE_URL is not set")
    try:
        return db.connect(data_dir, url=db.embedded_url(data_dir, cleanup_mode="stop"))
    except Exception as e:  # embedded Postgres unavailable on this machine
        if in_ci:
            raise
        pytest.skip(f"embedded postgres unavailable: {e}")
