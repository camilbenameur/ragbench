"""What a first run depends on: the interpreter, the platform, the version and the scripts."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_uv_picks_a_python_the_embedded_postgres_has_wheels_for():
    pin = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    pgserver = next(p for p in lock["package"] if p["name"] == "pgserver")
    tag = "-cp" + pin.replace(".", "") + "-"
    assert any(tag in w["url"] for w in pgserver["wheels"])
