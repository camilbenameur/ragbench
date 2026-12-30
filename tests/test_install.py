"""What a first run depends on: the interpreter, the platform, the version and the scripts."""

import ast
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import ragbench
from ragbench import db
from ragbench.api import create_app
from ragbench.llm import StubLLM

ROOT = Path(__file__).parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_uv_picks_a_python_the_embedded_postgres_has_wheels_for():
    pin = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    pgserver = next(p for p in lock["package"] if p["name"] == "pgserver")
    tag = "-cp" + pin.replace(".", "") + "-"
    assert any(tag in w["url"] for w in pgserver["wheels"])


def test_the_corpus_is_read_whatever_the_locale_encoding_is():
    """A Windows locale is not UTF-8; an ASCII locale reproduces that on Linux."""
    code = (
        "import sys; from pathlib import Path; from ragbench.parse import load_articles; "
        "lock = {'sources': [{'key': 'code-du-travail', 'json_file': 'legi_excerpt.json'}]}; "
        "print(len(load_articles(Path(sys.argv[1]), lock)))"
    )
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    fixtures = str(ROOT / "tests" / "fixtures")
    r = subprocess.run(
        [sys.executable, "-c", code, fixtures], env=env, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr[-500:]


def test_every_text_file_in_the_package_and_the_scripts_names_its_encoding():
    missing = []
    for path in sorted(
        [*(ROOT / "src" / "ragbench").glob("*.py"), *(ROOT / "scripts").glob("*.py")]
    ):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = ast.unparse(node.func)
            if func.split(".")[-1] not in ("read_text", "write_text", "open"):
                continue
            strings = [
                a.value
                for a in [*node.args, *(k.value for k in node.keywords)]
                if isinstance(a, ast.Constant) and isinstance(a.value, str)
            ]
            binary = func == "tarfile.open" or any(s in ("rb", "wb", "ab") for s in strings)
            if not binary and not any(k.arg == "encoding" for k in node.keywords):
                missing.append(f"{path.name}:{node.lineno}")
    assert missing == []


def test_the_embedded_postgres_is_only_required_where_it_has_wheels():
    deps = PYPROJECT["project"]["dependencies"]
    req = next(Requirement(d) for d in deps if d.startswith("pgserver"))

    def wanted(system, machine):
        env = {"sys_platform": system, "platform_machine": machine}
        return req.marker is None or req.marker.evaluate(env)

    assert wanted("linux", "x86_64") and wanted("darwin", "arm64") and wanted("win32", "AMD64")
    assert not wanted("linux", "aarch64")


def test_without_the_embedded_postgres_the_error_asks_for_database_url(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "_server", None)
    monkeypatch.setitem(sys.modules, "pgserver", None)  # makes `import pgserver` fail
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        db.embedded_url(tmp_path)


def test_the_embedded_postgres_stops_when_the_process_exits(tmp_path):
    pgserver = pytest.importorskip("pgserver")
    code = "import sys; from ragbench import db; db.embedded_url(sys.argv[1])"
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
    left_running = (tmp_path / "pgdata" / "postmaster.pid").exists()
    if left_running:
        pgserver.get_server(tmp_path / "pgdata").cleanup()
    assert not left_running


@pytest.mark.skipif(sys.platform == "win32", reason="runs a bash script with a POSIX PATH")
def test_install_tools_stops_on_anything_but_linux(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "uname").write_text('#!/bin/sh\n[ "$1" = -m ] && echo arm64 || echo Darwin\n')
    (fake / "curl").write_text('#!/bin/sh\necho "$@" >> "$CURL_LOG"\nexit 1\n')
    for f in fake.iterdir():
        f.chmod(0o755)
    env = {
        "PATH": f"{fake}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "CURL_LOG": str(tmp_path / "curl.log"),
    }
    script = str(ROOT / "scripts" / "install-tools.sh")
    r = subprocess.run(["bash", script], env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "Linux" in r.stderr, r.stderr
    assert not (tmp_path / "curl.log").exists() and not (tmp_path / ".local").exists()


def test_the_package_and_the_api_report_the_released_version():
    version = PYPROJECT["project"]["version"]
    assert ragbench.__version__ == version
    assert create_app(None, StubLLM()).version == version
