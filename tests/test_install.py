"""What a first run depends on: the interpreter, the platform, the version and the scripts."""

import ast
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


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


def test_every_text_file_in_the_package_names_its_encoding():
    missing = []
    for path in sorted((ROOT / "src" / "ragbench").glob("*.py")):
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
