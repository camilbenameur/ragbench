"""The Docker files cannot be run in the development environment: check their structure only."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent


def test_compose_wires_the_api_to_a_pgvector_database():
    c = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert c["services"]["db"]["image"].startswith("pgvector/pgvector:")
    api = c["services"]["api"]
    assert api["depends_on"]["db"]["condition"] == "service_healthy"
    assert "@db:5432/" in api["environment"]["DATABASE_URL"]
    assert api["ports"] == ["127.0.0.1:8000:8000"]  # not exposed beyond localhost


def test_dockerfile_installs_locked_dependencies_and_serves():
    text = (ROOT / "Dockerfile").read_text()
    assert "uv sync --frozen" in text and 'CMD ["ragbench", "serve"' in text
    # `serve --provider openai-compat` needs httpx, which only the llm extra brings
    sync = next(line for line in text.splitlines() if "uv sync" in line)
    assert "--extra llm" in sync
    assert "API_KEY" not in text  # no secret baked in the image


def test_ci_has_a_pgvector_service_and_the_recorded_replay():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    job = wf["jobs"]["test"]
    assert job["services"]["postgres"]["image"].startswith("pgvector/pgvector:")
    # the tests wipe `passages`: CI must hand them TEST_DATABASE_URL, never DATABASE_URL
    assert "TEST_DATABASE_URL" in job["env"] and "DATABASE_URL" not in job["env"]
    runs = " ".join(s.get("run", "") for s in job["steps"])
    assert "pytest" in runs and "--recorded" in runs and "ruff check" in runs


def test_vm_python_dependencies_come_from_the_locked_hashed_requirements():
    script = (ROOT / "deploy" / "vm" / "provision.sh").read_text()
    flat = " ".join(script.replace("\\\n", " ").split())
    assert '--require-hashes -r "$(dirname "$0")/requirements.txt"' in flat
    installs = [
        ln for ln in script.replace("\\\n", " ").splitlines() if re.search(r"pip\"? install", ln)
    ]
    assert installs and all("-r " in ln and ">=" not in ln for ln in installs)
    reqs = (ROOT / "deploy" / "vm" / "requirements.txt").read_text()
    names = [line.split("==")[0] for line in reqs.splitlines() if "==" in line]
    assert {"boto3", "fastapi", "uvicorn", "psycopg", "pgvector", "numpy"} <= set(names)
    assert "pgserver" not in names  # the VM uses its own PostgreSQL, not the embedded one
    assert all(f"{n}==" in reqs for n in names)
    assert reqs.count("--hash=sha256:") >= len(names)
    lock = (ROOT / "uv.lock").read_text()
    for line in reqs.splitlines():
        if "==" in line and not line.startswith(" "):
            name, version = line.split(" ")[0].split("==")
            assert f'name = "{name}"\nversion = "{version}"' in lock, name


def test_dockerfile_installs_the_client_of_the_provider_mode():
    lines = (ROOT / "Dockerfile").read_text().splitlines()
    sync = next(ln for ln in lines if "uv sync" in ln)
    assert "--extra llm" in sync


def test_requires_python_matches_the_wheels_of_pgserver():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    pgserver = next(p for p in lock["package"] if p["name"] == "pgserver")
    assert "sdist" not in pgserver
    assert {w["url"].rsplit("-", 3)[1] for w in pgserver["wheels"]} == {"cp312"}
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == ">=3.12,<3.13"
    assert "3.12 or newer" not in (ROOT / "README.md").read_text()
