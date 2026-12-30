"""Draw the target articles of the test set: a seeded, stratified random sample of the corpus.

Each answerable test question is written from one target article drawn here. A target that cannot carry a
self-contained question (a bare cross-reference, a transitional clause) is replaced by the next reserve of its
stratum, and the replacement is recorded in the question's notes.

evals/targets.json was drawn from the articles as parsed by version 0.1.0: the current parser gives another
sample, so do not write it over that file. To check the file, in a separate clone at the tag `v0.1.0`, after
`ragbench fetch` and `ragbench parse`:

    uv run python scripts/sample_targets.py | diff - evals/targets.json
"""

import json
import random
import sys
from pathlib import Path

SEED = 20261207
STRATA = {  # stratum: (how many targets, predicate on an article)
    "code-L": (26, lambda a: a["source"] == "code-du-travail" and a["num"].startswith("L")),
    "code-R-D": (6, lambda a: a["source"] == "code-du-travail" and a["num"][:1] in ("R", "D")),
    "syntec": (13, lambda a: a["source"] == "syntec"),
}
RESERVES = 3  # spare articles per target
STYLES = {
    "code-L": ["paraphrase", "scenario", "paraphrase", "scenario", "citation"],
    "code-R-D": ["paraphrase", "scenario", "citation"],
    "syntec": ["paraphrase", "scenario", "paraphrase", "citation", "scenario"],
}


def main(path: str = "data/processed/articles.jsonl") -> None:
    articles = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    usable = [a for a in articles if 250 <= len(a["text"]) <= 3500]
    rng = random.Random(SEED)
    out = []
    for name, (n, pred) in STRATA.items():
        pool = sorted((a for a in usable if pred(a)), key=lambda a: a["id"])
        drawn = rng.sample(pool, n * (1 + RESERVES))
        for i in range(n):
            pick = drawn[i * (1 + RESERVES) : (i + 1) * (1 + RESERVES)]
            out.append(
                {
                    "slot": f"{name}-{i + 1:02d}",
                    "stratum": name,
                    "style": STYLES[name][i % len(STYLES[name])],
                    "candidates": [a["id"] for a in pick],
                }
            )
    json.dump(
        {"seed": SEED, "pool_filter": "250 <= len(text) <= 3500", "targets": out},
        sys.stdout,
        indent=1,
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
