import json

import pytest
from psycopg.conninfo import make_conninfo

from pgtest import open_test_db, refuse_foreign_passages
from ragbench import cli, db
from ragbench.embed import HashEmbedder

PASSAGES = [
    (
        "A1",
        "L. 3121-27",
        "La durée légale de travail effectif des salariés est fixée à trente-cinq heures par semaine civile.",
    ),
    (
        "A2",
        "L. 3141-3",
        "Le salarié qui justifie avoir travaillé chez le même employeur pendant un temps équivalent à un minimum de dix jours de travail effectif a droit à un congé de deux jours et demi ouvrables par mois de travail.",
    ),
    (
        "A3",
        "L. 1234-1",
        "Lorsque le licenciement n'est pas motivé par une faute grave, le salarié a droit à un préavis dont la durée dépend de son ancienneté.",
    ),
    (
        "A4",
        "Article 3",
        "Les ingénieurs et cadres positionnés à la position 2.1 ont un coefficient de 120.",
    ),
    (
        "A5",
        "L. 4121-1",
        "L'employeur prend les mesures nécessaires pour assurer la sécurité et protéger la santé physique et mentale des travailleurs.",
    ),
]


def make_passages():
    out = []
    for aid, num, text in PASSAGES:
        out.append(
            {
                "passage_id": f"{aid}#0", "article_id": aid, "cid": aid + "c",
                "source": "syntec" if aid == "A4" else "code-du-travail",
                "num": num.replace(" ", ""), "display_num": num,
                "path": ["Livre", "Titre"], "text": text, "embed_text": f"{num} {text}",
                "part": 0, "n_parts": 1, "url": "https://example.test/" + aid,
            }
        )  # fmt: skip
    return out


@pytest.fixture
def passages():
    return make_passages()


@pytest.fixture(scope="session")
def indexed_conn(tmp_path_factory):
    conn = open_test_db(tmp_path_factory.mktemp("pg"))
    passages = make_passages()
    refuse_foreign_passages(conn, {p["passage_id"] for p in passages})
    emb = HashEmbedder().embed_passages([p["embed_text"] for p in passages])
    db.build_index(conn, passages, emb)
    yield conn
    conn.close()


@pytest.fixture
def fresh_db(indexed_conn):
    """URL of an empty database of its own, for tests that rebuild the index."""
    name = "ragbench_fresh"
    drop = f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"
    indexed_conn.execute(drop)
    indexed_conn.execute(f"CREATE DATABASE {name}")
    info = indexed_conn.info
    yield make_conninfo(info.dsn, dbname=name, password=info.password)
    indexed_conn.execute(drop)


@pytest.fixture
def on_test_db(indexed_conn, monkeypatch, tmp_path, passages):
    """`ragbench ...` through `cli.main`, against the test database with the hash embedder.

    Returns `run(command, *options)`, a question file (one test and one dev question) and the
    temporary directory.
    """
    monkeypatch.setattr(db, "connect", lambda *_a, **_k: indexed_conn)
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "passages.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in passages)
    )
    questions = tmp_path / "q.jsonl"
    text = "durée légale du travail effectif"
    base = {"answerable": True, "expected_ids": ["A1"], "author": "llm-drafted", "notes": ""}
    questions.write_text(
        "".join(
            json.dumps({"id": qid, "question": text, "split": split, **base}) + "\n"
            for qid, split in (("t1", "test"), ("d1", "dev"))
        )
    )

    def run(command, *options):
        argv = ["--data", str(tmp_path), command, "--fake-embedder", *map(str, options)]
        return cli.main(argv)

    return run, questions, tmp_path
