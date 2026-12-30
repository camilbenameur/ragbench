# Evaluation questions

- `dev.jsonl`: 45 questions (`author="draft-dev"`, `split="dev"`). They are never used for a published figure, and every report that includes them is stamped "NOT PUBLISHABLE".
  - `dev001` to `dev010`: written to debug the pipeline; 8 answerable, 2 unanswerable. `dev010` asks the same thing (the meal allowance of the building-trade agreement) as `test-unans-08` of the test set. The evidence gate (0.87) was read off these ten, so the correct refusal of `test-unans-08` is not independent of it. The overlap test compares expected articles, which unanswerable questions do not have.
  - `dev011` to `dev045`: 7 of each of five kinds, given at the start of `notes`: single-fact lookup, multi-passage synthesis, unanswerable, version or option, worded unlike the source. Drafted by an LLM from the corpus and checked against the article texts in separate LLM passes; rejected drafts were dropped and proposed rewordings applied, a few of which were not checked again. The 7 of each kind were drawn with a fixed seed from the drafts that were left. None of this is scripted or stored in this repository. Not reviewed by a lawyer.
  - As for the test set, no expected article is shared between the two splits (`tests/test_published.py`), and one draft that shared one was left out. Expected ids are the articles that state the answer, plus some restatements of them: an article that only gives context is not listed, and some restatements named in `notes` are not listed either. Recall divides by the number of expected ids.
- `questions.jsonl`: the test set, 60 questions (`author="llm-drafted"`, `split="test"`).
  - 45 answerable, each written from a target article drawn at random with a fixed seed (`targets.json`, from `scripts/sample_targets.py`, run on the articles as parsed by version 0.1.0: the tag `v0.1.0` reproduces the file, and the current parser gives another sample): 26 legislative articles of the Code du travail, 6 regulatory ones, 13 Syntec articles. Styles: plain paraphrase (19), short scenario (17), cited article number (9). A target that cannot carry a self-contained question (amendment wording, deposit formality, preamble) is replaced by the next draw of its stratum; the 6 replacements are listed in the notes.
  - 15 unanswerable: figures the texts do not state (SMIC amount, social-security ceiling), rules of other collective agreements, out-of-domain questions, references that do not exist.
  - Drafted by an LLM that saw only the target article. The author reports that each question was then read by a second LLM pass, that the quoted answer was checked against the article text, and that paraphrases were kept from copying the article's wording. None of this is scripted or stored in this repository, so it cannot be re-run from it: `ragbench questions check` validates the format, the ids against the corpus and the dev/test rule, and nothing more. Not reviewed by a lawyer.
  - Articles that answer equally well were added to `expected_ids` for 8 of the 45 answerable questions (all Syntec: `test-syntec-01`, `02`, `03`, `05`, `07`, `08`, `11`, `13`). How each extra id was found is not recorded. The tool offered for looking articles up, `ragbench questions search`, runs the lexical retriever that the evaluation scores, so the lexical mode may be slightly favoured on those 8 questions (the tool offers no vector or hybrid search). Over the 45 questions, lexical still scores lowest; on these 8 alone it does not on every measure.
- `recorded/dev-stub.jsonl`: retrieved passages and raw outputs of the offline stub model on `dev001` to `dev010`, replayed in CI with `ragbench answer-eval --recorded`. It exercises the gate, the citation checker and the metric code, not a model.
- `results/`: dated reports written by `ragbench eval` and `ragbench answer-eval`. Tracked: the published `*-test` reports (each as `.json` and `.md`: the current retrieval report and the first one, of 2026-12-07, the first scoring of the answer run and its re-scoring with the current citation checker) and one development run, `2026-12-24-193000-dev` (see below) with a copy of the questions it was scored on (`-dev-questions.jsonl`); everything else in this folder is ignored (see `.gitignore`).
- `runs/`: working files of a run (retrieved contexts, raw answer files); ignored. The committed copy of the answer run is `recorded/test-gpt-oss-20b.jsonl`, which the current answers report (2026-12-24) names as its `source`. The first answers report (2026-12-07) still names the original path `evals/runs/test-gpt-oss-20b-answers.jsonl`, which is not in the repository.

Format: one JSON object per line with `id`, `question`, `expected_ids` (article ids, `LEGIARTI...` or `KALIARTI...`; empty when `answerable` is false), `answerable`, `author`, `split`, `notes`. `ragbench questions check` validates a file against the corpus.

## The retrieval runs of 2026-12-24

Both were made at commit `769cbdf` on the same index (14,657 passages, embedded PostgreSQL 16.2), each by one run of `ragbench eval` with every retrieval setting at its default (RRF k, candidate count, BM25 k1 and b, rerank depth), and neither was repeated. The modes and settings were fixed before the first result was seen:

```bash
MODES=lexical,vector,hybrid,bm25,hybrid-bm25,lexical-rerank,vector-rerank,hybrid-rerank,bm25-rerank,hybrid-bm25-rerank
ragbench eval --questions evals/questions.jsonl --split test --tag test --threads 2 --modes $MODES
ragbench eval --questions evals/dev.jsonl --split dev --tag dev --threads 2 --modes $MODES
```

- `results/2026-12-24-184129-test.*`: the test set, published in the main README.
- `results/2026-12-24-193000-dev.*`: the 36 answerable dev questions. It is stamped "NOT PUBLISHABLE": it says which way to look, not how good a mode is, and the main README quotes no figure from it. `2026-12-24-193000-dev-questions.jsonl` is the copy of the questions it was scored on, so `dev.jsonl` can be corrected later without running the modes again. It replaces a run of 2026-12-23 made on an older corpus.

**The latency columns are only good for an order of magnitude** (the reranker against the rest): the machine was shared, and they mostly measure its load.

## The gpt-oss-20b answer run

`recorded/test-gpt-oss-20b.jsonl` holds, per question, the retrieved passages, the evidence score and the raw model output of the run reported in the README (hybrid retrieval, gate at 0.87, 5 passages). `ragbench answer-eval --recorded evals/recorded/test-gpt-oss-20b.jsonl` re-scores it with no model and no database, and `tests/test_published.py` checks the result against the README and the committed report.

What the repository does not hold: the GGUF file and its hash, the llama.cpp build, the server flags, the exact command line. The run is described as llama.cpp with MXFP4 weights on a 4-core ARM CPU at reasoning effort low (`--extra-body '{"chat_template_kwargs": {"reasoning_effort": "low"}}'`); the committed files record only the model name `openai-compat:gpt-oss-20b`. A fresh run on a CPU server would not be bit-identical. Runs made from this version on store their generation settings (server URL, model, extra body, gate, passage count; never a key) and their retrieval settings (mode, candidates, RRF k, BM25 or rerank settings when the mode uses them, and what the index was built from) with each record and in the report.
