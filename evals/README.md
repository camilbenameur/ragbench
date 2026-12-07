# Evaluation questions

- `dev.jsonl`: 10 questions (`author="draft-dev"`, `split="dev"`) used to debug the pipeline. They are never used for a published figure, and every report that includes them is stamped "NOT PUBLISHABLE".
- `questions.jsonl`: the test set, 60 questions (`author="llm-drafted"`, `split="test"`).
  - 45 answerable, each written from a target article drawn at random with a fixed seed (`targets.json`, from `scripts/sample_targets.py`): 26 legislative articles of the Code du travail, 6 regulatory ones, 13 Syntec articles. Styles: plain paraphrase (19), short scenario (17), cited article number (9). A target that cannot carry a self-contained question (amendment wording, deposit formality, preamble) is replaced by the next draw of its stratum; the 5 replacements are listed in the notes.
  - 15 unanswerable: figures the texts do not state (SMIC amount, social-security ceiling), rules of other collective agreements, out-of-domain questions, references that do not exist.
  - Drafted by an LLM that saw only the target article, then checked by a second LLM pass and by script: the quoted answer appears verbatim in the article, paraphrases share at most half of their content words with it, and other articles that answer equally were added by plain text search. The retrievers under test were never used to write or check a question. Not reviewed by a lawyer.
- `recorded/dev-stub.jsonl`: retrieved passages and raw outputs of the offline stub model on the dev set, replayed in CI with `ragbench answer-eval --recorded`. It exercises the gate, the citation checker and the metric code, not a model.
- `results/`: dated reports written by `ragbench eval` and `ragbench answer-eval` (not tracked).

Format: one JSON object per line with `id`, `question`, `expected_ids` (article ids, `LEGIARTI...` or `KALIARTI...`; empty when `answerable` is false), `answerable`, `author`, `split`, `notes`. `ragbench questions check` validates a file against the corpus.
