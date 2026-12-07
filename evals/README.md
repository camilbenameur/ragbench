# Evaluation questions

- `dev.jsonl`: 10 questions written by the tooling author (`author="draft-dev"`, `split="dev"`). They exist
  to exercise the pipeline and to debug retrieval. They are **never** used for a published figure, and
  every report that includes them is stamped "NOT PUBLISHABLE".
- `questions.jsonl` (not in the repository yet): the real set, to be written by hand with
  `ragbench questions search | show | add` (`author="human"`, `split="test"`).
- `results/`: dated JSON and Markdown reports from `ragbench eval`.

Format: one JSON object per line with `id`, `question`, `expected_ids` (article ids,
`LEGIARTI...` or `KALIARTI...`; empty when `answerable` is false), `answerable`, `author`, `split`,
`notes`. `ragbench questions check` validates a file against the corpus.

- `recorded/dev-stub.jsonl`: retrieved passages and raw outputs of the stub LLM on the dev set, for
  `ragbench answer-eval --recorded` (used by CI). Open-licence texts from the corpus; not a model result.
