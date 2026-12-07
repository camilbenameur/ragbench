# Evaluation questions

- `dev.jsonl`: 10 questions (`author="draft-dev"`, `split="dev"`) used to debug the pipeline. They are never used for a published figure, and every report that includes them is stamped "NOT PUBLISHABLE".
- `questions.jsonl` (not in the repository yet): the real set, written by hand with `ragbench questions search | show | add` (`author="human"`, `split="test"`).
- `recorded/dev-stub.jsonl`: retrieved passages and raw outputs of the offline stub model on the dev set, replayed in CI with `ragbench answer-eval --recorded`. It exercises the gate, the citation checker and the metric code, not a model.
- `results/`: dated reports written by `ragbench eval` and `ragbench answer-eval` (not tracked).

Format: one JSON object per line with `id`, `question`, `expected_ids` (article ids, `LEGIARTI...` or `KALIARTI...`; empty when `answerable` is false), `answerable`, `author`, `split`, `notes`. `ragbench questions check` validates a file against the corpus.
