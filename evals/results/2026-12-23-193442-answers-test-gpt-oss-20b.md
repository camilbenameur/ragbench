# Generation evaluation, 2026-12-23T19:34:42+01:00

- LLM: openai-compat:gpt-oss-20b; evidence gate: best cosine >= 0.87; code commit: the commit that adds this report
- source: recorded: evals/recorded/test-gpt-oss-20b.jsonl, re-scored with no model call after the citation checker treated all hyphens and dashes as '-'
- generation settings: not recorded
- questions: 60 (45 answerable, 15 unanswerable); estimated cost 0.0 USD (73181 tokens in, 8529 out)
- intervals: Wilson 95%

| measure | value |
|---|---|
| answerable: answered with checked citations | 29/45 = 0.644 [0.498, 0.768] |
| answerable: answered and cites an expected article | 25/45 = 0.556 [0.412, 0.691] |
| answerable: refused (false refusal) | 8/45 = 0.178 [0.093, 0.313] |
| answerable: answer withheld by the citation checker | 8/45 = 0.178 [0.093, 0.313] |
| unanswerable: refused (correct refusal) | 15/15 = 1.000 [0.796, 1.000] |
| unanswerable: answered anyway | 0/15 = 0.000 [0.000, 0.204] |

Status counts: answered=29, refused_no_evidence=13, refused_by_model=10, citation_check_failed=8, malformed_output=0

Citation checking verifies provenance (cited ids and quotes come from the retrieved passages). It does not verify that the quote supports the claim.
