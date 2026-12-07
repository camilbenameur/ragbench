# Generation evaluation, 2026-12-07T20:27:21+01:00

- LLM: openai-compat:gpt-oss-20b; evidence gate: best cosine >= 0.87
- questions: 60 (45 answerable, 15 unanswerable); estimated cost 0.0 USD (73181 tokens in, 8529 out)
- intervals: Wilson 95%

| measure | value |
|---|---|
| answerable: answered with checked citations | 28/45 = 0.622 [0.476, 0.749] |
| answerable: answered and cites an expected article | 24/45 = 0.533 [0.391, 0.671] |
| answerable: refused (false refusal) | 8/45 = 0.178 [0.093, 0.313] |
| answerable: answer withheld by the citation checker | 9/45 = 0.200 [0.109, 0.338] |
| unanswerable: refused (correct refusal) | 15/15 = 1.000 [0.796, 1.000] |
| unanswerable: answered anyway | 0/15 = 0.000 [0.000, 0.204] |

Status counts: answered=28, refused_no_evidence=13, refused_by_model=10, citation_check_failed=9, malformed_output=0

Citation checking verifies provenance (cited ids and quotes come from the retrieved passages). It does not verify that the quote supports the claim.
