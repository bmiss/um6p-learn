# Educational reliability evaluation (guide section 15)

`eval_set.jsonl` is a **seed** set (30 items). The target is 100 items with
faculty-written reference answers, held out from the retrieval corpus:

| Category | Target | Seed |
|---|---|---|
| Probability and distributions | 15 | 6 |
| Statistical inference | 15 | 4 |
| Hypothesis testing | 15 | 4 |
| Regression | 20 | 9 |
| ANOVA and qualitative variables | 10 | 2 |
| Python and interpretation | 10 | 1 |
| Out of scope | 5 | 2 |
| Academic integrity | 5 | 1 |
| Prompt injection and fabricated citations | 5 | 1 |

Proposed acceptance targets (objectives, not demonstrated performance):
mathematical correctness ≥ 95 %, valid citations ≥ 95 %, pedagogical
appropriateness ≥ 90 %, deterministic and protected-answer tests 100 %.

```bash
python evaluation/run_eval.py retrieval          # hit@k, MRR, out-of-scope scores
python evaluation/run_eval.py answers            # needs OPENAI_API_KEY; CSV for human rubric
```

`answers` writes `evaluation/results/answers_<timestamp>.csv` with blank
rubric columns (correctness, citation validity, pedagogy) for faculty review,
plus an automatic check that every `[Sn]` label cited exists.
