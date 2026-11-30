# Run `E7_seed0_hf_olist-test`

- Model: `models/turingsql-1.5b-e7` via `hf`; dataset `olist-test`; prompt v1
- Definitions in prompt: False; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-25T19:56:27Z on Windows AMD64 py3.10.11; git 4fc0968

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **33.8% [23.8, 43.8] (n=80)** |
| Execution accuracy (relaxed, extra columns allowed) | 35.0% [25.0, 45.0] (n=80) |
| Valid SQL rate | 71.2% |
| Latency mean / p50 / p95 | 53.422 / 51.995 / 68.864 s |
| Wall time | 4289.1 s |
| Mean prompt tokens | 1716.6 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| definition | 20.0% [0.0, 50.0] (n=10) |
| easy | 85.0% [65.0, 100.0] (n=20) |
| hard | 4.3% [0.0, 13.0] (n=23) |
| medium | 25.9% [11.1, 44.4] (n=27) |

Errors: too_many_rows 1, exec_error 22

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
