# Run `E3_seed0_hf_olist-test`

- Model: `models/turingsql-1.5b` via `hf`; dataset `olist-test`; prompt v1
- Definitions in prompt: False; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-25T16:07:44Z on Windows AMD64 py3.10.11; git 4fc0968

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **38.8% [27.5, 48.8] (n=80)** |
| Execution accuracy (relaxed, extra columns allowed) | 38.8% [27.5, 48.8] (n=80) |
| Valid SQL rate | 71.2% |
| Latency mean / p50 / p95 | 58.002 / 58.565 / 86.45 s |
| Wall time | 4664.3 s |
| Mean prompt tokens | 1716.6 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| definition | 0.0% [0.0, 0.0] (n=10) |
| easy | 80.0% [60.0, 95.0] (n=20) |
| hard | 13.0% [0.0, 30.4] (n=23) |
| medium | 44.4% [25.9, 63.0] (n=27) |

Errors: exec_error 21, too_many_rows 2

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
