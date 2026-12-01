# Run `E9_seed0_schema-types_repair1_olist-dev`

- Model: `models/turingsql-1.5b` via `hf`; dataset `olist-dev`; prompt v1
- Definitions in prompt: False; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-30T14:17:57Z on Windows AMD64 py3.10.11; git ea9e4dd
- Schema descriptions added to the prompt: types
- Notes: E9: main model (E3) with schema level 'types' and one retry on SQL errors
- Retry on error (max 1): first attempt 25.0% [12.5, 40.0] (n=40); 10 questions retried, 0 became correct

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **25.0% [12.5, 40.0] (n=40)** |
| Execution accuracy (relaxed, extra columns allowed) | 25.0% [12.5, 40.0] (n=40) |
| Valid SQL rate | 72.5% |
| Latency mean / p50 / p95 | 92.767 / 64.999 / 228.749 s |
| Wall time | 3758.9 s |
| Mean prompt tokens | 1716.6 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| definition | 0.0% [0.0, 0.0] (n=5) |
| easy | 80.0% [50.0, 100.0] (n=10) |
| hard | 0.0% [0.0, 0.0] (n=12) |
| medium | 15.4% [0.0, 38.5] (n=13) |

Errors: exec_error 9, too_many_rows 1, timeout 1

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
