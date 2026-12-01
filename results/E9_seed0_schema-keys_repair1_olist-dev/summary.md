# Run `E9_seed0_schema-keys_repair1_olist-dev`

- Model: `models/turingsql-1.5b` via `hf`; dataset `olist-dev`; prompt v1
- Definitions in prompt: False; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-30T15:24:54Z on Windows AMD64 py3.10.11; git ea9e4dd
- Schema descriptions added to the prompt: keys
- Notes: E9: main model (E3) with schema level 'keys' and one retry on SQL errors
- Retry on error (max 1): first attempt 27.5% [15.0, 42.5] (n=40); 11 questions retried, 0 became correct

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **27.5% [15.0, 42.5] (n=40)** |
| Execution accuracy (relaxed, extra columns allowed) | 27.5% [15.0, 42.5] (n=40) |
| Valid SQL rate | 72.5% |
| Latency mean / p50 / p95 | 98.801 / 75.232 / 235.726 s |
| Wall time | 3984.5 s |
| Mean prompt tokens | 1823.6 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| definition | 0.0% [0.0, 0.0] (n=5) |
| easy | 90.0% [70.0, 100.0] (n=10) |
| hard | 0.0% [0.0, 0.0] (n=12) |
| medium | 15.4% [0.0, 38.5] (n=13) |

Errors: exec_error 10, too_many_rows 1

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
