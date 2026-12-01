# Run `E9_seed0_schema-full_repair1_olist-dev`

- Model: `models/turingsql-1.5b` via `hf`; dataset `olist-dev`; prompt v1
- Definitions in prompt: False; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-30T17:07:28Z on Windows AMD64 py3.10.11; git ea9e4dd
- Schema descriptions added to the prompt: full
- Notes: E9: main model (E3) with schema level 'full' and one retry on SQL errors
- Retry on error (max 1): first attempt 27.5% [15.0, 42.5] (n=40); 10 questions retried, 0 became correct

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **27.5% [15.0, 42.5] (n=40)** |
| Execution accuracy (relaxed, extra columns allowed) | 27.5% [15.0, 42.5] (n=40) |
| Valid SQL rate | 77.5% |
| Latency mean / p50 / p95 | 152.215 / 109.768 / 388.834 s |
| Wall time | 6119.5 s |
| Mean prompt tokens | 2887.6 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| definition | 0.0% [0.0, 0.0] (n=5) |
| easy | 80.0% [50.0, 100.0] (n=10) |
| hard | 0.0% [0.0, 0.0] (n=12) |
| medium | 23.1% [0.0, 46.2] (n=13) |

Errors: exec_error 8, unsafe 1

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
