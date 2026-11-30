# Run `E7_seed0_hf_bird-dev`

- Model: `/kaggle/working/turingsql-1.5b-e7` via `hf`; dataset `bird-dev`; prompt v1
- Definitions in prompt: False; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-25T13:59:26Z on Linux x86_64 py3.13.16; git None

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **22.4% [18.8, 26.0] (n=500)** |
| Execution accuracy (relaxed, extra columns allowed) | 23.0% [19.4, 26.6] (n=500) |
| Valid SQL rate | 70.2% |
| Latency mean / p50 / p95 | 2.043 / 1.998 / 3.617 s |
| Wall time | 1034.2 s |
| Mean prompt tokens | 1299.9 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| all | 22.4% [18.8, 26.0] (n=500) |

Errors: unsafe 13, exec_error 135, too_many_rows 1

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
