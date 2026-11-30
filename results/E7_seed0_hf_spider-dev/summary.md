# Run `E7_seed0_hf_spider-dev`

- Model: `/kaggle/working/turingsql-1.5b-e7` via `hf`; dataset `spider-dev`; prompt v1
- Definitions in prompt: False; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-25T13:40:17Z on Linux x86_64 py3.13.16; git None

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **73.6% [69.8, 77.4] (n=500)** |
| Execution accuracy (relaxed, extra columns allowed) | 73.8% [70.0, 77.6] (n=500) |
| Valid SQL rate | 88.0% |
| Latency mean / p50 / p95 | 1.084 / 0.827 / 2.416 s |
| Wall time | 546.6 s |
| Mean prompt tokens | 498.8 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| all | 73.6% [69.8, 77.4] (n=500) |

Errors: exec_error 60

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
