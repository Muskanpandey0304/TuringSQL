# Run `E7_seed0_hf_olist-dev`

- Model: `/kaggle/working/turingsql-1.5b-e7` via `hf`; dataset `olist-dev`; prompt v1
- Definitions in prompt: False; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-25T13:30:55Z on Linux x86_64 py3.13.16; git None

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **37.5% [22.5, 52.5] (n=40)** |
| Execution accuracy (relaxed, extra columns allowed) | 37.5% [22.5, 52.5] (n=40) |
| Valid SQL rate | 70.0% |
| Latency mean / p50 / p95 | 2.08 / 1.799 / 4.113 s |
| Wall time | 85.3 s |
| Mean prompt tokens | 1716.6 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| definition | 0.0% [0.0, 0.0] (n=5) |
| easy | 80.0% [50.0, 100.0] (n=10) |
| hard | 0.0% [0.0, 0.0] (n=12) |
| medium | 53.8% [30.8, 76.9] (n=13) |

Errors: exec_error 11, unsafe 1

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
