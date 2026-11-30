# Run `E7_seed0_glossary_hf_olist-dev`

- Model: `/kaggle/working/turingsql-1.5b-e7` via `hf`; dataset `olist-dev`; prompt v1
- Definitions in prompt: True; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-25T14:01:22Z on Linux x86_64 py3.13.16; git None

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **37.5% [22.5, 52.5] (n=40)** |
| Execution accuracy (relaxed, extra columns allowed) | 37.5% [22.5, 52.5] (n=40) |
| Valid SQL rate | 75.0% |
| Latency mean / p50 / p95 | 2.121 / 1.863 / 4.272 s |
| Wall time | 97.0 s |
| Mean prompt tokens | 1752.1 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| definition | 0.0% [0.0, 0.0] (n=5) |
| easy | 80.0% [50.0, 100.0] (n=10) |
| hard | 0.0% [0.0, 0.0] (n=12) |
| medium | 53.8% [30.8, 76.9] (n=13) |

Errors: exec_error 9, timeout 1

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
