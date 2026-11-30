# Run `E0_qwen15b_hf_olist-test`

- Model: `models/Qwen2.5-Coder-1.5B-Instruct` via `hf`; dataset `olist-test`; prompt v1
- Definitions in prompt: False; few-shot examples: 0; sample rows: 2; concurrency 1; max_tokens 256
- Created 2026-11-30T07:13:50Z on Windows AMD64 py3.10.11; git 4866365

| Metric | Value |
|---|---|
| **Execution accuracy (strict)** | **31.2% [21.2, 41.2] (n=80)** |
| Execution accuracy (relaxed, extra columns allowed) | 31.2% [21.2, 41.2] (n=80) |
| Valid SQL rate | 50.0% |
| Latency mean / p50 / p95 | 65.969 / 64.098 / 108.636 s |
| Wall time | 5300.3 s |
| Mean prompt tokens | 1716.6 |
| Share of prompt tokens served from prefix cache | None |

| Level | EX strict, 95% CI |
|---|---|
| definition | 0.0% [0.0, 0.0] (n=10) |
| easy | 80.0% [60.0, 95.0] (n=20) |
| hard | 13.0% [0.0, 26.1] (n=23) |
| medium | 22.2% [7.4, 37.0] (n=27) |

Errors: timeout 1, exec_error 38, unsafe 1

95% intervals: percentile bootstrap over questions, 2,000 resamples, seed 0.
