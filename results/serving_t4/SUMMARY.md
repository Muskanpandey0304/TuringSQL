| run | concurrency | requests ok | TTFT p50 s | TTFT p90 s | output tok/s | requests/s |
|---|---|---|---|---|---|---|
| hf-40prompts-c1 | 1 | 40/40 | 0.143 | 0.692 | 23.8 | 0.67 |
| default-c1 | 1 | 200/200 | 0.029 | 0.037 | 59.6 | 1.65 |
| default-c16 | 16 | 200/200 | 0.056 | 0.085 | 532.2 | 14.78 |
| default-c4 | 4 | 200/200 | 0.049 | 0.077 | 189.3 | 5.25 |
| ngram-c1 | 1 | 200/200 | 0.029 | 0.035 | 63.5 | 1.76 |
| ngram-c16 | 16 | 200/200 | 0.056 | 0.089 | 540.6 | 15.01 |
| ngram-c4 | 4 | 200/200 | 0.058 | 0.064 | 183.7 | 5.10 |
| noprefix-c1 | 1 | 200/200 | 0.071 | 0.281 | 51.0 | 1.42 |
| noprefix-c16 | 16 | 200/200 | 0.274 | 0.637 | 217.6 | 6.04 |
| noprefix-c4 | 4 | 200/200 | 0.091 | 0.305 | 132.5 | 3.67 |
| ts-40prompts-c1 | 1 | 40/40 | 0.034 | 0.084 | 56.6 | 1.59 |

Correctness: 80/80 identical outputs, 80/80 same execution result.

Failed steps: none
