# TuringSQL

Fine-tune a small open model (Qwen2.5-Coder-1.5B) to turn plain-English business questions into SQL, measure it by
**running** the SQL, serve it on my own inference engine [TuringServe](https://github.com/Muskanpandey0304/turingserve), and point it at the data
warehouse from my [Olist analysis](https://github.com/Muskanpandey0304/Olist_Revenue_Leak_Analysis).

**Status: the main experiments and the serving study are done.** The E3 fine-tune (QLoRA on Spider + BIRD, Kaggle T4)
and the E7 domain-data run are trained, merged and evaluated, and run once each on the frozen Olist test set, next to
the base model. TuringServe served the merged model on a T4 and gave the same output as Hugging Face on 80 of 80
prompts. The main model's weights are on [Kaggle Models](https://www.kaggle.com/models/bhoomipandey234/turingsql-1-5b). **It is not accurate enough to trust without
checking:** on the business test set it answers fewer than 4 in 10 questions correctly.

Every accuracy number below comes from a `results/<run>/summary.md` file; the McNemar p-values come from
`scripts/compare.py`; serving numbers come from `results/serving_t4/`.

## Results

### Frozen Olist test set (80 questions, one run per model)

| Level | Questions | E0 base, zero-shot | E3 fine-tuned | E7 (E3 + Olist pairs) |
|---|---|---|---|---|
| **All** | 80 | **31.2%** [21.2, 41.2] | **38.8%** [27.5, 48.8] | **33.8%** [23.8, 43.8] |
| Easy | 20 | 80.0% | 80.0% | 85.0% |
| Medium | 27 | 22.2% | 44.4% | 25.9% |
| Hard | 23 | 13.0% | 13.0% | 4.3% |
| Definition | 10 | 0.0% | 0.0% | 20.0% |
| Valid SQL | 80 | 50.0% | 71.2% | 71.2% |

- **E3 is 7.5 points above the base model, but this is not significant:** E3 alone answered 10 questions correctly and
  the base model alone 4 (exact McNemar p = 0.18). 80 questions are too few to confirm a gap of this size.
- **Fine-tuning made more of the SQL run** (valid SQL 50.0% to 71.2%).
- **E7 is not shown to differ from E3** (p = 0.45) **or from the base model** (p = 0.82).
- All three runs: greedy decoding, fp32 on a laptop CPU. The dev and public-benchmark runs below used fp16 on a Kaggle
  T4.
- Hard and definition questions are the main weakness of all three models.

### Fine-tuning works on the public benchmarks (E3, 500-question samples of the dev sets, greedy, fp16)

| Dataset | E0 base, zero-shot | E1 base, 3-shot | **E3 fine-tuned** | E3 vs E0 (exact McNemar) |
|---|---|---|---|---|
| Spider dev | 64.4% [60.0, 68.8] | 63.2% [59.0, 67.4] | **73.0% [69.0, 77.0]** | +8.6 points, p = 0.0001 |
| BIRD dev | 18.4% [15.0, 21.8] | 16.6% [13.6, 19.8] | **24.4% [20.6, 28.0]** | +6.0 points, p = 0.0003 |
| Olist dev (40 questions) | 32.5% [17.5, 47.5] | 17.5% [7.5, 30.0] | 25.0% [12.5, 40.0] | -7.5 points, p = 0.45 (not significant) |

- Few-shot prompting does not help the base model; fine-tuning does. The share of SQL that runs rose too (Spider
  82.6% to 89.6%, BIRD 60.6% to 66.0%).
- **BIRD with its evidence hint in the prompt (E5):** 34.0% [30.0, 38.2], +9.6 points over E3 (p < 0.0001).
- **Olist dev did not improve** (E3 25.0%, E3 + glossary 22.5%, base 32.5%). With 40 questions these differences are
  within noise, so this is not evidence of harm, but it shows no transfer from Spider + BIRD to the business warehouse.
  E7 tested whether a little domain data helps.
- Merge check: 50/50 greedy outputs identical before and after merging the adapter.

### E7: does a little domain data help? (E3 adapter + 270 generated Olist pairs, dev sets)

| Dataset | E3 | **E7** | Change (exact McNemar) |
|---|---|---|---|
| Olist dev (40) | 25.0% [12.5, 40.0] | **37.5%** [22.5, 52.5] | +12.5 points, p = 0.125 (6 questions gained, 1 lost) |
| Olist dev + glossary (40) | 22.5% | **37.5%** | +15.0 points, p = 0.146 |
| Spider dev (500) | 73.0% | 73.6% | +0.6 points, p = 0.79 (unchanged) |
| BIRD dev (500) | 24.4% | 22.4% | -2.0 points, p = 0.19 (not significant; possible slight forgetting) |

- The Olist gain is a **direction, not a proven effect**: 40 questions are too few for p < 0.05. It comes entirely from
  the medium questions (15% to 54%). Hard and definition questions are still 0%, so 270 pairs did not teach the
  business definitions or multi-step SQL. The glossary adds nothing on top of E7 (37.5% with and without).
- Validation loss was lowest after epoch 1 (step 80, 0.260) and rose to 0.290 by epoch 2, so the second epoch
  overfit the 270 pairs; the saved model is the step-80 checkpoint.
- **The dev gain did not hold up on the frozen test set** (33.8% for E7 against 38.8% for E3; medium questions fell
  from 44.4% to 25.9%). The pair families were designed after reading the dev question style, which may have made the
  dev result optimistic; chance on small samples is another possible cause. These runs cannot separate the two.

### E9: do database descriptions or a retry help? (E3, Olist dev, 40 questions, fp32 on CPU)

While reading failed queries I found that the prompt labelled **18 number columns of the Olist marts as `TEXT`** (the
tables declare no type for them), and that the tables declare no keys. Each step below adds to the one before, and
every run may retry once when the SQL fails, with the database's error message.

| Prompt schema | Correct, first attempt | Correct after retry | SQL still failing | Mean time per question |
|---|---|---|---|---|
| As before | 10 (25.0%) | 10 (25.0%) | 10 | 94 s |
| + column types from the data | 10 (25.0%) | 10 (25.0%) | 11 | 93 s |
| + primary and foreign keys | 11 (27.5%) | 11 (27.5%) | 11 | 99 s |
| + table and column descriptions | 11 (27.5%) | 11 (27.5%) | 9 | 152 s |

- **None of these made a measurable difference.** One question gained against the first row is p = 1.0 (exact
  McNemar).
- **The type fix removed a real error** (queries comparing a 0/1 flag with text went from 5 to 0) but made no extra
  question correct. The app uses it.
- **The retry fixed nothing:** 0 of 42 retries gave a correct answer, and 23 repeated the same SQL.
- All Olist results above E9 were measured with the wrong type labels. Every model saw the same labels.
- These steps were designed after reading failed dev questions, so even a gain here would have needed a new test set.

## Serving on TuringServe (Kaggle T4, fp16, Triton kernels)

**Correctness:** on 80 prompts (40 Olist dev, 40 Spider dev), TuringServe and Hugging Face produced identical output
for 80 of 80. Identical does not mean correct: it shows the engine does not change the model's answers. Olist dev
accuracy through TuringServe was 25.0%, with the same SQL on all 40 questions as the Hugging Face GPU run.

| Setup | Prompts | Concurrent requests | Time to first token, p50 | Output tokens/s | Requests/s |
|---|---|---|---|---|---|
| Hugging Face baseline | 40 | 1 | 0.143 s | 23.8 | 0.67 |
| TuringServe | 40 | 1 | 0.034 s | 56.6 | 1.59 |
| TuringServe | 200 | 1 | 0.029 s | 59.6 | 1.65 |
| TuringServe | 200 | 4 | 0.049 s | 189.3 | 5.25 |
| TuringServe | 200 | 16 | 0.056 s | 532.2 | 14.78 |
| TuringServe, prefix cache off | 200 | 1 | 0.071 s | 51.0 | 1.42 |
| TuringServe, prefix cache off | 200 | 4 | 0.091 s | 132.5 | 3.67 |
| TuringServe, prefix cache off | 200 | 16 | 0.274 s | 217.6 | 6.04 |
| TuringServe, n-gram speculation | 200 | 1 | 0.029 s | 63.5 | 1.76 |
| TuringServe, n-gram speculation | 200 | 4 | 0.058 s | 183.7 | 5.10 |
| TuringServe, n-gram speculation | 200 | 16 | 0.056 s | 540.6 | 15.01 |

- **Against Hugging Face** (same 40 prompts, one at a time): 2.4 times the output tokens per second, and a first
  token 4.2 times sooner.
- **Prefix caching** at 16 concurrent requests: 2.4 times the throughput and a first token 4.9 times sooner. With one
  request at a time the throughput gain is 17%.
- **N-gram speculation** gave no clear gain (3% slower to 6% faster). The acceptance rate was not recorded, so the
  reason is unknown.
- **Limits:** each setting was measured once; the 200 prompts share 21 database schemas, which favours prefix caching;
  vLLM, INT8, draft-model speculation and peak memory are not reported here.

### Olist dev baselines run through TuringServe (40 questions)

| Run | Model | Prompt | Execution accuracy, 95% CI | Valid SQL |
|---|---|---|---|---|
| E0 | Qwen2.5-Coder-0.5B base | zero-shot | 22.5% [10.0, 37.5] | 47.5% |
| E5-base | Qwen2.5-Coder-0.5B base | + retrieved glossary | 22.5% [10.0, 37.5] | 32.5% |
| E0 | Qwen2.5-Coder-1.5B base (the model to fine-tune) | zero-shot | 32.5% [17.5, 47.5] | 60.0% |

All runs are full tables in [results/RESULTS.md](results/RESULTS.md). The base models get 70% of easy questions and
0% of the 5 definition questions. 13 of the 1.5B model's 16 failures are invented columns, which is what
fine-tuning on Spider + BIRD targets. 1.5B vs 0.5B is not yet a significant difference (McNemar p = 0.29 on 40
questions). When TuringServe served this run,
**95% of prompt tokens came from its prefix cache**, because every question shares the same schema prefix.

## How it fits together

```
Spider + BIRD train ──► QLoRA fine-tune (Kaggle T4) ──► merge ──► TuringServe (paged KV, prefix cache)
                                                                     │  OpenAI API
Olist question ──► glossary retrieval (AdaptiveRAG stack) ──► prompt ─┘
                                                                     ▼
                                     safety check ──► read-only SQLite (Olist marts) ──► answer
```

| Reused from | What |
|---|---|
| Olist project | A tested star schema (7 mart tables), metric definitions, and published numbers that the gold answers must reproduce |
| AdaptiveRAG | BM25 + e5 + RRF + bge-reranker retrieval, the confidence-gate idea, bootstrap CIs and McNemar tests |
| TuringServe | Serving (Qwen2 loader, paged KV cache, prefix cache, continuous batching); its `rag` workload runs TuringSQL prompts unchanged |

## The Olist benchmark
- 120 questions with gold SQL on the Olist marts: 30 easy, 40 medium, 35 hard and 15 needing a business definition.
  **They were drafted with AI and reviewed by me**, so they may not match how real users would ask.
- Split 40 dev / 80 test, stratified, with the test set frozen by hash (`data/olist/FROZEN.json`).
- Every gold query is validated:
  - safe and non-empty;
  - no ties at a `LIMIT`;
  - the right ordering flag;
  - several reproduce the Olist README's published numbers (`tests/test_olist_gold.py`).
- The grader runs both queries and compares results:
  - rows match as a multiset;
  - columns may be permuted;
  - numbers tolerate rounding.
- The grader was itself tested against the benchmark: gold vs gold gives 120/120, and gold vs other questions
  gives 0 strict false matches.

## Setup (CPU, Windows or Linux)

```bash
py -3.10 -m venv .venv            # Linux/macOS: python3.10 -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e . --no-deps
git clone https://github.com/Muskanpandey0304/turingserve ../turingserve   # the serving engine
pip install -e ../turingserve --no-deps

ruff check . && mypy && pytest -q -m "not slow and not gpu"
```

## Ask Olist (demo app)

```bash
pip install -r requirements-app.txt
python data_prep/build_olist_marts.py          # needs the Olist project's database

# terminal 1: serve the fine-tuned model (CPU shown; a first answer takes about a minute)
turingserve serve --model models/turingsql-1.5b --served-model-name turingsql \
    --device cpu --kernels reference --dtype float32 --port 8011
# terminal 2
streamlit run app/streamlit_app.py
```

`models/turingsql-1.5b` is the merged model: download it from [Kaggle Models](https://www.kaggle.com/models/bhoomipandey234/turingsql-1-5b) into that folder, or build it
with notebooks 2 and 3 ([docs/KAGGLE.md](docs/KAGGLE.md)). To try the base model instead, serve it and change the model name in the sidebar. The app always shows the SQL, and runs only
read-only queries.

## Reproduce

```bash
# Data
python data_prep/build_olist_marts.py                       # frozen copy of the Olist marts + content hash
python data_prep/validate_olist_questions.py                # checks all 120 gold queries
python data_prep/prepare_public.py spider --zip data/raw/spider/spider_data.zip
python data_prep/prepare_public.py bird-dev --zip data/raw/bird/dev.zip
python data_prep/build_sft.py --sources spider-train --tokenizer models/Qwen2.5-Coder-0.5B-Instruct

# Baseline through TuringServe
turingserve serve --model models/Qwen2.5-Coder-0.5B-Instruct --served-model-name qwen-coder-0.5b \
    --device cpu --kernels reference --dtype float32 --port 8011
python scripts/evaluate.py --engine openai --model qwen-coder-0.5b --dataset olist-dev \
    --run-id E0_qwen05b_turingserve_olist-dev --concurrency 4

# Glossary experiment
python scripts/retrieve_definitions.py --split dev --k 3 --min-prob 0.1
python scripts/evaluate.py ... --definitions

# Compare two runs (exact McNemar test)
python scripts/compare.py results/<run_a> results/<run_b>
```

GPU training, merging and evaluation: [docs/KAGGLE.md](docs/KAGGLE.md).

## Documentation
- [PROJECT_PLAN.md](PROJECT_PLAN.md): goals, experiments, timeline.
- [docs/DECISIONS.md](docs/DECISIONS.md): why each choice was made.
- [docs/lab_notes.md](docs/lab_notes.md): what was run and what was learned, including failures.
- [docs/data_quality_log.md](docs/data_quality_log.md): every dropped or changed example.

## Licences
- **Code:** MIT, see [LICENSE](LICENSE).
- **Model weights (E3):** Apache-2.0, the base model's licence, on [Kaggle Models](https://www.kaggle.com/models/bhoomipandey234/turingsql-1-5b). See the
  [model card](docs/MODEL_CARD.md) for the open question about the training data's licence.
- **Spider and BIRD:** CC BY-SA 4.0. The files derived from them in `data/processed/` stay under that licence.
- **Olist data:** belongs to Olist, under the licence on its Kaggle page. The database is not in this repository.
