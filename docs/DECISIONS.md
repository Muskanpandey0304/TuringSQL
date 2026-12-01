# Decisions

Why each choice was made, logged as the project is built. Newest at the bottom.

## 2026-11-24

1. **Base model: Qwen2.5-Coder-1.5B-Instruct (0.5B for debugging).** Code-tuned, small enough for QLoRA on a free
   T4, and the Qwen2 architecture is the only one TuringServe loads. Both sizes were checked: `Qwen2ForCausalLM`,
   tied embeddings.
2. **Develop on native Windows, not WSL.** The WSL disk failed to attach (access denied). TuringServe's CPU reference
   path runs fine on Windows with Python 3.10 (Day-1 check: 3/3 greedy outputs identical to HF).
3. **Every decoding setting is passed explicitly.** Qwen's `generation_config.json` sets `repetition_penalty: 1.05`,
   which HF applies even with `do_sample=False`. Comparisons must not inherit model defaults.
4. **One prompt module (`turingsql/prompt.py`, PROMPT_VERSION v1).** Training, evaluation and serving import the
   same template, so a model is never evaluated on a different prompt than it was trained on.
5. **Schema text is built from PRAGMA info, not the stored CREATE statements.** The stored SQL varies in formatting
   between databases. A normalised form is consistent across Spider, BIRD and Olist, and a stable prefix helps the
   prefix cache.
6. **Two safety layers for executing model SQL.** A sqlglot check (exactly one read-only query, no write, DDL,
   ATTACH or PRAGMA nodes) and a read-only connection with a timeout and a row cap. Either layer alone would stop a
   write.
7. **Statistics ported from AdaptiveRAG (commit 62fb23a)**, so both projects report CIs and McNemar tests the same way.
8. **Olist benchmark database = 7 frozen mart tables** (`data/olist/olist_marts.db`). Staging tables are hidden. The
   frozen state is a **content hash** of the sorted rows (`marts_manifest.json`), not a file hash, because SQLite file
   bytes can change while the data stays the same. `tests/test_olist_gold.py` checks that it reproduces the Olist
   README numbers.
9. **Gold SQL rules:**
   - Gold SQL never rounds; the grader handles numeric precision.
   - Questions state units ("as a percentage") and what to return.
   - Medium and hard questions say "delivered orders" explicitly (`is_delivered`).
   - Only the 15 `definition` questions rely on business terms (revenue, repeat rate, late rate, AOV, active
     customer), which use the analysis-window flags (`is_revenue_order` / `is_revenue_item`) exactly as Olist's
     `metrics_definitions.md` defines them.
10. **Top-N questions are checked for ties at the cut-off.** A tie would make the gold answer depend on arbitrary row
    order. The validator re-runs the query without `LIMIT` and compares the sort keys at the boundary.
11. **Split: 40 dev / 80 test, stratified by level, fixed seed 20261124.** This is done only after the review, and the
    test file is frozen by its sha256 at the same time.
12. **Grading rules for execution accuracy (`turingsql/eval/execution.py`):**
    - Rows are compared as a multiset unless the question needs an order.
    - Columns may be permuted.
    - **Strict** (the headline score): same number of columns as the gold answer. **Relaxed** (also reported): extra
      columns are allowed.
    - Numbers match within 1e-6 relative (float noise). A predicted float with 1-4 decimals also matches the gold
      value rounded to that many decimals. A whole number never matches a non-whole value.
    - This was checked on the benchmark itself: gold vs gold = 120/120. Each gold answer against the other 119 gives
      zero strict matches and exactly two relaxed matches. Both are true supersets (H02 contains M03, M28 contains
      M05).
13. **Frozen files are hashed by parsed JSON content** (`turingsql/benchmark.py`), not file bytes, so git
    line-ending conversion between Windows and Linux CI can't break the freeze. `load_questions()` refuses to load
    an edited file.
14. **Second review of the questions (2026-11-24) changed 12 questions before the freeze.** The details are in the
    data quality log and lab notes. The main ones:
    - E30 had two valid readings (7,827 vs 6,535).
    - E16 and E25 changed their answer depending on edge cases.
    - H04 had a tie in Sergipe.
    - H20 depended on whether cancelled orders count.
    - Four questions now say their 0/1 flag format, and three exclude the one order with no payment type.
15. **Prompt schema = 2 sample rows, values cut at 24 characters, floats to 6 significant digits** (about 1,660
    tokens for Olist instead of 2,659). Decided before any model was evaluated, so PROMPT_VERSION stays v1.
16. **Training data is pre-rendered.** `build_sft.py` writes chat messages with the schema already inside, using the
    same `prompt.py` as evaluation. Training on Kaggle then needs one small JSONL file, not the databases.
17. **Validation = 5% of training databases, held out whole** (seed 20261124). Validation loss then measures
    unseen schemas, the same situation as Spider/BIRD dev.
18. **Plain transformers `Trainer` + peft, not TRL.** Completion-only masking is done explicitly in
    `tokenize_example` and unit-tested. Qwen's chat template has no `{% generation %}` markers, which TRL's
    assistant-only loss needs. The model is trained on `<|im_end|>`, so it learns to stop, but not on the newline
    after it.
19. **Examples over 2,048 tokens are dropped, never truncated.** A cut schema or a cut SQL teaches wrong things.
20. **BIRD train is processed one database at a time on Kaggle** (32 GB unzipped does not fit on the laptop). BIRD
    dev databases stay local for evaluation.
21. **Glossary gate = reranker probability >= 0.1 OR verbatim term match**, and reranking uses the plain business
    wording (lab notes, 2026-11-24 afternoon). The glossary has one entry per row of the Olist project's
    `metrics_definitions.md`, written from that file and not per question.
22. **The Olist test split is never packaged for Kaggle** (`package_for_kaggle.py` asserts it). Final test numbers
    are produced locally with `--final`.
23. **E1 few-shot = 3 examples from Spider train, chosen by BM25 on the question, at most one per database.** Each
    example shows only the CREATE TABLE lines of the tables its SQL uses, so 3 examples add about 300 tokens, not
    about 1,800. Shots come from training data only, never from the Olist questions.
24. **"Ask Olist" adds LIMIT 1000 when the model's SQL has none, and always shows the SQL.** The answer table comes
    from the same read-only, single-SELECT path as the evaluator. Example questions in the app are new wording,
    not copies of benchmark questions.
25. **TuringServe serving benchmark: no change to the TuringServe repo.** Its existing `rag` workload reads
    `{system, prompt}` JSONL from `$TS_RAG_PROMPTS`; `scripts/export_bench_prompts.py` writes TuringSQL prompts in
    that format: all 40 Olist dev prompts (shared schema, the cache-friendly case) plus 160 Spider dev prompts over
    20 schemas.
26. **E4 (schema pruning) is deprioritised**, based on measurement (lab notes, "Schema pruning"): every BIRD dev
    schema fits in 3,014 tokens, and BM25 table pruning only saves about 12% of the text at 97% recall. The code
    and the recall script stay, for databases larger than these benchmarks.

## 2026-11-25

27. **E7 pairs come from a fixed set of question families filled with database values, instead of asking a larger
    model for each pair** (a change from the plan). The families were drafted with AI and reviewed by me (corrected
    2026-12-01: this entry first called them hand-written). 85 families give 270 training and 30 validation pairs; every SQL must execute and return
    rows, pairs overlapping dev or test are dropped, and 1 in 10 is written to a review file. Known weakness: the
    families were designed after reading the dev question style.
28. **E7 continues the E3 adapter** (lr 1e-4, 2 epochs) on the Olist pairs plus 1,000 random Spider/BIRD examples,
    to limit forgetting. The best checkpoint by validation loss is kept.
29. **Final test numbers: one run per model, on the laptop CPU in fp32.** The test split never goes to Kaggle
    (decision 22). The dev runs used fp16 on a T4, so dev and test differ in hardware and precision; E3 and E7 test
    runs share the same settings.
30. **E3 stays the main model.** E7 was ahead on Olist dev and behind on test, and neither difference is significant.
    E7 is not retuned against the test set; any later model run on test must be reported as a further look at it.

## 2026-11-30

31. **Every model query has memory and result limits.** SQLite's heap is capped at 256 MB (`hard_heap_limit`, which is
    process-wide), one result may hold at most 50 MB of text and blobs, and the app never shows more than its row limit
    even if the query asks for more. A limit that covers all allocations was chosen over blocking function names, which
    is easy to get around.
32. **Serving study on the T4 (notebook 5).** The correctness gate uses 40 Olist dev and 40 Spider dev prompts, not
    the 80 Olist test prompts the plan named, because the test split never goes to Kaggle (decision 22). TuringServe is
    used unchanged at tag `m3-rc`, which has the custom-prompt workload; its GPU kernel tests are not repeated. Each
    speed measurement starts a fresh server and sends each prompt once, so prefix caching is not measured on replayed
    prompts. vLLM is not included: TuringServe's own report already compares the engines.
33. **Schema descriptions are an option, outside the prompt version** (`data/olist/schema_notes.json`, levels types,
    keys, full). The default prompt is byte-for-byte unchanged, so earlier results can be reproduced. Descriptions come
    from the Olist project's build scripts and cover every column. The app uses the types level, because labelling
    number columns `TEXT` is wrong even though fixing it did not raise the score (E9). Keys and descriptions stay off.
34. **Retry on SQL errors stays off.** It feeds back only the database's error message. In E9 it corrected 0 of 42
    failed queries.

## 2026-12-01

35. **Training libraries are pinned** to the versions read from the E3 notebook with Kaggle's "Pin to original
    environment". They were not recorded at training time; `train.py` now writes them to `train_meta.json`. `trl` and
    `datasets` were removed because nothing imports them.
36. **E3 weights will be released under Apache-2.0**, the base model's licence. The code stays MIT. The ShareAlike
    question about the CC BY-SA 4.0 training data is stated in the model card; releasing under CC BY-SA 4.0 was the
    more cautious alternative. E7 is not released.
37. **Authorship is stated as it was:** the 120 benchmark questions and the E7 question families were drafted with AI
    and reviewed by me.
38. **The model is published on Kaggle Models, not Hugging Face Hub** (a change from the plan). I chose not to add a
    Hugging Face account after its July 2026 security breach; Kaggle was already in use for training. Only E3 is
    published (decision 36). `merge_report.json` is left out because it records a private input path.
