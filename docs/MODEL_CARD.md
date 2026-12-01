# TuringSQL-1.5B (E3)

A text-to-SQL model: Qwen2.5-Coder-1.5B-Instruct fine-tuned with QLoRA on Spider and BIRD training questions, then
merged into fp16 weights. **Download:** [Kaggle Models](https://www.kaggle.com/models/bhoomipandey234/turingsql-1-5b). The weights are not in this repository (3 GB);
they can also be rebuilt with `notebooks/kaggle_2_train_E3.ipynb` and `notebooks/kaggle_3_merge_eval.ipynb`
([docs/KAGGLE.md](KAGGLE.md)).

## Training
| | |
|---|---|
| Base model | `Qwen/Qwen2.5-Coder-1.5B-Instruct` |
| Method | QLoRA: 4-bit NF4 with double quantisation, fp16 compute (T4 has no bf16) |
| LoRA | r = 16, alpha = 32, dropout 0.05, all linear layers |
| Optimiser | `paged_adamw_8bit`, lr 2e-4, cosine, 3% warmup |
| Batch | 2 per device x 8 accumulation = 16 |
| Data | Spider train + BIRD train, chat format, loss on the SQL tokens only |
| Run | 2 epochs, 1,816 steps, 8.5 hours on one Kaggle T4, seed 0 (one seed only) |
| Libraries | see [requirements-train.txt](../requirements-train.txt) (read after training, from the same Kaggle environment) |
| Loss | final train loss 0.123, best validation loss 0.339 |
| Merge | LoRA merged into fp16 weights; 50 of 50 greedy outputs identical before and after |

## Prompt format
The schema (tables, columns, 2 sample rows) and the question go in the user turn, using the chat template in the
model folder. Decoding is greedy, at most 256 new tokens. See `turingsql/prompt.py`.

## Results (execution accuracy, greedy)
| Dataset | Base, zero-shot | Base, 3-shot | This model |
|---|---|---|---|
| Spider dev (500) | 64.4% | 63.2% | **73.0%** [69.0, 77.0] |
| BIRD dev (500) | 18.4% | 16.6% | **24.4%** [20.6, 28.0] |
| BIRD dev with evidence in the prompt (500) | | | **34.0%** [30.0, 38.2] |
| Olist dev (40) | 32.5% | 17.5% | 25.0% [12.5, 40.0] |
| Olist frozen test (80), fp32 on CPU | 31.2% [21.2, 41.2] | not run | 38.8% [27.5, 48.8] |

Spider and BIRD gains over the base model are significant (exact McNemar, p = 0.0001 and 0.0003). All runs:
[results/RESULTS.md](../results/RESULTS.md).

On the Olist test set the gain over the base model is not significant (p = 0.18). By level: easy 80.0%
(20 questions), medium 44.4% (27), hard 13.0% (23), definition 0.0% (10).

## Variant: E7 (E3 plus Olist pairs)
The E3 adapter trained further on 270 generated Olist question/SQL pairs mixed with 1,000 Spider/BIRD examples
(lr 1e-4, 2 epochs; the saved checkpoint is step 80, after the first epoch). Built by `notebooks/kaggle_4_E7.ipynb`.

| Dataset | E3 | E7 | Exact McNemar |
|---|---|---|---|
| Spider dev (500) | 73.0% | 73.6% | p = 0.79 |
| BIRD dev (500) | 24.4% | 22.4% | p = 0.19 |
| Olist dev (40) | 25.0% | 37.5% | p = 0.125 |
| Olist frozen test (80) | **38.8%** | 33.8% | p = 0.45 |

None of these differences is significant, and E7's Olist dev gain did not hold up on the test set. E3 therefore
remains the main model.

## Serving
On a Kaggle T4 (fp16), TuringServe gave the same greedy output as Hugging Face on 80 of 80 prompts. Speed figures are
in the [README](../README.md#serving-on-turingserve-kaggle-t4-fp16-triton-kernels).

## Limits
- **No significant improvement on the Olist business questions.** It scored below the base model on dev (25.0% against
  32.5%, 40 questions) and above it on test (38.8% against 31.2%, 80 questions); both differences are within noise.
- **Hard and definition-dependent business questions mostly fail** (13.0% and 0.0% on the test set).
- 24.4% on BIRD without evidence is low in absolute terms; about one answer in three on BIRD is not valid SQL.
- The Olist results above used a prompt that labelled 18 number columns as `TEXT`. Correcting the types, adding keys
  and column descriptions, and one retry on SQL errors did not measurably change Olist dev accuracy (experiment E9:
  25.0% to 27.5%).
- The Olist questions were drafted with AI and reviewed by the author.
- One training seed, so run-to-run noise is not measured. The 500-question dev samples have intervals of about
  plus or minus 4 points.
- English questions, SQLite only. It writes read-only queries; this repo runs them through a read-only checker.
- Intended for research and learning, not for unreviewed use on production data.

## Licences
- **These weights (E3): Apache-2.0**, the licence of the base model.
- Base model: [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct), Apache-2.0.
  Changes made: LoRA fine-tuning on the data below, merged into the weights.
- Training data: [Spider](https://yale-lily.github.io/spider) (Yu et al., 2018) and
  [BIRD](https://bird-bench.github.io) (Li et al., 2023), both CC BY-SA 4.0. BIRD's original paper named a
  non-commercial licence; its website records the later change.
- **Open question:** CC BY-SA requires adapted material to be shared under the same or a compatible licence. Whether
  model weights are adapted material of their training data is not settled. Check this for your own use.
- **E7 is not to be released:** it also trains on pairs built from the Olist dataset, whose licence on Kaggle may not
  allow commercial use.
- The code in this repository is MIT.
