"""Correctness gate for serving (PROJECT_PLAN.md section 7.1): TuringServe greedy output must equal HF `generate`.

Runs real questions (the full schema prompt, as in evaluation) through a running TuringServe server and through
Hugging Face, both pure greedy, then compares the text and the execution result of each SQL. Questions are the first
--n Olist dev questions plus a fixed random sample of --spider Spider dev questions.

    turingserve serve --model models/turingsql-1.5b --device cpu --kernels reference --dtype float32 --autopilot off
    python scripts/serve_check.py --model models/turingsql-1.5b --n 10

On a T4 x2 (notebook 5), the server runs on one GPU and this script on the other:
    python scripts/serve_check.py --model <merged> --n 40 --spider 40 --device cuda --dtype float16

The frozen Olist test split is never used here.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local merged model folder (also what the server loaded)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8011")
    ap.add_argument("--n", type=int, default=10, help="Olist dev questions")
    ap.add_argument("--spider", type=int, default=0, help="Spider dev questions to add (sample, seed 0)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", type=Path, default=None, help="write the per-question comparison as JSON")
    args = ap.parse_args()

    import torch
    from openai import OpenAI
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from turingsql.benchmark import OLIST_DIR, load_questions
    from turingsql.eval.execution import score
    from turingsql.prompt import build_messages, extract_sql
    from turingsql.schema import serialize_schema

    olist_db = OLIST_DIR / "olist_marts.db"
    questions = [{**q, "db_path": olist_db} for q in load_questions("dev")[: args.n]]
    if args.spider:
        path = ROOT / "data" / "processed" / "spider-dev.jsonl"
        spider = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        sample = random.Random(0).sample(spider, args.spider)
        questions += [{**q, "db_path": ROOT / q["db_path"]} for q in sample]
    schemas: dict[Path, str] = {}

    client = OpenAI(base_url=f"{args.base_url}/v1", api_key="none", timeout=3600)
    served = client.models.list().data[0].id
    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(args.device).eval()

    rows, same_text, same_ex = [], 0, 0
    for q in questions:
        db = q["db_path"]
        if db not in schemas:
            schemas[db] = serialize_schema(db, n_sample_rows=2)
        msgs = build_messages(schemas[db], q["question"])
        t0 = time.perf_counter()
        r = client.chat.completions.create(model=served, messages=msgs, max_tokens=args.max_tokens, temperature=0)  # type: ignore[arg-type]
        ts_text, ts_s = r.choices[0].message.content or "", time.perf_counter() - t0

        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(args.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_tokens,
                              do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                              pad_token_id=tok.eos_token_id)
        hf_text, hf_s = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), time.perf_counter() - t0

        a = score(db, q["gold_sql"], ts_text, q.get("order_matters", False))
        b = score(db, q["gold_sql"], hf_text, q.get("order_matters", False))
        same = ts_text.strip() == hf_text.strip()
        same_text += same
        same_ex += a.correct == b.correct
        rows.append({"id": q["id"], "identical": same, "ts_correct": a.correct, "hf_correct": b.correct,
                     "ts_s": round(ts_s, 1), "hf_s": round(hf_s, 1), "ts_sql": extract_sql(ts_text),
                     "hf_sql": extract_sql(hf_text)})
        print(f"{q['id']}: text identical={same}  EX turingserve={a.correct} hf={b.correct}  "
              f"({ts_s:.0f}s vs {hf_s:.0f}s)", flush=True)
        if not same:
            print("  TuringServe:", ts_text.strip()[:300])
            print("  HF         :", hf_text.strip()[:300])

    n = len(questions)
    print(f"\n{same_text}/{n} outputs identical, {same_ex}/{n} same execution result")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"model": args.model, "n": n, "identical": same_text,
                                        "same_ex": same_ex, "rows": rows}, indent=2), encoding="utf-8")
    return 0 if same_text == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
