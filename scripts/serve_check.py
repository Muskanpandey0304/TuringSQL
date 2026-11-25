"""Correctness gate for serving (PROJECT_PLAN.md section 7.1): TuringServe greedy output must equal HF `generate`.

Runs N real Olist questions (the full schema prompt, as in evaluation) through a running TuringServe server and
through Hugging Face, both pure greedy, then compares the text and the execution result of each SQL.

    turingserve serve --model models/turingsql-1.5b --device cpu --kernels reference --dtype float32 --autopilot off
    python scripts/serve_check.py --model models/turingsql-1.5b --n 10

Use --split dev (default). The frozen test split is only for final numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local merged model folder (also what the server loaded)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8011")
    ap.add_argument("--split", default="dev", choices=["dev"])
    ap.add_argument("--n", type=int, default=10)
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

    db = OLIST_DIR / "olist_marts.db"
    schema = serialize_schema(db, n_sample_rows=2)
    questions = load_questions(args.split)[: args.n]

    client = OpenAI(base_url=f"{args.base_url}/v1", api_key="none", timeout=3600)
    served = client.models.list().data[0].id
    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(args.device).eval()

    rows, same_text, same_ex = [], 0, 0
    for q in questions:
        msgs = build_messages(schema, q["question"])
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
