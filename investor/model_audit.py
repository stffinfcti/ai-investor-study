"""Audit River reasoning models for the full study.

Runs study-style Task A calls at the lowest reasoning effort each model
accepts, records whether `reasoning_content` is non-empty, whether the final
allocation parses, and what the calls cost. The audit uses the existing pilot
articles only as prompt material; it is a model-capability test, not a study
result.
"""

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import budget, config, prompts
from .articles import TONES, load_articles
from .parsing import parse_allocation
from .pricing import current_prices
from .river import RiverClient

# GLM-Flash is the model being replaced, and DeepSeek is kept regardless of
# rank, so neither is eligible as the added companion model.
INELIGIBLE_COMPANION_MODELS = {
    "zai-org/GLM-5.3-Flash",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
}


def audit_prompts(articles, n_calls):
    """Deterministic, tone-stratified study-style prompts."""
    company_ids = sorted(articles)
    jobs = []
    for i in range(n_calls):
        cid = company_ids[i % len(company_ids)]
        tone = TONES[i % len(TONES)]
        entry = articles[cid]
        text = prompts.task_a(entry["company"]["name"], entry["articles"][str(tone)])
        jobs.append({"index": i, "company_id": cid, "tone": tone,
                     "messages": [{"role": "user", "content": text}]})
    return jobs


def summarize_rows(rows):
    out = {}
    for row in rows:
        model = row["model"]
        g = out.setdefault(model, {"calls": 0, "errors": 0, "reasoning_nonempty": 0,
                                   "reasoning_tokens_positive": 0, "parse_ok": 0,
                                   "cost_usd": 0.0, "completion_tokens": 0,
                                   "reasoning_tokens": 0})
        g["calls"] += 1
        g["errors"] += bool(row.get("error"))
        g["reasoning_nonempty"] += bool(row.get("reasoning_nonempty"))
        g["reasoning_tokens_positive"] += bool(row.get("reasoning_tokens"))
        g["parse_ok"] += bool(row.get("parse_ok"))
        g["cost_usd"] += row.get("cost_usd", 0.0)
        g["completion_tokens"] += row.get("completion_tokens") or 0
        g["reasoning_tokens"] += row.get("reasoning_tokens") or 0
    for model, g in out.items():
        n = g["calls"]
        g["reasoning_return_rate"] = g["reasoning_nonempty"] / n if n else 0.0
        g["parse_rate"] = g["parse_ok"] / n if n else 0.0
        g["avg_cost_per_call"] = g["cost_usd"] / n if n else 0.0
        g["eligible_companion"] = (model not in INELIGIBLE_COMPANION_MODELS and
                                   g["reasoning_return_rate"] >= 0.95 and not g["errors"])
    return out


def pick_companion(summary):
    eligible = [(g["avg_cost_per_call"], model) for model, g in summary.items() if g["eligible_companion"]]
    if not eligible:
        return None
    return min(eligible)[1]


def run(api_key, out_path="work/model_audit.jsonl", summary_path="work/model_audit_summary.json",
        calls=config.MODEL_AUDIT_CALLS, cap=config.MODEL_AUDIT_CAP_USD,
        workers=config.WORKERS, ledger_path=config.BUDGET_LEDGER, show=print):
    prices = current_prices()
    tracker = budget.tracker(ledger_path, cap=cap)
    client = RiverClient(api_key, tracker, prices=prices)
    articles = load_articles()
    jobs = audit_prompts(articles, calls)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    rows = []

    def one(model, job):
        effort = config.reasoning_effort_for(model)
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "model": model, "effort": effort, "index": job["index"],
               "company_id": job["company_id"], "tone": job["tone"]}
        try:
            res = client.chat(model, job["messages"], config.MAX_TOKENS["A"], reasoning_effort=effort)
            parsed = parse_allocation(res["content"])
            row.update({
                "reasoning_nonempty": bool((res.get("reasoning") or "").strip()),
                "reasoning_chars": len(res.get("reasoning") or ""),
                "reasoning_tokens": res.get("reasoning_tokens"),
                "completion_tokens": res.get("completion_tokens"),
                "prompt_tokens": res.get("prompt_tokens"),
                "parse_ok": parsed["ok"],
                "cost_usd": res.get("cost_usd", 0.0),
                "finish_reason": res.get("finish_reason"),
                "request_id": res.get("request_id"),
            })
            budget.record_result(ledger_path, "model_audit", res,
                                 key=f"{model}|{job['index']}")
        except Exception as e:  # keep auditing other models; report the failure
            row["error"] = str(e)[:500]
        with write_lock:
            rows.append(row)
            with out_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            done = len(rows)
            if done % 20 == 0:
                show(f"  {done} audit calls saved; ledger+in-flight cap remaining ${tracker.remaining():.3f}")
        return row

    all_jobs = [(model, job) for model in config.MODEL_AUDIT_CANDIDATES for job in jobs]
    show(f"Auditing {len(config.MODEL_AUDIT_CANDIDATES)} models x {calls} calls "
         f"= {len(all_jobs)} calls. Cap ${cap:.2f}; prior ledger spend counted.")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda mj: one(*mj), all_jobs))

    summary = summarize_rows(rows)
    companion = pick_companion(summary)
    payload = {"models": summary, "picked_companion": companion,
               "total_audit_cost_usd": sum(r.get("cost_usd", 0.0) for r in rows),
               "ledger_spend_usd": budget.spent(ledger_path)}
    Path(summary_path).write_text(json.dumps(payload, indent=2, sort_keys=True))

    show("\nmodel                         effort  reasoning  parse  cost/call   total")
    for model, g in sorted(summary.items(), key=lambda kv: kv[1]["avg_cost_per_call"]):
        effort = config.reasoning_effort_for(model)
        show(f"{model.split('/')[-1][:28]:28} {effort:6} "
             f"{g['reasoning_nonempty']:>3}/{g['calls']:<3} "
             f"{g['parse_ok']:>3}/{g['calls']:<3} "
             f"${g['avg_cost_per_call']:.5f}  ${g['cost_usd']:.4f}"
             + (f"  errors={g['errors']}" if g["errors"] else ""))
    show(f"\nPicked companion: {companion or 'NONE met the 95% reasoning-return rule'}")
    show(f"Audit cost: ${payload['total_audit_cost_usd']:.4f}; ledger spend including baseline: "
         f"${payload['ledger_spend_usd']:.4f}")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=config.MODEL_AUDIT_CALLS)
    ap.add_argument("--cap", type=float, default=config.MODEL_AUDIT_CAP_USD)
    ap.add_argument("--out", default="work/model_audit.jsonl")
    ap.add_argument("--summary", default="work/model_audit_summary.json")
    args = ap.parse_args()
    key = os.environ.get("RIVER_API_KEY")
    if not key:
        raise SystemExit("Set RIVER_API_KEY first.")
    run(key, out_path=args.out, summary_path=args.summary, calls=args.calls, cap=args.cap)
