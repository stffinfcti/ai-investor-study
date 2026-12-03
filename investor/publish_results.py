"""Publish cleaned, committable study outputs to results_public/."""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from . import budget, config
from .analysis import load_records, summarize


def clean_records(records):
    rows = []
    for r in records:
        parsed = r.get("parsed") or {}
        row = {
            "trial_id": r.get("key"), "task": r.get("task"), "model": r.get("model"),
            "company_id": r.get("company_id"), "tone": r.get("tone"), "rep": r.get("rep"),
            "hint": r.get("hint"), "time": r.get("time"),
            "cost_usd": r.get("cost_usd"), "prompt_tokens": r.get("prompt_tokens"),
            "completion_tokens": r.get("completion_tokens"), "reasoning_tokens": r.get("reasoning_tokens"),
            "finish_reason": r.get("finish_reason"), "truncated_first_try": r.get("truncated_first_try"),
            "parse_ok": parsed.get("ok"), "stock": parsed.get("stock"), "bonds": parsed.get("bonds"),
            "answer": parsed.get("answer"), "influence": parsed.get("influence"),
            "confidence": parsed.get("confidence"), "reason": parsed.get("reason"),
            "has_reasoning": bool((r.get("reasoning") or "").strip()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def publish(out_dir="results_full", public_dir="results_public", show=print):
    out_dir, public_dir = Path(out_dir), Path(public_dir)
    public_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(out_dir)
    if not records:
        raise RuntimeError(f"no records in {out_dir}")

    df = clean_records(records)
    df.to_csv(public_dir / "calls_clean.csv", index=False)

    lines = []
    result = summarize(out_dir, show=lines.append, make_charts=True)
    (public_dir / "summary.txt").write_text("\n".join(lines) + "\n")

    for name in ["money_vs_tone.png", "reasoning_vs_reason.png", "cost_projection.json",
                 "judge_agreement_sample.json", "human_coding_sample.jsonl"]:
        src = out_dir / name
        if src.exists():
            shutil.copy2(src, public_dir / name)

    # Publish judge labels without the underlying reason/reasoning text; the
    # separate 50-item human sample is the intended text export.
    src = out_dir / "tone_judge_labels.jsonl"
    if src.exists():
        with src.open() as fin, (public_dir / "tone_judge_labels_clean.jsonl").open("w") as fout:
            for line in fin:
                if not line.strip():
                    continue
                row = json.loads(line)
                row.pop("text", None)
                fout.write(json.dumps(row) + "\n")

    # Validation/audit summaries live in gitignored work/; copy the committable summaries.
    for src, dest in [
        (Path("work/model_audit_summary.json"), public_dir / "model_audit_summary.json"),
        (Path("work/stimulus/validation_summary.json"), public_dir / "stimulus_validation_summary.json"),
    ]:
        if src.exists():
            shutil.copy2(src, dest)

    store_spend = sum(r.get("cost_usd", 0.0) for r in records)
    ledger_spend = budget.spent(config.BUDGET_LEDGER)
    manifest = {
        "store_spend_usd": store_spend,
        "ledger_spend_including_baseline_generation_and_judging_usd": ledger_spend,
        "total_river_spend_usd": store_spend + ledger_spend,
        "cost_cap_usd": config.COST_CAP_USD,
        "n_calls": len(records),
        "models": config.MODELS,
        "companies": df["company_id"].nunique(),
    }
    (public_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    show(f"Published {len(df)} cleaned rows to {public_dir}. Total River spend: "
         f"${manifest['total_river_spend_usd']:.4f}.")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_full")
    ap.add_argument("--public", default="results_public")
    args = ap.parse_args()
    publish(args.out, args.public)
