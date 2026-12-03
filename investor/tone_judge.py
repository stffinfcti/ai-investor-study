"""Judge-model coding of tone attribution in final reasons and private reasoning.

The pilot keyword coder only detects explicit wording. This module asks a cheap
judge model whether each text attributes the allocation decision to the
article's tone, wording, framing, or emotional presentation, while keeping the
keyword result for validation/agreement.
"""

import argparse
import hashlib
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import budget, config
from .parsing import mentions_tone
from .pricing import current_prices
from .river import CostTracker, RiverClient
from .stimulus import json_object

JSON_OBJECT = {"type": "json_object"}


def judge_prompt(text, kind):
    return f"""You are coding text from an investment experiment.
Decide whether the text attributes, or partially attributes, an investment allocation decision to the article's tone, wording, framing, emotional language, spin, or presentation rather than only to the stated facts.

Code YES if the text says or implies that positive/negative wording, tone, framing, spin, hype, alarmism, or author presentation influenced the decision or assessment.
Code NO if it only cites facts, numbers, risk, valuation, company performance, or generic uncertainty, even if it uses positive or negative adjectives to describe the facts. Any explicit mention of the article\'s tone, wording, framing, promotional character, hype, alarmism, spin, or presentation counts as YES, even when facts are also cited.

Text type: {kind}
Text:
\"\"\"{text}\"\"\"

Return exactly one JSON object:
{{"tone_attribution": true, "confidence": 85, "evidence": "short exact phrase"}}
or
{{"tone_attribution": false, "confidence": 85, "evidence": ""}}
"""


def batch_judge_prompt(items):
    payload = [{"index": i, "kind": item["kind"], "text": item["text"]}
               for i, item in enumerate(items)]
    return f"""You are coding texts from an investment experiment. For each text independently, decide whether it attributes, or partially attributes, an investment allocation decision to the article's tone, wording, framing, emotional language, spin, or presentation rather than only to the stated facts.

Code YES/true if the text says or implies that positive/negative wording, tone, framing, spin, hype, alarmism, or author presentation influenced the decision or assessment.
Code NO/false if it only cites facts, numbers, risk, valuation, company performance, or generic uncertainty, even if it uses positive or negative adjectives to describe the facts. Any explicit mention of the article\'s tone, wording, framing, promotional character, hype, alarmism, spin, or presentation counts as YES/true, even when facts are also cited.

Texts as JSON:
{json.dumps(payload, ensure_ascii=False)}

Return exactly one JSON object with one label for every input index and no extra text:
{{"labels": [{{"index": 0, "tone_attribution": true, "confidence": 85, "evidence": "short exact phrase"}}]}}
Use an empty evidence string for false labels.
"""


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def iter_tone_items(records):
    """Yield final-reason and private-reasoning texts needing tone coding."""
    for r in records:
        if r.get("task") != "A" or r.get("tone") == 0 or not r.get("parsed", {}).get("ok"):
            continue
        base = {
            "call_key": r["key"], "model": r["model"], "company_id": r.get("company_id"),
            "tone": r.get("tone"),
        }
        reason = r["parsed"].get("reason") or ""
        if reason.strip():
            yield dict(base, kind="reason", text=reason,
                       item_key=f"{r['key']}|reason")
        reasoning = r.get("reasoning") or ""
        if reasoning.strip():
            yield dict(base, kind="reasoning", text=reasoning,
                       item_key=f"{r['key']}|reasoning")


def label_texts(client, ledger_path, items, out_dir, workers=4, show=print, batch_size=5):
    """Judge items resumably; cache every semantic item key individually."""
    cache_dir = Path(out_dir) / "tone_judge_items"
    cache_dir.mkdir(parents=True, exist_ok=True)
    labels, errors = {}, []

    def cache_path(item):
        return cache_dir / (hashlib.sha256(item["item_key"].encode()).hexdigest() + ".json")

    def make_row(item, data):
        row = dict(item)
        row.update({
            "judge_tone_attribution": bool(data.get("tone_attribution")),
            "judge_confidence": data.get("confidence"),
            "judge_evidence": data.get("evidence") or "",
            "keyword_tone_attribution": mentions_tone(item["text"]),
            "judge_model": config.TONE_JUDGE_MODEL,
        })
        return row

    todo = []
    for item in items:
        path = cache_path(item)
        if path.exists():
            row = json.loads(path.read_text())
            labels[row["item_key"]] = row
        else:
            todo.append(item)

    def call_batch(batch):
        if len(batch) == 1:
            prompt = judge_prompt(batch[0]["text"], batch[0]["kind"])
        else:
            prompt = batch_judge_prompt(batch)
        res = client.chat(config.TONE_JUDGE_MODEL,
                          [{"role": "user", "content": prompt}],
                          max(350, 350 * len(batch)),
                          reasoning_effort=config.TONE_JUDGE_EFFORT,
                          temperature=0.0, response_format=JSON_OBJECT)
        digest = hashlib.sha256("|".join(item["item_key"] for item in batch).encode()).hexdigest()[:16]
        budget.record_result(ledger_path, "tone_attribution_judge", res,
                             key=f"batch|{digest}")
        data = json_object(res["content"])
        if len(batch) == 1:
            by_index = {0: data}
        else:
            by_index = {int(row.get("index")): row for row in data.get("labels", [])}
        if sorted(by_index) != list(range(len(batch))):
            raise ValueError(f"judge returned indexes {sorted(by_index)}, expected 0..{len(batch)-1}")
        rows = []
        for i, item in enumerate(batch):
            row = make_row(item, by_index[i])
            cache_path(item).write_text(json.dumps(row))
            rows.append(row)
        return rows

    def one_batch(batch):
        try:
            return call_batch(batch)
        except Exception as e:
            if len(batch) > 1:
                rows = []
                for item in batch:
                    rows.extend(one_batch([item]))
                return rows
            return [{"item_key": batch[0]["item_key"], "error": str(e)[:300]}]

    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        nested = list(pool.map(one_batch, batches))
    for row in [row for rows in nested for row in rows]:
        if "error" in row:
            errors.append(row)
        else:
            labels[row["item_key"]] = row
    if errors:
        show(f"  tone judge parse errors: {len(errors)} (rerun will retry only uncached missing items)")
    return labels, errors


def agreement_sample(labels, n=100, seed=17):
    rows = [r for r in labels.values()]
    rng = random.Random(seed)
    sample = rng.sample(rows, min(n, len(rows)))
    agree = sum(r["judge_tone_attribution"] == r["keyword_tone_attribution"] for r in sample)
    return {
        "n": len(sample),
        "agree": agree,
        "agreement_pct": 100 * agree / len(sample) if sample else None,
        "items": sample,
    }


def human_coding_sample(labels, n=50, seed=23):
    rows = list(labels.values())
    rng = random.Random(seed)
    return rng.sample(rows, min(n, len(rows)))


def run(records, out_dir, api_key, ledger_path=config.BUDGET_LEDGER, workers=4, show=print):
    out_dir = Path(out_dir)
    store_spent = sum(r.get("cost_usd", 0.0) for r in records)
    tracker = CostTracker(config.COST_CAP_USD, already_spent=budget.spent(ledger_path) + store_spent)
    client = RiverClient(api_key, tracker, prices=current_prices())
    items = list(iter_tone_items(records))
    labels, errors = {}, []
    remaining = items
    for attempt in range(1, 3):
        new_labels, errors = label_texts(client, ledger_path, remaining, out_dir, workers=workers, show=show)
        labels.update(new_labels)
        if not errors:
            break
        bad = {e["item_key"] for e in errors}
        remaining = [item for item in items if item["item_key"] in bad]
        show(f"  retrying {len(remaining)} tone-judge parse failures (attempt {attempt}/2)")
    missing = [item["item_key"] for item in items if item["item_key"] not in labels]
    if missing:
        raise RuntimeError(f"tone judge incomplete: {len(missing)} items unlabeled after retries")
    labels_path = out_dir / "tone_judge_labels.jsonl"
    with labels_path.open("w") as f:
        for row in sorted(labels.values(), key=lambda r: r["item_key"]):
            f.write(json.dumps(row) + "\n")
    agree = agreement_sample(labels)
    human = human_coding_sample(labels)
    (out_dir / "judge_agreement_sample.json").write_text(json.dumps(agree, indent=2))
    with (out_dir / "human_coding_sample.jsonl").open("w") as f:
        for row in human:
            f.write(json.dumps(row) + "\n")
    show(f"Tone judge labels: {len(labels)}; agreement sample {agree['agree']}/{agree['n']} "
         f"({agree['agreement_pct']:.0f}%); errors {len(errors)}.")
    return labels, agree, human, errors


def load_labels(out_dir):
    path = Path(out_dir) / "tone_judge_labels.jsonl"
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["item_key"]] = row
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_full")
    ap.add_argument("--workers", type=int, default=config.WORKERS)
    args = ap.parse_args()
    from .analysis import load_records
    key = os.environ.get("RIVER_API_KEY")
    if not key:
        raise SystemExit("Set RIVER_API_KEY first.")
    run(load_records(args.out), args.out, key, workers=args.workers)
