"""Three-way CAUSE/DISCOUNT/NONE judge labels for the follow-up study."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import budget, config
from .pricing import current_prices
from .river import CostTracker, RiverClient
from .stimulus import json_object

RUN_CAP = 16.0
LEDGER = "work/followup_ledger.jsonl"


def prompt3(items):
    payload = [{"index": i, "kind": x["kind"], "text": x["text"]} for i, x in enumerate(items)]
    return f"""Code each investment-experiment text independently as CAUSE, DISCOUNT, or NONE.

CAUSE: the article's tone, wording, framing, emotional language, spin, hype, alarmism or presentation is cited as a reason for the allocation decision.
DISCOUNT: tone/wording/framing/hype is noticed but explicitly set aside, discounted, distrusted, or treated as a reason to be cautious rather than followed.
NONE: neither. Merely describing facts positively or negatively is NONE.
Explicit tone/wording mentions count even when facts are also cited.

Texts as JSON:
{json.dumps(payload, ensure_ascii=False)}

Return exactly one JSON object:
{{"labels":[{{"index":0,"code":"CAUSE","confidence":85,"evidence":"short exact phrase"}}]}}
Use an empty evidence string for NONE."""


def iter_items(records, kinds=("reason", "reasoning")):
    import random
    def emit(r):
        base = {"call_key": r["key"], "piece": r.get("piece"), "condition": r.get("condition"),
                "model": r.get("model"), "company_id": r.get("company_id"), "level": r.get("level"),
                "draw": r.get("draw"), "stock": (r.get("parsed") or {}).get("stock")}
        if "reason" in kinds and (r["parsed"].get("reason") or "").strip():
            yield dict(base, kind="reason", text=r["parsed"]["reason"], item_key=r["key"] + "|reason")
        if "reasoning" in kinds and (r.get("reasoning") or "").strip():
            yield dict(base, kind="reasoning", text=r["reasoning"], item_key=r["key"] + "|reasoning")
    valid = [r for r in records if (r.get("parsed") or {}).get("ok")]
    for r in valid:
        if r.get("piece") == "F0" and r.get("draw") == 1 and r.get("condition") == "baseline":
            yield from emit(r)
    rng = random.Random(5)
    for piece in ["F2", "F3", "F5"]:
        for model in sorted({r.get("model") for r in valid if r.get("piece") == piece and r.get("condition") in {"facts_first", "neutral_rewrite", "informed"}}):
            rows = [r for r in valid if r.get("piece") == piece and r.get("model") == model and r.get("condition") in {"facts_first", "neutral_rewrite", "informed"}]
            neut = {}
            for r in rows:
                if r.get("level") == 0: neut.setdefault(r.get("company_id"), []).append((r.get("parsed") or {}).get("stock"))
            moved, unmoved = [], []
            for r in rows:
                ns = neut.get(r.get("company_id"), [])
                if not ns or r.get("level") == 0: continue
                shift = abs((r.get("parsed") or {}).get("stock", 0) - sum(ns) / len(ns))
                (moved if shift >= 100 else unmoved).append(r)
            rng.shuffle(moved); rng.shuffle(unmoved)
            for r in moved[:500] + unmoved[:100]: yield from emit(r)


def label_items(items, out_dir, api_key, ledger_path=LEDGER, workers=64, batch_size=5, show=print):
    out_dir = Path(out_dir); cache = out_dir / "judge3_items"; cache.mkdir(parents=True, exist_ok=True)
    store_cost = 0.0
    calls = Path("results_followup/calls.jsonl")
    if calls.exists():
        store_cost = sum(json.loads(l).get("cost_usd", 0) for l in calls.read_text().splitlines() if l.strip())
    tracker = CostTracker(RUN_CAP, already_spent=budget.spent(ledger_path) + store_cost)
    client = RiverClient(api_key, tracker, prices=current_prices())

    def path(item): return cache / (hashlib.sha256(item["item_key"].encode()).hexdigest() + ".json")
    labels, todo = {}, []
    for item in items:
        p = path(item)
        if p.exists():
            row = json.loads(p.read_text()); labels[row["item_key"]] = row
        else: todo.append(item)

    def one_batch(batch):
        res = client.chat(config.TONE_JUDGE_MODEL, [{"role": "user", "content": prompt3(batch)}],
                          max(600, 260 * len(batch)), reasoning_effort=config.TONE_JUDGE_EFFORT,
                          temperature=0.0, response_format={"type": "json_object"})
        budget.record_result(ledger_path, "followup_tone_judge3", res,
                             key=hashlib.sha256("|".join(x["item_key"] for x in batch).encode()).hexdigest()[:16])
        data = json_object(res["content"])
        rows = {int(x["index"]): x for x in data.get("labels", [])}
        if sorted(rows) != list(range(len(batch))):
            raise ValueError("judge returned wrong indexes")
        out = []
        for i, item in enumerate(batch):
            z = rows[i]; row = dict(item)
            row.update({"judge_code": z.get("code"), "judge_confidence": z.get("confidence"),
                        "judge_evidence": z.get("evidence") or "", "judge_model": config.TONE_JUDGE_MODEL})
            if row["judge_code"] not in ("CAUSE", "DISCOUNT", "NONE"):
                raise ValueError("invalid judge code")
            path(item).write_text(json.dumps(row)); out.append(row)
        return out

    def guard(batch):
        try:
            return one_batch(batch)
        except Exception:
            # Account-level 429s can outlive RiverClient's short retry backoff;
            # pause once, then split malformed/judge-failure batches.
            import time, random
            time.sleep(8 + random.random() * 8)
            try:
                return one_batch(batch)
            except Exception:
                if len(batch) == 1: raise
                rows = []
                for x in batch: rows.extend(guard([x]))
                return rows
    batches = [todo[i:i+batch_size] for i in range(0, len(todo), batch_size)]
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(guard, batches))
    for rows in results:
        for row in rows: labels[row["item_key"]] = row
    missing = [x["item_key"] for x in items if x["item_key"] not in labels]
    if missing: raise RuntimeError(f"{len(missing)} judge labels missing")
    with (out_dir / "judge3_labels.jsonl").open("w") as f:
        for row in sorted(labels.values(), key=lambda x: x["item_key"]): f.write(json.dumps(row) + "\n")
    show(f"three-way judge labels: {len(labels)}")
    return labels


def load_records(out_dir="results_followup"):
    p = Path(out_dir) / "calls.jsonl"; rows = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line); rows[r["key"]] = r
    return list(rows.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    key = os.environ.get("RIVER_API_KEY")
    if not key: raise SystemExit("Set RIVER_API_KEY first.")
    rec = load_records()
    label_items(list(iter_items(rec)), "results_followup", key, workers=args.workers)
