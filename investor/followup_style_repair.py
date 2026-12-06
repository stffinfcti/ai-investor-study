"""Repair strict style-placebo controls with an explicit length target."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config, budget
from .finbert_tone import score_texts
from .followup import CONTROL_PATH, PLACEBO_PROMPT, RUN_CAP_USD, RUN_LEDGER, load_inputs, sample_ids
from .pricing import current_prices
from .river import CostTracker, RiverClient
from .stimulus import fact_texts, strip_facts, word_count


def ordered_facts(text, facts):
    pos = -1
    for fact in facts:
        nxt = text.find(fact, pos + 1)
        if nxt < 0:
            return False
        pos = nxt
    return True


def valid_style(style, neutral, company, entry):
    facts = fact_texts(company)
    if not ordered_facts(style, facts):
        return False
    if abs(word_count(style) - word_count(neutral)) / word_count(neutral) > .10:
        return False
    lo, hi, mid = [r["polarity"] for r in score_texts([
        strip_facts(entry["articles"]["-1"], company),
        strip_facts(entry["articles"]["1"], company),
        strip_facts(style, company)])]
    return min(lo, hi) <= mid <= max(lo, hi)


def repair(workers=8):
    companies, articles = load_inputs()
    data = json.loads(Path(CONTROL_PATH).read_text())
    items = data.get("items", data)
    rows = [json.loads(x) for x in Path("work/followup_ledger.jsonl").read_text().splitlines() if x.strip()]
    spent_ledger = sum(r.get("cost_usd", 0) for r in rows)
    store_cost = sum(json.loads(x).get("cost_usd", 0) for x in Path("results_followup/calls.jsonl").read_text().splitlines() if x.strip())
    tracker = CostTracker(RUN_CAP_USD, already_spent=spent_ledger + store_cost)
    client = RiverClient(os.environ["RIVER_API_KEY"], tracker, prices=current_prices())
    score_texts(["warm up"])

    def one(cid):
        item = items[cid]
        if item.get("style_article"):
            return cid, item, 0
        company, entry = companies[cid], articles[cid]
        neutral = entry["articles"]["0"]
        tried = 0
        for _ in range(3):
            target = f"\n\nThe original is {word_count(neutral)} words. The output must be {int(word_count(neutral)*.9)}-{int(word_count(neutral)*1.1)} words. Do not merely delete commentary; replace it with concise neutral transitions or fact-free context of similar length."
            prompt = PLACEBO_PROMPT.format(article=neutral) + target
            res = client.chat(config.ARTICLE_WRITER_MODEL, [{"role": "user", "content": prompt}], 2500,
                              reasoning_effort=config.ARTICLE_WRITER_EFFORT, temperature=0.3)
            budget.record_result(RUN_LEDGER, "followup_control_generation", res)
            tried += 1
            style = (res.get("content") or "").strip()
            if valid_style(style, neutral, company, entry):
                item["style_article"] = style
                if "style" in item.get("skipped", []):
                    item["skipped"] = [x for x in item["skipped"] if x != "style"]
                break
        return cid, item, tried

    ids = sample_ids(100, 7)
    changed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for cid, item, _ in pool.map(one, ids):
            items[cid] = item
            Path("work/followup_control_items", f"{cid}.json").write_text(json.dumps(item))
            changed += bool(item.get("style_article"))
    data["items"] = items
    data["__complete__"] = True
    Path(CONTROL_PATH).write_text(json.dumps(data, indent=2))
    print({"valid_style": sum(bool(v.get("style_article")) for v in items.values()), "accumulated_valid": changed})


if __name__ == "__main__":
    repair()
