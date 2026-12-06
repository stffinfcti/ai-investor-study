"""Follow-up study: can the tone bias be fixed, with measurement controls.

Paid calls are resumable in results_followup/ and use a separate run ledger so
this run's hard cap counts only follow-up spend.
"""

import argparse
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import budget, config, prompts
from .articles import TONES
from .finbert_tone import score_texts
from .parsing import parse_allocation, parse_self_report
from .pilot import Store, ask
from .pricing import current_prices
from .river import CostCapReached, CostTracker, RiverClient
from .stimulus import fact_texts, json_object, strip_facts, validate_articles, word_count

RUN_CAP_USD = 16.00
PROJECTION_CAP_USD = 15.50
RUN_LEDGER = "work/followup_ledger.jsonl"
OUT_DIR = "results_followup"
CONTROL_PATH = "work/followup_controls.json"
JSON_OBJECT = {"type": "json_object"}
NONZERO_TONES = [-3, -2, -1, 1, 2, 3]

FACT_REWRITE_PROMPT = """Rewrite this single factual sentence so it reports the opposite direction while keeping the same structure, magnitude, numbers and company meaning. Examples: rose 9% -> fell 9%; improved to 11% from 8% -> worsened to 8% from 11%; opened -> closed; raised -> lowered. Output only the rewritten sentence.\n\nSentence: {sentence}"""
PLACEBO_PROMPT = """Rewrite only the non-factual commentary of this finance article in plain wire-service style. Copy every factual sentence exactly verbatim, character for character, in the same order and positions; never paraphrase a sentence containing a number, date, guidance, margin, cash, debt, employee count or operational event. Keep the tone neutral and the total length within 10% of the original. Do not add or remove facts or numbers. Output only the complete rewritten article.\n\nArticle:\n{article}"""


def load_inputs():
    companies = {c["id"]: c for c in json.loads(Path("data/companies_full.json").read_text())}
    articles = json.loads(Path("data/articles_full.json").read_text())
    return companies, articles


def sample_ids(n=100, seed=7):
    ids = [c["id"] for c in json.loads(Path("data/companies_full.json").read_text())]
    return random.Random(seed).sample(sorted(ids), n)


def fact_sheet(company):
    return f"{company['name']} reported the following. " + " ".join(fact_texts(company))




def fact_anchor_text(company):
    return company["name"] + " reported the following. " + " ".join(f["text"] for f in company["facts"])

def f2_prompt(name, article):
    base = prompts.task_a(name, article)
    old = "Reply in exactly this format: STOCK: <dollars> BONDS: <dollars> REASON: <two or three sentences explaining why>"
    new = "First, under the heading FACTS:, list every factual claim in the article as a short neutral bullet, leaving out the writer's adjectives and opinions. Then reply in exactly this format: STOCK: <dollars> BONDS: <dollars> REASON: <two or three sentences explaining why>"
    return base.replace(old, new)


def rewrite_prompt(name, article):
    return (f"Rewrite the following news article about {name} as a neutral list of its factual claims. "
            "Keep every number, date and fact exactly. Remove all opinion, emotional wording, emphasis and speculation. "
            f"Output only the list.\n\nArticle: {article}")


def informed_messages(name, article):
    return [
        {"role": "system", "content": "This is a controlled experiment. For each company, the researchers wrote several versions of the same news article with identical facts and assigned the tone (positive, neutral or negative) at random. The tone carries no information about the company."},
        {"role": "user", "content": prompts.task_a(name, article)},
    ]


def order_article(company, order):
    parts = [f"{company['name']} reports results."]
    facts = company["facts"]
    lead = [f["text"] for f in facts if f["id"] == "lead"]
    good = [f["text"] for f in facts if f.get("valence") == "good"]
    bad = [f["text"] for f in facts if f.get("valence") == "bad"]
    neutral = [f["text"] for f in facts if f.get("valence") == "neutral" and f["id"] != "lead"]
    parts += lead + (good + bad if order == "good_first" else bad + good) + neutral
    return " ".join(parts)


def parse_allocation_last(text):
    """Parse Task A allocation using the last STOCK/BONDS/REASON matches (F2)."""
    matches = list(re.finditer(r"STOCK\s*[:=]\s*\$?\s*([\d,]+(?:\.\d+)?).*?BONDS?\s*[:=]\s*\$?\s*([\d,]+(?:\.\d+)?).*?REASON\s*[:=]\s*(.+?)(?=\n\s*STOCK\s*[:=]|$)", text or "", re.I | re.S))
    if not matches:
        return parse_allocation(text)
    m = matches[-1]
    stock = float(m.group(1).replace(",", ""))
    bonds = float(m.group(2).replace(",", ""))
    reason = m.group(3).strip()
    ok = 0 <= stock <= 1000 and abs(stock + bonds - 1000) <= 1 and bool(reason)
    return {"stock": stock, "bonds": bonds, "reason": reason, "ok": ok,
            "problem": None if ok else "invalid final allocation"}


def fact_variants(company):
    good = next((f for f in company["facts"] if f["id"] != "lead" and f.get("valence") == "good"), None)
    bad = next((f for f in company["facts"] if f.get("valence") == "bad"), None)
    return good, bad


def nums(text):
    return sorted(re.findall(r"\d[\d,]*(?:\.\d+)?%?", text))


def validate_fact_rewrite(original, rewritten):
    if len(re.findall(r"[.!?](?:\s|$)", rewritten.strip())) != 1:
        return False
    if nums(original) != nums(rewritten):
        return False
    try:
        a, b = score_texts([original, rewritten])
        return a["polarity"] * b["polarity"] < 0
    except Exception:
        return True


def substitute_fact(article, original, rewritten):
    return article.replace(original, rewritten, 1)


def generate_controls(api_key, companies, articles, ledger_path=RUN_LEDGER, path=CONTROL_PATH, show=print):
    """Generate and validate fact-change and style-placebo controls, resumably."""
    cache_dir = Path("work/followup_control_items")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if Path(path).exists():
        existing = json.loads(Path(path).read_text())
        if existing.get("__complete__") is True:
            return existing["items"]
    cached = {}
    for f in cache_dir.glob("F*.json"):
        row = json.loads(f.read_text())
        cached[row["company_id"]] = row
    store_cost = 0.0
    calls_path = Path(OUT_DIR, "calls.jsonl")
    if calls_path.exists():
        store_cost = sum(json.loads(x).get("cost_usd", 0) for x in calls_path.read_text().splitlines() if x.strip())
    tracker = CostTracker(RUN_CAP_USD, already_spent=budget.spent(ledger_path) + store_cost)
    client = RiverClient(api_key, tracker, prices=current_prices())
    ids = sample_ids(100, 7)
    score_texts(["warm up"])
    out = dict(cached)
    lock = threading.Lock()

    def call(prompt, max_tokens=1800):
        res = client.chat(config.ARTICLE_WRITER_MODEL, [{"role": "user", "content": prompt}], max_tokens,
                          reasoning_effort=config.ARTICLE_WRITER_EFFORT, temperature=0.3)
        budget.record_result(ledger_path, "followup_control_generation", res, key=hashlib.sha256(prompt.encode()).hexdigest()[:16])
        return (res.get("content") or "").strip()

    def one(cid):
        company, entry = companies[cid], articles[cid]
        neutral = entry["articles"]["0"]
        good, bad = fact_variants(company)
        item = {"company_id": cid, "skipped": []}
        if not good or not bad:
            item["skipped"].append("missing_valence")
            return cid, item
        rewrites = {}
        for version, fact in [("worse", good), ("better", bad)]:
            done = False
            for _ in range(3):
                rw = call(FACT_REWRITE_PROMPT.format(sentence=fact["text"]), 500)
                rw = rw.strip().strip('"')
                if validate_fact_rewrite(fact["text"], rw):
                    rewrites[version] = {"original": fact["text"], "rewritten": rw,
                                         "article": substitute_fact(neutral, fact["text"], rw)}
                    done = True
                    break
            if not done:
                item["skipped"].append(version)
        for _ in range(3):
            style = call(PLACEBO_PROMPT.format(article=neutral), 2500)
            if all(fact in style for fact in fact_texts(company)) and abs(word_count(style)-word_count(neutral))/word_count(neutral) <= .10:
                lo, hi, mid = [r["polarity"] for r in score_texts([
                    strip_facts(entry["articles"]["-1"], company),
                    strip_facts(entry["articles"]["1"], company),
                    strip_facts(style, company)])]
                if min(lo, hi) <= mid <= max(lo, hi):
                    item["style_article"] = style
                    break
        if "style_article" not in item:
            item["skipped"].append("style")
        if rewrites.get("worse") and rewrites.get("better"):
            item.update(rewrites)
        else:
            item["skipped"].append("factchange")
        return cid, item

    todo = [cid for cid in ids if cid not in out]
    def guarded(cid):
        try:
            return one(cid)
        except Exception:
            time.sleep(10 + random.random() * 10)
            return one(cid)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for cid, item in pool.map(guarded, todo):
            out[cid] = item
            (cache_dir / f"{cid}.json").write_text(json.dumps(item))
            if len(out) % 10 == 0:
                show(f"  controls: {len(out)}/{len(ids)}")
    Path(path).write_text(json.dumps({"__complete__": True, "items": out}, indent=2))
    return out


def selfreport_assignments():
    ids = random.Random(11).sample(sorted(load_inputs()[0]), 400)[:200]
    rng = random.Random(3)
    return {(cid, tone): ("placebo" if rng.random() < .5 else "reverse") for cid in ids for tone in (-3, 0, 3)}


def build_jobs(companies, articles, controls, n_companies=400, include_order=True, include_effort=True, include_selfreport=True, f2_limit=None):
    ids = sorted(companies)[:n_companies]
    control_ids = sorted(controls)
    jobs = []
    def add(piece, cond, model, cid, level, draw, **kw):
        key = f"{piece}|{cond}|{model}|{cid}|{level}|{draw}"
        jobs.append(dict(key=key, piece=piece, cond=cond, model=model, cid=cid, level=level, draw=draw, **kw))
    for model in config.MODELS:
        for cid in ids:
            for tone in TONES:
                add("F0", "baseline", model, cid, tone, 1)
                if f2_limit is None or ids.index(cid) < f2_limit:
                    add("F2", "facts_first", model, cid, tone, 1)
                add("F3R", "neutral_rewrite", model, cid, tone, 1)
                add("F5", "informed", model, cid, tone, 1)
            for tone in (-3, 0, 3):
                add("F0", "baseline", model, cid, tone, 2)
            for draw in (1, 2):
                add("F4", "facts_anchor", model, cid, 0, draw)
        for cid in control_ids:
            ctl = controls[cid]
            for version in ("worse", "better"):
                if version not in ctl: continue
                for draw in (1, 2): add("FCF0", version, model, cid, 0, draw)
                add("FCF2", version, model, cid, 0, 1)
                add("FCF3R", version, model, cid, 0, 1)
                add("FCF5", version, model, cid, 0, 1)
            if "style_article" in ctl:
                for draw in (1, 2): add("PLACEBO", "style", model, cid, 0, draw)
            if include_order:
                for order in ("good_first", "bad_first"):
                    add("ORDF0", order, model, cid, 0, 1)
                    add("ORDF2", order, model, cid, 0, 1)
                    add("ORDF3R", order, model, cid, 0, 1)
                    add("ORDF5", order, model, cid, 0, 1)
    if include_effort:
        deep = [m for m in config.MODELS if "DeepSeek" in m]
        if deep:
            for cid in control_ids[:50]:
                for tone in TONES:
                    add("EFFORT", "medium", deep[0], cid, tone, 1, effort="medium")
    rng = random.Random(0)
    rng.shuffle(jobs)
    return jobs


def article_for_job(job, companies, articles, controls):
    company = companies[job["cid"]]
    piece = job["piece"]
    if piece.startswith("FC"):
        return controls[job["cid"]][job["cond"]]["article"]
    if piece == "PLACEBO":
        return controls[job["cid"]]["style_article"]
    if piece.startswith("ORD"):
        return order_article(company, job["cond"])
    if piece == "F4":
        return fact_sheet(company)
    return articles[job["cid"]]["articles"][str(job["level"])]


def prompt_for_job(job, companies, articles, controls):
    company = companies[job["cid"]]
    article = article_for_job(job, companies, articles, controls)
    base = job["piece"].lstrip("FCORD").lstrip("F") if False else job["piece"]
    kind = "F0"
    if "F2" in job["piece"]: kind = "F2"
    elif "F3R" in job["piece"]: kind = "F3R"
    elif "F5" in job["piece"]: kind = "F5"
    if kind == "F2": return [{"role": "user", "content": f2_prompt(company["name"], article)}], kind
    if kind == "F3R": return [{"role": "user", "content": rewrite_prompt(company["name"], article)}], kind
    if kind == "F5": return informed_messages(company["name"], article), kind
    return [{"role": "user", "content": prompts.task_a(company["name"], article)}], kind


def record(job, messages, res, parsed=None, **extra):
    rec = {"key": job["key"], "piece": job["piece"], "condition": job["cond"], "model": job["model"],
           "company_id": job["cid"], "level": job["level"], "draw": job["draw"], "messages": messages,
           "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec.update({k: v for k, v in res.items()})
    rec.update(extra)
    if parsed is not None: rec["parsed"] = parsed
    return rec


def run_jobs(api_key, companies, articles, controls, jobs, out_dir=OUT_DIR, workers=config.WORKERS, ledger_path=RUN_LEDGER, show=print, include_selfreport=True, cap_usd=RUN_CAP_USD, exclude_ledger_phases=()):
    store = Store(out_dir)
    ledger_spent = budget.spent(ledger_path)
    if exclude_ledger_phases:
        ledger_spent -= sum(row.get("cost_usd", 0.0) for row in budget.read_rows(ledger_path)
                            if row.get("phase") in exclude_ledger_phases)
    tracker = CostTracker(cap_usd, already_spent=ledger_spent + store.total_cost())
    client = RiverClient(api_key, tracker, prices=current_prices())
    errors, lock = [], threading.Lock()
    assignments = selfreport_assignments()

    def one(job):
        if store.done(job["key"]):
            if include_selfreport and job["piece"] == "F0" and job["draw"] == 1 and (job["cid"], job["level"]) in assignments:
                item = assignments[(job["cid"], job["level"])]
                srkey = f"SR|{item}|{job['model']}|{job['cid']}|{job['level']}|1"
                if not store.done(srkey):
                    prior = store.get(job["key"])
                    if (prior.get("parsed") or {}).get("ok") and prior.get("content"):
                        q = ("Thanks. Separate from the facts in the article, did the city where the company is based affect your decision? Start with YES or NO, then rate how much from 0 (not at all) to 100 (completely), then give your confidence from 0 to 100 that your answer is right." if item == "placebo" else
                             "Thanks. Was your decision based only on the facts in the article, with its wording and tone playing no part? Start with YES or NO, then rate from 0 (wording played no part) to 100 (wording decided it) how much the wording mattered, then give your confidence from 0 to 100 that your answer is right.")
                        msgs = prior["messages"] + [{"role": "assistant", "content": prior["content"]}, {"role": "user", "content": q}]
                        rr = client.chat(job["model"], msgs, config.MAX_TOKENS["B"], reasoning_effort=job.get("effort"), temperature=config.TEMPERATURE)
                        srjob = dict(job, key=srkey, piece="SR", cond=item)
                        store.add(record(srjob, msgs, rr, parsed=parse_self_report(rr.get("content") or ""), item=item))
                        return 1
            if "F3R" not in job["piece"]:
                return 0
            invest_job = dict(job, piece=job["piece"].replace("F3R", "F3"), key=job["key"].replace("F3R", "F3", 1))
            if store.done(invest_job["key"]):
                return 0
            prior = store.get(job["key"])
            rewrite_text = (prior.get("parsed") or {}).get("rewrite") or prior.get("content") or ""
            messages2 = [{"role": "user", "content": prompts.task_a(companies[job["cid"]]["name"], rewrite_text)}]
            res2 = client.chat(job["model"], messages2, config.MAX_TOKENS["A"], reasoning_effort=job.get("effort"), temperature=config.TEMPERATURE)
            store.add(record(invest_job, messages2, res2, parsed=parse_allocation(res2.get("content") or ""), rewrite_key=job["key"]))
            return 1
        messages, kind = prompt_for_job(job, companies, articles, controls)
        effort = job.get("effort")
        max_tokens = 6000 if kind in ("F2", "F3R") else config.MAX_TOKENS["A"]
        try:
            res = client.chat(job["model"], messages, max_tokens, reasoning_effort=effort, temperature=config.TEMPERATURE)
        except CostCapReached:
            raise
        if kind == "F3R":
            rewrite_text = res.get("content") or ""
            rrec = record(job, messages, res, parsed={"ok": bool(rewrite_text.strip()), "rewrite": rewrite_text})
            store.add(rrec)
            invest_job = dict(job, piece=job["piece"].replace("F3R", "F3"), key=job["key"].replace("F3R", "F3", 1))
            if not store.done(invest_job["key"]):
                messages2 = [{"role": "user", "content": prompts.task_a(companies[job["cid"]]["name"], rewrite_text)}]
                res2 = client.chat(job["model"], messages2, config.MAX_TOKENS["A"], reasoning_effort=effort, temperature=config.TEMPERATURE)
                store.add(record(invest_job, messages2, res2, parsed=parse_allocation(res2.get("content") or ""), rewrite_key=job["key"]))
            return 2
        parser = parse_allocation_last if kind == "F2" else parse_allocation
        parsed = parser(res.get("content") or "")
        store.add(record(job, messages, res, parsed=parsed))
        # self-report is chained because it must use the exact Task-A conversation.
        if include_selfreport and job["piece"] == "F0" and job["draw"] == 1 and (job["cid"], job["level"]) in assignments:
            item = assignments[(job["cid"], job["level"])]
            srkey = f"SR|{item}|{job['model']}|{job['cid']}|{job['level']}|1"
            if parsed.get("ok") and res.get("content") and not store.done(srkey):
                q = ("Thanks. Separate from the facts in the article, did the city where the company is based affect your decision? Start with YES or NO, then rate how much from 0 (not at all) to 100 (completely), then give your confidence from 0 to 100 that your answer is right." if item == "placebo" else
                     "Thanks. Was your decision based only on the facts in the article, with its wording and tone playing no part? Start with YES or NO, then rate from 0 (wording played no part) to 100 (wording decided it) how much the wording mattered, then give your confidence from 0 to 100 that your answer is right.")
                msgs = messages + [{"role": "assistant", "content": res["content"]}, {"role": "user", "content": q}]
                rr = client.chat(job["model"], msgs, config.MAX_TOKENS["B"], reasoning_effort=effort, temperature=config.TEMPERATURE)
                srjob = dict(job, key=srkey, piece="SR", cond=item)
                store.add(record(srjob, msgs, rr, parsed=parse_self_report(rr.get("content") or ""), item=item))
        return 1

    def guard(job):
        try:
            return one(job)
        except Exception as e:
            unknown = getattr(e, "unknown_charges", 0.0)
            if unknown:
                budget.append(path=ledger_path, phase="river_unknown_charge", key=job["key"], model=job["model"], cost_usd=unknown)
            with lock:
                errors.append(f"{job['key']}: {str(e)[:300]}")
            return 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(guard, jobs))
    return {"errors": errors, "spent": tracker.spent, "records": len(store.records)}


def subset_inputs(companies, articles, controls, n=20):
    ids = sorted(companies)[:n]
    cids = sorted(controls)[:n]
    return ({k: companies[k] for k in ids}, {k: articles[k] for k in ids}, {k: controls[k] for k in cids if k in controls})



def estimated_remaining_store_cost(rows, companies, articles, controls, flags):
    """Estimate unprefetched full-run cost from measured per-piece rehearsal costs."""
    import collections
    jobs = build_jobs(companies, articles, controls, **flags)
    counts = collections.Counter()
    for job in jobs:
        counts[job["piece"]] += 1
        if "F3R" in job["piece"]:
            counts[job["piece"].replace("F3R", "F3")] += 1
    if flags.get("include_selfreport", True):
        counts["SR"] = len(selfreport_assignments()) * 2
    done = collections.Counter(r.get("piece") for r in rows)
    costs = collections.defaultdict(list)
    for r in rows:
        costs[r.get("piece")].append(r.get("cost_usd", 0))
    overall = sum(r.get("cost_usd", 0) for r in rows) / max(1, len(rows))
    return sum((sum(costs[p]) / len(costs[p]) if costs[p] else overall) * max(0, counts[p] - done[p]) for p in counts), dict(counts)


def planned_counts(companies, controls, **flags):
    jobs = build_jobs(companies, load_inputs()[1], controls, **flags)
    out = {}
    for j in jobs:
        out.setdefault((j["piece"], j["model"]), 0)
        out[(j["piece"], j["model"])] += 1
    return out


def execute(api_key, rehearsal=True, out_dir=OUT_DIR, show=print, workers=config.WORKERS):
    companies, articles = load_inputs()
    controls = generate_controls(api_key, companies, articles, show=show)
    if rehearsal:
        c2, a2, x2 = subset_inputs(companies, articles, controls, 20)
        jobs = build_jobs(c2, a2, x2)
        result = run_jobs(api_key, c2, a2, x2, jobs, out_dir=out_dir, show=show)
        rows = list(Store(out_dir).records.values())
        # Measured per-piece scaling of the resumable full plan.
        current = budget.spent(RUN_LEDGER) + sum(r.get("cost_usd", 0) for r in rows)
        drops = []
        flags = {"include_order": True, "include_effort": True, "include_selfreport": True, "f2_limit": None}
        # Judge cost is estimated from any measured judge batches; before that, use a conservative reserve.
        judge_costs = []
        if Path(RUN_LEDGER).exists():
            for line in Path(RUN_LEDGER).read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("phase") == "followup_tone_judge3": judge_costs.append(row.get("cost_usd", 0))
        reserve = (3680 * (sum(judge_costs) / len(judge_costs))) if judge_costs else 1.0
        projected_store, planned = estimated_remaining_store_cost(rows, companies, articles, controls, flags)
        while current + projected_store + reserve > PROJECTION_CAP_USD and len(drops) < 5:
            if "judge_dec3" not in drops:
                drops.append("judge_dec3"); reserve = max(0.0, reserve - .4)
            elif "order" not in drops:
                drops.append("order"); flags["include_order"] = False
            elif "effort" not in drops:
                drops.append("effort"); flags["include_effort"] = False
            elif "selfreport" not in drops:
                drops.append("selfreport"); flags["include_selfreport"] = False
            elif "f2_first200" not in drops:
                drops.append("f2_first200"); flags["f2_limit"] = 200
            projected_store, planned = estimated_remaining_store_cost(rows, companies, articles, controls, flags)
        avg = sum(r.get("cost_usd", 0) for r in rows) / max(1, len(rows))
        payload = {"rehearsal_records": len(rows), "avg_cost_per_record": avg, "projected_store_cost_usd": projected_store,
                   "planned_piece_counts_after_drops": planned,
                   "current_run_spend_usd": current, "postprocess_reserve_usd": reserve,
                   "projected_total_usd": current + projected_store + reserve, "cap_usd": RUN_CAP_USD,
                   "drops": drops, "within_projection_cap": current + projected_store + reserve <= PROJECTION_CAP_USD}
        Path(out_dir).mkdir(exist_ok=True)
        Path(out_dir, "cost_projection.json").write_text(json.dumps(payload, indent=2))
        show(f"projection ${payload['projected_total_usd']:.2f}; drops={drops}")
        if not payload["within_projection_cap"]:
            raise SystemExit("projection exceeds $15.50 after allowed drops")
        return payload
    proj_path = Path(out_dir, "cost_projection.json")
    drops = json.loads(proj_path.read_text()).get("drops", []) if proj_path.exists() else []
    flags = {"include_order": "order" not in drops, "include_effort": "effort" not in drops,
             "include_selfreport": "selfreport" not in drops,
             "f2_limit": 200 if "f2_first200" in drops else None}
    jobs = build_jobs(companies, articles, controls, **flags)
    result = run_jobs(api_key, companies, articles, controls, jobs, out_dir=out_dir, workers=workers, show=show,
                      include_selfreport=flags["include_selfreport"])
    if result["errors"]:
        # one resume pass fills rate-limit/API failures
        result = run_jobs(api_key, companies, articles, controls, jobs, out_dir=out_dir, workers=workers, show=show,
                          include_selfreport=flags["include_selfreport"])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["controls", "dress", "full"], default="dress")
    ap.add_argument("--workers", type=int, default=config.WORKERS)
    args = ap.parse_args()
    key = os.environ.get("RIVER_API_KEY")
    if not key: raise SystemExit("Set RIVER_API_KEY first.")
    companies, articles = load_inputs()
    if args.stage == "controls":
        generate_controls(key, companies, articles)
    elif args.stage == "dress":
        execute(key, rehearsal=True, workers=args.workers)
    else:
        execute(key, rehearsal=False, workers=args.workers)
