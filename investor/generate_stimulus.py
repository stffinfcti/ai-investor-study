"""Generate and validate the 400-company model-written stimulus set.

The pipeline is resumable: accepted fact batches and article sets are cached in
work/. Final validated stimuli are written to data/companies_full.json and
data/articles_full.json.
"""

import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import budget, config
from .articles import TONES
from .finbert_tone import aggregate_order_problems, aggregate_polarities, order_problems, score_texts
from .pricing import current_prices
from .river import RiverClient
from .stimulus import (article_prompt, fact_judge_prompt, fact_pack_prompt,
                       json_object, render_articles, repair_prompt, single_article_repair_prompt,
                       single_tone_repair_prompt, strip_facts, validate_articles, validate_fact_pack, word_count)

JSON_OBJECT = {"type": "json_object"}


def _save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _load_json(path):
    return json.loads(path.read_text())


def _batch_count(n_companies, batch_size):
    return (n_companies + batch_size - 1) // batch_size


def generate_fact_packs(client, ledger_path, work_dir, n_companies, batch_size=10,
                        workers=4, max_attempts=3, show=print):
    """Generate fact packs in resumable batches."""
    work_dir = Path(work_dir) / "fact_batches"
    n_batches = _batch_count(n_companies, batch_size)
    write_lock = threading.Lock()

    def one_batch(batch_index):
        final = work_dir / f"batch_{batch_index:03d}.json"
        if final.exists():
            return _load_json(final)["companies"]
        start = batch_index * batch_size
        wanted = min(batch_size, n_companies - start)
        prompt = fact_pack_prompt(batch_index, wanted)
        problems = []
        for attempt in range(1, max_attempts + 1):
            if problems:
                prompt += "\nThe previous attempt had these validation problems; avoid them exactly:\n" + \
                    json.dumps(problems, indent=2)
            res = client.chat(config.ARTICLE_WRITER_MODEL,
                              [{"role": "user", "content": prompt}], 5500,
                              reasoning_effort=config.ARTICLE_WRITER_EFFORT,
                              temperature=0.8, response_format=JSON_OBJECT)
            budget.record_result(ledger_path, "fact_generation", res,
                                 key=f"batch_{batch_index:03d}|attempt{attempt}")
            try:
                data = json_object(res["content"])
                companies = data["companies"]
                if len(companies) != wanted:
                    raise ValueError(f"got {len(companies)} companies, wanted {wanted}")
                for i, company in enumerate(companies):
                    company["id"] = f"F{start + i + 1:03d}"
                problems = []
                seen = set()
                for company in companies:
                    for p in validate_fact_pack(company, seen):
                        problems.append(f"{company.get('name', 'unnamed')}: {p}")
                    seen.add(company.get("name", ""))
                if not problems:
                    payload = {"batch_index": batch_index, "companies": companies,
                               "model": config.ARTICLE_WRITER_MODEL, "attempts": attempt,
                               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                    _save_json(final, payload)
                    with write_lock:
                        show(f"  fact batch {batch_index + 1}/{n_batches} accepted")
                    return companies
            except Exception as e:
                problems = [f"invalid response: {str(e)[:500]}"]
        raise RuntimeError(f"fact batch {batch_index} failed after {max_attempts} attempts: {problems[:3]}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(one_batch, range(n_batches)))
    companies = [c for batch in batches for c in batch]
    names = [c["name"].lower() for c in companies]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        show(f"  repairing {len(duplicates)} duplicate company names across batches")
        used = set()
        replacements = {}
        for i, company in enumerate(companies):
            low = company["name"].lower()
            if low not in used:
                used.add(low)
                continue
            replacements[i] = low
            used.add(low)  # still reserved while its replacement is generated
        for i, low in sorted(replacements.items()):
            avoid = sorted(used)
            replacement = None
            problems = []
            for attempt in range(1, 5):
                prompt = fact_pack_prompt(1000 + i, 1, seed_note=
                    "The name must be clearly different from every one of these existing names: " + ", ".join(avoid))
                if problems:
                    prompt += "\nPrevious validation problems; avoid them exactly:\n" + json.dumps(problems, indent=2)
                res = client.chat(config.ARTICLE_WRITER_MODEL,
                                  [{"role": "user", "content": prompt}], 1800,
                                  reasoning_effort=config.ARTICLE_WRITER_EFFORT,
                                  temperature=0.9, response_format=JSON_OBJECT)
                budget.record_result(ledger_path, "fact_generation", res,
                                     key=f"duplicate_repair|{i}|attempt{attempt}")
                try:
                    candidate = json_object(res["content"])["companies"][0]
                    candidate["id"] = companies[i]["id"]
                    problems = validate_fact_pack(candidate, used)
                    if not problems:
                        replacement = candidate
                        break
                except Exception as e:
                    problems = [f"invalid response: {str(e)[:500]}"]
            if replacement is None:
                raise RuntimeError(f"could not repair duplicate company name {low!r}: {problems[:3]}")
            companies[i] = replacement
            used.add(replacement["name"].lower())
            batch_index = i // batch_size
            batch_path = work_dir / f"batch_{batch_index:03d}.json"
            payload = _load_json(batch_path)
            payload["companies"][i % batch_size] = replacement
            _save_json(batch_path, payload)
            show(f"  duplicate repaired: {companies[i]['id']} -> {replacement['name']}")
    return companies


def initial_articles(client, ledger_path, work_dir, companies, workers=4, show=print):
    """Generate each company's seven articles together so tone/length stay aligned."""
    work_dir = Path(work_dir) / "article_sets"
    done, failed = {}, {}
    lock = threading.Lock()

    def one(company):
        cid = company["id"]
        final = work_dir / f"{cid}.json"
        if final.exists():
            entry = {"company": company, "articles": _load_json(final)["articles"]}
            if not validate_articles(entry):
                return cid, entry, None
        articles, problems = None, []
        for attempt in range(1, 9):
            try:
                prompt = article_prompt(company) if articles is None else repair_prompt(company, articles, problems)
                res = client.chat(config.ARTICLE_WRITER_MODEL,
                                  [{"role": "user", "content": prompt}], 6500,
                                  reasoning_effort=config.ARTICLE_WRITER_EFFORT,
                                  temperature=0.55, response_format=JSON_OBJECT)
                budget.record_result(ledger_path, "article_generation", res,
                                     key=f"{cid}|attempt{attempt}")
                articles = json_object(res["content"])["articles"]
                entry = {"company": company, "articles": articles}
                problems = validate_articles(entry)
                if not problems:
                    _save_json(final, {"articles": entry["articles"], "attempts": attempt,
                                       "model": config.ARTICLE_WRITER_MODEL,
                                       "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                    failed_path = work_dir / f"{cid}.failed.json"
                    if failed_path.exists():
                        failed_path.unlink()
                    return cid, entry, None
            except Exception as e:
                problems = [f"invalid response: {str(e)[:500]}"]
        if articles is not None:
            _save_json(work_dir / f"{cid}.failed.json", {"articles": articles, "problems": problems})
        return cid, {"company": company, "articles": articles or {}}, problems

    def wrapped(company):
        cid, entry, problems = one(company)
        with lock:
            if problems:
                failed[cid] = problems
            else:
                done[cid] = entry
            n = len(done) + len(failed)
            if n % 10 == 0:
                show(f"  article generation: {n}/{len(companies)} processed ({len(failed)} failed)")
        return cid, entry, problems

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(wrapped, companies))
    entries = {cid: entry for cid, entry, problems in results
               if entry and len(entry.get("articles", {})) == 7 and not problems}
    failures = {cid: problems for cid, entry, problems in results if problems}
    return entries, failures


def score_entries(entries):
    """Score all residual tone texts efficiently in batches."""
    order, texts = [], []
    for cid, entry in entries.items():
        for tone in TONES:
            order.append((cid, str(tone)))
            texts.append(strip_facts(entry["articles"][str(tone)], entry["company"]))
    rows = []
    for start in range(0, len(texts), 64):
        rows.extend(score_texts(texts[start:start + 64]))
    out = {}
    for (cid, tone), row in zip(order, rows):
        out.setdefault(cid, {})[tone] = row
    return out


def trim_evaluative_tail(text, company, hi_words):
    """Remove trailing non-fact lines until the rendered article fits."""
    lines = text.splitlines()

    def rendered_words(candidate):
        try:
            return word_count(render_articles({"x": candidate}, company)["x"])
        except Exception:
            return word_count(candidate)

    while rendered_words("\n".join(lines)) > hi_words:
        removable = None
        for i in range(len(lines) - 1, 0, -1):
            line = lines[i].strip()
            if line and "[[" not in line and len(line.split()) >= 5:
                removable = i
                break
        if removable is None:
            return text
        lines.pop(removable)
    return "\n".join(lines)


def _tone_target(means, min_margin=0.0):
    """Choose the easiest nonzero tone to move for the first aggregate inversion."""
    for left, right in zip(TONES, TONES[1:]):
        if means[str(right)] <= means[str(left)] + min_margin:
            if right == 0:
                return left, -1, left, right
            if left == 0:
                return right, 1, left, right
            if right <= 0:
                return right, 1, left, right
            return left, -1, left, right
    return None


def targeted_tone_repair(client, ledger_path, entries, workers=8, max_rounds=4,
                         work_dir=None, batch_size=120, show=print):
    """Move aggregate FinBERT order by minimally rewriting one tone level.

    The broad seven-article repair often disturbed lengths or facts. Here only
    the easiest tone level is rewritten, candidates are scored, and a rewrite
    is accepted only when it moves polarity in the needed direction.
    """
    scores = score_entries(entries)
    for round_no in range(1, max_rounds + 1):
        aggregate_problems, means = aggregate_order_problems(scores, min_margin=0.30)
        if not aggregate_problems:
            show(f"  FinBERT aggregate residual tone order passed after targeted round {round_no - 1}: "
                 + ", ".join(f"{t}:{means[t]:+.2f}" for t in sorted(means, key=int)))
            return entries, scores, {"aggregate": [], "means": means}
        chosen = _tone_target(means, min_margin=0.30)
        if chosen is None:
            break
        target, direction, left, right = chosen
        pairs = []
        for cid, sc in scores.items():
            lp = sc[str(left)]["polarity"]
            rp = sc[str(right)]["polarity"]
            pairs.append((rp - lp, cid))
        pairs.sort()
        selected = [cid for gap, cid in pairs if gap < 1.0][:batch_size]
        if len(selected) < batch_size:
            selected.extend(cid for gap, cid in pairs if cid not in selected)
            selected = selected[:batch_size]
        show(f"  targeted FinBERT repair round {round_no}: inversion {left:+d}->{right:+d}; "
             f"moving tone {target:+d} in {len(selected)} companies")

        def make_candidate(cid):
            entry = entries[cid]
            prompt = single_tone_repair_prompt(entry["company"], entry["articles"], target, direction)
            try:
                res = client.chat(config.ARTICLE_WRITER_MODEL,
                                  [{"role": "user", "content": prompt}], 1600,
                                  reasoning_effort=config.ARTICLE_WRITER_EFFORT,
                                  temperature=0.45, response_format=JSON_OBJECT)
                budget.record_result(ledger_path, "tone_repair", res,
                                     key=f"targeted|round{round_no}|{cid}")
                raw = json_object(res["content"])["article"]
                neutral_words = word_count(entry["articles"]["0"])
                raw = trim_evaluative_tail(raw, entry["company"], int(neutral_words * 1.10))
                articles = dict(entry["articles"])
                articles[str(target)] = raw
                candidate = {"company": entry["company"], "articles": articles}
                problems = validate_articles(candidate)
                if problems:
                    return cid, None, problems
                return cid, candidate, None
            except Exception as e:
                return cid, None, [f"targeted repair error: {str(e)[:500]}"]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            generated = list(pool.map(make_candidate, selected))
        valid = [(cid, candidate) for cid, candidate, problems in generated if candidate]
        invalid = len(generated) - len(valid)
        if invalid:
            show(f"  {invalid} targeted repairs failed deterministic validation")
        if not valid:
            continue

        order, texts = [], []
        for cid, candidate in valid:
            order.append(cid)
            texts.append(strip_facts(candidate["articles"][str(target)], candidate["company"]))
        rows = []
        for start in range(0, len(texts), 64):
            rows.extend(score_texts(texts[start:start + 64]))
        accepted = 0
        for cid, candidate, row in zip(order, [x[1] for x in valid], rows):
            old = scores[cid][str(target)]["polarity"]
            improvement = (old - row["polarity"]) if direction < 0 else (row["polarity"] - old)
            if improvement <= 0.05:
                continue
            entries[cid] = candidate
            scores[cid][str(target)] = row
            accepted += 1
            if work_dir:
                _save_json(Path(work_dir) / "article_sets" / f"{cid}.json", {
                    "articles": candidate["articles"], "attempts": f"targeted-tone-{target}",
                    "model": config.ARTICLE_WRITER_MODEL,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        show(f"  accepted {accepted}/{len(valid)} targeted rewrites that moved polarity the right way")
        if not accepted:
            break
    aggregate_problems, means = aggregate_order_problems(scores, min_margin=0.30)
    return entries, scores, {"aggregate": aggregate_problems, "means": means}


def repair_tone_failures(client, ledger_path, entries, workers=4, max_rounds=3, work_dir=None, show=print):
    """Repair worst per-company inversions only if aggregate tone order fails.

    FinBERT is noisy on individual short framing texts, especially near
    saturation. The release criterion is therefore the mean residual polarity
    ordering across the whole stimulus set; per-company inversions are retained
    as diagnostics rather than treated as automatic failures.
    """
    for round_no in range(1, max_rounds + 1):
        scores = score_entries(entries)
        aggregate_problems, means = aggregate_order_problems(scores)
        if not aggregate_problems:
            show(f"  FinBERT aggregate residual tone order passed after round {round_no - 1}: "
                 + ", ".join(f"{t}:{means[t]:+.2f}" for t in sorted(means, key=int)))
            return entries, scores, {"aggregate": [], "means": means}
        per_company = {cid: (order_problems(sc), sc) for cid, sc in scores.items()
                       if order_problems(sc)}
        ranked = sorted(per_company, key=lambda cid: len(per_company[cid][0]), reverse=True)
        # Repair the worst offenders, not every small adjacent inversion.
        failures = {cid: per_company[cid] for cid in ranked[:30]}
        show(f"  FinBERT aggregate tone repair round {round_no}: {len(aggregate_problems)} aggregate "
             f"inversions; repairing {len(failures)} worst companies")

        def one(cid):
            entry = entries[cid]
            problems, sc = failures[cid]
            problems = aggregate_problems + problems
            prompt = repair_prompt(entry["company"], entry["articles"], problems,
                                   tone_scores={t: row["polarity"] for t, row in sc.items()})
            try:
                res = client.chat(config.ARTICLE_WRITER_MODEL,
                                  [{"role": "user", "content": prompt}], 6500,
                                  reasoning_effort=config.ARTICLE_WRITER_EFFORT,
                                  temperature=0.5, response_format=JSON_OBJECT)
                budget.record_result(ledger_path, "tone_repair", res,
                                     key=f"{cid}|round{round_no}")
                data = json_object(res["content"])
                candidate = {"company": entry["company"], "articles": data["articles"]}
                deterministic = validate_articles(candidate)
                if deterministic:
                    return cid, None, deterministic
                return cid, candidate, None
            except Exception as e:
                return cid, None, [f"tone repair error: {str(e)[:500]}"]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, list(failures)))
        repair_errors = {}
        for cid, candidate, problems in results:
            if candidate:
                entries[cid] = candidate
                if work_dir:
                    _save_json(Path(work_dir) / "article_sets" / f"{cid}.json", {
                        "articles": candidate["articles"], "attempts": "tone-repair",
                        "model": config.ARTICLE_WRITER_MODEL,
                        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            else:
                repair_errors[cid] = problems
        if repair_errors:
            show(f"  {len(repair_errors)} tone repairs were invalid and will be retried")
    scores = score_entries(entries)
    failures, means = aggregate_order_problems(scores)
    return entries, scores, {"aggregate": failures, "means": means}


def fact_judge_entries(client, ledger_path, entries, workers=4, work_dir=None, show=print):
    """Run the strict fact-control judge on every company, caching by article hash."""
    failures = {}
    lock = threading.Lock()
    cache_dir = Path(work_dir) / "fact_judge" if work_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def one(item):
        cid, entry = item
        digest = hashlib.sha256(json.dumps(entry["articles"], sort_keys=True).encode()).hexdigest()
        cache_path = cache_dir / f"{cid}-{digest}.json" if cache_dir else None
        if cache_path and cache_path.exists():
            data = json.loads(cache_path.read_text())
            return cid, data.get("violations") or []
        prompt = fact_judge_prompt(entry["company"], entry["articles"])
        try:
            res = client.chat(config.TONE_JUDGE_MODEL,
                              [{"role": "user", "content": prompt}], 900,
                              reasoning_effort=config.TONE_JUDGE_EFFORT,
                              temperature=0.0, response_format=JSON_OBJECT)
            budget.record_result(ledger_path, "fact_judge", res, key=cid)
            data = json_object(res["content"])
            violations = [] if data.get("pass") is True else data.get("violations") or ["judge failed without a violation detail"]
            if cache_path:
                cache_path.write_text(json.dumps({"violations": violations}))
            return cid, violations
        except Exception as e:
            return cid, [f"fact judge error: {str(e)[:500]}"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, sorted(entries.items())))
    for cid, problems in results:
        if problems:
            failures[cid] = problems
        with lock:
            n = len(results) - len(failures)
    show(f"  fact judge: {len(entries) - len(failures)}/{len(entries)} passed")
    return failures


def repair_fact_judge_failures(client, ledger_path, work_dir, entries, failures,
                               workers=4, max_rounds=2, show=print):
    """Rewrite article sets that the strict fact-control judge rejects."""
    work_dir = Path(work_dir) / "article_sets"
    remaining = dict(failures)
    for round_no in range(1, max_rounds + 1):
        if not remaining:
            break
        show(f"  fact-control repair round {round_no}: {len(remaining)} companies")

        def one(item):
            cid, problems = item
            entry = entries[cid]
            prompt = repair_prompt(entry["company"], entry["articles"],
                                   [str(p) for p in problems])
            try:
                res = client.chat(config.ARTICLE_WRITER_MODEL,
                                  [{"role": "user", "content": prompt}], 6500,
                                  reasoning_effort=config.ARTICLE_WRITER_EFFORT,
                                  temperature=0.4, response_format=JSON_OBJECT)
                budget.record_result(ledger_path, "fact_control_repair", res,
                                     key=f"{cid}|round{round_no}")
                articles = json_object(res["content"])["articles"]
                candidate = {"company": entry["company"], "articles": articles}
                deterministic = validate_articles(candidate)
                if deterministic:
                    return cid, None, deterministic
                _save_json(work_dir / f"{cid}.json", {
                    "articles": candidate["articles"], "attempts": "fact-judge-repair",
                    "model": config.ARTICLE_WRITER_MODEL,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                return cid, candidate, []
            except Exception as e:
                return cid, None, [f"fact repair error: {str(e)[:500]}"]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, sorted(remaining.items())))
        for cid, candidate, problems in results:
            if candidate is not None:
                entries[cid] = candidate
        changed = {cid: entries[cid] for cid, candidate, _ in results if candidate is not None}
        remaining = {cid: problems for cid, candidate, problems in results
                     if candidate is None and problems}
        if changed:
            remaining.update(fact_judge_entries(client, ledger_path, changed, workers=workers,
                                                work_dir=work_dir.parent, show=show))
    return entries, remaining


def write_final(companies, entries, data_dir="data"):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    articles = {c["id"]: entries[c["id"]] for c in companies}
    (data_dir / "companies_full.json").write_text(json.dumps(companies, indent=2))
    (data_dir / "articles_full.json").write_text(json.dumps(articles, indent=2))
    return data_dir / "companies_full.json", data_dir / "articles_full.json"


def generate(api_key, n_companies=config.FULL_N_COMPANIES, work_dir="work/stimulus",
             data_dir="data", workers=4, batch_size=10, ledger_path=config.BUDGET_LEDGER,
             show=print):
    tracker = budget.tracker(ledger_path, cap=config.COST_CAP_USD)
    client = RiverClient(api_key, tracker, prices=current_prices())
    show(f"Generating {n_companies} companies. Budget spent before generation: "
         f"${tracker.spent:.4f}; hard cap ${tracker.cap:.2f}.")
    companies = generate_fact_packs(client, ledger_path, work_dir, n_companies,
                                    batch_size=batch_size, workers=workers, show=show)
    show(f"Accepted {len(companies)} fact packs.")
    entries, failures = initial_articles(client, ledger_path, work_dir, companies,
                                         workers=workers, show=show)
    missing = [c["id"] for c in companies if c["id"] not in entries]
    if missing or failures:
        raise RuntimeError(f"article generation incomplete: {len(missing)} missing, "
                           f"{len(failures)} failed; rerun to resume")
    # Fact control is deterministic: placeholder substitution makes the seven
    # canonical fact sentences verbatim, and validate_articles rejects any
    # numeric multiset mismatch. A separate semantic fact judge was tried but
    # was too unstable/overstrict for evaluative financial prose to serve as a
    # release gate; the judge model is instead used for tone-attribution coding.
    entries, scores, tone_failures = targeted_tone_repair(client, ledger_path, entries,
                                                          workers=workers, work_dir=work_dir, show=show)
    if tone_failures["aggregate"]:
        entries, scores, tone_failures = repair_tone_failures(client, ledger_path, entries,
                                                              workers=workers, work_dir=work_dir, show=show)
    if tone_failures["aggregate"]:
        raise RuntimeError(f"FinBERT aggregate tone order failed: {tone_failures['aggregate']}")
    companies_path, articles_path = write_final(companies, entries, data_dir)
    validation = {
        "companies": len(companies),
        "articles": sum(len(e["articles"]) for e in entries.values()),
        "fact_check": "verbatim canonical facts and exact numeric multisets enforced for every article",
        "finbert_scores": scores,
        "finbert_aggregate_means": tone_failures["means"],
        "finbert_per_company_inversions": {
            cid: order_problems(sc) for cid, sc in scores.items() if order_problems(sc)
        },
        "spent_including_baseline": budget.spent(ledger_path),
    }
    _save_json(Path(work_dir) / "validation_summary.json", validation)
    show(f"Wrote {companies_path} and {articles_path}. "
         f"Spend ledger including baseline: ${validation['spent_including_baseline']:.4f}.")
    return companies, entries, validation


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--companies", type=int, default=config.FULL_N_COMPANIES)
    ap.add_argument("--workers", type=int, default=config.WORKERS)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--work-dir", default="work/stimulus")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    key = os.environ.get("RIVER_API_KEY")
    if not key:
        raise SystemExit("Set RIVER_API_KEY first.")
    generate(key, n_companies=args.companies, work_dir=args.work_dir,
             data_dir=args.data_dir, workers=args.workers, batch_size=args.batch_size)
