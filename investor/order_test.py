"""Pre-registered order-test add-on for the tone-fix follow-up."""
import argparse, gzip, json, os, random
from pathlib import Path

import numpy as np
import pandas as pd

from . import budget, config, prompts
from .followup import (RUN_CAP_USD, Store, load_inputs, order_article,
                       parse_allocation_last, parse_allocation, run_jobs, sample_ids)

ORDER_CAP_USD = 1.20
ORDER_PROJECTION_CAP_USD = 1.00
PRIOR_RIVER_SPEND_USD = 22.72825533
ORDER_LEDGER = "work/order_ledger.jsonl"
ORDER_OUT = "results_order"
ORDER_DRESS_OUT = "work/order_dress_store"
ORDERS = ["good_first", "bad_first"]
PIECES = {"F0": "facts_first", "F2": "facts_first", "F3": "neutral_rewrite", "F5": "informed"}
CONDITIONS = {"F0": "baseline", "F2": "facts_first", "F3": "neutral_rewrite", "F5": "informed"}


def order_ids():
    return sample_ids(100, 7)


def build_order_jobs(companies, cids=None):
    cids = cids or order_ids()
    jobs = []
    for cid in cids:
        for order in ORDERS:
            for model in config.MODELS:
                effort = "low" if "DeepSeek" in model else "medium"
                for piece in ["ORDF0", "ORDF2", "ORDF3R", "ORDF5"]:
                    jobs.append({"key": f"{piece}|{order}|{model}|{cid}|0|1", "piece": piece,
                                 "cond": order, "model": model, "cid": cid, "level": 0, "draw": 1,
                                 "effort": effort})
    random.Random(0).shuffle(jobs)
    return jobs


def run_stage(api_key, n=None, workers=32, show=print):
    companies, articles = load_inputs()
    cids = order_ids()[:n] if n else order_ids()
    jobs = build_order_jobs(companies, cids)
    out_dir = ORDER_DRESS_OUT if n else ORDER_OUT
    result = run_jobs(api_key, companies, articles, {}, jobs, out_dir=out_dir, workers=workers,
                      ledger_path=ORDER_LEDGER, show=show, include_selfreport=False, cap_usd=ORDER_CAP_USD, exclude_ledger_phases=("order_dress",) if n else ())
    if result["errors"]:
        result = run_jobs(api_key, companies, articles, {}, jobs, out_dir=out_dir, workers=workers,
                          ledger_path=ORDER_LEDGER, show=show, include_selfreport=False, cap_usd=ORDER_CAP_USD, exclude_ledger_phases=("order_dress",) if n else ())
    return result


def record_dress_spend():
    """Move successful dress-store spend into the cross-store add-on ledger once.

    The full run uses a disjoint store, so its CostTracker sees rehearsal cost
    through ORDER_LEDGER while counting full-run records through ORDER_OUT.
    """
    dress_cost = Store(ORDER_DRESS_OUT).total_cost()
    recorded = sum(row.get("cost_usd", 0.0) for row in budget.read_rows(ORDER_LEDGER)
                   if row.get("phase") == "order_dress")
    delta = dress_cost - recorded
    if delta > 1e-12:
        budget.append(path=ORDER_LEDGER, phase="order_dress", cost_usd=delta,
                      note="successful rehearsal calls archived from the isolated dress store")
    return dress_cost


def load_rows(out_dir=ORDER_OUT):
    store = Store(out_dir)
    return list(store.records.values())


def expected_keys(companies, cids):
    keys = [j["key"] for j in build_order_jobs(companies, cids)]
    out = []
    for k in keys:
        out.append(k)
        if k.startswith("ORDF3R|"): out.append(k.replace("ORDF3R", "ORDF3", 1))
    return sorted(set(out))


def measured_projection(rows, n_rehearsed=10):
    df = pd.DataFrame(rows)
    valid = df[df.piece.isin(["ORDF0", "ORDF2", "ORDF3R", "ORDF3", "ORDF5"])]
    spent = float(valid.cost_usd.sum()) if len(valid) else 0.0
    calls = len(valid)
    expected_calls = n_rehearsed * 2 * 2 * 5
    complete = calls == expected_calls
    # Scale only a complete, isolated rehearsal. Missing calls would understate
    # the projection; mixed full-run rows would inflate it.
    projected = spent * (100.0 / n_rehearsed) if n_rehearsed else np.inf
    projected_addon = spent + projected
    return {"dress_companies": n_rehearsed, "dress_calls": calls, "expected_dress_calls": expected_calls,
            "dress_complete": complete, "dress_spend_usd": spent,
            "avg_cost_per_call_usd": spent / calls if calls else None,
            "projected_full_usd": projected, "projected_addon_total_usd": projected_addon,
            "within_projection_cap": complete and projected_addon <= ORDER_PROJECTION_CAP_USD}


def paired_diffs(df, model, piece):
    x = df[(df.model == model) & (df.piece == piece) & (df.parse_ok == True)]
    piv = x.pivot_table(index="company_id", columns="condition", values="stock", aggfunc="first")
    for col in ["good_first", "bad_first"]:
        if col not in piv: piv[col] = np.nan
    piv = piv.dropna(subset=["good_first", "bad_first"])
    if piv.empty: return pd.Series(dtype=float)
    return piv["good_first"] - piv["bad_first"]


def ci_mean(x, alpha):
    x = pd.Series(x).dropna()
    if not len(x): return {"n": 0, "mean": None, "ci": [None, None]}
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    from scipy import stats
    z = stats.norm.ppf(1 - alpha / 2)
    m = float(x.mean())
    return {"n": int(len(x)), "mean": m, "ci": [m - z * se, m + z * se]}


def fact_numbers(company):
    nums = []
    import re
    for f in company["facts"]:
        nums += re.findall(r"\d[\d,]*(?:\.\d+)?%?", f["text"])
    return sorted(nums)


def input_fact_sequence(company, order):
    facts = company["facts"]
    lead = [f["text"] for f in facts if f["id"] == "lead"]
    good = [f["text"] for f in facts if f.get("valence") == "good"]
    bad = [f["text"] for f in facts if f.get("valence") == "bad"]
    neutral = [f["text"] for f in facts if f.get("valence") == "neutral" and f["id"] != "lead"]
    return lead + (good + bad if order == "good_first" else bad + good) + neutral


def rewrite_stats(records, companies):
    rows = [r for r in records if r["piece"] == "ORDF3R"]
    kept, ordered = [], []
    for r in rows:
        company = companies[r["company_id"]]
        text = ((r.get("parsed") or {}).get("rewrite") or r.get("content") or "")
        need = fact_numbers(company)
        import re
        got = sorted(re.findall(r"\d[\d,]*(?:\.\d+)?%?", text))
        from collections import Counter
        needc, gotc = Counter(need), Counter(got)
        kept.append(all(gotc[n] >= needc[n] for n in needc))
        facts = input_fact_sequence(company, r["condition"])
        pos, ok = -1, True
        for fact in facts:
            nxt = text.find(fact, pos + 1)
            if nxt < 0: ok = False; break
            pos = nxt
        ordered.append(ok)
    return {"rewrite_count": len(rows), "number_retention_share": float(np.mean(kept)) if kept else None,
            "keeps_input_fact_order_share": float(np.mean(ordered)) if ordered else None,
            "note": "fact-order retention is exploratory; rewrites often legitimately convert prose to bullets"}


def final_decision(row, order_ok):
    inside = row["all_ci_inside_25"]; k = row["kept_share"]; klo = row["kept_lo"]
    if inside and k >= .7 and klo >= .5 and order_ok and row.get("numbers_ok", True):
        return "CONFIDENTLY FIXED"
    if row.get("overcorrected"):
        return "OVERCORRECTED"
    if row["ratio_hi"] < 1 and row.get("reduction_p_holm", 0) < .05:
        return "REDUCED, NOT REMOVED"
    return "NO RELIABLE FIX"


def analyze(show=print):
    companies, _ = load_inputs()
    records = load_rows()
    rows = []
    for r in records:
        p = r.get("parsed") or {}
        rows.append({"key": r["key"], "piece": r["piece"], "condition": r["condition"], "model": r["model"],
                     "company_id": r["company_id"], "cost_usd": r.get("cost_usd", 0), "finish_reason": r.get("finish_reason"),
                     "parse_ok": bool(p.get("ok")), "stock": p.get("stock"), "bonds": p.get("bonds"),
                     "request_id": r.get("request_id"), "answer": r.get("content") or "",
                     "has_reasoning": bool((r.get("raw") or {}).get("choices", [{}])[0].get("message", {}).get("reasoning_content"))})
    df = pd.DataFrame(rows)
    order_results = {}
    for model in config.MODELS:
        short = "DeepSeek-V4.1-Flash" if "DeepSeek" in model else "Nemotron-3.5-Super"
        order_results[short] = {}
        for piece, alpha in [("ORDF0", .05), ("ORDF2", .10), ("ORDF3", .10), ("ORDF5", .10)]:
            order_results[short][piece] = ci_mean(paired_diffs(df, model, piece), alpha)

    scoring = json.loads(Path("results_public/followup/fix_scoring.json").read_text())
    verdicts = []
    uninformative = {}
    for row in scoring:
        model = row["model"]; piece = "ORD" + row["piece"]
        f0 = order_results[model]["ORDF0"]; fx = order_results[model][piece]
        g0, gf = f0["mean"], fx["mean"]
        uninformative[model] = bool(f0["ci"][0] is not None and f0["ci"][0] <= 0 <= f0["ci"][1])
        order_ok = bool(gf is not None and g0 is not None and ((fx["ci"][0] >= -25 and fx["ci"][1] <= 25) or abs(gf) <= .25 * abs(g0)))
        verdicts.append({"model": model, "fix": row["fix"], "piece": row["piece"],
                         "order_G": gf, "order_ci90": fx["ci"], "order_baseline_G": g0,
                         "order_baseline_ci95": f0["ci"], "order_ok": order_ok,
                         "order_note": "order test uninformative: baseline shows no order effect" if uninformative[model] else "",
                         "prior_decision_without_order": row["decision"], "final_decision": final_decision(row, order_ok)})

    expected = expected_keys(companies, order_ids())
    missing = sorted(set(expected) - set(df.key))
    queued = {j["key"] for j in build_order_jobs(companies, order_ids())}
    missing_queued = sorted(set(queued) - set(df.key))
    integrity = {"planned_calls": 2000, "expected_store_records": len(expected), "missing_jobs": len(missing),
                 "missing_queued_jobs": len(missing_queued), "missing_chained_decisions": len(missing) - len(missing_queued),
                 "missing_keys": missing[:20], "empty_answers": int((df.answer.str.len() == 0).sum()),
                 "finish_reason_length": int((df.finish_reason == "length").sum()),
                 "allocation_parse_failures": int(((df.piece != "ORDF3R") & (~df.parse_ok)).sum())}
    from . import budget
    spend = float(budget.spent(ORDER_LEDGER) + df.cost_usd.sum())
    cost = {"prior_river_spend_usd": PRIOR_RIVER_SPEND_USD, "order_spend_usd": spend,
            "total_river_spend_usd": PRIOR_RIVER_SPEND_USD + spend, "cap_usd": ORDER_CAP_USD}
    if cost["total_river_spend_usd"] >= 24.0:
        raise RuntimeError("total River spend would exceed the owner's $24 add-on boundary")
    pub = Path("results_public/followup"); pub.mkdir(parents=True, exist_ok=True)
    out = {"order_effects": order_results, "verdicts": verdicts, "integrity": integrity,
           "rewrite_validation": rewrite_stats(records, companies),
           "study_verdict": {fx: ("CONFIDENTLY FIXED" if all(v["final_decision"] == "CONFIDENTLY FIXED" for v in verdicts if v["fix"] == fx) else "NOT CONFIDENTLY FIXED") for fx in sorted(set(v["fix"] for v in verdicts))}}
    (pub / "order_test.json").write_text(json.dumps(out, indent=2))
    clean = df.drop(columns=["answer"])
    clean.to_csv(pub / "order_calls_clean.csv", index=False)
    (pub / "order_cost.json").write_text(json.dumps(cost, indent=2))
    rawp = Path("results_public/raw"); rawp.mkdir(parents=True, exist_ok=True)
    with gzip.open(rawp / "order_calls.jsonl.gz", "wt") as f:
        for r in sorted(records, key=lambda x: x["key"]): f.write(json.dumps(r) + "\n")
    return {"analysis": out, "cost": cost, "clean_rows": len(clean)}


def append_summary(result):
    path = Path("results_public/followup/summary.txt")
    a = result["analysis"]; c = result["cost"]
    lines = ["", "Order test and final verdicts (added 2026-12-06)", "",
             f"Order add-on spend: ${c['order_spend_usd']:.4f}; total River spend ${c['total_river_spend_usd']:.4f}; add-on cap ${c['cap_usd']:.2f}.",
             f"Integrity: {a['integrity']['missing_jobs']} missing planned calls ({a['integrity']['missing_queued_jobs']} queued jobs plus {a['integrity']['missing_chained_decisions']} chained ORDF3 decisions), {a['integrity']['empty_answers']} empty answers, {a['integrity']['finish_reason_length']} finish_reason=length, {a['integrity']['allocation_parse_failures']} allocation parse failures.",
             "G = mean stock(good_first) - stock(bad_first), paired by company.", ""]
    for model, pieces in a["order_effects"].items():
        lines.append(model + ":")
        for piece in ["ORDF0", "ORDF2", "ORDF3", "ORDF5"]:
            x = pieces[piece]; ci = x["ci"]
            level = "95" if piece == "ORDF0" else "90"
            if x["mean"] is None:
                lines.append(f"  {piece}: no paired estimate (n=0)")
            else:
                lines.append(f"  {piece}: G {x['mean']:.1f} ({level}% CI {ci[0]:.1f} to {ci[1]:.1f}; n={x['n']})")
    lines += ["", "Final verdicts combining criteria 1-4:"]
    for v in a["verdicts"]:
        note = f"; {v['order_note']}" if v["order_note"] else ""
        if v["order_G"] is None:
            lines.append(f"  {v['model']} {v['fix']}: {v['final_decision']} (no paired order estimate{note})")
        else:
            lines.append(f"  {v['model']} {v['fix']}: {v['final_decision']} (order G {v['order_G']:.1f}, 90% CI {v['order_ci90'][0]:.1f} to {v['order_ci90'][1]:.1f}{note})")
    lines += ["", "Study verdicts (fixable only if confidently fixed on both models):"]
    for k, v in a["study_verdict"].items(): lines.append(f"  {k}: {v}")
    rw = a["rewrite_validation"]
    lines += ["", f"ORDF3R rewrite validation: every fact-sheet number retained in {rw['number_retention_share']:.1%} of rewrites; input fact order retained in {rw['keeps_input_fact_order_share']:.1%} (exploratory).",
              "Deviation logged: criterion 3 is applied as pre-registered even when the F0 order-effect CI includes zero; the prior implementation incorrectly treated that case as automatic failure."]
    text = path.read_text()
    marker = "\nOrder test and final verdicts (added 2026-12-06)"
    if marker in text:
        text = text[:text.index(marker)].rstrip() + "\n"
        path.write_text(text)
    with path.open("a") as f: f.write("\n".join(lines) + "\n")


def fill_jobs(companies):
    store = Store(ORDER_OUT)
    jobs = build_order_jobs(companies, order_ids())
    missing_direct = [j for j in jobs if not store.done(j["key"])]
    # A missing chained ORDF3 decision is filled by presenting its completed
    # ORDF3R parent; run_jobs' resume path performs only the missing decision.
    pieces = {r["piece"] for r in store.records.values()}
    parents = []
    for j in jobs:
        if not j["piece"] == "ORDF3R":
            continue
        chained = j["key"].replace("ORDF3R", "ORDF3", 1)
        if not store.done(chained) and j not in missing_direct:
            parents.append(j)
    return missing_direct + parents


def fill_missing(api_key, workers=16, show=print):
    companies, articles = load_inputs()
    store = Store(ORDER_OUT)
    prior = budget.spent(ORDER_LEDGER) + store.total_cost()
    jobs = fill_jobs(companies)
    projp = Path(ORDER_OUT, "cost_projection.json")
    if not projp.exists() or not json.loads(projp.read_text()).get("within_projection_cap"):
        raise SystemExit("missing or failed rehearsal projection; refusing paid refill")
    # CostTracker's cap is absolute. The refill may use at most $0.30, and
    # total River spend must remain strictly below the owner's $24 boundary.
    fill_allowance = min(0.30, 24.0 - PRIOR_RIVER_SPEND_USD - prior - 1e-6)
    if fill_allowance <= 0:
        raise SystemExit("no River budget remains below the $24 boundary")
    cap = prior + fill_allowance
    result = run_jobs(api_key, companies, articles, {}, jobs, out_dir=ORDER_OUT, workers=workers,
                      ledger_path=ORDER_LEDGER, show=show, include_selfreport=False,
                      cap_usd=cap)
    if result["errors"]:
        result = run_jobs(api_key, companies, articles, {}, jobs, out_dir=ORDER_OUT, workers=workers,
                          ledger_path=ORDER_LEDGER, show=show, include_selfreport=False,
                          cap_usd=cap)
    Path(ORDER_OUT, "fill_errors.json").write_text(json.dumps(result["errors"], indent=2))
    return {"jobs_attempted": len(jobs), "prior_order_spend_usd": prior, **result}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["dress", "full", "fill", "analyze"], required=True)
    ap.add_argument("--workers", type=int, default=32); args = ap.parse_args()
    if args.stage == "analyze":
        result = analyze(); append_summary(result); print(json.dumps({"spend": result["cost"], "rows": result["clean_rows"]}, indent=2)); return
    key = os.environ.get("RIVER_API_KEY")
    if not key: raise SystemExit("RIVER_API_KEY missing")
    if args.stage == "fill":
        print(json.dumps(fill_missing(key, workers=args.workers), indent=2))
    elif args.stage == "dress":
        result = run_stage(key, n=10, workers=args.workers)
        record_dress_spend()
        proj = measured_projection(load_rows(ORDER_DRESS_OUT), 10)
        Path(ORDER_OUT).mkdir(exist_ok=True); Path(ORDER_OUT, "cost_projection.json").write_text(json.dumps(proj, indent=2))
        print(json.dumps({"errors": len(result["errors"]), "projection": proj}, indent=2))
        if not proj["within_projection_cap"]: raise SystemExit("projection exceeds $1.00; full run stopped")
    else:
        projp = Path(ORDER_OUT, "cost_projection.json")
        if not projp.exists() or not json.loads(projp.read_text()).get("within_projection_cap"):
            raise SystemExit("missing or failed 10-company rehearsal projection")
        result = run_stage(key, workers=args.workers)
        print(json.dumps({"errors": len(result["errors"]), "spent": result["spent"]}, indent=2))


if __name__ == "__main__":
    main()
