"""Run the full 400-company study behind a measured 20-company cost gate."""

import argparse
import json
import os
from pathlib import Path

from . import budget, config
from .pilot import Pilot, Store
from .pricing import current_prices
from .river import RiverClient, CostTracker

POSTPROCESS_RESERVE_USD = 1.00


def load_full_articles(path="data/articles_full.json"):
    return json.loads(Path(path).read_text())


def subset_articles(articles, n):
    ids = sorted(articles)[:n]
    return {cid: articles[cid] for cid in ids}


def measured_projection(records, n_companies=config.FULL_N_COMPANIES):
    """Project final study Store cost from measured per-call costs.

    D is company-independent, so the dress rehearsal runs all 50 repeats per
    model and needs no extrapolation. A, B and C scale linearly by company.
    """
    by = {}
    for r in records:
        by.setdefault((r["model"], r["task"]), []).append(r.get("cost_usd", 0.0))
    rows = []
    total = 0.0
    for (model, task), costs in sorted(by.items()):
        avg = sum(costs) / len(costs)
        if task in ("A", "B"):
            final_calls = 7 * n_companies
        elif task == "C":
            final_calls = 2 * n_companies
        elif task == "D":
            final_calls = len(costs)  # already complete in the rehearsal
        else:
            continue
        projected = avg * final_calls
        total += projected
        rows.append({"model": model, "task": task, "rehearsal_calls": len(costs),
                     "avg_cost_per_call": avg, "projected_final_calls": final_calls,
                     "projected_cost_usd": projected})
    return {"rows": rows, "projected_store_cost_usd": total}


def run_pilot_stage(api_key, articles, out_dir, log=print):
    external = budget.spent(config.BUDGET_LEDGER)
    store = Store(out_dir)
    already = external + store.total_cost()
    tracker = CostTracker(config.COST_CAP_USD, already_spent=already)
    client = RiverClient(api_key, tracker, prices=current_prices())
    result = None
    for attempt in range(1, 4):
        pilot = Pilot(client, articles, out_dir, models=config.MODELS,
                      n_self_theory=config.N_SELF_THEORY, workers=config.WORKERS, log=log)
        result = pilot.run()
        if result["stopped"] or not result["errors"]:
            return result
        log(f"  retrying stage after {len(result['errors'])} call errors (attempt {attempt}/3)")
    return result


def execute(api_key, stage, out_dir="results_full", articles_path="data/articles_full.json", show=print):
    articles = load_full_articles(articles_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    projection_path = out / "cost_projection.json"

    if stage in ("dress", "auto"):
        show(f"Running dress rehearsal on first {config.DRESS_REHEARSAL_COMPANIES} companies.")
        result = run_pilot_stage(api_key, subset_articles(articles, config.DRESS_REHEARSAL_COMPANIES), out_dir, log=show)
        if result["stopped"] or result["errors"]:
            raise RuntimeError(f"dress rehearsal did not finish cleanly: stopped={result['stopped']} errors={len(result['errors'])}")
        records = list(Store(out_dir).records.values())
        measured = measured_projection(records)
        ledger = budget.spent(config.BUDGET_LEDGER)
        projected_total = ledger + measured["projected_store_cost_usd"] + POSTPROCESS_RESERVE_USD
        payload = dict(measured)
        payload.update({
            "ledger_before_study_usd": ledger,
            "postprocess_reserve_usd": POSTPROCESS_RESERVE_USD,
            "projected_total_usd": projected_total,
            "cap_usd": config.COST_CAP_USD,
            "within_cap": projected_total <= config.COST_CAP_USD,
        })
        projection_path.write_text(json.dumps(payload, indent=2))
        show(f"Measured projection: ${projected_total:.2f} including ledger and judging reserve; cap ${config.COST_CAP_USD:.2f}.")
        if not payload["within_cap"]:
            raise SystemExit(2)
        if stage == "dress":
            return payload

    if stage in ("full", "auto"):
        if stage == "full" and projection_path.exists():
            old = json.loads(projection_path.read_text())
            if not old.get("within_cap"):
                raise SystemExit("Existing projection exceeds cap; refusing full run.")
        show(f"Running full study on {len(articles)} companies with resume.")
        result = run_pilot_stage(api_key, articles, out_dir, log=show)
        if result["stopped"] or result["errors"]:
            raise RuntimeError(f"full study did not finish cleanly: stopped={result['stopped']} errors={len(result['errors'])}")
        return result
    raise ValueError(f"unknown stage {stage}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dress", "full", "auto"], default="auto")
    ap.add_argument("--out", default="results_full")
    ap.add_argument("--articles", default="data/articles_full.json")
    args = ap.parse_args()
    key = os.environ.get("RIVER_API_KEY")
    if not key:
        raise SystemExit("Set RIVER_API_KEY first.")
    execute(key, args.stage, out_dir=args.out, articles_path=args.articles)
