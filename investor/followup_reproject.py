"""Recompute the follow-up budget projection from measured per-piece costs."""

import collections
import json
from pathlib import Path

from .followup import (PROJECTION_CAP_USD, RUN_CAP_USD, RUN_LEDGER, build_jobs,
                       load_inputs, selfreport_assignments)


def reproject(out_dir="results_followup", ledger_path=RUN_LEDGER):
    companies, articles = load_inputs()
    controls = json.loads(Path("work/followup_controls.json").read_text())
    controls = controls.get("items", controls)
    rows = [json.loads(x) for x in Path(out_dir, "calls.jsonl").read_text().splitlines() if x.strip()]
    costs = collections.defaultdict(list)
    for r in rows: costs[r.get("piece")].append(r.get("cost_usd", 0))
    avgp = {p: sum(v) / len(v) for p, v in costs.items() if v}
    base = sum(r.get("cost_usd", 0) for r in rows) / max(1, len(rows))
    done = collections.Counter(r.get("piece") for r in rows)
    current = sum(r.get("cost_usd", 0) for r in rows)
    if Path(ledger_path).exists():
        ledger_rows = [json.loads(x) for x in Path(ledger_path).read_text().splitlines() if x.strip()]
        current += sum(r.get("cost_usd", 0) for r in ledger_rows)
    else: ledger_rows = []
    judge_measured = [r.get("cost_usd", 0) for r in ledger_rows if r.get("phase") == "followup_tone_judge3"]
    judge_batch = sum(judge_measured) / len(judge_measured) if judge_measured else 0.000225
    # F0 has 11,200 reason/reasoning items; F2/F3/F5 subsets add at most 7,200.
    judge_reserve = (11200 + 7200) / 5 * judge_batch

    def estimate(flags):
        jobs = build_jobs(companies, articles, controls, **flags)
        counts = collections.Counter()
        for job in jobs:
            counts[job["piece"]] += 1
            if "F3R" in job["piece"]: counts[job["piece"].replace("F3R", "F3")] += 1
        if flags.get("include_selfreport", True): counts["SR"] = len(selfreport_assignments()) * 2
        remaining = sum((avgp.get(p, base)) * max(0, counts[p] - done[p]) for p in counts)
        return remaining, dict(counts)

    drops = []
    flags = {"include_order": True, "include_effort": True, "include_selfreport": True, "f2_limit": None}
    remaining, counts = estimate(flags)
    while current + remaining + judge_reserve > PROJECTION_CAP_USD and len(drops) < 5:
        if "judge_dec3" not in drops:
            # Dec-3 relabel is additional and not in the reserve above.
            drops.append("judge_dec3")
        elif "order" not in drops:
            drops.append("order"); flags["include_order"] = False
        elif "effort" not in drops:
            drops.append("effort"); flags["include_effort"] = False
        elif "selfreport" not in drops:
            drops.append("selfreport"); flags["include_selfreport"] = False
        else:
            drops.append("f2_first200"); flags["f2_limit"] = 200
        remaining, counts = estimate(flags)
    payload = {"rehearsal_records": 1663, "measured_piece_avg_costs": avgp,
               "current_run_spend_usd": current, "estimated_remaining_store_cost_usd": remaining,
               "measured_or_estimated_judge_batch_cost_usd": judge_batch,
               "postprocess_reserve_usd": judge_reserve,
               "projected_total_usd": current + remaining + judge_reserve,
               "cap_usd": RUN_CAP_USD, "projection_gate_usd": PROJECTION_CAP_USD,
               "drops": drops, "planned_piece_counts_after_drops": counts,
               "within_projection_cap": current + remaining + judge_reserve <= PROJECTION_CAP_USD,
               "note": "Measured per-piece projection over remaining resumable calls; Dec-3 judge relabel reserve excluded."}
    Path(out_dir, "cost_projection.json").write_text(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    print(json.dumps(reproject(), indent=2))
