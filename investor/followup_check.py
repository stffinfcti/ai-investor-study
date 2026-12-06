"""Completion check for the resumable follow-up run."""

import json
from pathlib import Path

from .followup import build_jobs, load_inputs, selfreport_assignments
from .pilot import Store


def missing_jobs(out_dir="results_followup"):
    companies, articles = load_inputs()
    controls = json.loads(Path("work/followup_controls.json").read_text())
    controls = controls.get("items", controls)
    proj = json.loads(Path(out_dir, "cost_projection.json").read_text()) if Path(out_dir, "cost_projection.json").exists() else {}
    drops = proj.get("drops", [])
    flags = {"include_order": "order" not in drops, "include_effort": "effort" not in drops,
             "include_selfreport": "selfreport" not in drops, "f2_limit": 200 if "f2_first200" in drops else None}
    jobs = build_jobs(companies, articles, controls, **flags)
    store = Store(out_dir)
    missing = []
    for job in jobs:
        if not store.done(job["key"]):
            missing.append(job["key"])
        if "F3R" in job["piece"] and store.done(job["key"]):
            ik = job["key"].replace("F3R", "F3", 1)
            if not store.done(ik): missing.append(ik)
    if flags["include_selfreport"]:
        assignments = selfreport_assignments()
        for job in jobs:
            if job["piece"] == "F0" and job["draw"] == 1 and (job["cid"], job["level"]) in assignments and store.done(job["key"]):
                rec = store.get(job["key"])
                if (rec.get("parsed") or {}).get("ok"):
                    item = assignments[(job["cid"], job["level"])]
                    sk = f"SR|{item}|{job['model']}|{job['cid']}|{job['level']}|1"
                    if not store.done(sk): missing.append(sk)
    return sorted(set(missing))


if __name__ == "__main__":
    missing = missing_jobs()
    print(json.dumps({"missing": len(missing), "examples": missing[:10]}, indent=2))
    raise SystemExit(1 if missing else 0)
