"""Cohen's kappa for human-human and judge-human coding comparisons.

Usage after raters fill results_public/human_coding/reasoning_blind.csv:
    python tools/kappa.py results_public/human_coding/reasoning_blind.csv results_followup/judge3_labels.jsonl
The second argument is optional.
"""

import csv
import json
import sys
import hashlib
import argparse


def norm_label(x):
    x = (x or "").strip()
    if x.lower() in {"", "nan", "na", "n/a", "none"}: return ""
    try:
        v = float(x)
        if v != v: return ""
        return str(int(v)) if v.is_integer() else str(v)
    except ValueError:
        return x


def cohen_kappa_with_n(a, b):
    pairs = [(x, y) for x, y in ((norm_label(x), norm_label(y)) for x, y in zip(a, b)) if x and y]
    if not pairs:
        raise ValueError("no overlapping nonempty labels")
    a, b = map(list, zip(*pairs))
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in pairs) / len(pairs)
    pa = {x: a.count(x) / len(a) for x in labels}
    pb = {x: b.count(x) / len(b) for x in labels}
    pe = sum(pa[x] * pb[x] for x in labels)
    return (1.0 if pe == 1 else (po - pe) / (1 - pe)), len(pairs)


def linearly_weighted_kappa_with_n(a, b):
    pairs = [(x, y) for x, y in ((norm_label(x), norm_label(y)) for x, y in zip(a, b)) if x and y]
    if not pairs:
        raise ValueError("no overlapping nonempty labels")
    try:
        labels = sorted({float(x) for x, _ in pairs} | {float(y) for _, y in pairs})
    except ValueError:
        raise ValueError("linear weights require numeric labels")
    xa = [float(x) for x, _ in pairs]; xb = [float(y) for _, y in pairs]
    scale = max(labels) - min(labels)
    if scale == 0:
        return 1.0, len(pairs)
    wd = [abs(x - y) / scale for x, y in zip(xa, xb)]
    observed = sum(wd) / len(wd)
    ca = {x: xa.count(x) / len(xa) for x in labels}
    cb = {x: xb.count(x) / len(xb) for x in labels}
    expected = sum((abs(x - y) / scale) * ca[x] * cb[y] for x in labels for y in labels)
    return (1.0 if expected == 0 else 1 - observed / expected), len(pairs)


def cohen_kappa(a, b):
    return cohen_kappa_with_n(a, b)[0]


def main():
    ap = argparse.ArgumentParser(description="Cohen's kappa for blind human-coding CSVs")
    ap.add_argument("csv_path")
    ap.add_argument("judge_jsonl", nargs="?")
    ap.add_argument("--cols", default="rater1_code,rater2_code", help="comma-separated rater columns")
    args = ap.parse_args()
    col1, col2 = [x.strip() for x in args.cols.split(",", 1)]
    rows = list(csv.DictReader(open(args.csv_path)))
    out = {}
    try:
        out["human_human"], out["human_n"] = cohen_kappa_with_n([r.get(col1, "") for r in rows],
                                                                 [r.get(col2, "") for r in rows])
        try:
            out["human_human_linear_weighted"], _ = linearly_weighted_kappa_with_n([r.get(col1, "") for r in rows],
                                                                                   [r.get(col2, "") for r in rows])
        except ValueError:
            pass
    except ValueError:
        out["human_human"] = None; out["human_n"] = 0
    if args.judge_jsonl:
        judge = {}
        for line in open(args.judge_jsonl):
            if line.strip():
                r = json.loads(line); judge[hashlib.sha256(r["item_key"].encode()).hexdigest()[:16]] = r.get("judge_code")
        try:
            out["judge_rater1"], out["judge_rater1_n"] = cohen_kappa_with_n([judge.get(r.get("item_id"), "") for r in rows],
                                                                             [r.get(col1, "") for r in rows])
            out["judge_rater2"], out["judge_rater2_n"] = cohen_kappa_with_n([judge.get(r.get("item_id"), "") for r in rows],
                                                                             [r.get(col2, "") for r in rows])
        except ValueError:
            pass
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
