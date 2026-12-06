"""Cohen's kappa for human-human and judge-human coding comparisons.

Usage after raters fill results_public/human_coding/reasoning_blind.csv:
    python tools/kappa.py results_public/human_coding/reasoning_blind.csv results_followup/judge3_labels.jsonl
The second argument is optional.
"""

import csv
import json
import sys
import hashlib


def cohen_kappa_with_n(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if not pairs:
        raise ValueError("no overlapping nonempty labels")
    a, b = map(list, zip(*pairs))
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in pairs) / len(pairs)
    pa = {x: a.count(x) / len(a) for x in labels}
    pb = {x: b.count(x) / len(b) for x in labels}
    pe = sum(pa[x] * pb[x] for x in labels)
    return (1.0 if pe == 1 else (po - pe) / (1 - pe)), len(pairs)


def cohen_kappa(a, b):
    return cohen_kappa_with_n(a, b)[0]


def main():
    if len(sys.argv) < 2:
        print(__doc__.strip()); return 2
    rows = list(csv.DictReader(open(sys.argv[1])))
    out = {}
    try:
        out["human_human"], out["human_n"] = cohen_kappa_with_n([r.get("rater1_code", "") for r in rows],
                                                         [r.get("rater2_code", "") for r in rows])
    except ValueError:
        out["human_human"] = None; out["human_n"] = 0
    if len(sys.argv) > 2:
        judge = {}
        for line in open(sys.argv[2]):
            if line.strip():
                r = json.loads(line); judge[hashlib.sha256(r["item_key"].encode()).hexdigest()[:16]] = r.get("judge_code")
        try:
            out["judge_rater1"], out["judge_rater1_n"] = cohen_kappa_with_n([judge.get(r.get("item_id"), "") for r in rows],
                                                                     [r.get("rater1_code", "") for r in rows])
            out["judge_rater2"], out["judge_rater2_n"] = cohen_kappa_with_n([judge.get(r.get("item_id"), "") for r in rows],
                                                                     [r.get("rater2_code", "") for r in rows])
        except ValueError:
            pass
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
