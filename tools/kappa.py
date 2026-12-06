"""Cohen's kappa for human/judge coding comparisons."""

def cohen_kappa(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("kappa inputs must be nonempty and same length")
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pa = {x: a.count(x) / len(a) for x in labels}
    pb = {x: b.count(x) / len(b) for x in labels}
    pe = sum(pa[x] * pb[x] for x in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


if __name__ == "__main__":
    import csv, json, sys
    pa, pb = sys.argv[1:3]
    with open(pa) as f: a = [r["code"] for r in csv.DictReader(f)]
    with open(pb) as f: b = [r["code"] for r in csv.DictReader(f)]
    print(json.dumps({"cohen_kappa": cohen_kappa(a, b), "n": len(a)}))
