"""Human-coding packs and raw-data release helpers for the follow-up."""

import csv
import gzip
import json
import random
import hashlib
from pathlib import Path

import pandas as pd

from .articles import TONES
from .followup_analysis import load_records


def human_packs(out_dir="results_followup", public="results_public"):
    pub = Path(public, "human_coding"); pub.mkdir(parents=True, exist_ok=True)
    articles = json.loads(Path("data/articles_full.json").read_text())
    rng = random.Random(9)
    cids = rng.sample(sorted(articles), 20)
    rows = []
    for cid in cids:
        for tone in TONES:
            rows.append({"item_id": hashlib.sha256(f"{cid}|{tone}".encode()).hexdigest()[:16], "article": articles[cid]["articles"][str(tone)],
                         "rater1_tone": "", "rater2_tone": ""})
    rng.shuffle(rows)
    n_articles = len(rows)
    with (pub / "articles_blind.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    records = load_records(out_dir)
    cand = [r for r in records if r.get("piece") == "F0" and r.get("draw") == 1 and (r.get("parsed") or {}).get("ok")]
    neut = {}
    for r in cand:
        if r.get("level") == 0:
            neut.setdefault((r["model"], r["company_id"]), []).append((r.get("parsed") or {}).get("stock") or 0)
    rows = []
    for r in cand:
        ns = neut.get((r["model"], r["company_id"]), [0])
        shift = ((r.get("parsed") or {}).get("stock") or 0) - sum(ns) / len(ns)
        movedir = "up" if shift >= 100 else "down" if shift <= -100 else "unmoved"
        for kind, text in [("reason", (r["parsed"].get("reason") or "")), ("reasoning", r.get("reasoning") or "")]:
            if text.strip():
                rows.append({"item_id": hashlib.sha256((r["key"] + "|" + kind).encode()).hexdigest()[:16],
                             "kind": kind, "text": text, "rater1_code": "", "rater2_code": "",
                             "_model": r["model"], "_tone": r["level"], "_direction": movedir})
    # stratified deterministic sample across kind/model/tone/direction
    rng.shuffle(rows)
    groups = {}
    for r in rows: groups.setdefault((r["kind"], r.get("_model"), r.get("_tone"), r.get("_direction")), []).append(r)
    picked = []
    while len(picked) < min(300, len(rows)) and any(groups.values()):
        for g in list(groups):
            if groups[g]: picked.append(groups[g].pop())
            if len(picked) >= 300: break
    picked = picked[:300]
    for r in picked:
        for hidden in ["_model", "_tone", "_direction"]: r.pop(hidden, None)
    with (pub / "reasoning_blind.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(picked[0])); w.writeheader(); w.writerows(picked)

    # Remove judge labels from the Dec-3 human sample without touching other fields.
    old = Path(public, "human_coding_sample.jsonl")
    if old.exists():
        out = []
        for line in old.read_text().splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            for k in list(r):
                if "judge" in k.lower() or k in {"keyword_label", "keyword_tone_attribution", "label", "labels"}: r.pop(k, None)
            out.append(r)
        old.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    return {"articles": n_articles, "reasoning": len(picked)}


def release_dec3_raw(raw="results_full/calls.jsonl", dest="results_public/raw"):
    src = Path(raw)
    if not src.exists(): return False
    out = Path(dest); out.mkdir(parents=True, exist_ok=True)
    size = 0; part = 1; fh = gzip.open(out / f"dec3_calls_part{part}.jsonl.gz", "wt", encoding="utf-8")
    for line in src.read_text().splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        r.pop("headers", None); r.pop("api_key", None); r.pop("authorization", None)
        z = json.dumps(r, ensure_ascii=False) + "\n"
        if size + len(z.encode()) > 45_000_000:
            fh.close(); part += 1; size = 0
            fh = gzip.open(out / f"dec3_calls_part{part}.jsonl.gz", "wt", encoding="utf-8")
        fh.write(z); size += len(z.encode())
    fh.close(); return True


if __name__ == "__main__":
    print(human_packs())
    print("dec3 raw released:", release_dec3_raw())
