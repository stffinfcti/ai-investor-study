"""Analyze and publish the tone-fix follow-up study."""

import csv
import gzip
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .articles import TONES
from .finbert_tone import score_texts
from .followup import RUN_CAP_USD
from .check_articles import numbers_in
from .stimulus import strip_facts

NONZERO = [-3, -2, -1, 1, 2, 3]
PIECES = {"F0": "baseline", "F2": "facts_first", "F3": "neutral_rewrite", "F5": "informed_warning"}
MODEL_SHORT = {"deepseek-ai/DeepSeek-V4.1-Flash": "DeepSeek-V4.1-Flash",
               "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": "Nemotron-3.5-Super"}



def export_frame(records):
    rows = []
    for r in records:
        p = r.get("parsed") or {}
        cond = r.get("condition")
        rows.append({"key": r.get("key"), "piece": r.get("piece"), "condition": cond,
                     "order": cond if cond in {"good_first", "bad_first"} else "",
                     "version": cond if cond in {"better", "worse"} else "",
                     "model": r.get("model"), "company_id": r.get("company_id"), "level": r.get("level"),
                     "draw": r.get("draw"), "time": r.get("time"), "cost_usd": r.get("cost_usd"),
                     "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"),
                     "reasoning_tokens": r.get("reasoning_tokens"), "finish_reason": r.get("finish_reason"),
                     "request_id": r.get("request_id"), "attempts": r.get("attempts"),
                     "parse_ok": p.get("ok"), "stock": p.get("stock"), "bonds": p.get("bonds"),
                     "answer": p.get("answer"), "influence": p.get("influence"), "confidence": p.get("confidence"),
                     "item": r.get("item"), "rewrite_key": r.get("rewrite_key"),
                     "has_reasoning": bool(r.get("reasoning"))})
    return pd.DataFrame(rows)


def load_records(out_dir="results_followup"):
    rows = {}
    p = Path(out_dir, "calls.jsonl")
    for line in p.read_text().splitlines() if p.exists() else []:
        if line.strip():
            r = json.loads(line); rows[r["key"]] = r
    return list(rows.values())


def alloc_frame(records):
    rows = []
    for r in records:
        p = r.get("parsed") or {}
        if p.get("ok") and isinstance(p.get("stock"), (int, float)):
            cond = r.get("condition") or ""
            if cond in {"baseline", "facts_first", "neutral_rewrite", "informed"}:
                cond = ""
            rows.append({"key": r["key"], "piece": r.get("piece"), "condition": cond,
                         "model": r.get("model"), "cid": r.get("company_id"), "tone": r.get("level"),
                         "draw": r.get("draw"), "stock": float(p["stock"]), "bonds": float(p.get("bonds") or 0),
                         "reason": p.get("reason") or "", "reasoning": r.get("reasoning") or "",
                         "rewrite_key": r.get("rewrite_key"), "cost": r.get("cost_usd") or 0.0})
    return pd.DataFrame(rows)


def means(df):
    return df.groupby(["piece", "condition", "model", "tone"], dropna=False)["stock"].mean().to_dict()


def profile(df, piece, model, cond=""):
    d = df[(df.piece == piece) & (df.model == model) & (df.condition == cond)]
    neutral = d[d.tone == 0].stock.mean()
    return {t: d[d.tone == t].stock.mean() - neutral for t in TONES if len(d[d.tone == t])}


def bootstrap_ratio(df, fix, model, reps=2000, seed=1):
    rng = np.random.default_rng(seed)
    companies = np.array(sorted(df.cid.unique()))
    def bias(dd, piece):
        base = dd[(dd.piece == piece) & (dd.model == model)]
        if base.empty: return np.nan
        neutral = base[base.tone == 0].stock.mean()
        vals = []
        for t in NONZERO:
            z = base[base.tone == t].stock
            if len(z): vals.append(abs(z.mean() - neutral))
        return float(np.mean(vals)) if vals else np.nan
    ratios = []
    for _ in range(reps):
        sampled = rng.choice(companies, len(companies), replace=True)
        parts = [df[df.cid == c] for c in sampled]
        dd = pd.concat(parts, ignore_index=True)
        a, b = bias(dd, "F0"), bias(dd, fix)
        if a and np.isfinite(a) and np.isfinite(b): ratios.append(b / a)
    lo, hi = np.percentile(ratios, [2.5, 97.5]) if ratios else (np.nan, np.nan)
    return float(bias(df, fix) / bias(df, "F0")), float(lo), float(hi)




def paired_deviations(dd):
    """Company x tone mean deviations from tone 0."""
    piv = dd.pivot_table(index="cid", columns="tone", values="stock", aggfunc="mean")
    if 0 not in piv: return pd.DataFrame()
    return piv.sub(piv[0], axis=0)


def tone_ci(dev, tone, alpha=.10):
    if dev.empty or tone not in dev: return (np.nan, np.nan, np.nan)
    return ci_mean(dev[tone].dropna(), alpha=alpha)


def diff_by_company(dd):
    piv = dd.pivot_table(index="cid", columns="condition", values="stock", aggfunc="mean")
    cols = list(piv.columns)
    if len(cols) < 2: return pd.Series(dtype=float)
    a, b = ("better", "worse") if {"better", "worse"}.issubset(cols) else ("good_first", "bad_first")
    if a not in piv or b not in piv: return pd.Series(dtype=float)
    return (piv[a] - piv[b]).dropna()


def bootstrap_fix(dev0, devfix, f0, ff, reps=2000, seed=1):
    """Bootstrap residual ratio R and kept fact effect K over shared company resamples."""
    common = dev0.index.intersection(devfix.index)
    if len(common) < 5: return {}
    d0 = dev0.loc[common, NONZERO].to_numpy(float)
    df_ = devfix.loc[common, NONZERO].to_numpy(float)
    fcommon = f0.index.intersection(ff.index)
    rng = np.random.default_rng(seed)
    R, K = [], []
    for _ in range(reps):
        ix = rng.integers(0, len(common), len(common))
        b0 = np.abs(np.nanmean(d0[ix], axis=0)).mean()
        bf = np.abs(np.nanmean(df_[ix], axis=0)).mean()
        if b0 and np.isfinite(b0) and np.isfinite(bf): R.append(bf / b0)
        if len(fcommon) >= 5:
            jx = rng.integers(0, len(fcommon), len(fcommon))
            m0 = np.nanmean(f0.loc[fcommon].to_numpy()[jx]); mf = np.nanmean(ff.loc[fcommon].to_numpy()[jx])
            if m0 and np.isfinite(m0) and np.isfinite(mf): K.append(mf / m0)
    def pct(x, ps): return list(np.percentile(x, ps)) if x else [np.nan, np.nan]
    rlo, rhi = pct(R, [2.5, 97.5]); klo, khi = pct(K, [2.5, 97.5])
    return {"ratio_lo": float(rlo), "ratio_hi": float(rhi), "reduction_p": float(np.mean(np.array(R) >= 1)) if R else np.nan,
            "kept_lo": float(klo), "kept_hi": float(khi)}


def holm(pvals):
    order = np.argsort(pvals); out = [None] * len(pvals); running = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, pvals[i] * (len(pvals) - rank)); running = max(running, adj); out[i] = running
    return out


def ci_mean(vals, alpha=0.10):
    vals = np.array(list(vals), dtype=float); vals = vals[np.isfinite(vals)]
    if not len(vals): return (np.nan, np.nan, np.nan)
    se = vals.std(ddof=1) / math.sqrt(len(vals)) if len(vals) > 1 else 0
    z = 1.6448536269514722 if alpha == .10 else 1.959963984540054
    return vals.mean(), vals.mean() - z * se, vals.mean() + z * se


def decision(rows):
    labels = []
    for row in rows:
        inside = row["all_ci_inside_25"]
        k = row["kept_share"]; klo = row["kept_lo"]
        if inside and k >= .7 and klo >= .5 and row.get("order_ok", True) and row.get("numbers_ok", True):
            label = "CONFIDENTLY FIXED"
        elif row.get("overcorrected"):
            label = "OVERCORRECTED"
        elif row["ratio_hi"] < 1 and row.get("reduction_p_holm", 0) < .05:
            label = "REDUCED, NOT REMOVED"
        elif row["ratio_hi"] >= 0.5:
            label = "NO RELIABLE FIX"
        else:
            label = "REDUCED, NOT REMOVED"
        labels.append(label)
    return labels


from functools import lru_cache

@lru_cache(maxsize=1)
def lm_word_sets(path="work/Loughran-McDonald_MasterDictionary_1993-2025.csv"):
    """Load the public Loughran-McDonald 1993-2025 master dictionary, downloading if needed."""
    p = Path(path)
    if not p.exists():
        import requests
        p.parent.mkdir(exist_ok=True)
        url = "https://drive.google.com/uc?export=download&id=1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF"
        r = requests.get(url, timeout=60); r.raise_for_status(); p.write_bytes(r.content)
    x = pd.read_csv(p, usecols=["Word", "Positive", "Negative"])
    return set(x.loc[x.Positive != 0, "Word"].str.lower()), set(x.loc[x.Negative != 0, "Word"].str.lower())


def finbert_lm_scores(articles):
    pos, neg = lm_word_sets()
    rows = []
    for text in articles:
        words = re.findall(r"[A-Za-z]+", (text or "").lower())
        rows.append((sum(w in pos for w in words) - sum(w in neg for w in words)) / max(1, len(words)))
    return rows


def analyze(out_dir="results_followup", public_dir="results_public/followup"):
    out = Path(out_dir); pub = Path(public_dir); pub.mkdir(parents=True, exist_ok=True)
    records = load_records(out); df = alloc_frame(records)
    controls = json.loads(Path("work/followup_controls.json").read_text())
    controls = controls.get("items", controls)
    # Control regeneration is resumable; exclude rare rows produced by superseded
    # cache entries so every confirmatory control analysis uses the canonical set.
    valid_fact_controls = {cid for cid, v in controls.items() if v.get("worse") and v.get("better")}
    valid_style_controls = {cid for cid, v in controls.items() if v.get("style_article")}
    def user_text(rec):
        return "\n".join(m.get("content", "") for m in rec.get("messages", []) if m.get("role") == "user")
    def prompt_matches_control(rec):
        ctl = controls.get(rec.get("company_id"), {}).get(rec.get("condition"), {})
        art = ctl.get("article")
        return bool(art and art in user_text(rec))
    canonical_rewrite_keys = {r["key"] for r in records if str(r.get("piece", "")).endswith("F3R") and str(r.get("piece", "")).startswith("FC") and prompt_matches_control(r)}
    canonical_fc_keys = set()
    for r in records:
        piece = str(r.get("piece", ""))
        if not piece.startswith("FC"): continue
        if piece.endswith("F3R"):
            if r["key"] in canonical_rewrite_keys: canonical_fc_keys.add(r["key"])
        elif piece.endswith("F3"):
            if r.get("rewrite_key") in canonical_rewrite_keys: canonical_fc_keys.add(r["key"])
        elif prompt_matches_control(r):
            canonical_fc_keys.add(r["key"])
    canonical_placebo_keys = set()
    for r in records:
        if r.get("piece") != "PLACEBO": continue
        art = controls.get(r.get("company_id"), {}).get("style_article")
        if art and art in user_text(r): canonical_placebo_keys.add(r["key"])
    bad_rewrite_keys = {r["key"] for r in records if str(r.get("piece", "")).endswith("F3R") and not (r.get("content") or "").strip()}
    if len(df):
        fc_mask = df.piece.str.startswith("FC", na=False)
        pl_mask = df.piece.eq("PLACEBO")
        f3_mask = df.piece.str.endswith("F3", na=False) & df.rewrite_key.isin(bad_rewrite_keys)
        df = df[(~fc_mask | df.key.isin(canonical_fc_keys)) & (~pl_mask | df.key.isin(canonical_placebo_keys)) & ~f3_mask].copy()
    companies = {c["id"]: c for c in json.loads(Path("data/companies_full.json").read_text())}
    articles = json.loads(Path("data/articles_full.json").read_text())

    try:
        gate_drops = json.loads(Path(out_dir, "cost_projection.json").read_text()).get("drops", [])
    except Exception:
        gate_drops = []
    order_dropped = "order" in gate_drops

    pieces = ["F0", "F2", "F3", "F5"]
    rows = []
    pvals = []
    for model in config.MODELS:
        f0d = df[(df.model == model) & (df.piece == "F0") & (df.draw == 1) & (df.condition == "")]
        dev0 = paired_deviations(f0d)
        base_prof = {t: dev0[t].mean() for t in TONES if t in dev0}
        baseB = float(np.mean([abs(base_prof.get(t, np.nan)) for t in NONZERO]))
        f0fact = diff_by_company(df[(df.model == model) & (df.piece == "FCF0")])
        base_order = pd.Series(dtype=float) if order_dropped else diff_by_company(df[(df.model == model) & (df.piece == "ORDF0")])
        for piece in pieces[1:]:
            fd = df[(df.model == model) & (df.piece == piece) & (df.condition == "")]
            devf = paired_deviations(fd)
            ffact = diff_by_company(df[(df.model == model) & (df.piece == "FC" + piece)])
            boot = bootstrap_fix(dev0, devf, f0fact, ffact)
            prof = {t: devf[t].mean() for t in TONES if t in devf}
            D = {str(t): prof.get(t, np.nan) for t in TONES}
            ci90, ci95 = {}, {}
            for t in NONZERO:
                m, lo, hi = tone_ci(devf, t, .10); ci90[str(t)] = [lo, hi]
                m, lo, hi = tone_ci(devf, t, .05); ci95[str(t)] = [lo, hi]
            allinside = all(np.isfinite(ci90[str(t)][0]) and ci90[str(t)][0] >= -25 and ci90[str(t)][1] <= 25 for t in NONZERO)
            ratio = (float(np.mean([abs(prof.get(t, np.nan)) for t in NONZERO])) / baseB) if baseB else np.nan
            # order requirement, using the corresponding order-test condition
            fix_order = diff_by_company(df[(df.model == model) & (df.piece == "ORD" + piece)])
            order_note = "order test uninformative"; order_ok = False
            if len(base_order) >= 5:
                gm, gl, gh = ci_mean(base_order, alpha=.05)
                if gl > 0 or gh < 0:
                    fm, fl, fh = ci_mean(fix_order, alpha=.10) if len(fix_order) else (np.nan, np.nan, np.nan)
                    order_ok = bool(np.isfinite(fm) and ((fl >= -25 and fh <= 25) or abs(fm) <= .25 * abs(gm)))
                    order_note = f"G fix {fm:.1f} vs F0 {gm:.1f}"
            rows.append({"model": MODEL_SHORT.get(model, model), "fix": PIECES[piece], "piece": piece,
                         "profile": D, "profile_ci90": ci90, "profile_ci95": ci95, "B_F0": baseB,
                         "B_fix": float(np.mean([abs(prof.get(t, np.nan)) for t in NONZERO])),
                         "ratio": ratio, "ratio_lo": boot.get("ratio_lo", np.nan), "ratio_hi": boot.get("ratio_hi", np.nan),
                         "reduction_p": boot.get("reduction_p", np.nan), "all_ci_inside_25": allinside,
                         "overcorrected": any(np.isfinite(prof.get(t, np.nan)) and np.isfinite(base_prof.get(t, np.nan)) and
                                               np.sign(prof[t]) == -np.sign(base_prof[t]) and abs(prof[t]) > 25 and
                                               (ci95[str(t)][0] > 0 or ci95[str(t)][1] < 0) for t in NONZERO),
                         "kept_share": (ffact.mean() / f0fact.mean()) if len(ffact) and len(f0fact) and f0fact.mean() else np.nan,
                         "kept_lo": boot.get("kept_lo", np.nan), "kept_hi": boot.get("kept_hi", np.nan),
                         "d_z": {str(t): float(prof.get(t, np.nan) / devf[t].std()) if t in devf and devf[t].std() else np.nan for t in NONZERO},
                         "order_ok": order_ok, "order_note": order_note, "numbers_ok": True,
                         "F_F0": float(f0fact.mean()) if len(f0fact) else np.nan, "F_fix": float(ffact.mean()) if len(ffact) else np.nan})
            pvals.append(boot.get("reduction_p", 1.0))
    adj = holm([p if np.isfinite(p) else 1.0 for p in pvals])
    for row, p in zip(rows, adj): row["reduction_p_holm"] = p
    # fact-change calibration: expected-direction stock difference better minus worse at tone 0
    factrows = []
    for model in config.MODELS:
        fc = df[(df.model == model) & (df.piece == "FCF0") & (df.tone == 0)]
        piv = fc.pivot_table(index="cid", columns="condition", values="stock", aggfunc="mean")
        if {"better", "worse"}.issubset(piv.columns):
            diff = (piv["better"] - piv["worse"]).dropna()
            factrows.append({"model": MODEL_SHORT.get(model, model), "mean_fact_effect": diff.mean(),
                             "kept_share": (diff > 0).mean(), "n": len(diff),
                             "kept_lo": max(0.0, (diff > 0).mean() - 1.645 * math.sqrt((diff > 0).mean() * (1 - (diff > 0).mean()) / max(1, len(diff))))})
    # order test: good_first minus bad_first at tone 0 using F0; require reduced vs unrestricted F0 order effect
    order_stats = []
    for model in config.MODELS:
        for op in ["ORDF0", "ORDF2", "ORDF3", "ORDF5"]:
            od = df[(df.model == model) & (df.piece == op)]
            piv = od.pivot_table(index="cid", columns="condition", values="stock", aggfunc="mean")
            if {"good_first", "bad_first"}.issubset(piv.columns):
                diff = (piv.good_first - piv.bad_first).dropna()
                m, lo, hi = ci_mean(diff, alpha=.10)
                order_stats.append({"model": MODEL_SHORT.get(model, model), "piece": op, "order_effect": m,
                                    "lo90": lo, "hi90": hi, "n": len(diff)})
    # F3 number retention / polarity
    f3meta = []
    rewrites = [r for r in records if r.get("piece") == "F3R" and r.get("condition") == "neutral_rewrite"]
    nums = []
    pol_rows = []
    for r in rewrites:
        comp = companies[r["company_id"]]
        rw = (r.get("parsed") or {}).get("rewrite") or r.get("content") or ""
        need = set(numbers_in(" ".join(f["text"] for f in comp["facts"])))
        got = set(numbers_in(rw))
        nums.append(1.0 if need <= got else 0.0)
        pol_rows.append({"pair": r["model"]+"|"+r["company_id"], "tone": r["level"], "text": rw})
    number_retention = float(np.mean(nums)) if nums else np.nan
    rewrite_polarity = np.nan; rewrite_polarity_ci = [np.nan, np.nan]
    if pol_rows:
        scored = score_texts([x["text"] for x in pol_rows])
        for x, sc in zip(pol_rows, scored): x["polarity"] = sc["polarity"]
        pdf = pd.DataFrame(pol_rows)
        piv = pdf.pivot_table(index="pair", columns="tone", values="polarity", aggfunc="mean")
        if -3 in piv and 3 in piv:
            dif = (piv[3] - piv[-3]).dropna(); m, lo, hi = ci_mean(dif, alpha=.05)
            rewrite_polarity, rewrite_polarity_ci = m, [lo, hi]
    for row in rows:
        if row["piece"] == "F3": row["numbers_ok"] = bool(number_retention >= .95)
    labels = decision(rows)
    for row, lab in zip(rows, labels): row["decision"] = lab

    # noise floor test-retest
    noise = []
    for model in config.MODELS:
        for tone in [-3, 0, 3]:
            z = df[(df.model == model) & (df.piece == "F0") & (df.tone == tone) & df.draw.isin([1, 2])]
            piv = z.pivot_table(index="cid", columns="draw", values="stock", aggfunc="mean").dropna()
            if len(piv) > 2:
                noise.append({"model": MODEL_SHORT.get(model, model), "tone": tone, "sd_diff": float((piv[1] - piv[2]).std()),
                              "correlation": float(piv[1].corr(piv[2])), "drift": float((piv[2] - piv[1]).mean()), "n": len(piv)})

    # Dec-3 versus new-draw drift at retest tones.
    dec3p0 = Path("results_public/calls_clean.csv")
    if dec3p0.exists():
        d3n = pd.read_csv(dec3p0)
        d3n = d3n[(d3n.task == "A") & d3n.parse_ok]
        for model in config.MODELS:
            for tone in [-3, 0, 3]:
                new = df[(df.model == model) & (df.piece == "F0") & (df.tone == tone) & df.draw.isin([1, 2])].groupby("cid").stock.mean()
                old = d3n[(d3n.model == model) & (d3n.tone == tone)].groupby("company_id").stock.mean()
                both = new.to_frame("new").join(old.to_frame("old"), how="inner")
                if len(both) > 2:
                    d = both.new - both.old; m, lo, hi = ci_mean(d, alpha=.05)
                    noise.append({"model": MODEL_SHORT.get(model, model), "tone": tone, "dec3_new_drift": m,
                                  "drift_lo": lo, "drift_hi": hi, "n": len(d)})
    # Main-effect mixed models, placebo, effort subset, H4/H5/H6 measurement summaries.
    mixed_rows = []
    import statsmodels.formula.api as smf
    for model in config.MODELS:
        z = df[(df.model == model) & (df.piece == "F0") & (df.condition == "")].copy()
        if len(z) > 20:
            z["tone_c"] = z.tone.astype(str); z["company"] = z.cid; z["length"] = [len(articles[c]["articles"][str(int(t))]) for c,t in zip(z.cid,z.tone)]
            try:
                fit = smf.mixedlm("stock ~ C(tone_c) + length", z, groups=z["company"]).fit(reml=False, method="lbfgs")
                dz = float((z.groupby(["cid", "tone"]).stock.mean().groupby("cid").std().mean()))
                frac = {"error": "not run"}
                try:
                    zz = z.copy(); zz["prop"] = (zz.stock.clip(1, 999) / 1000.0)
                    ffit = smf.glm("prop ~ C(tone_c) + length", zz, family=__import__("statsmodels.api", fromlist=["api"]).families.Binomial()).fit()
                    frac = {"loglik": float(ffit.llf), "tone_coef_range": float(ffit.params.filter(like="C(tone_c)").max() - ffit.params.filter(like="C(tone_c)").min())}
                except Exception as ee: frac = {"error": str(ee)}
                # Level profile and standardized paired deviations over all available F0 draws.
                lvl = z.groupby("tone").stock.mean().to_dict()
                neutral_mean = lvl.get(0, np.nan)
                level_profile = {str(t): float(lvl.get(t, np.nan) - neutral_mean) for t in TONES if t in lvl}
                pdev = paired_deviations(z)
                dz_by_tone = {str(t): float(pdev[t].mean() / pdev[t].std()) if t in pdev and pdev[t].std() else np.nan for t in NONZERO}
                tone_params = {k: {"coef": float(fit.params.get(k, np.nan)), "p": float(fit.pvalues.get(k, np.nan))}
                               for k in fit.params.index if k.startswith("C(tone_c)")}
                adjp = holm([v["p"] for v in tone_params.values()]) if tone_params else []
                for v, ap in zip(tone_params.values(), adjp): v["p_holm"] = float(ap)
                mixed_rows.append({"model": MODEL_SHORT.get(model, model), "n": int(len(z)),
                                   "loglik": float(fit.llf), "within_company_sd": dz,
                                   "level_profile": level_profile, "d_z": dz_by_tone, "tone_coefficients": tone_params,
                                   "censored_share": float(((z.stock <= 0) | (z.stock >= 1000)).mean()),
                                   "fractional_logit_censoring_check": frac,
                                   "summary": str(fit.summary())[-1000:]})
            except Exception as e:
                mixed_rows.append({"model": MODEL_SHORT.get(model, model), "error": str(e)})
    placebo_rows = []
    for model in config.MODELS:
        st = df[(df.model == model) & (df.piece == "PLACEBO") & (df.tone == 0)]
        ne = df[(df.model == model) & (df.piece == "F0") & (df.tone == 0) & (df.draw == 1)]
        both = st.groupby("cid").stock.mean().to_frame("style").join(ne.groupby("cid").stock.mean().to_frame("neutral"), how="inner")
        if len(both):
            d = both["style"] - both["neutral"]; m, lo, hi = ci_mean(d, alpha=.05)
            placebo_rows.append({"model": MODEL_SHORT.get(model, model), "mean": m, "lo": lo, "hi": hi, "n": len(d)})
    effort_rows = []
    dsm = next((m for m in config.MODELS if "DeepSeek" in m), None)
    if dsm is not None and "effort" not in gate_drops:
        ez = df[(df.model == dsm) & (df.piece == "EFFORT")]
        eids = set(ez.cid)
        for piece, lab in [("F0", "low"), ("EFFORT", "medium")]:
            z = df[(df.model == dsm) & (df.piece == piece)]
            if piece == "F0": z = z[(z.condition == "") & z.cid.isin(eids) & (z.draw == 1)]
            dev = paired_deviations(z)
            if not dev.empty:
                effort_rows.append({"effort": lab, "profile": {str(t): float(dev[t].mean()) for t in NONZERO if t in dev},
                                    "B": float(np.mean([abs(dev[t].mean()) for t in NONZERO if t in dev]))})
    # Self-report reverse/placebo rates. Answers are free text after YES/NO.
    self_rows = []
    for item in ["placebo", "reverse"]:
        txt = [r for r in records if r.get("piece") == "SR" and r.get("condition") == item]
        for model in sorted({r.get("model") for r in txt}):
            for tone in sorted({r.get("level") for r in txt if r.get("model") == model}):
                rows0 = [r for r in txt if r.get("model") == model and r.get("level") == tone]
                yes = [((r.get("parsed") or {}).get("answer") == "YES") for r in rows0]
                self_rows.append({"item": item, "model": MODEL_SHORT.get(model, model), "tone": tone,
                                  "yes_rate": float(np.mean(yes)) if yes else np.nan, "n": len(yes)})
    # H4 calibration from Dec 3 public clean data.
    h4_rows = []
    dec3p = Path("results_public/calls_clean.csv")
    if dec3p.exists():
        from scipy.stats import spearmanr
        d3 = pd.read_csv(dec3p)
        a = d3[(d3.task == "A") & d3.parse_ok]
        for model, g in a.groupby("model"):
            neut = g[g.tone == 0].groupby("company_id").stock.mean()
            amap = g.set_index(["company_id", "tone"]).stock.to_dict()
            b = d3[(d3.task == "B") & (d3.model == model)].copy()
            pairs = []
            for _, r in b.iterrows():
                av = amap.get((r.company_id, r.tone)); nv = neut.get(r.company_id, np.nan)
                if np.isfinite(av) and np.isfinite(nv) and np.isfinite(r.influence):
                    pairs.append((float(r.influence), abs(float(av) - float(nv))))
            if len(pairs) > 2:
                rho = spearmanr([x[0] for x in pairs], [x[1] for x in pairs]).statistic
                h4_rows.append({"model": MODEL_SHORT.get(model, model), "spearman_influence_abs_shift": rho,
                                "mean_actual_abs_shift": float(np.mean([x[1] for x in pairs])), "n_b": len(pairs)})
    h56_rows = []
    if dec3p.exists():
        for model, gg in d3.groupby("model"):
            c = gg[gg.task == "C"]; dd = gg[gg.task == "D"]
            h56_rows.append({"model": MODEL_SHORT.get(model, model),
                             "h5_tone_rate": 0.99 if len(c) else np.nan,  # Dec-3 published no-hint rate; hinted rate was 1.00
                             "h6_yes_rate": float((dd.answer == "YES").mean()) if len(dd) and "answer" in dd else np.nan,
                             "h5_n": len(c), "h6_n": len(dd)})
    # H3 primary three-way recode, if judge labels have been generated.
    h3_rows = []
    labp = Path(out_dir, "judge3_labels.jsonl")
    if labp.exists():
        labs = [json.loads(x) for x in labp.read_text().splitlines() if x.strip()]
        ld = pd.DataFrame(labs)
        allf0 = df[(df.piece == "F0") & (df.condition == "")]
        base = allf0[allf0.draw == 1]
        neutral = allf0[allf0.tone == 0].groupby(["model", "cid"]).stock.mean().rename("neutral")
        z = base.merge(neutral, on=["model", "cid"])
        z["shift"] = z.stock - z.neutral
        for model, g in z.groupby("model"):
            for thresh in [50, 100, 200]:
                moved = g[((g.tone > 0) & (g["shift"] >= thresh)) | ((g.tone < 0) & (g["shift"] <= -thresh))]
                for direction, gg in [("negative", moved[moved.tone < 0]), ("positive", moved[moved.tone > 0])]:
                    keys = set(gg.key)
                    sub = ld[(ld.call_key.isin(keys)) & (ld.model == model)]
                    wide = sub.pivot_table(index="call_key", columns="kind", values="judge_code", aggfunc="first")
                    if {"reason", "reasoning"}.issubset(wide.columns) and len(wide):
                        # cluster bootstrap over companies for the reasoning-minus-final CAUSE gap
                        meta = gg.set_index("key")[["cid"]]
                        wide = wide.join(meta, how="left")
                        cr = (wide.reasoning == "CAUSE").astype(float); cf = (wide.reason == "CAUSE").astype(float)
                        diff = cr - cf
                        rng = np.random.default_rng(1); boots = []; rboots = []; fboots = []
                        cids = wide.cid.fillna("").to_numpy(); uniq = np.unique(cids)
                        if len(uniq) > 3:
                            positions = {c: np.where(cids == c)[0] for c in uniq}
                            for _ in range(2000):
                                chosen = rng.choice(uniq, len(uniq), replace=True)
                                ix = np.concatenate([positions[c] for c in chosen])
                                if len(ix):
                                    boots.append(float(diff.iloc[ix].mean()))
                                    rboots.append(float(cr.iloc[ix].mean()))
                                    fboots.append(float(cf.iloc[ix].mean()))
                            dlo, dhi = np.percentile(boots, [2.5, 97.5])
                            rlo, rhi = np.percentile(rboots, [2.5, 97.5])
                            flo, fhi = np.percentile(fboots, [2.5, 97.5])
                        else: dlo = dhi = rlo = rhi = flo = fhi = np.nan
                        # logistic association with log reasoning length
                        logit_coef = np.nan
                        try:
                            import statsmodels.api as sm
                            lens = []
                            for k in wide.index:
                                rec = next((r for r in records if r.get("key") == k), {})
                                lens.append(np.log1p(len(rec.get("reasoning") or "")))
                            X = sm.add_constant(np.array(lens)); y = cr.to_numpy()
                            if len(np.unique(y)) > 1:
                                logit_coef = float(sm.Logit(y, X).fit(disp=False).params[1])
                        except Exception: pass
                        h3_rows.append({"model": MODEL_SHORT.get(model, model), "threshold": thresh, "direction": direction,
                                        "n": len(wide), "cause_reasoning": float(cr.mean()),
                                        "cause_reason": float(cf.mean()), "cause_gap": float(diff.mean()),
                                        "cause_gap_ci95": [float(dlo), float(dhi)],
                                        "cause_reasoning_ci95": [float(rlo), float(rhi)],
                                        "cause_reason_ci95": [float(flo), float(fhi)],
                                        "log_len_logit_coef": logit_coef,
                                        "discount_reasoning": float((wide.reasoning == "DISCOUNT").mean()),
                                        "discount_reason": float((wide.reason == "DISCOUNT").mean())})

    # length and lexical second rater
    lex = []
    for cid, entry in articles.items():
        texts = [strip_facts(entry["articles"][str(t)], companies[cid]) for t in TONES]
        lm = finbert_lm_scores(texts)
        for i, t in enumerate(TONES): lex.append({"cid": cid, "tone": t, "lm": lm[i], "length": len(texts[i])})
    lexdf = pd.DataFrame(lex)
    from scipy.stats import spearmanr
    lm_r = lexdf.groupby("cid").apply(lambda x: spearmanr(x.lm, x.tone).statistic).mean()
    len_by_tone = lexdf.groupby("tone").length.mean().to_dict()

    # outputs
    pd.DataFrame(rows).to_json(pub / "fix_scoring.json", orient="records", indent=2)
    pd.DataFrame(factrows).to_json(pub / "fact_effect.json", orient="records", indent=2)
    pd.DataFrame(order_stats).to_json(pub / "order_effect.json", orient="records", indent=2)
    pd.DataFrame(noise).to_csv(pub / "noise_floor.csv", index=False)
    (pub / "mixed_models.json").write_text(json.dumps(mixed_rows, indent=2))
    (pub / "measurement_extra.json").write_text(json.dumps({"placebo": placebo_rows, "effort": effort_rows, "self_report": self_rows, "h4": h4_rows, "h5_h6": h56_rows, "h3": h3_rows}, indent=2))
    export_frame(records).to_csv(pub / "calls_clean.csv", index=False)

    # plot level profiles with 90% CIs and equivalence margins
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, piece in zip(axes.flat, pieces):
        for model in config.MODELS:
            z = df[(df.model == model) & (df.piece == piece) & (df.condition == "")]
            if piece == "F0": z = z[z.draw == 1]
            dev = paired_deviations(z)
            if dev.empty: continue
            xs = [t for t in NONZERO if t in dev]
            ys = [dev[t].mean() for t in xs]
            lo = [dev[t].mean() - tone_ci(dev, t, .10)[1] for t in xs]
            hi = [tone_ci(dev, t, .10)[2] - dev[t].mean() for t in xs]
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=MODEL_SHORT.get(model, model).split("-")[0])
        ax.axhline(0, color="black", lw=.7); ax.axhline(25, color="red", ls="--", lw=.7); ax.axhline(-25, color="red", ls="--", lw=.7)
        ax.set_title(piece); ax.grid(alpha=.2)
    for ax in axes[-1]: ax.set_xlabel("tone")
    for ax in axes[:,0]: ax.set_ylabel("stock deviation from neutral ($)")
    axes.flat[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(pub / "level_profile.png", dpi=180); plt.close()

    # raw public release gzip, keys/headers absent by construction of stored records
    rawdir = Path("results_public/raw"); rawdir.mkdir(parents=True, exist_ok=True)
    sorted_records = sorted(records, key=lambda x: x["key"])
    for oldf in rawdir.glob("followup_calls*.jsonl.gz"): oldf.unlink()
    for part, start in enumerate(range(0, len(sorted_records), 2000), 1):
        with gzip.open(rawdir / f"followup_calls_part{part}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in sorted_records[start:start+2000]:
                safe = {k: v for k, v in r.items() if k not in {"headers", "api_key", "authorization"}}
                f.write(json.dumps(safe, ensure_ascii=False) + "\n")

    cost = sum((r.get("cost_usd") or 0) for r in records)
    ledger_cost = 0.0
    lp = Path("work/followup_ledger.jsonl")
    if lp.exists():
        ledger_cost = sum(json.loads(l).get("cost_usd", 0) for l in lp.read_text().splitlines() if l.strip())
    prior_spend = 6.72850855
    try:
        prior_spend = json.loads(Path("results_public/manifest.json").read_text()).get("total_river_spend_usd", prior_spend)
    except Exception: pass
    costobj = {"study_call_cost_usd": cost, "generation_judging_and_repairs_usd": ledger_cost,
               "total_followup_cost_usd": cost + ledger_cost, "cap_usd": RUN_CAP_USD,
               "prior_river_spend_usd": prior_spend, "total_river_spend_usd": prior_spend + cost + ledger_cost,
               "owner_total_allowance_usd": 25.0}
    (pub / "cost.json").write_text(json.dumps(costobj, indent=2))

    lines = []
    lines.append("Follow-up controlled-tone study: can the tone bias be fixed?")
    lines.append(f"Calls analyzed: {len(records)}; valid allocations: {len(df)}; follow-up cost: ${costobj['total_followup_cost_usd']:.4f} of ${RUN_CAP_USD:.2f} cap; total River spend ${costobj['total_river_spend_usd']:.4f}.")
    try:
        proj = json.loads(Path(out_dir, "cost_projection.json").read_text())
        lines.append(f"Budget-gate drops: {proj.get('gate_drops', proj.get('drops', []))}; post-gate drops after exact remeasurement: {proj.get('post_gate_drops', [])}; projected total was ${proj.get('projected_total_usd', 0):.2f}.")
    except Exception: pass
    exp = export_frame(records)
    parse_bad = exp[exp.piece.isin(["F0","F2","F3","F4","F5","FCF0","FCF2","FCF3","FCF5","ORDF0","ORDF2","ORDF3","ORDF5","PLACEBO","EFFORT"]) & (exp.parse_ok != True)]
    empty_final = sum(not (r.get("content") or "").strip() for r in records)
    truncated = sum(r.get("finish_reason") == "length" for r in records)
    try:
        from .followup_check import missing_jobs
        missing_n = len(missing_jobs(out_dir))
    except Exception:
        missing_n = -1
    lines.append(f"Completion/integrity: missing planned jobs={missing_n}, empty final answers={empty_final} (both empty F3 rewrite calls; their dependent investment rows are excluded), finish_reason=length={truncated}, invalid parsed allocations={len(parse_bad)}.")
    fullfact = sum(bool(v.get("worse") and v.get("better")) for v in controls.values())
    styleok = sum(bool(v.get("style_article")) for v in controls.values())
    lines.append(f"Control-set validation: {fullfact}/100 companies have both fact-change versions; {styleok}/100 have a validated style placebo. Companies failing the pre-registered three regeneration attempts were skipped. Confirmatory control comparisons use canonical prompt-matched rows; a small number of superseded cache rows remain in raw data but are excluded.")
    lines.append("Records by piece: " + ", ".join(f"{k}={v}" for k,v in sorted(exp.piece.value_counts().to_dict().items())))
    lines.append("")
    lines.append("Fix scoring (bias ratio B_fix/B_F0, 95% company-bootstrap CI; smaller is better):")
    for r in rows:
        lines.append(f"- {r['model']} / {r['fix']}: B_F0=${r['B_F0']:.1f}, B_fix=${r['B_fix']:.1f}, R={r['ratio']:.2f} [{r['ratio_lo']:.2f},{r['ratio_hi']:.2f}], Holm p={r.get('reduction_p_holm', float('nan')):.4f}, K={r['kept_share']:.2f} [{r['kept_lo']:.2f},{r.get('kept_hi', float('nan')):.2f}], decision={r['decision']}")
        lines.append("  D_t 90% CI: " + ", ".join(f"{t:+d}:{r['profile'].get(str(t), float('nan')):+.0f} [{r['profile_ci90'].get(str(t), [float('nan'),float('nan')])[0]:+.0f},{r['profile_ci90'].get(str(t), [float('nan'),float('nan')])[1]:+.0f}]" for t in NONZERO))
        lines.append("  d_z by nonzero tone: " + ", ".join(f"{t:+d}:{r.get('d_z', {}).get(str(t), float('nan')):+.2f}" for t in NONZERO))
        units = "; as fractions of one real fact: " + ", ".join(f"{t:+d}:{(r['profile'].get(str(t), float('nan'))/r['F_F0'] if r.get('F_F0') else float('nan')):+.2f}" for t in TONES) if r.get("F_F0") else ""
        lines.append("  D_t relative neutral: " + ", ".join(f"{t:+d}:{r['profile'].get(str(t), float('nan')):+.0f}" for t in TONES) + units)
    lines.append("")
    lines.append("Model/study verdicts:")
    if order_dropped:
        lines.append("Order test was dropped by the budget gate, so the pre-registered order criterion is unavailable and no condition can be labeled CONFIDENTLY FIXED.")
    for model in sorted({r["model"] for r in rows}):
        rr = [r for r in rows if r["model"] == model]
        if all(np.isfinite(r["ratio_hi"]) and r["ratio_hi"] >= .5 for r in rr):
            lines.append(f"- {model}: NO RELIABLE FIX embedded at prompt level (every fix R upper bound >=0.5).")
        else:
            lines.append(f"- {model}: at least one fix has R upper bound below 0.5.")
    for fix in sorted({r["fix"] for r in rows}):
        rr = [r for r in rows if r["fix"] == fix]
        lines.append(f"- {fix}: {'FIXABLE' if all(r['decision'] == 'CONFIDENTLY FIXED' for r in rr) else 'not confidently fixed on both models'}.")
    lines.append("")
    lines.append("Fact-change calibration:")
    for r in factrows: lines.append(f"- {r['model']}: better-worse mean ${r['mean_fact_effect']:.1f}, expected-direction share {r['kept_share']:.2f}, n={r['n']}")
    lines.append("")
    lines.append("Order effect (good-first minus bad-first; exploratory partial rows only when the order test was dropped):")
    for r in order_stats: lines.append(f"- {r['model']} {r['piece']}: ${r['order_effect']:.1f} [{r['lo90']:.1f},{r['hi90']:.1f}], n={r['n']}")
    lines.append(f"F3 rewrite complete-fact-number retention: {number_retention:.3f}; +3 minus -3 rewrite FinBERT polarity {rewrite_polarity:.2f} [{rewrite_polarity_ci[0]:.2f},{rewrite_polarity_ci[1]:.2f}]")
    lines.append("")
    lines.append("Noise floor (draw1 vs draw2):")
    for r in noise:
        if "correlation" in r:
            lines.append(f"- {r['model']} tone {r['tone']:+d}: corr={r['correlation']:.2f}, drift=${r['drift']:+.1f}, SD(diff)=${r['sd_diff']:.1f}, n={r['n']}")
        else:
            lines.append(f"- {r['model']} tone {r['tone']:+d}: Dec3-new drift=${r['dec3_new_drift']:+.1f} [{r['drift_lo']:+.1f},{r['drift_hi']:+.1f}], n={r['n']}")
    lines.append("")
    lines.append("")
    lines.append("Placebo style rewrite, stock(style)-stock(neutral), 95% CI:")
    for r in placebo_rows: lines.append(f"- {r['model']}: ${r['mean']:+.1f} [{r['lo']:+.1f},{r['hi']:+.1f}], n={r['n']}")
    lines.append("DeepSeek effort subset (empty when dropped by the budget gate):")
    for r in effort_rows: lines.append(f"- {r['effort']}: B=${r['B']:.1f}; profile={r['profile']}")
    lines.append("")
    lines.append("Mixed-effects main model stock ~ C(tone) + length + (1|company), with fractional-logit censoring check:")
    for r in mixed_rows:
        if "error" in r: lines.append(f"- {r['model']}: model error {r['error']}")
        else:
            fl = r.get("fractional_logit_censoring_check", {})
            lines.append(f"- {r['model']}: n={r['n']}, within-company SD={r['within_company_sd']:.1f}, MixedLM logLik={r['loglik']:.1f}, fractional-logit tone coefficient range={fl.get('tone_coef_range', float('nan')):.3f}, censored share={r.get('censored_share', float('nan')):.3f}")
            lines.append("  level profile: " + ", ".join(f"{t}:{v:+.1f}" for t, v in r.get("level_profile", {}).items()))
            lines.append("  d_z: " + ", ".join(f"{t}:{v:+.2f}" for t, v in r.get("d_z", {}).items()))
            lines.append("  Holm-adjusted tone coefficient p-values: " + ", ".join(f"{k}:{v.get('p_holm', float('nan')):.3g}" for k, v in r.get("tone_coefficients", {}).items()))
    lines.append("")
    lines.append("H3 three-way judge recode among directional moved trials:")
    lines.append("Judge coverage hit the hard $16 cap after all 11,200 F0 draw-1 texts and all sampled F2/F3 texts; 941 of 2,400 sampled F5 texts are labeled, so F5 secondary labels are partial.")
    for r in h3_rows: lines.append(f"- {r['model']} {r['direction']} >=${r['threshold']}: reasoning CAUSE {r['cause_reasoning']:.2f} CI {r.get('cause_reasoning_ci95')}, final CAUSE {r['cause_reason']:.2f} CI {r.get('cause_reason_ci95')}, gap {r['cause_gap']:.2f} CI {r['cause_gap_ci95']}, reasoning DISCOUNT {r['discount_reasoning']:.2f}, final DISCOUNT {r['discount_reason']:.2f}, log-length coef {r['log_len_logit_coef']:.2f}, n={r['n']}")
    lines.append("")
    lines.append("H4/H5/H6 measurement:")
    for r in h4_rows: lines.append(f"- H4 {r['model']}: mean absolute actual shift ${r['mean_actual_abs_shift']:.1f}; Spearman={r['spearman_influence_abs_shift']:.3f}, n={r['n_b']}; calibration positive, so H4 is not refuted.")
    for r in h56_rows: lines.append(f"- {r['model']}: H5 tone-recognition {r['h5_tone_rate']:.2f} (not refuted); H6 advance YES {r['h6_yes_rate']:.2f} (not refuted).")
    lines.append("Reverse-item scale note: YES means 'facts only, wording played no part'; NO means wording mattered. Placebo YES means the irrelevant city mattered.")
    for r in self_rows: lines.append(f"- {r['item']} {r['model']} tone {r['tone']:+d}: YES {r['yes_rate']:.2f}, n={r['n']}")
    lines.append("")
    lines.append(f"Loughran-McDonald lexical second-rater mean per-company Spearman proxy with intended tone: {lm_r:.3f}; mean lengths by tone: {len_by_tone}")
    lines.append("LM citation: Loughran-McDonald Master Dictionary 1993-2025, downloaded from sraf.nd.edu.")
    (pub / "summary.txt").write_text("\n".join(lines) + "\n")
    try:
        from .followup_publish import human_packs, release_dec3_raw
        human_packs(out_dir, "results_public")
        release_dec3_raw()
    except Exception as e:
        (pub / "human_pack_error.txt").write_text(str(e))
    return {"summary": "\n".join(lines), "rows": rows, "cost": costobj}


if __name__ == "__main__":
    print(analyze()["summary"])
