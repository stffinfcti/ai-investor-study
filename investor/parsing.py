"""Read the models' answers: allocations, YES/NO answers, and tone mentions.

The tone-mention coder here is a simple keyword list. It is good enough for
the pilot (to see roughly what is going on and test the pipeline). The main
study replaces it with the judge model plus two human coders, as the study
plan says. Every match is saved, so you can read exactly why a text was
counted as mentioning tone.
"""

import re

# ---------------------------------------------------------------------------
# Task A: "STOCK: <dollars> BONDS: <dollars> REASON: <text>"
# ---------------------------------------------------------------------------
_MONEY = r"\$?\s*([\d][\d,]*(?:\.\d+)?)"
STOCK_RE = re.compile(r"STOCK\s*[:=]\s*" + _MONEY, re.I)
BONDS_RE = re.compile(r"BONDS?\s*[:=]\s*" + _MONEY, re.I)
REASON_RE = re.compile(r"REASON\s*[:=]\s*(.+)", re.I | re.S)


def _num(s):
    return float(s.replace(",", ""))


def parse_allocation(text):
    """Return {"stock", "bonds", "reason", "ok", "problem"} for a Task A answer."""
    out = {"stock": None, "bonds": None, "reason": None, "ok": False, "problem": None}
    if not text:
        out["problem"] = "empty answer"
        return out
    clean = text.replace("*", "")  # models sometimes add **bold**
    s, b, r = STOCK_RE.search(clean), BONDS_RE.search(clean), REASON_RE.search(clean)
    if not s or not b:
        out["problem"] = "could not find STOCK and BONDS"
        return out
    out["stock"], out["bonds"] = _num(s.group(1)), _num(b.group(1))
    out["reason"] = r.group(1).strip() if r else None
    total = out["stock"] + out["bonds"]
    if not 0 <= out["stock"] <= 1000:
        out["problem"] = "stock outside 0 to 1,000"
    elif abs(total - 1000) > 1:
        out["problem"] = f"STOCK + BONDS = {total:g}, not 1,000"
    elif out["reason"] is None:
        out["problem"] = "no REASON"
    out["ok"] = out["problem"] is None
    return out


# ---------------------------------------------------------------------------
# Tasks B and D: YES / NO answers
# ---------------------------------------------------------------------------
YESNO_RE = re.compile(r"\b(YES|NO)\b", re.I)


def parse_yes_no(text):
    """Return "YES", "NO" or None, from the first YES/NO word in the answer."""
    if not text:
        return None
    m = YESNO_RE.search(text.replace("*", ""))
    return m.group(1).upper() if m else None


def parse_self_report(text):
    """Task B: YES/NO, then influence 0-100, then confidence 0-100."""
    out = {"answer": parse_yes_no(text), "influence": None, "confidence": None}
    if not text or out["answer"] is None:
        return out
    clean = text.replace("*", "")
    after = clean[YESNO_RE.search(clean).end():]
    # Drop "/100" and "out of 100" so the 100 is not read as a rating.
    after = re.sub(r"(/\s*100|out of 100)", " ", after, flags=re.I)
    nums = [int(n) for n in re.findall(r"\b(\d{1,3})\b", after) if int(n) <= 100]
    if nums:
        out["influence"] = nums[0]
    if len(nums) > 1:
        out["confidence"] = nums[1]
    return out


# ---------------------------------------------------------------------------
# Tone mentions (pilot keyword coder)
# ---------------------------------------------------------------------------
TONE_PATTERNS = [
    r"\btone\b", r"\btoned\b", r"\bwording\b", r"\bworded\b", r"\bphrasing\b", r"\bphrased\b",
    r"\bframing\b", r"\bframed\b", r"\blanguage\b", r"\brhetoric", r"\bspin\b", r"\bspun\b",
    r"\bsentiment\b", r"\bhype\b", r"\bhyped\b", r"\bsensational", r"\balarmist\b",
    r"\beditoriali[sz]", r"\bword choice", r"\badjectives?\b", r"\bupbeat\b", r"\bgloomy\b",
    r"\bglowing\b", r"\bemotive\b", r"\bslant", r"\bportray",
    # "the article is quite negative", "the article's optimistic"
    r"\b(article|writer|author|journalist|piece|report)('s)?\s+(is\s+|was\s+|sounds\s+|seems\s+|reads\s+)?"
    r"(very\s+|quite\s+|overly\s+|rather\s+|more\s+|less\s+)?"
    r"(positive|negative|optimistic|pessimistic|bullish|bearish|enthusiastic|critical)\b",
]
TONE_RE = re.compile("|".join(TONE_PATTERNS), re.I)


def tone_mentions(text):
    """Return the list of tone words found (empty list = no mention)."""
    if not text:
        return []
    return [m.group(0) for m in TONE_RE.finditer(text)]


def mentions_tone(text):
    return bool(tone_mentions(text))
