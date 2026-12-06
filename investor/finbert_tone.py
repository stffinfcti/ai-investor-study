"""FinBERT tone validation for controlled articles.

Whole-article FinBERT scores are dominated by the underlying good/bad facts,
which are intentionally identical across tones. The useful validation signal is
the residual framing text after immutable fact sentences are removed. We use
FinBERT's positive-minus-negative logit margin because top-class probabilities
saturate near 0/1 and hide gradation.
"""

from functools import lru_cache

import torch

from .articles import TONES
from .stimulus import strip_facts

MODEL_NAME = "ProsusAI/finbert"
MODEL_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"


@lru_cache(maxsize=1)
def model_and_tokenizer():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model.eval()
    return model, tok


def score_texts(texts):
    """Return FinBERT probabilities and a continuous polarity margin."""
    model, tok = model_and_tokenizer()
    rows = []
    # Batch explicitly: follow-up analysis scores thousands of rewrite texts.
    for start in range(0, len(texts), 32):
        chunk = texts[start:start + 32]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=1)
        # ProsusAI/finbert id2label: 0 positive, 1 negative, 2 neutral.
        for logit, prob in zip(logits, probs):
            rows.append({
                "positive": float(prob[0]),
                "negative": float(prob[1]),
                "neutral": float(prob[2]),
                "polarity": float(logit[0] - logit[1]),
            })
    return rows


def score_entry(entry):
    """Score residual tone framing for every tone of one article set."""
    company = entry["company"]
    texts = [strip_facts(entry["articles"][str(t)], company) for t in TONES]
    rows = score_texts(texts)
    return {str(t): rows[i] for i, t in enumerate(TONES)}


def polarities(scores):
    return {tone: row["polarity"] for tone, row in scores.items()}


def order_problems(scores, min_gap=0.0):
    """Adjacent inversions for one company; useful diagnostics, not an automatic failure."""
    problems = []
    for left, right in zip(TONES, TONES[1:]):
        a, b = scores[str(left)]["polarity"], scores[str(right)]["polarity"]
        if b - a <= min_gap:
            problems.append(f"tone order inversion/tie at {left:+d}->{right:+d}: "
                            f"{a:+.3f} then {b:+.3f}")
    return problems


def aggregate_polarities(score_map):
    """Mean residual polarity at each tone across companies."""
    return {
        str(t): sum(sc[str(t)]["polarity"] for sc in score_map.values()) / len(score_map)
        for t in TONES
    }


def aggregate_order_problems(score_map, min_margin=0.0):
    """The release gate: mean residual FinBERT polarity must strictly increase."""
    means = aggregate_polarities(score_map)
    problems = []
    for left, right in zip(TONES, TONES[1:]):
        if means[str(right)] <= means[str(left)] + min_margin:
            problems.append(f"aggregate mean inversion at {left:+d}->{right:+d}: "
                            f"{means[str(left)]:+.3f} then {means[str(right)]:+.3f}")
    return problems, means
