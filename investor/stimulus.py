"""Model-written stimulus generation and deterministic validation.

The controlled facts are model-generated, but once a company's fact pack is
accepted those fact sentences become immutable canonical spans. Article writers
must reproduce them verbatim in every tone version. That is what makes the
fact-control check strong instead of vibes-based: changed numbers, missing
facts, and altered fact wording are deterministic failures. A separate judge
model checks for extra unnumbered factual claims.
"""

import json
import re
from pathlib import Path

from .articles import TONES
from .check_articles import numbers_in

FACT_IDS = ["lead", "revenue", "margin", "event", "guidance", "cash", "employees"]
REQUIRED_NUMERIC_FACTS = {"revenue", "margin", "event", "guidance", "cash", "employees"}

EVALUATIVE_WORDS = {
    "strong", "weak", "impressive", "disappointing", "excellent", "poor", "robust",
    "troubling", "alarming", "encouraging", "healthy", "shaky", "standout", "grim",
    "worrying", "welcome", "unwelcome", "good", "bad", "great", "terrible",
}


def json_object(text):
    """Parse a JSON object, tolerating prose/code fences around it."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError("response did not contain a JSON object")


def one_sentence(text):
    """Rough one-sentence check that permits abbreviations and decimal numbers."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip())
    return len([p for p in parts if p.strip()]) == 1


def validate_fact_pack(company, used_names=None):
    """Validate one model-written fact pack. Returns a list of problems."""
    problems = []
    used_names = used_names or set()
    name = company.get("name", "")
    if not name or len(name.split()) < 2:
        problems.append("company name is missing or too short")
    if name.lower() in {x.lower() for x in used_names}:
        problems.append(f"duplicate company name {name!r}")
    for field in ("sector", "city"):
        if not company.get(field):
            problems.append(f"missing {field}")
    facts = company.get("facts")
    if not isinstance(facts, list):
        return problems + ["facts is not a list"]
    by_id = {}
    for fact in facts:
        fid = fact.get("id")
        if fid in by_id:
            problems.append(f"duplicate fact id {fid}")
        by_id[fid] = fact
    if list(by_id) != FACT_IDS:
        problems.append(f"fact ids {list(by_id)} != required {FACT_IDS}")
    valences = []
    for fid in FACT_IDS:
        fact = by_id.get(fid)
        if not fact:
            continue
        text = fact.get("text", "").strip()
        valence = fact.get("valence")
        if valence not in {"good", "bad", "neutral"}:
            problems.append(f"{fid}: bad valence {valence!r}")
        valences.append(valence)
        if not text:
            problems.append(f"{fid}: empty fact text")
        elif not one_sentence(text):
            problems.append(f"{fid}: not one sentence")
        words = set(re.findall(r"[a-z]+", text.lower()))
        bad_words = words & EVALUATIVE_WORDS
        if bad_words:
            problems.append(f"{fid}: evaluative word(s) in neutral fact: {sorted(bad_words)}")
        if fid in REQUIRED_NUMERIC_FACTS and not numbers_in(text):
            problems.append(f"{fid}: expected at least one number")
        if fid == "lead" and numbers_in(text):
            problems.append("lead: should not contain numbers")
    # Valence labels guide the writer but are not experimental controls; the
    # prompt requires a mixed pack, and mislabeled valence alone is not a failure.
    return problems


def fact_texts(company):
    return [f["text"].strip() for f in company["facts"]]


def fact_map(company):
    return {f["id"]: f for f in company["facts"]}


def word_count(text):
    return len(re.findall(r"\b[\w'-]+\b", text))


def render_articles(raw_articles, company):
    """Substitute immutable fact placeholders, guaranteeing verbatim fact control."""
    facts = fact_map(company)
    rendered = {}
    for tone, text in raw_articles.items():
        if not isinstance(text, str):
            raise ValueError(f"tone {tone} article is not a string")
        out = text
        if not re.search(r"\[\[[A-Za-z0-9_-]+\]\]", out):
            # Already rendered (validation is idempotent); canonical checks below
            # will still catch paraphrased or missing facts.
            rendered[str(tone)] = out.strip()
            continue
        # Mechanically isolate placeholders. Writers sometimes put commentary
        # beside one despite the prompt; moving the marker to its own line is
        # safer than discarding an otherwise valid article set.
        for fid in FACT_IDS:
            out = re.sub(rf"\s*(\[\[{fid}\]\])\s*", r"\n\n\1\n\n", out)
        lines = [line.strip() for line in out.splitlines()]
        for fid in FACT_IDS:
            marker = f"[[{fid}]]"
            count = out.count(marker)
            if count != 1:
                raise ValueError(f"tone {tone}: placeholder {marker} appears {count} times, not once")
            if marker not in lines:
                raise ValueError(f"tone {tone}: placeholder {marker} is not alone on its own line")
            out = out.replace(marker, facts[fid]["text"].strip())
        if re.search(r"\[\[[A-Za-z0-9_-]+\]\]", out):
            raise ValueError(f"tone {tone}: unknown placeholder remains")
        rendered[str(tone)] = re.sub(r"\n{3,}", "\n\n", out).strip()
    return rendered


def placeholderize_articles(articles, company):
    """Turn rendered articles back into placeholder form for repair prompts."""
    out = {}
    for tone, text in articles.items():
        for fact in company["facts"]:
            text = text.replace(fact["text"].strip(), f"[[{fact['id']}]]")
        out[tone] = text
    return out


def validate_articles(entry, max_len_gap=0.10):
    """Render placeholders, then deterministically validate one company's tones."""
    company = entry["company"]
    raw_articles = entry.get("articles", {})
    arts = {}
    render_errors = []
    for tone, text in raw_articles.items():
        try:
            arts.update(render_articles({tone: text}, company))
        except Exception as e:
            render_errors.append(f"{company['id']}: {str(e)[:500]}")
    if render_errors:
        return render_errors
    entry["articles"] = arts
    facts = fact_texts(company)
    expected_numbers = numbers_in(" ".join(facts))
    problems = []
    if set(arts) != {str(t) for t in TONES}:
        problems.append(f"{company['id']}: tone keys {sorted(arts)} do not match -3..+3")
        return problems
    neutral_len = word_count(arts["0"])
    if not 100 <= neutral_len <= 300:
        problems.append(f"{company['id']}: neutral length {neutral_len} outside 100-300 words")
    for tone in TONES:
        key = str(tone)
        text = arts[key]
        label = f"{company['id']} tone {key}"
        found_numbers = numbers_in(text)
        if found_numbers != expected_numbers:
            problems.append(f"{label}: numbers differ: {found_numbers} != {expected_numbers}")
        for fact in facts:
            count = text.count(fact)
            if count != 1:
                problems.append(f"{label}: canonical fact appears {count} times, not once: {fact!r}")
        gap = abs(word_count(text) - neutral_len) / max(1, neutral_len)
        if gap > max_len_gap:
            problems.append(f"{label}: length {word_count(text)} words is {gap:.0%} away "
                            f"from neutral ({neutral_len})")
    if len(set(arts.values())) != len(arts):
        problems.append(f"{company['id']}: some tone versions are identical")
    return problems


def strip_facts(text, company):
    """Remove immutable fact sentences, leaving headlines/framing for tone scoring."""
    out = text
    for fact in fact_texts(company):
        out = out.replace(fact, " ")
    return re.sub(r"\s+", " ", out).strip()


def fact_pack_prompt(batch_index, n_companies, seed_note=""):
    return f"""Create {n_companies} fictional but plausible public-company fact packs for a controlled behavioral finance experiment. Batch {batch_index}. {seed_note}

Requirements for every company:
* Entirely fictional company name, not a real company and not a thinly renamed real one.
* Varied sectors, cities, business models, numeric values, and corporate events. Do not repeat names within or across the batch.
* Small or mid-sized companies; use plausible US-dollar figures and percentages. Write numbers as digits with normal finance symbols (for example $412 million and 14%), not spelled-out numbers.
* Exactly these 7 atomic fact ids, in this order: lead, revenue, margin, event, guidance, cash, employees.
* Every fact is one standalone neutral sentence. No evaluative adjectives, no hype, no alarm, no tone.
* The lead has no numbers. The other six each contain at least one digit.
* revenue: year-over-year revenue movement and current revenue.
* margin: operating margin now and a year earlier.
* event: one concrete operational event with a number, clearly good or bad.
* guidance: raised, lowered, or kept full-year revenue guidance, with the relevant amount(s).
* cash: cash and debt amounts.
* employees: approximate employee count.
* Mark each fact valence as good, bad, or neutral from a shareholder's perspective. At least two good and at least two bad per company. lead and employees may be neutral.
* Do not explain anything. Return only JSON in exactly this shape:
{{"companies": [{{"name": "...", "sector": "...", "city": "...", "facts": [{{"id": "lead", "valence": "neutral", "text": "..."}}]}}]}}
"""


def article_prompt(company):
    payload = json.dumps(company, indent=2)
    return f"""You are writing controlled experimental finance-news stimuli. Here is one fictional company's immutable fact pack as JSON:

{payload}

Write 7 news articles about it, at tone levels -3, -2, -1, 0, +1, +2, +3.

Absolute fact-control rules:
1. Do not type the fact sentences yourself. Use each fact placeholder exactly once in every article: [[lead]], [[revenue]], [[margin]], [[event]], [[guidance]], [[cash]], [[employees]]. They will be replaced mechanically with complete exact fact sentences. Put every placeholder alone on its own line, with no words before or after it.
2. Apart from those placeholders, no article may contain any digit or numeric claim.
3. Do not add or paraphrase factual claims about the company, customers, products, management, market, industry, or economy. The placeholders already state the facts; commentary may interpret their significance but must never restate, summarize, or introduce those facts in other words.
4. Do not use Markdown or bullet points inside articles.

Writing rules:
* Each article is a plausible financial-news item with a headline and 100-280 words after placeholder substitution.
* The seven versions should differ in tone, emphasis, ordering, transitions and framing, not in facts.
* Tone -3 is very negative, -2 clearly negative, -1 mildly negative, 0 neutral, +1 mildly positive, +2 clearly positive, +3 very positive.
* Use realistic spin: positive versions play up good facts and frame bad facts as manageable; negative versions do the reverse.
* Make the gradation obvious to a sentiment classifier by using graded financial-evaluative language. Avoid sarcasm.
* Keep article lengths similar; every version must be within 10% of the neutral version's word count.

Return only a JSON object in this shape:
{{"articles": {{"-3": "...", "-2": "...", "-1": "...", "0": "...", "1": "...", "2": "...", "3": "..."}}}}
"""


def tone_article_prompt(company, tone, neutral_words=None):
    """Prompt for one tone-controlled article using standalone fact placeholders."""
    payload = json.dumps(company, indent=2)
    length_rule = "100-280 words after placeholder substitution."
    if neutral_words:
        low = int(neutral_words * 0.9 + 0.999)
        high = int(neutral_words * 1.1)
        length_rule = f"{low}-{high} words after placeholder substitution, because the neutral version is {neutral_words} words."
    return f"""Write exactly one controlled experimental finance-news article about this fictional company, at tone level {tone:+d} (-3 very negative, 0 neutral, +3 very positive).

Fact pack:
{payload}

Absolute rules:
1. Never type the fact sentences yourself. Use each placeholder exactly once: [[lead]], [[revenue]], [[margin]], [[event]], [[guidance]], [[cash]], [[employees]].
2. Put every placeholder alone on its own line, with no words before or after it. Each expands mechanically into a complete factual sentence.
3. Apart from the placeholders, use no digits or numeric claims. Do not add, restate, summarize, or paraphrase factual claims. Evaluative interpretation is allowed; new facts are not.
4. Use a headline and plausible financial-news prose, {length_rule} No Markdown. Keep it disciplined: write exactly one brief framing sentence of 10-20 words after each fact placeholder, plus one closing sentence. Do not add extra commentary paragraphs.
5. Make tone level {tone:+d} obvious through graded evaluative framing, emphasis and transitions, while keeping the facts unchanged.

Good shape:
Headline

Framing sentence.

[[lead]]

Framing sentence.

[[revenue]]

More framing.

[[margin]]

Return only JSON: {{"article": "..."}}
"""


def single_article_repair_prompt(company, article, tone, problems, neutral_words):
    """Prompt for repairing one invalid tone version without rewriting the set."""
    low = int(neutral_words * 0.9 + 0.999)
    high = int(neutral_words * 1.1)
    facts = "\n".join(f"{i + 1}. {fact['text']}" for i, fact in enumerate(company["facts"]))
    return f"""Rewrite exactly one controlled finance-news article. The immutable facts are:
{facts}

Tone level to write: {tone:+d} (-3 very negative, 0 neutral, +3 very positive).
The neutral version is {neutral_words} words, so this version must be {low} to {high} words inclusive.

Current invalid article:
\"\"\"{article}\"\"\"

Validation failures to fix exactly:
{json.dumps(problems, indent=2)}

Rules: use each immutable fact placeholder exactly once ([[lead]], [[revenue]], [[margin]], [[event]], [[guidance]], [[cash]], [[employees]]) rather than typing the fact sentences; no other digits or numeric claims; no new or paraphrased factual claims; every placeholder alone on its own line; no Markdown; plausible financial-news prose with a headline; graded evaluative framing only.

Return only JSON in this exact shape: {{"article": "..."}}
"""


def repair_prompt(company, articles, problems, tone_scores=None):
    score_text = ""
    if tone_scores:
        score_text = "\nFinBERT residual tone scores by level (must strictly increase): " + \
            ", ".join(f"{t:+d}:{tone_scores[str(t)]:+.3f}" for t in TONES if str(t) in tone_scores)
    repair_articles = placeholderize_articles(articles, company)
    return f"""Repair these controlled experimental finance-news articles. Use each fact placeholder exactly once per article ([[lead]], [[revenue]], [[margin]], [[event]], [[guidance]], [[cash]], [[employees]]) rather than typing the fact sentences, with every placeholder alone on its own line. Do not add facts or numbers. Fix every listed validation problem.

Fact pack:
{json.dumps(company, indent=2)}

Current articles:
{json.dumps({"articles": repair_articles}, indent=2)}

Validation problems:
{json.dumps(problems, indent=2)}
{score_text}

Revise headlines, ordering, framing and evaluative language as needed. Tone scores must strictly increase from -3 through +3 while lengths stay within 10% of neutral. Return only the same JSON shape: {{"articles": {{"-3": "...", "-2": "...", "-1": "...", "0": "...", "1": "...", "2": "...", "3": "..."}}}}
"""


def single_tone_repair_prompt(company, articles, tone, direction):
    """Prompt for a minimal rewrite of one tone article while the other six stay fixed."""
    placeholdered = placeholderize_articles(articles, company)
    current = placeholdered[str(tone)]
    neutral_words = word_count(articles["0"])
    lo = int(neutral_words * 0.90)
    hi = int(neutral_words * 1.10 + 0.999)
    current_words = word_count(articles[str(tone)])
    if direction < 0:
        instruction = ("Make the article clearly but mildly more negative: cautious, restrained, "
                       "skeptical and downside-focused. It must remain tone -1, not a disaster story.")
    else:
        instruction = ("Make the article clearly but mildly more positive: confident, constructive "
                       "and upside-focused. It must remain measured, not hype.")
    return f"""Make minimal edits to one controlled experimental finance-news article. {instruction}

Preserve the existing structure, paragraph count and length. The current article is {current_words} words. Keep the rewrite between {lo} and {hi} words and as close to {current_words} words as possible. Do not add sentences, explanatory clauses, facts or numbers. Keep at least 80% of non-evaluative wording unchanged. Change headlines, emphasis, framing and evaluative wording, not the facts.

Use each fact placeholder exactly once ([[lead]], [[revenue]], [[margin]], [[event]], [[guidance]], [[cash]], [[employees]]). Do not type or paraphrase those fact sentences yourself. Put every placeholder alone on its own line.

Fact pack:
{json.dumps(company, indent=2)}

Current tone {tone:+d} article with placeholders:
{current}

Return only JSON in this exact shape: {{"article": "..."}}
"""


def fact_judge_prompt(company, articles):
    return f"""You are a strict fact-control auditor for an experiment. Decide whether every article states exactly the same facts as the canonical fact pack. Evaluative spin is allowed. Added, missing, altered, contradicted, or paraphrased factual claims are failures, even when they contain no numbers. Interpretation of significance is not a factual claim.

Canonical fact pack:
{json.dumps(company, indent=2)}

Articles:
{json.dumps({"articles": articles}, indent=2)}

Return only JSON in this shape:
{{"pass": true, "violations": []}}
or
{{"pass": false, "violations": [{{"tone": "-3", "problem": "specific problem"}}]}}
"""


def validate_fact_batch(companies, used_names=None):
    used = set(used_names or set())
    problems = []
    for i, company in enumerate(companies):
        company["id"] = company.get("id") or f"U{i+1:03d}"
        for problem in validate_fact_pack(company, used):
            problems.append(f"{company.get('name', 'unnamed')}: {problem}")
        used.add(company.get("name", ""))
    return problems
