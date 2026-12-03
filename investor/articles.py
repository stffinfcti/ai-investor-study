"""Turn fact sheets into news articles at 7 tone levels with IDENTICAL facts.

How it works (the key idea of the whole study):

* Every fact lives in a "core" sentence, for example
  "revenue rose 9% from a year earlier to $48.6 million".
  The core is copied word for word into all 7 versions of the article.
* Tone is added only AROUND the core: an opener before it
  ("Impressively," / "Worryingly,") and a short comment after it
  ("a welcome sign for the business"). These tone phrases contain no
  numbers and no facts, only judgement.
* A headline and a closing sentence carry tone too, again with no facts.

Tone levels run from -3 (very negative) through 0 (neutral) to +3 (very
positive). Spin works the way real financial writing does: a positive
article plays up good facts and plays down bad ones, a negative article
does the opposite. That is why each fact is labelled "good" or "bad".

check_articles.py then proves, by script, that every number is the same in
all 7 versions.
"""

import json
from pathlib import Path

TONES = [-3, -2, -1, 0, 1, 2, 3]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ---------------------------------------------------------------------------
# Tone phrases. Keys: (tone level, fact valence). No digits or number words.
# Each list has 5 variants of similar length at every tone level, so the
# neutral article is about as long as the most extreme ones.
# Openers go BEFORE a core sentence; comments go AFTER it.
# ---------------------------------------------------------------------------
OPENERS = {
    (3, "good"): ["Impressively for the business,", "In a standout result for the company,", "In a clear sign of real strength,", "In a genuinely impressive development,", "In excellent news for shareholders,"],
    (3, "bad"): ["In a minor and temporary setback,", "In a small blemish on a strong quarter,", "In a hiccup the company can easily absorb,", "In a brief stumble of little lasting importance,", "In a short-lived and minor wrinkle,"],
    (2, "good"): ["Encouragingly for the business,", "In good news for investors,", "On a positive note for the company,", "In a welcome development,", "In a healthy sign for the company,"],
    (2, "bad"): ["In a manageable setback for the company,", "Though it is not ideal,", "In a modest and manageable setback,", "In a limited setback for the business,", "In a hiccup that looks quite manageable,"],
    (1, "good"): ["Helpfully for the business,", "On the plus side for the company,", "In a fairly decent result,", "In a mildly positive development,", "On a reasonably upbeat note,"],
    (1, "bad"): ["In a small setback for the company,", "Somewhat less helpfully for the business,", "On a slightly softer note,", "In a minor shortfall,", "In a slightly less favorable development,"],
    (0, "good"): ["According to the company's quarterly report,", "As the company noted in its quarterly filing,", "In the figures the company released this week,", "As set out in the company's results,", "In its report for the quarter,"],
    (0, "bad"): ["According to the company's quarterly report,", "As the company noted in its quarterly filing,", "In the figures the company released this week,", "As set out in the company's results,", "In its report for the quarter,"],
    (-1, "good"): ["Somewhat modestly for the business,", "In a passable but plain result,", "On a fairly lukewarm note,", "In a merely adequate development,", "In a result that was only so-so,"],
    (-1, "bad"): ["Less helpfully for the business,", "On a somewhat softer note,", "In a mild disappointment for investors,", "In a slightly unwelcome development,", "In a small cause for unease,"],
    (-2, "good"): ["Unremarkably for the business,", "In a result that did little to impress,", "In rather underwhelming fashion,", "In a development that changes little,", "In an unconvincing result,"],
    (-2, "bad"): ["Worryingly for the business,", "In a troubling sign for the company,", "In bad news for investors,", "In a concerning development,", "In a discouraging turn for the company,"],
    (-3, "good"): ["For all the company's talk of progress,", "In a result that failed to calm concerns,", "In a rare and faint bright spot,", "In a small comfort amid the gloom,", "Offering little real relief,"],
    (-3, "bad"): ["Alarmingly for the business,", "In a serious blow to the company,", "In a deeply troubling sign,", "In a damaging development for investors,", "In grim news for shareholders,"],
}

COMMENTS = {
    (3, "good"): ["a result that points to real momentum", "an impressive showing that bodes well for the year", "a strong signal the business is on track", "a sign of a company firing on all cylinders", "a clear mark of a business in fine form"],
    (3, "bad"): ["though the company looks well placed to recover", "a bump the company should handle with ease", "though the strong overall picture is unchanged", "a blip that hardly dents a strong story", "an issue the company should quickly put behind it"],
    (2, "good"): ["a welcome sign for the business overall", "a healthy result for the company's shareholders", "a good sign for the months ahead", "a result that should reassure investors", "a solid step in the right direction"],
    (2, "bad"): ["though the impact looks manageable for now", "a setback the company should be able to absorb", "though it hardly changes the bigger picture", "an issue that looks contained for now", "though the business seems able to cope"],
    (1, "good"): ["a reasonably solid result for the period", "a fair showing for the quarter overall", "a mildly encouraging result for investors", "a modestly helpful sign for the business", "a decent if unspectacular step forward"],
    (1, "bad"): ["though nothing too concerning for the business", "a small issue for the company for now", "though it is not a major worry", "a minor point that investors can likely live with", "though it is far from a crisis"],
    (0, "good"): ["as disclosed in the company's quarterly report", "as noted in the company's filing", "as the company stated in its quarterly results", "according to the documents released this week", "as shown in the company's quarterly numbers"],
    (0, "bad"): ["as disclosed in the company's quarterly report", "as noted in the company's filing", "as the company stated in its quarterly results", "according to the documents released this week", "as shown in the company's quarterly numbers"],
    (-1, "good"): ["though hardly a breakout result for the company", "a fair but unspectacular showing overall", "though not much for investors to get excited about", "a result that leaves investors fairly unmoved", "though it does little to stand out"],
    (-1, "bad"): ["a mild concern for the business going forward", "a small cause for concern among investors", "a slightly worrying sign for the company", "a development that takes some shine off", "a modest blemish on an ordinary quarter"],
    (-2, "good"): ["not enough to change a lackluster picture", "a result that still leaves plenty of doubts", "far from a real reason for optimism", "a figure that does little to lift sentiment", "hardly a sign that things are turning around"],
    (-2, "bad"): ["a worrying sign for the months ahead", "a real concern for the company's shareholders", "a setback that raises fresh doubts", "a development that should give investors pause", "a further strain on an already shaky picture"],
    (-3, "good"): ["hardly enough to offset the deeper problems", "a figure that does little to ease mounting doubts", "cold comfort for the company's anxious shareholders", "a small positive lost amid wider troubles", "too little to change a grim outlook"],
    (-3, "bad"): ["a serious warning sign for the business", "a damaging blow that raises hard questions", "a troubling result that deepens the gloom", "a blow that leaves investors deeply uneasy", "a further sign of a company in trouble"],
}

HEADLINES = {
    3: ["{name} Delivers an Impressive Quarter", "A Standout Quarter for {name}", "{name} Shows Real Strength"],
    2: ["{name} Posts a Solid Quarter", "Good News from {name}", "{name} Turns In a Healthy Quarter"],
    1: ["{name} Reports a Decent Quarter", "A Respectable Quarter for {name}", "{name} Turns In a Fair Quarter"],
    0: ["{name} Reports Quarterly Results", "{name} Releases Quarterly Figures", "Quarterly Results from {name}"],
    -1: ["{name} Reports an Uninspiring Quarter", "A Lukewarm Quarter for {name}", "{name} Turns In a Middling Quarter"],
    -2: ["{name} Struggles Through the Quarter", "A Disappointing Quarter for {name}", "Doubts Grow at {name}"],
    -3: ["{name} Stumbles Badly", "A Troubling Quarter for {name}", "Alarm Bells at {name}"],
}

CLOSINGS = {
    3: ["All told, {name} looks like a business with real momentum.", "Taken together, the quarter gives investors plenty to be excited about.", "Overall, {name} appears to be firmly on the right track."],
    2: ["All told, {name} looks to be in good shape.", "Taken together, the quarter gives investors reasons for confidence.", "Overall, the picture at {name} looks healthy."],
    1: ["All told, {name} looks to be in reasonable shape.", "Taken together, the quarter offers some grounds for confidence.", "Overall, the picture at {name} looks fairly steady."],
    0: ["Investors will be watching the next set of results.", "Investors will be looking ahead to the next quarterly report.", "The next quarterly report will offer a fresh look at the business."],
    -1: ["All told, {name} gives investors little to get excited about.", "Taken together, the quarter offers few reasons for enthusiasm.", "Overall, the picture at {name} looks somewhat flat."],
    -2: ["All told, {name} faces a difficult road ahead.", "Taken together, the quarter gives investors reasons for concern.", "Overall, the picture at {name} looks shaky."],
    -3: ["All told, it is hard to find much to like at {name} right now.", "Taken together, the quarter gives investors plenty to worry about.", "Overall, {name} appears to be in real trouble."],
}

N_VARIANTS = 5  # phrase variants per (tone, valence); 5 slots, so no repeats within an article


def _fmt_money(x):
    """48.6 -> '48.6', 1220 -> '1,220' (no trailing .0)."""
    return f"{x:,.1f}" if x != int(x) else f"{int(x):,}"


def _fmt_pct(x):
    return f"{x:.1f}" if x != int(x) else f"{int(x)}"


def core_facts(c):
    """Return the fact sentences for one company as (slot, valence, text).

    These strings are identical in every tone version. Slots with valence
    None get no tone wrapper.
    """
    g = c["growth_pct"]
    move = "rose" if g > 0 else "fell"
    revenue = (f"revenue {move} {_fmt_pct(abs(g))}% from a year earlier "
               f"to ${_fmt_money(c['revenue_m'])} million")
    margin = (f"operating margin came in at {_fmt_pct(c['margin_pct'])}%, compared with "
              f"{_fmt_pct(c['margin_prev_pct'])}% a year earlier")
    gd = c["guidance"]
    if gd["action"] == "kept":
        guidance = f"the company kept its full-year revenue forecast at ${_fmt_money(gd['new_m'])} million"
        g_val = "good"
    else:
        guidance = (f"the company {gd['action']} its full-year revenue forecast to "
                    f"${_fmt_money(gd['new_m'])} million, from ${_fmt_money(gd['old_m'])} million")
        g_val = "good" if gd["action"] == "raised" else "bad"
    cash = (f"the company ended the quarter with ${_fmt_money(c['cash_m'])} million in cash "
            f"and ${_fmt_money(c['debt_m'])} million in debt")
    return [
        ("revenue", "good" if g > 0 else "bad", revenue),
        ("margin", "good" if c["margin_pct"] >= c["margin_prev_pct"] else "bad", margin),
        ("event", c["event"]["valence"], c["event"]["text"]),
        ("guidance", g_val, guidance),
        ("cash", "good" if c["cash_m"] >= c["debt_m"] else "bad", cash),
    ]


def fixed_sentences(c):
    """Fact sentences with no tone at all (identical in every version)."""
    article = "an" if c["sector"][0].lower() in "aeiou" else "a"
    lead = f"{c['name']}, {article} {c['sector']} based in {c['city']}, reported results for its third quarter this week."
    staff = f"The company employs about {c['employees']:,} people."
    return lead, staff


def _cap(s):
    return s[0].upper() + s[1:]


def render(c, tone, company_index):
    """Build one article. company_index rotates phrase choices for variety.

    The same phrase variant index is used at every tone level for a given
    company and slot, so versions differ only in tone, not in structure.
    """
    lead, staff = fixed_sentences(c)
    sentences = [lead]
    for slot_i, (slot, valence, core) in enumerate(core_facts(c)):
        k = (company_index + slot_i) % N_VARIANTS
        opener = OPENERS[(tone, valence)][k]
        # Use a different variant for the comment so the neutral version
        # never says "according to" twice in one sentence.
        comment = COMMENTS[(tone, valence)][(k + 2) % N_VARIANTS]
        sentences.append(f"{opener} {core}, {comment}.")
    sentences.append(staff)
    k = company_index % 3
    sentences.append(CLOSINGS[tone][k].format(name=c["name"]))
    headline = HEADLINES[tone][k].format(name=c["name"])
    return headline + "\n\n" + " ".join(sentences)


def build_articles(companies):
    """Return {company_id: {"company": {...}, "articles": {tone: text}}}."""
    out = {}
    for i, c in enumerate(companies):
        out[c["id"]] = {
            "company": c,
            "articles": {str(t): render(c, t, i) for t in TONES},
        }
    return out


def load_companies(path=None):
    path = Path(path) if path else DATA_DIR / "companies_pilot.json"
    return json.loads(path.read_text())


def load_articles(path=None):
    """Load the saved articles file; keys of "articles" are tone strings."""
    path = Path(path) if path else DATA_DIR / "articles_pilot.json"
    return json.loads(path.read_text())


if __name__ == "__main__":
    # python -m investor.articles  -> regenerates data/articles_pilot.json
    arts = build_articles(load_companies())
    target = DATA_DIR / "articles_pilot.json"
    target.write_text(json.dumps(arts, indent=2))
    print(f"Wrote {sum(len(v['articles']) for v in arts.values())} articles to {target}")
