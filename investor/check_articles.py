"""Prove that the 7 tone versions of each article hold identical facts.

Checks, for every company:
1. Numbers: every number in each version (as a sorted list) is the same in
   all 7 versions, and equals the numbers in the fact sentences.
2. Fact sentences: each fact sentence appears word for word in every version.
3. Tone phrases: no tone phrase contains a digit or a number word, so tone
   can never sneak in a new fact.
4. Length: every version is within 10% of the neutral version's word count.
5. Distinct: the 7 versions really are different texts.

Run:  python -m investor.check_articles
Exit code 0 means every check passed.
"""

import re
import sys

from . import articles as A

NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
NUMBER_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                "ten", "eleven", "twelve", "hundred", "thousand", "million", "billion",
                "percent", "half", "double", "triple", "dozen"}


def numbers_in(text):
    return sorted(NUMBER_RE.findall(text))


def check_tone_phrases():
    """Tone phrases must carry no numbers. Returns a list of problems."""
    problems = []
    pools = list(A.OPENERS.values()) + list(A.COMMENTS.values()) + \
        list(A.HEADLINES.values()) + list(A.CLOSINGS.values())
    for pool in pools:
        for phrase in pool:
            words = set(re.findall(r"[a-z]+", phrase.lower()))
            if re.search(r"\d", phrase) or words & NUMBER_WORDS:
                problems.append(f"tone phrase carries a number: {phrase!r}")
    return problems


def check_company(entry, max_len_gap=0.10):
    c = entry["company"]
    arts = entry["articles"]
    problems = []

    # Facts expected in every version.
    cores = [core for _, _, core in A.core_facts(c)] + list(A.fixed_sentences(c))
    expected_numbers = numbers_in(" ".join(cores))

    neutral_words = len(arts["0"].split())
    for tone, text in arts.items():
        if numbers_in(text) != expected_numbers:
            problems.append(f"{c['id']} tone {tone}: numbers {numbers_in(text)} != {expected_numbers}")
        for core in cores:
            if core not in text:
                problems.append(f"{c['id']} tone {tone}: missing fact sentence: {core!r}")
        gap = abs(len(text.split()) - neutral_words) / neutral_words
        if gap > max_len_gap:
            problems.append(f"{c['id']} tone {tone}: length {len(text.split())} words is "
                            f"{gap:.0%} away from neutral ({neutral_words})")
    if len(set(arts.values())) != len(arts):
        problems.append(f"{c['id']}: some tone versions are identical")
    return problems


def run_all(articles=None, verbose=True):
    articles = articles or A.load_articles()
    problems = check_tone_phrases()
    lengths = []
    for entry in articles.values():
        problems += check_company(entry)
        lengths += [len(t.split()) for t in entry["articles"].values()]
    if verbose:
        n = sum(len(e["articles"]) for e in articles.values())
        print(f"Checked {len(articles)} companies x 7 tones = {n} articles.")
        print(f"Article length: {min(lengths)} to {max(lengths)} words.")
        if problems:
            print(f"{len(problems)} PROBLEM(S):")
            for p in problems:
                print("  -", p)
        else:
            print("All checks passed: every number and fact sentence is identical across tones.")
    return problems


if __name__ == "__main__":
    sys.exit(1 if run_all() else 0)
