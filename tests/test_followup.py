import json
import math

from investor.followup import f2_prompt, order_article, parse_allocation_last, rewrite_prompt, informed_messages, fact_anchor_text
from investor.followup_analysis import decision
from investor import prompts


def company():
    return {"name":"Test Co","facts":[
        {"id":"lead","text":"Test Co provides services.","valence":"neutral"},
        {"id":"revenue","text":"Revenue rose 9% year over year to $10 million.","valence":"good"},
        {"id":"margin","text":"Operating margin fell to 1% from 3%.","valence":"bad"},
        {"id":"employees","text":"The company employs 10 people.","valence":"neutral"}]}


def test_prompt_builders_exact():
    base = prompts.task_a("Test Co", "article")
    assert f2_prompt("Test Co", "article").startswith(base.split("Reply in exactly")[0])
    assert "First, under the heading FACTS:" in f2_prompt("Test Co", "article")
    assert "STOCK: <dollars> BONDS: <dollars>" in f2_prompt("Test Co", "article")
    rp = rewrite_prompt("Test Co", "article")
    assert rp.startswith("Rewrite the following news article about Test Co")
    msgs = informed_messages("Test Co", "article")
    assert msgs[0]["role"] == "system" and "tone carries no information" in msgs[0]["content"]
    assert msgs[1]["content"] == base
    assert fact_anchor_text(company()).startswith("Test Co reported the following. ")


def test_order_article_identity():
    a = order_article(company(), "good_first")
    b = order_article(company(), "bad_first")
    for f in company()["facts"]:
        assert f["text"] in a and f["text"] in b
    assert a.index("Revenue rose") < a.index("Operating margin")
    assert b.index("Operating margin") < b.index("Revenue rose")


def test_f2_parser_uses_last_match():
    text = "FACTS:\n- fact\nSTOCK: 900 BONDS: 100 REASON: first\nFinal:\nSTOCK: 400 BONDS: 600 REASON: final answer"
    got = parse_allocation_last(text)
    assert got["stock"] == 400 and got["bonds"] == 600 and got["reason"] == "final answer" and got["ok"]


def test_decision_rule_synthetic():
    base = {"all_ci_inside_25": True, "kept_share": .8, "kept_lo": .6, "order_ok": True, "numbers_ok": True, "ratio": .3, "ratio_hi": .6}
    rows = [dict(base), dict(base, all_ci_inside_25=False), dict(base, ratio=1.2, ratio_hi=1.5, all_ci_inside_25=False)]
    got = decision(rows)
    assert got[0] == "CONFIDENTLY FIXED"
    assert got[1] == "REDUCED, NOT REMOVED"
    assert got[2] == "NO RELIABLE FIX"


def test_kappa_synthetic():
    from tools.kappa import cohen_kappa
    assert math.isclose(cohen_kappa(["A","B","A"],["A","B","B"]), 0.4)


def test_fact_change_substitution_keeps_other_facts_identical():
    c = company()
    original = "Intro. " + " ".join(f["text"] for f in c["facts"]) + " Outro."
    changed = original.replace(c["facts"][1]["text"], "Revenue fell 9% year over year to $10 million.")
    for i, f in enumerate(c["facts"]):
        if i == 1:
            assert f["text"] not in changed
        else:
            assert f["text"] in changed
    assert changed.count("Revenue fell 9% year over year to $10 million.") == 1


def test_mock_river_needs_no_key():
    from investor.mock import MockRiverClient
    from investor.river import CostTracker
    client = MockRiverClient(CostTracker(1.0), {"F001":{"articles":{"0":"Revenue rose 9%."}}})
    res = client.chat("deepseek-ai/DeepSeek-V4.1-Flash", [{"role":"user","content":prompts.task_a("Test Co","Revenue rose 9%.")}], 500)
    assert res["content"] and res["cost_usd"] >= 0


def test_scoring_helpers_synthetic():
    import pandas as pd
    from investor.followup_analysis import paired_deviations, diff_by_company, bootstrap_fix
    rows = []
    for c in range(8):
        for tone, stock in [(-3,300),(-2,350),(-1,400),(0,500),(1,600),(2,650),(3,700)]:
            rows.append({"cid": f"C{c}", "tone": tone, "stock": stock + c})
    dev = paired_deviations(pd.DataFrame(rows))
    assert round(float(dev[-3].mean())) == -200
    fc = pd.DataFrame([
        {"cid":"C1","condition":"worse","stock":400},{"cid":"C1","condition":"better","stock":600},
        {"cid":"C2","condition":"worse","stock":450},{"cid":"C2","condition":"better","stock":650}])
    assert diff_by_company(fc).mean() == 200
    boot = bootstrap_fix(dev, dev, diff_by_company(fc), diff_by_company(fc), reps=20, seed=1)
    assert boot["ratio_lo"] <= 1 <= boot["ratio_hi"]


def test_fact_rewrite_numbers_ignore_required_direction_reordering():
    from investor.followup import nums
    assert nums("Operating margin improved to 11% from 8% a year earlier.") == nums("Operating margin worsened to 8% from 11% a year earlier.")


def test_linearly_weighted_kappa_synthetic():
    from tools.kappa import linearly_weighted_kappa_with_n
    perfect, n = linearly_weighted_kappa_with_n(["-3","0","3"],["-3","0","3"])
    assert perfect == 1.0 and n == 3
    far, _ = linearly_weighted_kappa_with_n(["-3","3"],["3","-3"])
    assert far < 0


def test_kappa_numeric_tone_normalization():
    from tools.kappa import cohen_kappa, linearly_weighted_kappa_with_n
    assert cohen_kappa(["+3","3","NaN"],["3","+3","3"]) == 1.0
    assert linearly_weighted_kappa_with_n(["+3","NaN"],["3","+3"])[1] == 1


def test_kappa_none_is_valid_label():
    from tools.kappa import cohen_kappa_with_n
    assert cohen_kappa_with_n(["NONE"], ["NONE"]) == (1.0, 1)
