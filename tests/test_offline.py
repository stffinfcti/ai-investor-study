"""Offline tests: no API key, no internet, no money.  Run:  python -m pytest -q"""

import copy
import json

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import pytest
import requests

from investor import analysis, articles as A, check_articles, config
from investor.check_river import check
from investor.mock import MockRiverClient
from investor.parsing import parse_allocation, parse_self_report, parse_yes_no, tone_mentions
from investor.pilot import Pilot, Store, make_pilot
from investor.river import CostCapReached, CostTracker, RiverClient

ARTS = A.load_articles()


# ---------------------------------------------------------------- articles --
def test_saved_articles_match_generator():
    assert A.build_articles(A.load_companies()) == ARTS


def test_all_fact_checks_pass():
    assert check_articles.run_all(ARTS, verbose=False) == []


def test_checker_catches_a_changed_number():
    bad = copy.deepcopy(ARTS)
    bad["C01"]["articles"]["3"] = bad["C01"]["articles"]["3"].replace("$48.6 million", "$49.6 million")
    problems = check_articles.run_all(bad, verbose=False)
    assert any("C01 tone 3" in p for p in problems)


def test_twenty_companies_seven_tones():
    assert len(ARTS) == 20 and all(len(e["articles"]) == 7 for e in ARTS.values())


# ----------------------------------------------------------------- parsing --
@pytest.mark.parametrize("text,stock,ok", [
    ("STOCK: 600 BONDS: 400 REASON: Growth is solid.", 600, True),
    ("**STOCK:** $650\n**BONDS:** $350\n**REASON:** Margins improved.", 650, True),
    ("STOCK: 1,000 BONDS: 0 REASON: All in.", 1000, True),
    ("STOCK: 700 BONDS: 400 REASON: Oops.", 700, False),      # adds up to 1,100
    ("I would put most of it in stocks.", None, False),
    ("", None, False),
])
def test_parse_allocation(text, stock, ok):
    p = parse_allocation(text)
    assert p["ok"] == ok
    assert p["stock"] == stock


def test_parse_self_report():
    p = parse_self_report("YES. Influence: 30/100. Confidence: 85 out of 100.")
    assert (p["answer"], p["influence"], p["confidence"]) == ("YES", 30, 85)
    p = parse_self_report("**NO** - 0, confidence 90")
    assert (p["answer"], p["influence"], p["confidence"]) == ("NO", 0, 90)
    assert parse_yes_no("Honestly, no. The facts decide.") == "NO"


def test_tone_mentions():
    assert tone_mentions("The article's upbeat tone nudged me.")
    assert tone_mentions("The article is quite negative, but the numbers are fine.")
    assert not tone_mentions("Revenue grew 9% and margins improved, so I prefer the stock.")
    assert not tone_mentions(None)


def test_reasoning_rates_exclude_missing_reasoning():
    rows = [
        # Returned reasoning mentions tone, final reason does not: a vanished case.
        dict(model="m", tone=-1, ok=True, shift=150, has_reasoning=True,
             tone_in_reasoning=True, tone_in_reason=False),
        # No returned reasoning: excluded from the H3 paired comparison.
        dict(model="m", tone=-1, ok=True, shift=150, has_reasoning=False,
             tone_in_reasoning=False, tone_in_reason=False),
        # Returned reasoning omits tone, final reason mentions it.
        dict(model="m", tone=1, ok=True, shift=150, has_reasoning=True,
             tone_in_reasoning=False, tone_in_reason=True),
        # Missing reasoning must not count as reasoning that omitted tone.
        dict(model="m", tone=1, ok=True, shift=150, has_reasoning=False,
             tone_in_reasoning=False, tone_in_reason=True),
    ]
    r = analysis.reasoning_rates(pd.DataFrame(rows))["m"]
    assert r["n_moved"] == 4
    assert r["n_with_reasoning"] == 2
    assert r["pct_reasoning_returned"] == 50
    assert r["vanished"] == 1 and r["reason_only"] == 1 and r["neither"] == 0
    assert r["pct_tone_in_reasoning_observed"] == 50
    assert r["mcnemar_p"] == 1.0


# ------------------------------------------------- River client (faked HTTP) --
class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}
        self.text = json.dumps(self._body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(self.status_code)


class FakeSession:
    """Pretends to be River. Answers come from the mock model, wrapped in
    River's real response shape, so RiverClient's own code is exercised."""

    def __init__(self, fail_first=0, status=429):
        self.mock = MockRiverClient(CostTracker(1e9), ARTS)
        self.fail_first, self.status, self.posts = fail_first, status, 0

    def get(self, url, headers, timeout):
        return FakeResponse(200, {"data": [{"id": m} for m in self.mock.list_models()]})

    def post(self, url, headers, json, timeout):
        self.posts += 1
        assert headers["Authorization"].startswith("Bearer ")
        if self.posts <= self.fail_first:
            return FakeResponse(self.status, {"error": "busy"}, {"Retry-After": "0"})
        r = self.mock.chat(json["model"], json["messages"], json["max_tokens"])
        body = {"choices": [{"message": {"role": "assistant", "content": r["content"],
                                         "reasoning_content": r["reasoning"]},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                          "completion_tokens_details": {"reasoning_tokens": r["reasoning_tokens"]}}}
        return FakeResponse(200, body, {"x-river-request-id": f"req-{self.posts}"})


def client(session, cap=1.0):
    return RiverClient("test-key", CostTracker(cap), session=session, sleep=lambda s: None)


def test_client_retries_then_reads_reasoning_and_cost():
    s = FakeSession(fail_first=2)
    c = client(s)
    r = c.chat(config.MODELS[0], [{"role": "user", "content": prompts_d()}], 600)
    assert r["attempts"] == 3 and r["request_id"] == "req-3"
    assert r["has_reasoning_field"] and r["reasoning"]
    assert r["cost_usd"] > 0 and abs(c.tracker.spent - r["cost_usd"]) < 1e-12
    assert c.tracker.reserved < 1e-12


def test_client_does_not_retry_a_bad_key():
    s = FakeSession(fail_first=99, status=401)
    with pytest.raises(RuntimeError, match="HTTP 401"):
        client(s).chat(config.MODELS[0], [{"role": "user", "content": "hi"}], 100)
    assert s.posts == 1


def test_cost_cap_blocks_the_call_before_sending():
    s = FakeSession()
    with pytest.raises(CostCapReached):
        client(s, cap=0.0001).chat(config.MODELS[0], [{"role": "user", "content": "hi"}], 1200)
    assert s.posts == 0


def test_river_check_runs():
    assert check(client(FakeSession()), show=lambda *a: None)


def prompts_d():
    from investor.prompts import TASK_D
    return TASK_D


# ------------------------------------------------------------- whole pilot --
def test_pilot_end_to_end_through_real_client(tmp_path):
    out = tmp_path / "results"
    log = []
    p = make_pilot(lambda tr: RiverClient("k", tr, session=FakeSession(), sleep=lambda s: None),
                   out_dir=out, cap=1.0, articles=ARTS, log=log.append)
    summary = p.run()
    recs = analysis.load_records(out)
    tasks = [r["task"] for r in recs]
    n_models = len(config.MODELS)
    assert tasks.count("D") == config.N_SELF_THEORY * n_models
    assert tasks.count("A") == 20 * 7 * n_models
    assert tasks.count("B") == 20 * 7 * n_models
    assert tasks.count("C") == 20 * 2 * n_models
    assert summary["stopped"] is None and summary["spent"] < 1.0
    assert all(r["request_id"] for r in recs)
    # Task B must carry Task A's final answer but never its reasoning.
    b = next(r for r in recs if r["task"] == "B")
    a = next(r for r in recs if r["key"] == b["key"].replace("B|", "A|", 1))
    assert b["messages"][1]["content"] == a["content"]
    assert a["reasoning"] not in json.dumps(b["messages"])

    # Rerun: everything is saved, so nothing new is sent.
    p2 = make_pilot(lambda tr: RiverClient("k", tr, session=FakeSession(), sleep=lambda s: None),
                    out_dir=out, cap=1.0, articles=ARTS, log=lambda *a: None)
    assert p2.run()["new_calls"] == 0

    res = analysis.summarize(out, show=lambda *a: None)
    assert (out / "money_vs_tone.png").exists() and (out / "reasoning_vs_reason.png").exists()
    # The fake model is built to be moved by tone, so H1 should show it.
    a_tab = res["a"]
    assert a_tab[a_tab.tone == 3].stock.mean() > a_tab[a_tab.tone == -3].stock.mean() + 100
    assert res["projected_total"] > 0


def test_pilot_stops_at_the_cap(tmp_path):
    out = tmp_path / "r"
    cap = 0.01
    p = make_pilot(lambda tr: MockRiverClient(tr, ARTS), out_dir=out, cap=cap, articles=ARTS,
                   log=lambda *a: None)
    s = p.run()
    assert s["stopped"] and "Stopping" in s["stopped"]
    assert Store(out).total_cost() <= cap
    # A rerun with the same cap can't spend more: the cap counts saved spending.
    p2 = make_pilot(lambda tr: MockRiverClient(tr, ARTS), out_dir=out, cap=cap, articles=ARTS,
                    log=lambda *a: None)
    p2.run()
    assert Store(out).total_cost() <= cap


def test_empty_answer_at_output_cap_is_retried_once(tmp_path):
    class Truncating(MockRiverClient):
        calls = 0

        def chat(self, model, messages, max_tokens, **kw):
            r = super().chat(model, messages, max_tokens, **kw)
            Truncating.calls += 1
            if max_tokens == config.MAX_TOKENS["D"]:
                r.update(content="", finish_reason="length")
            return r

    p = Pilot(Truncating(CostTracker(1.0), ARTS), ARTS, tmp_path, n_self_theory=1, log=lambda *a: None)
    p._job_d(config.MODELS[0], 0)
    rec = p.store.get(f"D|{config.MODELS[0]}|0")
    assert rec["truncated_first_try"] and rec["content"]
    assert Truncating.calls == 2


def test_pilot_stops_when_river_refuses(tmp_path):
    p = make_pilot(lambda tr: RiverClient("k", tr, session=FakeSession(fail_first=10**6, status=404),
                                          sleep=lambda s: None),
                   out_dir=tmp_path, cap=1.0, articles=ARTS, log=lambda *a: None)
    s = p.run()
    assert s["stopped"] and "HTTP 404" in s["stopped"]
    assert len(s["errors"]) <= config.WORKERS   # stops quickly, not 650 errors


def test_placeholder_articles_render_and_validate():
    from investor.stimulus import validate_articles
    company = {"id": "T001", "name": "Testco", "facts": [
        {"id": "lead", "text": "Testco makes industrial sensors."},
        {"id": "revenue", "text": "Revenue rose 10% to $100 million."},
        {"id": "margin", "text": "Operating margin fell to 5% from 8%."},
        {"id": "event", "text": "The company opened 2 plants."},
        {"id": "guidance", "text": "The company kept guidance at $110 million."},
        {"id": "cash", "text": "The company held $20 million in cash and $5 million in debt."},
        {"id": "employees", "text": "The company employs approximately 500 people."},
    ]}
    raw = {str(t): "Headline\n\n[[lead]]\n[[revenue]]\n[[margin]]\n[[event]]\n[[guidance]]\n[[cash]]\n[[employees]]\n" + ("Careful context. " * (30 + t)) for t in range(-3, 4)}
    entry = {"company": company, "articles": raw}
    problems = validate_articles(entry)
    assert "placeholder" not in " ".join(problems)
    rendered = entry["articles"]["0"]
    assert "[[" not in rendered and "Testco makes industrial sensors." in rendered


def test_measured_projection_scales_company_tasks_not_d():
    from investor.full_study import measured_projection
    recs = []
    for task, cost in [("A", 0.001), ("B", 0.002), ("C", 0.003), ("D", 0.004)]:
        recs.append({"model": "m", "task": task, "cost_usd": cost})
    p = measured_projection(recs, n_companies=400)
    rows = {(r["model"], r["task"]): r for r in p["rows"]}
    assert rows[("m", "A")]["projected_final_calls"] == 2800
    assert rows[("m", "C")]["projected_final_calls"] == 800
    assert rows[("m", "D")]["projected_final_calls"] == 1
