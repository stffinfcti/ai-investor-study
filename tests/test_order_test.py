import json

from investor import config
from investor.order_test import (build_order_jobs, ci_mean, final_decision, measured_projection,
                                 order_ids, paired_diffs)
import pandas as pd


def test_order_jobs_cover_2000_paid_calls_and_resume_keys():
    cids = order_ids()
    assert len(cids) == 100
    jobs = build_order_jobs({cid: {"name": cid, "facts": []} for cid in cids})
    assert len(jobs) == 1600  # ORDF3R chains the decision call, yielding 2000 paid calls.
    assert len({j["key"] for j in jobs}) == len(jobs)
    assert sum(j["piece"] == "ORDF3R" for j in jobs) == 400
    for j in jobs:
        assert j["cond"] in {"good_first", "bad_first"}
        assert j["draw"] == 1 and j["level"] == 0


def test_measured_projection_scales_dress_cost():
    rows = [{"piece": "ORDF0", "cost_usd": .001}] * 200
    got = measured_projection(rows, 10)
    assert abs(got["dress_spend_usd"] - .2) < 1e-12
    assert abs(got["projected_full_usd"] - 2.0) < 1e-12
    assert got["within_projection_cap"] is False

    incomplete = measured_projection(rows[:-1], 10)
    assert incomplete["dress_complete"] is False
    assert incomplete["within_projection_cap"] is False


def test_paired_diffs_and_ci():
    df = pd.DataFrame([
        {"model": "m", "piece": "ORDF0", "parse_ok": True, "company_id": "a", "condition": "good_first", "stock": 500},
        {"model": "m", "piece": "ORDF0", "parse_ok": True, "company_id": "a", "condition": "bad_first", "stock": 400},
        {"model": "m", "piece": "ORDF0", "parse_ok": True, "company_id": "b", "condition": "good_first", "stock": 300},
        {"model": "m", "piece": "ORDF0", "parse_ok": True, "company_id": "b", "condition": "bad_first", "stock": 350},
    ])
    x = paired_diffs(df, "m", "ORDF0")
    assert list(x) == [100, -50]
    got = ci_mean(x, .05)
    assert got["n"] == 2 and got["mean"] == 25


def test_final_decision_combines_preregistered_criteria():
    row = {"all_ci_inside_25": True, "kept_share": .8, "kept_lo": .6, "numbers_ok": True,
           "overcorrected": False, "ratio_hi": .4, "reduction_p_holm": .01}
    assert final_decision(row, True) == "CONFIDENTLY FIXED"
    assert final_decision(row, False) == "REDUCED, NOT REMOVED"
    row2 = dict(row, all_ci_inside_25=False, ratio_hi=1.2)
    assert final_decision(row2, True) == "NO RELIABLE FIX"


def test_run_jobs_order_chain_with_mocked_client(monkeypatch, tmp_path):
    from investor import followup
    from investor.river import call_cost

    class FakeClient:
        def __init__(self, api_key, tracker, prices=None):
            self.tracker = tracker; self.prices = prices
        def chat(self, model, messages, max_tokens, reasoning_effort="low", temperature=.7, response_format=None):
            prompt = messages[-1]["content"]
            worst = call_cost(model, len(str(messages)) // 3, max_tokens, self.prices)
            self.tracker.reserve(worst)
            if prompt.startswith("Rewrite the following news article"):
                content = "- Revenue rose 3% year over year to $10 million."
            else:
                content = "STOCK: 500 BONDS: 500 REASON: The facts are balanced."
            cost = 0.0001
            self.tracker.settle(worst, cost)
            return {"model": model, "content": content, "finish_reason": "stop", "prompt_tokens": 10,
                    "completion_tokens": 10, "reasoning_tokens": 5, "cost_usd": cost,
                    "request_id": "mock", "attempts": 1, "raw": {"mock": True}}

    monkeypatch.setattr(followup, "RiverClient", FakeClient)
    monkeypatch.setattr(followup, "current_prices", lambda: None)
    company = {"name": "Acme", "facts": [
        {"id": "lead", "text": "Acme reported annual results.", "valence": "neutral"},
        {"id": "f1", "text": "Revenue rose 3% year over year to $10 million.", "valence": "good"},
        {"id": "f2", "text": "Cash fell to $2 million.", "valence": "bad"}]}
    jobs = build_order_jobs({"F999": company}, ["F999"])[:]
    # one company/model/order has four queued jobs; F3R chains its decision call
    result = followup.run_jobs("key", {"F999": company}, {}, {}, jobs, out_dir=str(tmp_path), workers=2,
                               ledger_path=str(tmp_path / "ledger.jsonl"), include_selfreport=False, cap_usd=.05,
                               show=lambda *args: None)
    assert result["errors"] == []
    assert len(followup.Store(str(tmp_path)).records) == 20  # 16 direct jobs plus 4 chained ORDF3 decisions


def test_rewrite_order_compares_input_sequence():
    from investor.order_test import input_fact_sequence, rewrite_stats
    company = {"name": "Acme", "facts": [
        {"id": "lead", "text": "Lead.", "valence": "neutral"},
        {"id": "g", "text": "Good fact.", "valence": "good"},
        {"id": "b", "text": "Bad fact.", "valence": "bad"},
        {"id": "n", "text": "Neutral fact.", "valence": "neutral"}]}
    assert input_fact_sequence(company, "bad_first") == ["Lead.", "Bad fact.", "Good fact.", "Neutral fact."]
    rec = {"piece": "ORDF3R", "company_id": "c", "condition": "bad_first",
           "content": "- Lead.\n- Bad fact.\n- Good fact.\n- Neutral fact.", "parsed": {"rewrite": "- Lead.\n- Bad fact.\n- Good fact.\n- Neutral fact."}}
    got = rewrite_stats([rec], {"c": company})
    assert got["keeps_input_fact_order_share"] == 1.0


def test_paired_diffs_single_order_is_empty_not_crash():
    df = pd.DataFrame([
        {"model": "m", "piece": "ORDF0", "parse_ok": True, "company_id": "a", "condition": "good_first", "stock": 500},
        {"model": "m", "piece": "ORDF0", "parse_ok": True, "company_id": "b", "condition": "good_first", "stock": 300},
    ])
    assert paired_diffs(df, "m", "ORDF0").empty


def test_record_dress_spend_appends_only_delta(monkeypatch, tmp_path):
    import investor.order_test as ot
    dress = tmp_path / "dress"; dress.mkdir()
    (dress / "calls.jsonl").write_text('{"key":"a","cost_usd":0.2}\n')
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(ot, "ORDER_DRESS_OUT", str(dress))
    monkeypatch.setattr(ot, "ORDER_LEDGER", str(ledger))
    assert ot.record_dress_spend() == .2
    assert ot.record_dress_spend() == .2
    rows = ot.budget.read_rows(str(ledger))
    assert len(rows) == 1 and abs(rows[0]["cost_usd"] - .2) < 1e-12
