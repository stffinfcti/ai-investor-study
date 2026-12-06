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
    rows = [{"piece": "ORDF0", "cost_usd": .01}] * 20
    got = measured_projection(rows, 10)
    assert abs(got["dress_spend_usd"] - .2) < 1e-12
    assert abs(got["projected_full_usd"] - 2.0) < 1e-12
    assert got["within_projection_cap"] is False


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
