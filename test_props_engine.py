import numpy as np, pandas as pd
import props_engine as pe


def test_devig_sums_to_one():
    for m in ("power", "multiplicative"):
        po, pu, s = pe.devig_two_way(1.87, 1.95, m)
        assert abs(po + pu - 1) < 1e-6 and s > 1
    po, _, _ = pe.devig_two_way(1.5, 2.6)
    assert 0.55 < po < 0.65  # lopsided market stays lopsided


def test_prob_dist_sums_and_monotone():
    po, pu, pp = pe.prob_dist(22, 0.4, 21.0)
    assert abs(po + pu + pp - 1) < 1e-9 and pp > 0
    assert pe.prob_dist(22, 0.4, 21.5)[0] > pe.prob_dist(22, 0.4, 24.5)[0]
    assert pe.prob_dist(25, 0.4, 22.5)[0] > pe.prob_dist(20, 0.4, 22.5)[0]


def test_implied_mean_roundtrip():
    for mu in (4.2, 11.0, 24.0, 41.0):
        line = round(mu) - 0.5
        p = pe.p_over_cond(mu, 0.4, line)
        assert abs(pe.implied_mean(p, line, 0.4) - mu) < 0.08


def test_kelly_and_ev():
    assert pe.kelly_fraction(0.5, 0.5, 1.91) == 0.0
    assert pe.kelly_fraction(0.56, 0.44, 1.91) > 0
    assert pe.ev_pct(0.55, 0.45, 1.91) > 0


def test_parlay_correlation_raises_joint():
    legs = [{"player": "A", "stat_col": "PTS", "team": "X", "game": "g"},
            {"player": "A", "stat_col": "PRA", "team": "X", "game": "g"}]
    r = pe.leg_corr(*legs)
    assert r > 0.7
    c = np.array([[1, r], [r, 1]])
    out = pe.parlay_joint_prob([0.55, 0.55], c)
    assert out["joint"] > out["independent"] + 0.05


def test_market_mean_and_blend_shopping():
    offers = [{"book": "a", "line": 22.5, "over_odds": 1.91, "under_odds": 1.91},
              {"book": "b", "line": 22.5, "over_odds": 1.95, "under_odds": 1.87},
              {"book": "c", "line": 23.5, "over_odds": 1.91, "under_odds": 1.91}]
    m = pe.market_mean(offers, 0.4)
    assert 22.5 < m["mu"] < 24.5 and m["n_books"] == 3 and m["line_spread"] == 1.0


def test_calibration_report_detects_overconfidence():
    rng = np.random.default_rng(1)
    p_true = rng.uniform(0.4, 0.6, 4000)
    y = (rng.uniform(size=4000) < p_true).astype(int)
    over = 0.5 + (p_true - 0.5) * 3.0  # overconfident model
    df = pd.DataFrame({"p_model": over.clip(.02, .98), "p_market": p_true, "p_final": over.clip(.02, .98), "y": y})
    rep = pe.calibration_report(df)
    assert rep["brier_market"] < rep["brier_model"] and rep["skill_vs_market"] < 0


def test_ww_effect_and_rate():
    ids = list(range(30, 0, -1))
    star_ids = [i for i in ids if i % 3 != 0]  # star missed every 3rd game
    mins = [34 if i % 3 == 0 else 30 for i in ids]
    pts = [24 if i % 3 == 0 else 18 for i in ids]
    logs = pd.DataFrame({"GAME_ID": ids, "MIN": mins, "PTS": pts})
    star = pd.DataFrame({"GAME_ID": star_ids, "MIN": 35, "PTS": 25})
    r = pe.with_without_effect(logs, [("Star", star)], "PTS")
    assert r["n_used"] == 1 and r["d_minutes"] > 1 and r["rate_mult"] > 1.05
    assert pe.per_minute_rate(logs, "PTS", 0.9, 250) > pe.per_minute_rate(logs, "PTS", None)
