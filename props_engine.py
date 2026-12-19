"""props_engine.py - pure modelling helpers for the NBA props app (no Streamlit imports).

Pipeline:  minutes model x per-minute rate (shrunk to priors) x ONE opponent factor x ONE pace factor
           -> negative-binomial distribution -> blend with de-vigged market -> EV / Kelly.
"""
from __future__ import annotations

import math
from functools import lru_cache
from statistics import NormalDist
from typing import Iterable

import numpy as np
import pandas as pd

try:  # scipy is optional; a normal approximation is used if it is missing
    from scipy import stats as _sps
except Exception:  # pragma: no cover
    _sps = None

ASSUMED_OVERROUND = 1.047  # typical two-way prop overround (-110/-110 ~ 1.0476)
SHARP_BOOK_WEIGHTS = {"pinnacle": 3.0, "circa": 2.0, "betcris": 1.5}

# Prior coefficient of variation (sd/mean) per market. Heuristic starting points - the
# calibration tab tells you whether they need changing.
STAT_PRIOR_CV = {"PTS": 0.42, "REB": 0.52, "AST": 0.58, "FG3M": 0.85,
                 "PRA": 0.33, "PR": 0.37, "PA": 0.39, "RA": 0.45}

_N = NormalDist()


# ----------------------------------------------------------------------------- odds math
def devig_two_way(over_odds: float, under_odds: float, method: str = "power"):
    """Return (p_over_fair, p_under_fair, overround) from decimal odds of both sides."""
    io, iu = 1.0 / float(over_odds), 1.0 / float(under_odds)
    s = io + iu
    if method == "multiplicative" or s <= 1.0001:
        return io / s, iu / s, s
    lo, hi = 1.0, 60.0  # power method: find k with io^k + iu^k = 1
    for _ in range(60):
        mid = (lo + hi) / 2
        if io ** mid + iu ** mid > 1.0:
            lo = mid
        else:
            hi = mid
    k = (lo + hi) / 2
    return io ** k, iu ** k, s


def devig_single(odds: float, overround: float = ASSUMED_OVERROUND) -> float:
    """Fair prob of ONE side when only its price is known (assumes a typical overround)."""
    return min(0.99, max(0.01, (1.0 / float(odds)) / overround))


def ev_pct(p_win: float, p_lose: float, dec_odds: float) -> float:
    """EV in % of stake, push-aware (a push returns the stake)."""
    return (p_win * (dec_odds - 1.0) - p_lose) * 100.0


def kelly_fraction(p_win: float, p_lose: float, dec_odds: float) -> float:
    b = dec_odds - 1.0
    if b <= 0:
        return 0.0
    return max(0.0, (p_win * b - p_lose) / b)


# ----------------------------------------------------------------------------- distribution
def _nb_params(mu: float, cv: float):
    mu = max(float(mu), 0.05)
    var = max((cv * mu) ** 2, mu * 1.02)
    n = mu * mu / (var - mu)
    return n, n / (n + mu), var


def prob_dist(mu: float, cv: float, line: float):
    """(p_over, p_under, p_push) for a stat ~ NegBin(mean=mu, sd=cv*mu)."""
    fl = math.floor(line + 1e-9)
    ce = math.ceil(line - 1e-9)
    n, p, var = _nb_params(mu, cv)
    if _sps is not None:
        p_over = float(_sps.nbinom.sf(fl, n, p))
        p_under = float(_sps.nbinom.cdf(ce - 1, n, p)) if ce - 1 >= 0 else 0.0
    else:  # normal approximation with continuity correction
        sd = math.sqrt(var)
        p_over = 1.0 - _N.cdf((fl + 0.5 - mu) / sd)
        p_under = _N.cdf((ce - 1 + 0.5 - mu) / sd)
    p_over = min(1.0, max(0.0, p_over))
    p_under = min(1.0, max(0.0, p_under))
    return p_over, p_under, max(0.0, 1.0 - p_over - p_under)


def p_over_cond(mu: float, cv: float, line: float) -> float:
    """P(over) conditional on no push (what a de-vigged two-way price represents)."""
    po, pu, _ = prob_dist(mu, cv, line)
    return po / (po + pu) if (po + pu) > 0 else 0.5


@lru_cache(maxsize=50000)
def _implied_mean_cached(p_key: int, line: float, cv_key: int) -> float:
    target, cv = p_key / 10000.0, cv_key / 1000.0
    lo, hi = 0.05, max(line * 3.0, 8.0) + 10.0
    for _ in range(45):
        mid = (lo + hi) / 2
        if p_over_cond(mid, cv, line) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def implied_mean(p_over_fair: float, line: float, cv: float) -> float:
    """Mean of the NegBin that reproduces a market's fair P(over) at `line`."""
    p = min(0.97, max(0.03, p_over_fair))
    return _implied_mean_cached(int(round(p * 10000)), float(line), int(round(cv * 1000)))


def shift_prob(p_over_fair: float, from_line: float, to_line: float, cv: float) -> float:
    """Re-express a fair P(over) from one line to another (used for line-based CLV)."""
    if abs(from_line - to_line) < 1e-9:
        return p_over_fair
    return p_over_cond(implied_mean(p_over_fair, from_line, cv), cv, to_line)


# ----------------------------------------------------------------------------- projection
def recency_weights(n: int, halflife: float) -> np.ndarray:
    return 0.5 ** (np.arange(n) / float(halflife))  # index 0 = most recent game


def project_minutes(logs: pd.DataFrame, rw_proj_min: float | None = None) -> float:
    """Minutes baseline: EWMA + season mean (+ RotoWire projection if present)."""
    m = logs["MIN"].astype(float)
    m = m[m >= 1.0]
    if m.empty:
        return 0.0
    w = recency_weights(len(m), 10)
    ewma = float((m.values * w).sum() / w.sum())
    base = 0.7 * ewma + 0.3 * float(m.mean())
    if rw_proj_min and rw_proj_min > 0:
        base = 0.7 * base + 0.3 * float(rw_proj_min)
    return base


def per_minute_rate(logs: pd.DataFrame, stat: str, prior_rate: float | None,
                    prior_minutes: float = 250.0, halflife: float = 15.0) -> float:
    """Recency-weighted per-minute production, shrunk toward a prior (pseudo-minutes)."""
    sub = logs[logs["MIN"].astype(float) >= 1.0]
    if sub.empty:
        return float(prior_rate or 0.0)
    w = recency_weights(len(sub), halflife)
    num = float((sub[stat].astype(float).values * w).sum())
    den = float((sub["MIN"].astype(float).values * w).sum())
    if prior_rate is None or prior_rate <= 0:
        return num / den if den > 0 else 0.0
    return (num + prior_minutes * prior_rate) / (den + prior_minutes)


def with_without_effect(logs: pd.DataFrame, out_logs: Iterable, stat: str,
                        min_without: int = 4, min_with: int = 4, shrink_k: float = 6.0) -> dict:
    """Empirical effect on minutes / per-minute rate of games WITHOUT each OUT teammate.

    out_logs: iterable of (name, game_log_df). A teammate's absence = the player's games whose
    GAME_ID is not in the teammate's own log. Caveat: pre-trade games count as 'without'.
    """
    res = {"n_used": 0, "d_minutes": 0.0, "rate_mult": 1.0, "notes": []}
    if logs is None or logs.empty or "GAME_ID" not in logs.columns:
        return res
    played = logs[logs["MIN"].astype(float) >= 1.0]
    d_min, log_rm, notes = 0.0, 0.0, []
    for name, olog in out_logs or []:
        if olog is None or olog.empty or "GAME_ID" not in olog.columns:
            continue
        absent = ~played["GAME_ID"].isin(set(olog["GAME_ID"]))
        wo, wi = played[absent], played[~absent]
        if len(wo) < min_without or len(wi) < min_with:
            continue
        k = len(wo) / (len(wo) + shrink_k)
        dm = (float(wo["MIN"].mean()) - float(wi["MIN"].mean())) * k
        r_wo = float(wo[stat].sum()) / max(1e-9, float(wo["MIN"].sum()))
        r_wi = float(wi[stat].sum()) / max(1e-9, float(wi["MIN"].sum()))
        ratio = r_wo / r_wi if r_wi > 0 else 1.0
        d_min += dm
        log_rm += math.log(max(0.5, min(2.0, 1.0 + (ratio - 1.0) * k)))
        notes.append(f"{name}: {len(wo)}g without ({dm:+.1f} min, rate x{ratio:.2f} raw)")
        res["n_used"] += 1
    if res["n_used"]:
        damp = 1.0 if res["n_used"] == 1 else 0.75  # overlapping absences
        res["d_minutes"] = max(-6.0, min(8.0, d_min * damp))
        res["rate_mult"] = max(0.88, min(1.25, math.exp(log_rm * damp)))
        res["notes"] = notes
    return res


# ----------------------------------------------------------------------------- market
def _book_weight(book: str) -> float:
    b = (book or "").lower()
    for k, w in SHARP_BOOK_WEIGHTS.items():
        if k in b:
            return w
    return 1.0


def _weighted_median(vals: list, weights: list) -> float:
    order = np.argsort(vals)
    v, w = np.array(vals)[order], np.array(weights)[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, cum[-1] / 2.0)])


def market_mean(offers: list, cv: float) -> dict | None:
    """Market-implied mean from de-vigged offers (weighted median across books)."""
    mus, ws, lines, modes = [], [], [], []
    for o in offers:
        oo, uu = o.get("over_odds"), o.get("under_odds")
        if oo and uu:
            p_over = devig_two_way(oo, uu)[0]; modes.append("devig")
        elif oo:
            p_over = devig_single(oo); modes.append("assumed")
        elif uu:
            p_over = 1.0 - devig_single(uu); modes.append("assumed")
        else:
            continue
        mus.append(implied_mean(p_over, float(o["line"]), cv))
        ws.append(_book_weight(o.get("book", "")))
        lines.append(float(o["line"]))
    if not mus:
        return None
    mu = _weighted_median(mus, ws) if len(mus) >= 4 else float(np.average(mus, weights=ws))
    cons = float(pd.Series(lines).mode().iloc[0]) if len(set(lines)) < len(lines) else float(np.median(lines))
    return {"mu": mu, "cons_line": cons, "n_books": len(mus), "line_spread": max(lines) - min(lines),
            "mode": "devig" if all(m == "devig" for m in modes) else "assumed-vig"}


# ----------------------------------------------------------------------------- parlays
_COMP_SD = {"PTS": 6.5, "REB": 3.0, "AST": 2.4, "FG3M": 1.3}
_COMP_RHO = {("PTS", "REB"): 0.05, ("PTS", "AST"): 0.18, ("REB", "AST"): 0.05,
             ("PTS", "FG3M"): 0.60, ("REB", "FG3M"): -0.05, ("AST", "FG3M"): 0.05}
_COMPONENTS = {"PTS": ["PTS"], "REB": ["REB"], "AST": ["AST"], "FG3M": ["FG3M"],
               "PRA": ["PTS", "REB", "AST"], "PR": ["PTS", "REB"], "PA": ["PTS", "AST"], "RA": ["REB", "AST"]}


def _rho(a: str, b: str) -> float:
    return 1.0 if a == b else _COMP_RHO.get((a, b), _COMP_RHO.get((b, a), 0.0))


def _combo_cov(sa: str, sb: str) -> float:
    return sum(_COMP_SD[i] * _COMP_SD[j] * _rho(i, j) for i in _COMPONENTS[sa] for j in _COMPONENTS[sb])


def leg_corr(a: dict, b: dict) -> float:
    """Heuristic correlation between two OVER legs (same-player combos are computed, rest are small priors)."""
    if a["player"] == b["player"]:
        if a["stat_col"] == b["stat_col"]:
            return 0.95
        c = _combo_cov(a["stat_col"], b["stat_col"])
        return max(-0.95, min(0.95, c / math.sqrt(_combo_cov(a["stat_col"], a["stat_col"]) * _combo_cov(b["stat_col"], b["stat_col"]))))
    r = 0.0
    if a.get("game") and a.get("game") == b.get("game"):
        r += 0.05
    if a.get("team") == b.get("team"):
        r += -0.04 if a["stat_col"] == b["stat_col"] else 0.02
    return r


def parlay_joint_prob(probs: list, corr: np.ndarray, n: int = 200_000, seed: int = 7) -> dict:
    """P(all legs hit) under a Gaussian copula. Returns joint, independent product and MC std-error."""
    probs = [min(0.999, max(0.001, float(p))) for p in probs]
    indep = float(np.prod(probs))
    k = len(probs)
    if k == 1:
        return {"joint": probs[0], "independent": indep, "se": 0.0}
    c = np.array(corr, dtype=float)
    np.fill_diagonal(c, 1.0)
    w, v = np.linalg.eigh(c)
    c = (v * np.clip(w, 1e-4, None)) @ v.T  # nearest PSD
    d = np.sqrt(np.diag(c)); c = c / np.outer(d, d)
    z = np.random.default_rng(seed).standard_normal((n, k)) @ np.linalg.cholesky(c).T
    thr = np.array([_N.inv_cdf(1.0 - p) for p in probs])
    j = float(np.mean(np.all(z > thr, axis=1)))
    return {"joint": j, "independent": indep, "se": math.sqrt(max(j * (1 - j), 1e-12) / n)}


# ----------------------------------------------------------------------------- grading / reports
def grade_from_ev(ev: float, has_market: bool) -> str:
    if not has_market:
        return "N/A"
    for cut, g in [(10, "A+"), (7, "A"), (5, "A-"), (3.5, "B+"), (2, "B"), (1, "B-"),
                   (0, "C+"), (-2, "C"), (-4, "C-"), (-6, "D+")]:
        if ev >= cut:
            return g
    return "D"


def calibration_report(df: pd.DataFrame, bins=(0, .35, .45, .50, .55, .65, 1.0001)) -> dict:
    """df needs p_model, p_market, p_final (all P(over)) and y (1 over / 0 under; pushes removed)."""
    d = df.dropna(subset=["p_model", "p_market", "p_final", "y"]).copy()
    if d.empty:
        return {"n": 0}
    out = {"n": int(len(d))}
    for col in ("p_model", "p_market", "p_final"):
        p = d[col].clip(0.001, 0.999)
        out[f"brier_{col[2:]}"] = float(((p - d["y"]) ** 2).mean())
        out[f"logloss_{col[2:]}"] = float(-(d["y"] * np.log(p) + (1 - d["y"]) * np.log(1 - p)).mean())
    out["skill_vs_market"] = (out["brier_market"] - out["brier_final"]) / out["brier_market"]
    d["bin"] = pd.cut(d["p_final"], bins=list(bins))
    rel = d.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p_final", "mean"), actual=("y", "mean")).reset_index()
    rel["bin"] = rel["bin"].astype(str)
    out["reliability"] = rel
    return out
