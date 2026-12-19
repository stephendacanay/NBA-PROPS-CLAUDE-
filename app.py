from datetime import datetime, timedelta
import json
import math
import os
import re
from zoneinfo import ZoneInfo
from urllib.parse import quote_plus
import requests
import pandas as pd
import streamlit as st
import numpy as np

import props_engine as pe
import props_store as store

# ---------------------------------------------------------
# PAGE CONFIG & SESSION STATE INIT
# ---------------------------------------------------------
st.set_page_config(
    page_title="NBA Pre-Game Prop, Ladder & Parlay Analyzer",
    page_icon="🏀",
    layout="wide",
)

BET_LOG_FILE = "nba_bet_tracker.csv"  # legacy CSV, auto-imported once into SQLite

# Betting-engine settings (overwritten from the sidebar on every run)
BETTING_CFG = {
    "bankroll": 1000.0, "model_weight": 0.30, "min_ev_pct": 2.0, "kelly_frac": 0.25, "max_bet_pct": 2.0,
    "min_games": 8, "regions": "us,eu", "my_books": [], "log_evals": True, "league_total": 226.0,
}
store.init()
store.migrate_legacy_csv(BET_LOG_FILE)

if "parlay_legs" not in st.session_state:
    st.session_state.parlay_legs = []
if "book_lines_map" not in st.session_state:
    # Keyed by f"{player_id}_{stat_col}" -> {"line": float, "odds": float, "closing_line": float | None}
    st.session_state.book_lines_map = {}
if "minutes_caps_map" not in st.session_state:
    # Keyed by player_id -> float (0 = no cap)
    st.session_state.minutes_caps_map = {}

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_WEB_BASE = "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}

def _to_et_date(iso: str) -> str:
    """ESPN gameDate is UTC; convert to the US/Eastern calendar date so it matches the slate date."""
    try:
        return pd.to_datetime(iso, utc=True).tz_convert("America/New_York").strftime("%Y-%m-%d")
    except Exception:
        return str(iso)[:10]


PROP_STAT_MAP = {
    "Points (PTS)": "PTS",
    "Rebounds (REB)": "REB",
    "Assists (AST)": "AST",
    "Pts + Reb + Ast (PRA)": "PRA",
    "Pts + Reb (PR)": "PR",
    "Pts + Ast (PA)": "PA",
    "Reb + Ast (RA)": "RA",
    "3-Pointers Made (FG3M)": "FG3M",
}

LADDER_STEP_MAP = {
    "PTS": 2.0,
    "REB": 1.0,
    "AST": 1.0,
    "PRA": 3.0,
    "PR": 2.0,
    "PA": 2.0,
    "RA": 2.0,
    "FG3M": 1.0,
}


def pos_bucket(pos_str: str) -> str:
    p = str(pos_str).upper()
    if "C" in p and "G" not in p:
        return "C"
    if "F" in p:
        return "F"
    return "G"


def decimal_to_implied_prob(odds: float) -> float:
    """Converts decimal odds (e.g. 1.97, 2.00) to implied probability (0..1)."""
    try:
        d = float(odds)
    except Exception:
        return 0.5
    if d <= 1.0:
        return 0.5
    return 1.0 / d


def prob_to_decimal_odds(prob: float) -> str:
    """Converts win probability (0..1) to fair decimal odds (e.g. 1.97, 2.00)."""
    if prob <= 0.01:
        return "100.00"
    if prob >= 0.995:
        return "1.01"
    return f"{1.0 / prob:.2f}"


def compute_ev_pct(win_prob: float, decimal_odds: float) -> float:
    """Expected Value % per unit staked using decimal odds: (p * (dec - 1) - (1 - p)) * 100."""
    try:
        dec = max(1.0, float(decimal_odds))
    except Exception:
        dec = 1.91
    profit_if_win = max(0.0, dec - 1.0)
    ev = (win_prob * profit_if_win) - (1.0 - win_prob)
    return round(ev * 100.0, 2)


def compute_clv_pct(bet_line: float, closing_line: float, side: str = "Over") -> float:
    """Computes percentage Closing Line Value (CLV) relative to the closing prop line."""
    if closing_line <= 0:
        return 0.0
    if str(side).lower() == "over":
        return round(((closing_line - bet_line) / max(1.0, closing_line)) * 100.0, 2)
    return round(((bet_line - closing_line) / max(1.0, closing_line)) * 100.0, 2)




ODDS_API_MARKET_MAP = {
    "PTS": "player_points",
    "REB": "player_rebounds",
    "AST": "player_assists",
    "PRA": "player_points_rebounds_assists",
    "PR": "player_points_rebounds",
    "PA": "player_points_assists",
    "RA": "player_rebounds_assists",
    "FG3M": "player_threes",
}


def _norm_player_name(name: str) -> str:
    s = str(name).lower().strip()
    for suffix in [" jr.", " sr.", " iii", " ii", " iv", " jr", " sr"]:
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    return "".join(ch for ch in s if ch.isalnum() or ch == " ")


@st.cache_data(ttl=300)
def _fetch_live_market_cached(
    away_name: str,
    home_name: str,
    away_abbr: str,
    home_abbr: str,
    odds_api_key: str,
    regions: str,
) -> tuple[dict, str]:
    """
    Pulls EVERY book's line + both-side prices from The Odds API (for de-vigging and line shopping).
    result_map[(norm_player, stat)] = {"line": consensus line, "over_odds"/"under_odds": best price at that
    line, "offers": [{book, line, over_odds, under_odds, assumed}], "has_real_odds": bool, ...}
    """
    result_map: dict[tuple[str, str], dict] = {}
    api_key = str(odds_api_key or "").strip()

    def _finalize(bucket: dict, real: bool) -> None:
        for k_pair, offers in bucket.items():
            lines = [o["line"] for o in offers]
            ser = pd.Series(lines)
            cons = float(ser.mode().iloc[0]) if ser.duplicated().any() else float(ser.median())
            at_cons = [o for o in offers if abs(o["line"] - cons) < 1e-9]
            ov = [o for o in at_cons if o.get("over_odds")]
            un = [o for o in at_cons if o.get("under_odds")]
            b_o = max(ov, key=lambda x: x["over_odds"]) if ov else None
            b_u = max(un, key=lambda x: x["under_odds"]) if un else None
            result_map[k_pair] = {
                "line": cons,
                "over_odds": float(b_o["over_odds"]) if b_o else 1.91,
                "under_odds": float(b_u["under_odds"]) if b_u else 1.91,
                "over_book": b_o["book"] if b_o else "", "under_book": b_u["book"] if b_u else "",
                "book": (b_o or b_u or offers[0])["book"],
                "offers": offers, "n_books": len({o["book"] for o in offers}),
                "has_real_odds": real,
            }

    if api_key:
        try:
            ev_resp = requests.get("https://api.the-odds-api.com/v4/sports/basketball_nba/events", params={"apiKey": api_key}, timeout=15)
            if ev_resp.status_code != 200:
                return {}, f"⚠️ Odds API returned status {ev_resp.status_code}. Check your API key or quota."
            matched_event_id = None
            for ev in ev_resp.json():
                h_t, a_t = str(ev.get("home_team", "")).lower(), str(ev.get("away_team", "")).lower()
                if (home_name.lower() in h_t or h_t in home_name.lower()) and (away_name.lower() in a_t or a_t in away_name.lower()):
                    matched_event_id = ev.get("id")
                    break
            if not matched_event_id:
                return {}, f"⚠️ Matchup {away_abbr} @ {home_abbr} not currently listed on Odds API."
            p_resp = requests.get(
                f"https://api.the-odds-api.com/v4/sports/basketball_nba/events/{matched_event_id}/odds",
                params={"apiKey": api_key, "regions": regions, "markets": ",".join(ODDS_API_MARKET_MAP.values()), "oddsFormat": "decimal"},
                timeout=20,
            )
            if p_resp.status_code != 200:
                return {}, f"⚠️ Odds API props call returned status {p_resp.status_code}."
            rev_mkt = {v: k for k, v in ODDS_API_MARKET_MAP.items()}
            bookmakers = p_resp.json().get("bookmakers", [])
            bucket: dict[tuple[str, str], list[dict]] = {}
            for bm in bookmakers:
                bm_title = bm.get("title", "Market")
                for mkt in bm.get("markets", []):
                    stat_c = rev_mkt.get(mkt.get("key", ""))
                    if not stat_c:
                        continue
                    tmp: dict[tuple[str, float], dict] = {}
                    for out in mkt.get("outcomes", []):
                        p_desc = str(out.get("description", "")).strip()
                        side_name = str(out.get("name", "")).strip().lower()
                        pt_line, price = out.get("point"), out.get("price")
                        if not p_desc or pt_line is None or price is None:
                            continue
                        e = tmp.setdefault((_norm_player_name(p_desc), round(float(pt_line), 2)),
                                           {"book": bm_title, "line": float(pt_line), "over_odds": None, "under_odds": None, "assumed": False})
                        if side_name == "over":
                            e["over_odds"] = round(float(price), 3)
                        elif side_name == "under":
                            e["under_odds"] = round(float(price), 3)
                    for (norm_p, _), e in tmp.items():
                        if e["over_odds"] or e["under_odds"]:
                            bucket.setdefault((norm_p, stat_c), []).append(e)
            _finalize(bucket, True)
            if result_map:
                return result_map, f"✅ Loaded {len(result_map)} player props from {len(bookmakers)} books (all books kept for de-vig + line shopping)."
            return {}, "⚠️ Game found on Odds API, but player prop markets are not posted yet for this matchup."
        except Exception as exc:
            return {}, f"⚠️ Could not reach Odds API: {exc}"

    # Fallback: ESPN PickCenter lines. These carry NO real prices, so they are never bettable.
    try:
        sb = requests.get(f"{ESPN_BASE}/scoreboard", headers=HEADERS, timeout=12).json()
        target_event_id = None
        for ev in sb.get("events", []):
            comps = ev.get("competitions", [{}])[0].get("competitors", [])
            abbrs = {c.get("team", {}).get("abbreviation", "").upper() for c in comps}
            if away_abbr.upper() in abbrs and home_abbr.upper() in abbrs:
                target_event_id = str(ev.get("id", ""))
                break
        if target_event_id:
            summ = requests.get(f"{ESPN_BASE}/summary?event={target_event_id}", headers=HEADERS, timeout=12).json()
            bucket = {}
            for pc in summ.get("pickcenter", []):
                for prop in pc.get("playerProps", []) or []:
                    ath_name = prop.get("athlete", {}).get("displayName", "")
                    stat_txt = str(prop.get("type", {}).get("name", "")).upper()
                    line_v = prop.get("line")
                    if ath_name and line_v is not None:
                        s_code = "PTS" if "POINT" in stat_txt else ("REB" if "REBOUND" in stat_txt else ("AST" if "ASSIST" in stat_txt else ("FG3M" if "THREE" in stat_txt or "3PT" in stat_txt else "")))
                        if s_code:
                            bucket.setdefault((_norm_player_name(ath_name), s_code), []).append(
                                {"book": "ESPN PickCenter", "line": float(line_v), "over_odds": 1.91, "under_odds": 1.91, "assumed": True})
            _finalize(bucket, False)
            if result_map:
                return result_map, f"ℹ️ Loaded {len(result_map)} ESPN PickCenter lines (no real prices — market anchor only, not bettable)."
    except Exception:
        pass
    return {}, "ℹ️ Enter a free The-Odds-API key in the sidebar to auto-pull live lines from every book, or type your own lines below."


def fetch_live_market_player_props(away_name, home_name, away_abbr, home_abbr, odds_api_key: str = "") -> tuple[dict, str]:
    """Same signature as before; regions come from the sidebar settings."""
    return _fetch_live_market_cached(away_name, home_name, away_abbr, home_abbr, odds_api_key, BETTING_CFG.get("regions", "us,eu"))


ODDS_API_ALT_MAP = {
    "PTS": "player_points_alternate", "REB": "player_rebounds_alternate", "AST": "player_assists_alternate",
    "FG3M": "player_threes_alternate", "PRA": "player_points_rebounds_assists_alternate",
    "PR": "player_points_rebounds_alternate", "PA": "player_points_assists_alternate",
    "RA": "player_rebounds_assists_alternate",
}


@st.cache_data(ttl=300)
def fetch_alt_ladder(away_name: str, home_name: str, odds_api_key: str, stat_col: str, regions: str = "us,eu") -> dict:
    """Real alternate-line OVER prices: {norm_player: [{line, over_odds, book}, ...]} (best price per line)."""
    out: dict[str, dict[float, dict]] = {}
    key = str(odds_api_key or "").strip()
    mkt_key = ODDS_API_ALT_MAP.get(stat_col)
    if not key or not mkt_key:
        return {}
    try:
        evs = requests.get("https://api.the-odds-api.com/v4/sports/basketball_nba/events", params={"apiKey": key}, timeout=15).json()
        ev_id = next((e["id"] for e in evs if home_name.lower() in str(e.get("home_team", "")).lower()
                      and away_name.lower() in str(e.get("away_team", "")).lower()), None)
        if not ev_id:
            return {}
        r = requests.get(f"https://api.the-odds-api.com/v4/sports/basketball_nba/events/{ev_id}/odds",
                         params={"apiKey": key, "regions": regions, "markets": mkt_key, "oddsFormat": "decimal"}, timeout=20)
        if r.status_code != 200:
            return {}
        for bm in r.json().get("bookmakers", []):
            for mk in bm.get("markets", []):
                for o in mk.get("outcomes", []):
                    if str(o.get("name", "")).lower() != "over" or o.get("point") is None or o.get("price") is None:
                        continue
                    pn = _norm_player_name(str(o.get("description", "")))
                    ln, px = float(o["point"]), float(o["price"])
                    cur = out.setdefault(pn, {}).get(ln)
                    if cur is None or px > cur["over_odds"]:
                        out[pn][ln] = {"line": ln, "over_odds": px, "book": bm.get("title", "")}
    except Exception:
        return {}
    return {pn: sorted(v.values(), key=lambda x: x["line"]) for pn, v in out.items()}


def build_statmuse_ask_url(query_text: str) -> str:
    """Builds a direct StatMuse natural-language NBA query URL."""
    slug = re.sub(r"[^a-z0-9\s-]", "", str(query_text).lower()).strip()
    slug = re.sub(r"\s+", "-", slug)
    return f"https://www.statmuse.com/nba/ask/{slug}"


@st.cache_data(ttl=900)
def fetch_statmuse_player_snapshot(player_name: str, opp_abbr: str = "", stat_col: str = "PTS") -> dict:
    """
    Queries StatMuse for player context & generates verified StatMuse natural-language query links
    (season splits, vs opponent gamelog, and without-teammate splits) so every player has instant
    StatMuse verification alongside live ESPN logs.
    """
    clean_p = str(player_name).strip()
    stat_word_map = {
        "PTS": "points",
        "REB": "rebounds",
        "AST": "assists",
        "PRA": "points rebounds assists",
        "PR": "points rebounds",
        "PA": "points assists",
        "RA": "rebounds assists",
        "FG3M": "three pointers",
    }
    stat_word = stat_word_map.get(stat_col, "points")
    season_url = build_statmuse_ask_url(f"{clean_p} stats this season")
    gamelog_url = build_statmuse_ask_url(f"{clean_p} {stat_word} gamelog this season")
    vs_opp_url = (
        build_statmuse_ask_url(f"{clean_p} gamelog vs {opp_abbr}")
        if opp_abbr
        else build_statmuse_ask_url(f"{clean_p} last 10 games gamelog")
    )

    summary_line = ""
    try:
        resp = requests.get(
            season_url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "text/html,application/xhtml+xml",
            },
            timeout=8,
        )
        if resp.status_code == 200:
            m_desc = re.search(r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)["\']', resp.text, re.I)
            if m_desc:
                summary_line = m_desc.group(1).strip()
    except Exception:
        pass

    return {
        "summary": summary_line,
        "season_url": season_url,
        "gamelog_url": gamelog_url,
        "vs_opp_url": vs_opp_url,
    }


@st.cache_data(ttl=600)
def fetch_rotowire_lineups_and_minutes(away_abbr: str, home_abbr: str) -> tuple[dict, list[str], str]:
    """
    RotoWire NBA daily lineups. Parsed per team list (`<ul class="lineup__list ...">`): the first five
    `lineup__player` entries before the "May Not Play" title are starters; each team has its own status badge
    (Confirmed / Expected). Returns (player_map_by_norm_name, confirmed_out_names, status_banner).
    NOTE: this is regex-parsing third-party HTML; if RotoWire changes markup the app falls back to ESPN data.
    """
    rw_players: dict[str, dict] = {}
    rw_out_names: list[str] = []
    url = "https://www.rotowire.com/basketball/nba-lineups.php"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                                          "Accept": "text/html,application/xhtml+xml"}, timeout=12)
        if resp.status_code != 200:
            return {}, [], f"ℹ️ RotoWire lineups feed returned HTTP {resp.status_code}; using ESPN roster + injury report."
        html_txt = resp.text
        boxes = re.findall(r'<div class="lineup is-nba".*?</div>\s*</div>\s*</div>', html_txt, re.S)
        target_abbrs = {away_abbr.upper(), home_abbr.upper()}
        for box in boxes:
            if not (set(re.findall(r'<div class="lineup__abbr">([A-Z]{2,3})</div>', box)) & target_abbrs):
                continue
            for seg in re.split(r'<ul class="lineup__list', box)[1:]:
                status_m = re.search(r'<li class="lineup__status[^"]*">([^<]+)</li>', seg)
                lineup_status = status_m.group(1).strip() if status_m else "Expected"
                items = re.findall(r'<li class="lineup__(?:player|title)[^"]*".*?</li>', seg, re.S)
                starters_seen, bench_section = 0, False
                for li in items:
                    if 'lineup__title' in li[:40]:
                        bench_section = bench_section or ("may not play" in li.lower())
                        continue
                    name_m = re.search(r'title="([^"]+)"', li) or re.search(r">([A-Z][a-zA-Z.' -]+)<", li)
                    if not name_m:
                        continue
                    p_name = name_m.group(1).strip()
                    inj_m = re.search(r'<span class="lineup__inj">([^<]+)</span>', li)
                    inj_tag = inj_m.group(1).strip().upper() if inj_m else ""
                    min_m = re.search(r"(\d{1,2}(?:\.\d)?)\s*(?:min|MIN|m)\b", li)
                    is_starter = (not bench_section) and starters_seen < 5
                    if not bench_section:
                        starters_seen += 1
                    rw_players[_norm_player_name(p_name)] = {
                        "name": p_name, "status": lineup_status, "injury": inj_tag,
                        "rw_proj_min": float(min_m.group(1)) if min_m else None, "is_starter": is_starter,
                        "confirmed": "confirm" in lineup_status.lower(),
                    }
                    if inj_tag == "OUT":
                        rw_out_names.append(p_name)
        if rw_players:
            n_conf = sum(1 for v in rw_players.values() if v["confirmed"])
            return (rw_players, list(dict.fromkeys(rw_out_names)),
                    f"✅ Synced RotoWire lineups ({len(rw_players)} players; {n_conf} on confirmed lineups; {len(rw_out_names)} OUT flags).")
        return {}, [], "ℹ️ RotoWire matchup card not posted yet; stakes are halved until lineups are confirmed."
    except Exception as exc:
        return {}, [], f"ℹ️ RotoWire feed unavailable ({exc}); stakes are halved while lineups are unconfirmed."


def smart_player_line(logs: pd.DataFrame, stat_col: str) -> float:
    """Computes a realistic sportsbook-style .5 line anchored between median and mean."""
    if logs.empty or stat_col not in logs.columns:
        return 0.5
    med_val = float(logs[stat_col].median())
    avg_val = float(logs[stat_col].mean())
    anchor = (0.55 * med_val) + (0.45 * avg_val)
    base_half = math.floor(anchor) + 0.5
    return max(0.5, base_half)


def infer_player_archetype(player_row: pd.Series, logs: pd.DataFrame) -> str:
    """Automatically classifies player style from real box-score & shooting stats."""
    pg = pos_bucket(player_row.get("POSITION", "F"))
    if logs.empty:
        return (
            "Physical / Paint Forward"
            if pg == "F"
            else ("Interior Big / Rim Runner" if pg == "C" else "Perimeter / 3-Level Scorer")
        )

    avg_ast = float(logs["AST"].mean()) if "AST" in logs.columns else 0.0
    avg_reb = float(logs["REB"].mean()) if "REB" in logs.columns else 0.0
    avg_3pm = float(logs["FG3M"].mean()) if "FG3M" in logs.columns else 0.0
    avg_pts = float(logs["PTS"].mean()) if "PTS" in logs.columns else 0.0
    fg3_share = (avg_3pm * 3.0 / max(1.0, avg_pts)) if avg_pts > 0 else 0.0

    if avg_ast >= 5.5:
        return "High-Usage Playmaker / Hub"
    if pg == "C":
        return "Interior Big / Rim Runner"
    if pg == "F":
        if avg_reb >= 7.0 and avg_pts >= 14.0:
            return "Physical / Paint Forward"
        if avg_3pm >= 2.2 or fg3_share >= 0.42:
            return "Stretch / Catch-and-Shoot Wing"
        return "Transition / Slasher"
    if avg_3pm >= 2.8 or fg3_share >= 0.45:
        return "Stretch / Catch-and-Shoot Wing"
    return "Perimeter / 3-Level Scorer"


def infer_team_tendencies_from_stats(team_row: pd.Series, pos_matrix_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Automatically derives opponent defensive/game tendencies & clear weaknesses purely from
    ESPN standings & positional stats allowed (including combo stats).
    Returns (auto_tags, clear_weakness_bullets).
    """
    tags = []
    weaknesses = []

    opp_ppg = float(team_row.get("OPP_PTS", 112.0))
    team_ppg = float(team_row.get("PTS", 112.0))
    def_soft_rk = int(team_row.get("DEF_SOFTNESS_RK", 15))
    pace_soft_rk = int(team_row.get("PACE_SOFTNESS_RK", 15))
    abbr = str(team_row.get("TEAM_ABBR", "OPP")).upper()

    if pace_soft_rk <= 10 or (team_ppg + opp_ppg) >= 230.0:
        tags.append("High-Pace Shootout / Fast Tempo")
        weaknesses.append(f"Fast Tempo / High Total: {team_ppg + opp_ppg:.1f} combined PPG (#{pace_soft_rk} fastest scoring environment)")
    elif pace_soft_rk >= 23 or (team_ppg + opp_ppg) <= 217.0:
        weaknesses.append(f"Slow / Grind-It-Out Pace: {team_ppg + opp_ppg:.1f} combined PPG (#{pace_soft_rk} pace rank — watch volume)")

    if def_soft_rk >= 20 or opp_ppg >= 115.0:
        tags.append("Gives up Transition / Fastbreak")
        weaknesses.append(f"Leaky Overall Defense: Allows {opp_ppg:.1f} OPP PPG (#{def_soft_rk} softest out of 30)")
    elif def_soft_rk <= 7:
        weaknesses.append(f"Stingy Overall Defense: Allows just {opp_ppg:.1f} OPP PPG (#{def_soft_rk} softest / Top-7 toughest)")

    if not pos_matrix_df.empty:
        sub = pos_matrix_df[pos_matrix_df["OPP_ABBR"] == abbr]
        if not sub.empty:
            pos_label_map = {"G": "Guards (G)", "F": "Forwards (F)", "C": "Centers (C)"}
            stat_checks = [
                ("PTS_ALWD", "PTS_ALWD_SOFT_RK", "Points"),
                ("REB_ALWD", "REB_ALWD_SOFT_RK", "Rebounds"),
                ("AST_ALWD", "AST_ALWD_SOFT_RK", "Assists"),
                ("3PM_ALWD", "3PM_ALWD_SOFT_RK", "3-Pointers Made"),
                ("PRA_ALWD", "PRA_ALWD_SOFT_RK", "PRA"),
            ]
            vuln_hits = []
            for _, r in sub.iterrows():
                pg = r["POS_GROUP"]
                for val_c, rk_c, s_name in stat_checks:
                    rk_val = int(r[rk_c])
                    if rk_val <= 10:
                        vuln_hits.append((rk_val, pg, s_name, float(r[val_c])))
            vuln_hits.sort(key=lambda x: x[0])
            for rk_val, pg, s_name, avg_alwd in vuln_hits[:5]:
                weaknesses.append(
                    f"Weak vs {pos_label_map.get(pg, pg)} {s_name}: Allows {avg_alwd:.1f}/G (#{rk_val} softest in NBA)"
                )

            f_row = sub[sub["POS_GROUP"] == "F"]
            c_row = sub[sub["POS_GROUP"] == "C"]
            g_row = sub[sub["POS_GROUP"] == "G"]

            if not f_row.empty and int(f_row.iloc[0]["PTS_ALWD_SOFT_RK"]) <= 10:
                tags.append("Gives up Physical / Paint Forwards")
            if not c_row.empty and int(c_row.iloc[0]["REB_ALWD_SOFT_RK"]) <= 10:
                tags.append("Vulnerable on Offensive Glass / Second Chance")
            if not g_row.empty:
                gr = g_row.iloc[0]
                if int(gr["3PM_ALWD_SOFT_RK"]) <= 10:
                    tags.append("Over-helps / Opens Kickout 3s")
                elif int(gr["PTS_ALWD_SOFT_RK"]) <= 10:
                    tags.append("Drops / Soft vs Pull-Up & Midrange")

    if not weaknesses:
        weaknesses.append("No major positional leaks (Top-10 softest); plays balanced defensive coverage.")

    dedup_tags = list(dict.fromkeys(tags))
    return dedup_tags, weaknesses


def compute_game_pace_total_context(away_row: pd.Series, home_row: pd.Series, market_total: float | None = None) -> dict:
    """
    Computes game-level combined PPG, pace softness rank (#1=fastest, #30=slowest),
    and a multiplicative + additive adjustment affecting Overs.
    """
    away_ppg = float(away_row.get("PTS", 112.0))
    home_ppg = float(home_row.get("PTS", 112.0))
    away_opp = float(away_row.get("OPP_PTS", 112.0))
    home_opp = float(home_row.get("OPP_PTS", 112.0))

    # Expected game total anchored around team offense & opponent defense
    proj_total = round(((away_ppg + home_opp) + (home_ppg + away_opp)) / 2.0, 1)
    if market_total and float(market_total) > 150:
        proj_total = round(float(market_total), 1)  # the market total is a better pace/total anchor than season PPG
    combined_ppg = round(away_ppg + home_ppg, 1)

    away_pace_rk = int(away_row.get("PACE_SOFTNESS_RK", 15))
    home_pace_rk = int(home_row.get("PACE_SOFTNESS_RK", 15))
    avg_pace_rk = round((away_pace_rk + home_pace_rk) / 2.0, 1)

    # League baseline total ~224.0; pace rank 15.5 is neutral
    total_delta = (proj_total - 224.0) / 14.0  # e.g. 214 -> -0.71, 236 -> +0.86
    pace_rk_delta = (15.5 - avg_pace_rk) / 14.5  # #29 -> -0.93 (slow), #1 -> +1.0 (fast)

    # Stat multiplier for Overs (clamped to [-0.08, +0.08])
    over_mult = 1.0 + max(-0.08, min(0.08, (0.045 * total_delta) + (0.035 * pace_rk_delta)))
    # Direct probability shift for Overs (clamped to [-0.06, +0.06])
    over_prob_adj = max(-0.06, min(0.06, (0.03 * total_delta) + (0.025 * pace_rk_delta)))

    if proj_total >= 232.0 or avg_pace_rk <= 8:
        tempo_label = f"⚡ Fast / High-Total ({proj_total} Proj | Pace #{avg_pace_rk:.0f})"
    elif proj_total <= 217.5 or avg_pace_rk >= 24:
        tempo_label = f"🐢 Slow / Low-Total ({proj_total} Proj | Pace #{avg_pace_rk:.0f})"
    else:
        tempo_label = f"⚖️ Mid Tempo ({proj_total} Proj | Pace #{avg_pace_rk:.0f})"

    return {
        "proj_total": proj_total,
        "combined_ppg": combined_ppg,
        "avg_pace_rk": avg_pace_rk,
        "over_mult": round(over_mult, 4),
        "over_prob_adj": round(over_prob_adj, 4),
        "tempo_label": tempo_label,
    }


def compute_automated_scheme_fit(
    archetype: str,
    def_team_row: pd.Series,
    pos_matrix_df: pd.DataFrame,
) -> tuple[float, list[str], list[str]]:
    """
    Automatically computes style/tendency adjustment from ESPN team & positional stats.
    Returns (adjustment_prob, matching_reasons, detected_team_tags).
    """
    detected_tags, _ = infer_team_tendencies_from_stats(def_team_row, pos_matrix_df)
    adj = 0.0
    reasons = []
    tags_set = set(detected_tags)

    fit_rules = {
        "Physical / Paint Forward": {
            "Gives up Physical / Paint Forwards": (0.055, "ESPN stats: OPP allows high PTS to Forwards"),
            "Vulnerable on Offensive Glass / Second Chance": (0.02, "ESPN stats: OPP soft on big/glass production"),
            "Over-helps / Opens Kickout 3s": (0.02, "ESPN stats: OPP leaks perimeter 3PM"),
            "High-Pace Shootout / Fast Tempo": (0.015, "ESPN stats: high-scoring tempo"),
        },
        "Transition / Slasher": {
            "Gives up Transition / Fastbreak": (0.06, "ESPN stats: OPP surrenders high PPG (#softest defense)"),
            "High-Pace Shootout / Fast Tempo": (0.03, "ESPN stats: fast scoring tempo"),
        },
        "Perimeter / 3-Level Scorer": {
            "Drops / Soft vs Pull-Up & Midrange": (0.055, "ESPN stats: OPP allows elevated Guard scoring"),
            "Gives up Transition / Fastbreak": (0.025, "ESPN stats: soft overall PPG allowed"),
            "High-Pace Shootout / Fast Tempo": (0.015, "ESPN stats: high-scoring tempo"),
        },
        "High-Usage Playmaker / Hub": {
            "Over-helps / Opens Kickout 3s": (0.05, "ESPN stats: OPP leaks 3PM (kickout/drive-and-kick profile)"),
            "Gives up Transition / Fastbreak": (0.025, "ESPN stats: soft overall scoring defense"),
            "High-Pace Shootout / Fast Tempo": (0.025, "ESPN stats: high-scoring tempo"),
        },
        "Stretch / Catch-and-Shoot Wing": {
            "Over-helps / Opens Kickout 3s": (0.065, "ESPN stats: OPP surrenders high 3PM volume"),
            "High-Pace Shootout / Fast Tempo": (0.015, "ESPN stats: high-scoring tempo"),
        },
        "Interior Big / Rim Runner": {
            "Vulnerable on Offensive Glass / Second Chance": (0.06, "ESPN stats: OPP allows high Center REB"),
            "Gives up Physical / Paint Forwards": (0.035, "ESPN stats: OPP allows high Forward scoring"),
            "High-Pace Shootout / Fast Tempo": (0.015, "ESPN stats: high-scoring tempo"),
        },
    }

    rules_for_arch = fit_rules.get(archetype, {})
    for tag in tags_set:
        if tag in rules_for_arch:
            delta, msg = rules_for_arch[tag]
            adj += delta
            reasons.append(msg)

    def_tough_rk = int(def_team_row.get("DEF_TOUGHNESS_RK", 15))
    if def_tough_rk <= 7 and not reasons:
        adj -= 0.025
        reasons.append(f"ESPN stats: stingy overall defense (#{def_tough_rk} fewest OPP PPG allowed)")

    adj = max(-0.07, min(0.095, adj))
    return round(adj, 4), reasons, detected_tags


PH_TZ = ZoneInfo("Asia/Manila")
ROLLOVER_HOUR_PH = 23  # 11:00 PM PH time


def get_target_slate_date_ph(rollover_hour: int = ROLLOVER_HOUR_PH):
    """
    Returns the target US NBA slate date based on PH time.
    At 11:00 PM PHT (10:00 AM ET), advances to the upcoming PH-morning US slate
    (same US calendar date as current PH date: now_ph.date()).
    Before 11:00 PM PHT, keeps the current morning's US slate (now_ph.date() - 1 day).
    """
    now_ph = datetime.now(PH_TZ)
    slate_dt = (
        now_ph.date()
        if now_ph.hour >= rollover_hour
        else now_ph.date() - timedelta(days=1)
    )
    return slate_dt, now_ph


@st.cache_data(ttl=300)
def fetch_todays_nba_scoreboard(slate_yyyymmdd: str | None = None) -> list[dict]:
    """Fetches all games on the target NBA slate from the public ESPN scoreboard endpoint."""
    games = []
    try:
        if not slate_yyyymmdd:
            slate_dt, _ = get_target_slate_date_ph()
            slate_yyyymmdd = slate_dt.strftime("%Y%m%d")
        sb = requests.get(
            f"{ESPN_BASE}/scoreboard",
            params={"dates": slate_yyyymmdd},
            headers=HEADERS,
            timeout=15,
        ).json()
        for ev in sb.get("events", []):
            comps = ev.get("competitions", [{}])[0].get("competitors", [])
            if len(comps) < 2:
                continue
            home_c = next((c for c in comps if c.get("homeAway") == "home"), comps[0])
            away_c = next((c for c in comps if c.get("homeAway") == "away"), comps[1])
            status_txt = ev.get("status", {}).get("type", {}).get("shortDetail", "Scheduled")
            state_txt = ev.get("status", {}).get("type", {}).get("state", "pre")
            odds_list = ev.get("competitions", [{}])[0].get("odds", [])
            spread_val = 0.0
            if odds_list:
                try:
                    spread_val = float(odds_list[0].get("spread", 0.0) or 0.0)
                except Exception:
                    spread_val = 0.0
            total_val = 0.0
            if odds_list:
                try:
                    total_val = float(odds_list[0].get("overUnder", 0.0) or 0.0)
                except Exception:
                    total_val = 0.0
            games.append({
                "event_id": str(ev.get("id", "")),
                "away_id": str(away_c.get("team", {}).get("id", "")),
                "away_name": str(away_c.get("team", {}).get("displayName", "")),
                "away_abbr": str(away_c.get("team", {}).get("abbreviation", "")),
                "home_id": str(home_c.get("team", {}).get("id", "")),
                "home_name": str(home_c.get("team", {}).get("displayName", "")),
                "home_abbr": str(home_c.get("team", {}).get("abbreviation", "")),
                "status": status_txt,
                "state": state_txt,
                "home_spread": spread_val,
                "total": total_val,
            })
    except Exception:
        pass
    return games


@st.cache_data(ttl=900)
def fetch_espn_teams_and_standings() -> pd.DataFrame:
    """Fetches all 30 NBA teams with real 2026-27 PPG, OPP PPG, and records."""
    teams_resp = requests.get(f"{ESPN_BASE}/teams?limit=40", headers=HEADERS, timeout=20).json()
    raw_teams = teams_resp["sports"][0]["leagues"][0]["teams"]

    standings_resp = requests.get(
        "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings",
        headers=HEADERS,
        timeout=20,
    ).json()

    stats_by_id = {}
    for group in standings_resp.get("children", []):
        for entry in group.get("standings", {}).get("entries", []):
            tid = str(entry["team"]["id"])
            stat_dict = {s["name"]: s.get("value", 0.0) for s in entry.get("stats", [])}
            stats_by_id[tid] = stat_dict

    rows = []
    for item in raw_teams:
        t = item["team"]
        tid = str(t["id"])
        st_data = stats_by_id.get(tid, {})
        wins = int(st_data.get("wins", 0))
        losses = int(st_data.get("losses", 0))
        gp = max(1, wins + losses)
        ppg = round(float(st_data.get("avgPointsFor", 112.0)), 1)
        opp_ppg = round(float(st_data.get("avgPointsAgainst", 112.0)), 1)

        rows.append({
            "TEAM_ID": tid,
            "TEAM_NAME": t["displayName"],
            "TEAM_ABBR": t["abbreviation"],
            "GP": gp,
            "W": wins,
            "L": losses,
            "PTS": ppg,
            "OPP_PTS": opp_ppg,
            "NET_DIFF": round(ppg - opp_ppg, 1),
        })

    df = pd.DataFrame(rows).sort_values("TEAM_NAME").reset_index(drop=True)
    df["DEF_TOUGHNESS_RK"] = df["OPP_PTS"].rank(ascending=True, method="min").astype(int)
    df["DEF_SOFTNESS_RK"] = df["OPP_PTS"].rank(ascending=False, method="min").astype(int)
    df["OFF_RANK_HIGH_TO_LOW"] = df["PTS"].rank(ascending=False, method="min").astype(int)
    df["PACE_SOFTNESS_RK"] = (df["PTS"] + df["OPP_PTS"]).rank(ascending=False, method="min").astype(int)
    return df


@st.cache_data(ttl=900)
def fetch_team_roster(team_id: str) -> pd.DataFrame:
    """Fetches current active roster and injury flags for a team."""
    url = f"{ESPN_BASE}/teams/{team_id}/roster"
    resp = requests.get(url, headers=HEADERS, timeout=20).json()
    rows = []
    for ath in resp.get("athletes", []):
        injuries = ath.get("injuries", [])
        inj_status = injuries[0].get("status", "") if injuries else ""
        rows.append({
            "PLAYER_ID": str(ath["id"]),
            "PLAYER_NAME": ath.get("fullName", "Unknown"),
            "POSITION": ath.get("position", {}).get("abbreviation", "F"),
            "INJURY_STATUS": inj_status,
        })
    return pd.DataFrame(rows)


def _fetch_player_gamelog_raw(player_id: str) -> pd.DataFrame:
    """Fetches real 2026-27 regular-season game logs for a player (uncached)."""
    url = f"{ESPN_WEB_BASE}/athletes/{player_id}/gamelog"
    resp = requests.get(url, headers=HEADERS, timeout=20).json()
    labels = resp.get("labels", [])
    events_meta = resp.get("events", {})
    log_rows = []

    for st_block in resp.get("seasonTypes", []):
        if "Regular Season" not in st_block.get("displayName", ""):
            continue
        for cat in st_block.get("categories", []):
            for ev in cat.get("events", []):
                ev_id = str(ev.get("eventId", ""))
                stats_arr = ev.get("stats", [])
                if not stats_arr or len(stats_arr) != len(labels):
                    continue
                stat_map = dict(zip(labels, stats_arr))
                ev_info = events_meta.get(ev_id, {})
                opp_abbr = ev_info.get("opponent", {}).get("abbreviation", "OPP").upper()
                at_vs = ev_info.get("atVs", "vs")

                def parse_val(val):
                    try:
                        return float(str(val).split("-")[0])
                    except Exception:
                        return 0.0

                pts = parse_val(stat_map.get("PTS", 0))
                reb = parse_val(stat_map.get("REB", 0))
                ast = parse_val(stat_map.get("AST", 0))
                fg3m = parse_val(stat_map.get("3PT", "0-0"))
                minutes = parse_val(stat_map.get("MIN", 0))

                log_rows.append({
                    "GAME_ID": ev_id,
                    "GAME_DATE": _to_et_date(ev_info.get("gameDate", "")),
                    "MATCHUP": f"{at_vs} {opp_abbr}",
                    "OPP_ABBR": opp_abbr,
                    "MIN": int(round(minutes)),
                    "PTS": int(round(pts)),
                    "REB": int(round(reb)),
                    "AST": int(round(ast)),
                    "FG3M": int(round(fg3m)),
                    "PRA": int(round(pts + reb + ast)),
                    "PR": int(round(pts + reb)),
                    "PA": int(round(pts + ast)),
                    "RA": int(round(reb + ast)),
                })

    if not log_rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(log_rows)
        .drop_duplicates(subset=["GAME_ID"])
        .sort_values("GAME_DATE", ascending=False)
        .reset_index(drop=True)
    )


_PREFETCH: dict = {}


def prefetch_player_logs(player_ids, workers: int = 12) -> None:
    """Fetch many ESPN game logs in parallel (plain requests, no Streamlit calls inside the threads)."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [str(p) for p in dict.fromkeys(player_ids) if str(p) not in _PREFETCH]

    def _one(pid: str) -> None:
        try:
            _PREFETCH[pid] = _fetch_player_gamelog_raw(pid)
        except Exception:
            pass

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(_one, todo))


@st.cache_data(ttl=900)
def fetch_player_gamelog(player_id: str) -> pd.DataFrame:
    """Cached game log (uses the parallel prefetch buffer when it was filled)."""
    pid = str(player_id)
    df = _PREFETCH.pop(pid, None)
    return df if df is not None else _fetch_player_gamelog_raw(pid)


@st.cache_data(ttl=900)
def build_team_player_summary(team_id: str, team_abbr: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Builds per-game, per-minute, and last-5 averages for ALL rotation players on a team."""
    roster_df = fetch_team_roster(team_id)
    prefetch_player_logs(roster_df["PLAYER_ID"].tolist())
    summary_rows = []
    logs_by_player = {}

    for _, r in roster_df.iterrows():
        pid = r["PLAYER_ID"]
        logs = fetch_player_gamelog(pid)
        logs_by_player[pid] = logs
        if logs.empty:
            continue
        avg_min = round(logs["MIN"].mean(), 1)
        if avg_min < 8.0:
            continue
        l5 = logs.head(5)
        summary_rows.append({
            "PLAYER_ID": pid,
            "PLAYER_NAME": r["PLAYER_NAME"],
            "TEAM_ABBR": team_abbr,
            "POSITION": r["POSITION"],
            "INJURY": r["INJURY_STATUS"],
            "GP": len(logs),
            "MIN": avg_min,
            "L5_MIN": round(l5["MIN"].mean(), 1),
            "PTS": round(logs["PTS"].mean(), 1),
            "REB": round(logs["REB"].mean(), 1),
            "AST": round(logs["AST"].mean(), 1),
            "FG3M": round(logs["FG3M"].mean(), 1),
            "PRA": round(logs["PRA"].mean(), 1),
            "L5_PTS": round(l5["PTS"].mean(), 1),
            "L5_REB": round(l5["REB"].mean(), 1),
            "L5_AST": round(l5["AST"].mean(), 1),
        })

    df_sum = pd.DataFrame(summary_rows)
    if not df_sum.empty:
        df_sum = df_sum.sort_values("MIN", ascending=False).reset_index(drop=True)
    return df_sum, logs_by_player


@st.cache_data(ttl=900)
def build_league_position_allowed_matrix(teams_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates actual opponent box-score stats (including combo stats PR/PA/RA/PRA) surrendered by position group."""
    all_logs = []
    _all_pids = []
    for _, _t in teams_df.iterrows():
        try:
            _all_pids += fetch_team_roster(_t["TEAM_ID"])["PLAYER_ID"].tolist()
        except Exception:
            pass
    prefetch_player_logs(_all_pids)
    for _, t_row in teams_df.iterrows():
        tid = t_row["TEAM_ID"]
        roster = fetch_team_roster(tid)
        pos_map = {
            str(r["PLAYER_ID"]): pos_bucket(r["POSITION"])
            for _, r in roster.iterrows()
        }
        for pid, p_pos in pos_map.items():
            logs = fetch_player_gamelog(pid)
            if logs.empty:
                continue
            tmp = logs[["GAME_ID", "OPP_ABBR", "PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]].copy()
            tmp["POS_GROUP"] = p_pos
            all_logs.append(tmp)

    if not all_logs:
        return pd.DataFrame()

    combined = pd.concat(all_logs, ignore_index=True)
    game_pos_totals = (
        combined.groupby(["OPP_ABBR", "GAME_ID", "POS_GROUP"], as_index=False)
        .agg(
            G_PTS=("PTS", "sum"),
            G_REB=("REB", "sum"),
            G_AST=("AST", "sum"),
            G_3PM=("FG3M", "sum"),
            G_PRA=("PRA", "sum"),
            G_PR=("PR", "sum"),
            G_PA=("PA", "sum"),
            G_RA=("RA", "sum"),
        )
    )
    games_per_def = (
        combined.groupby("OPP_ABBR")["GAME_ID"]
        .nunique()
        .reset_index(name="DEF_GP")
    )

    pos_avgs = (
        game_pos_totals.groupby(["OPP_ABBR", "POS_GROUP"], as_index=False)
        .agg(
            TOT_PTS=("G_PTS", "sum"),
            TOT_REB=("G_REB", "sum"),
            TOT_AST=("G_AST", "sum"),
            TOT_3PM=("G_3PM", "sum"),
            TOT_PRA=("G_PRA", "sum"),
            TOT_PR=("G_PR", "sum"),
            TOT_PA=("G_PA", "sum"),
            TOT_RA=("G_RA", "sum"),
        )
        .merge(games_per_def, on="OPP_ABBR", how="left")
    )
    pos_avgs["DEF_GP"] = pos_avgs["DEF_GP"].clip(lower=1)
    for col, out_col in [
        ("TOT_PTS", "PTS_ALWD"),
        ("TOT_REB", "REB_ALWD"),
        ("TOT_AST", "AST_ALWD"),
        ("TOT_3PM", "3PM_ALWD"),
        ("TOT_PRA", "PRA_ALWD"),
        ("TOT_PR", "PR_ALWD"),
        ("TOT_PA", "PA_ALWD"),
        ("TOT_RA", "RA_ALWD"),
    ]:
        _raw = pos_avgs[col] / pos_avgs["DEF_GP"]
        _lg = _raw.groupby(pos_avgs["POS_GROUP"]).transform("mean")
        # shrink small-sample teams toward the league mean (8 pseudo-games)
        pos_avgs[out_col] = ((_raw * pos_avgs["DEF_GP"] + 8.0 * _lg) / (pos_avgs["DEF_GP"] + 8.0)).round(1)

    for metric in ["PTS_ALWD", "REB_ALWD", "AST_ALWD", "3PM_ALWD", "PRA_ALWD", "PR_ALWD", "PA_ALWD", "RA_ALWD"]:
        pos_avgs[f"{metric}_SOFT_RK"] = (
            pos_avgs.groupby("POS_GROUP")[metric]
            .rank(ascending=False, method="min")
            .astype(int)
        )
        pos_avgs[f"{metric}_TOUGH_RK"] = (
            pos_avgs.groupby("POS_GROUP")[metric]
            .rank(ascending=True, method="min")
            .astype(int)
        )

    pos_avgs = pos_avgs.merge(
        teams_df[["TEAM_ABBR", "TEAM_NAME", "OPP_PTS", "DEF_TOUGHNESS_RK", "DEF_SOFTNESS_RK"]],
        left_on="OPP_ABBR",
        right_on="TEAM_ABBR",
        how="inner",
    )
    return pos_avgs


def format_matchup_grade(score: float) -> str:
    if score >= 85:
        return "A+"
    if score >= 78:
        return "A"
    if score >= 72:
        return "A-"
    if score >= 66:
        return "B+"
    if score >= 60:
        return "B"
    if score >= 54:
        return "B-"
    if score >= 47:
        return "C+"
    if score >= 40:
        return "C"
    if score >= 33:
        return "C-"
    if score >= 25:
        return "D+"
    return "D"


def best_position_by_stat_against_opp(
    opp_row: pd.Series,
    pos_matrix_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Identifies the SINGLE BEST position (G, F, or C) to attack against `opp_row`
    for EACH stat category: Points, Rebounds, Assists, 3PT Made, PRA, PR, PA, and RA.
    """
    opp_abbr = str(opp_row["TEAM_ABBR"]).upper()
    sub_mat = pos_matrix_df[pos_matrix_df["OPP_ABBR"] == opp_abbr] if not pos_matrix_df.empty else pd.DataFrame()
    if sub_mat.empty:
        return pd.DataFrame()

    pos_full = {
        "G": "Guards (PG / SG)",
        "F": "Forwards (SF / PF)",
        "C": "Centers (C)",
    }

    stat_defs = [
        ("Points (PTS)", "PTS_ALWD", "PTS_ALWD_SOFT_RK"),
        ("Rebounds (REB)", "REB_ALWD", "REB_ALWD_SOFT_RK"),
        ("Assists (AST)", "AST_ALWD", "AST_ALWD_SOFT_RK"),
        ("3-Pointers Made (3PM)", "3PM_ALWD", "3PM_ALWD_SOFT_RK"),
        ("Pts + Reb + Ast (PRA)", "PRA_ALWD", "PRA_ALWD_SOFT_RK"),
        ("Pts + Reb (PR)", "PR_ALWD", "PR_ALWD_SOFT_RK"),
        ("Pts + Ast (PA)", "PA_ALWD", "PA_ALWD_SOFT_RK"),
        ("Reb + Ast (RA)", "RA_ALWD", "RA_ALWD_SOFT_RK"),
    ]

    rows = []
    for stat_label, val_col, soft_rk_col in stat_defs:
        ranked = sub_mat.sort_values([soft_rk_col, val_col], ascending=[True, False]).reset_index(drop=True)
        best = ranked.iloc[0]
        second = ranked.iloc[1] if len(ranked) > 1 else best

        best_pg = best["POS_GROUP"]
        best_rk = int(best[soft_rk_col])
        best_val = float(best[val_col])
        runner_pg = second["POS_GROUP"]
        runner_rk = int(second[soft_rk_col])

        if best_rk <= 9:
            spot_tag = "🟢 SMASH"
        elif best_rk <= 16:
            spot_tag = "🟡 LEAN"
        else:
            spot_tag = "🔴 TOUGH"

        rows.append({
            "Stat Market": stat_label,
            "Best Position to Target": f"{pos_full.get(best_pg, best_pg)}",
            f"{opp_abbr} Given Up / G": best_val,
            "Softness Rank (#1=Softest)": f"#{best_rk} Softest",
            "Spot Rating": spot_tag,
            "2nd Best Position": f"{runner_pg} (#{runner_rk} Soft)",
        })

    return pd.DataFrame(rows)


def compute_vacancy_boosts(team_players: pd.DataFrame, out_names: list[str]) -> tuple[dict, dict, dict, dict, list[str]]:
    """
    Computes per-minute-weighted vacancy boosts when teammates are ruled OUT.
    Returns (pts_boost, reb_boost, ast_boost, min_boost, notes).
    """
    pts_b = {r["PLAYER_ID"]: 0.0 for _, r in team_players.iterrows()}
    reb_b = {r["PLAYER_ID"]: 0.0 for _, r in team_players.iterrows()}
    ast_b = {r["PLAYER_ID"]: 0.0 for _, r in team_players.iterrows()}
    min_b = {r["PLAYER_ID"]: 0.0 for _, r in team_players.iterrows()}
    notes = []

    if not out_names or team_players.empty:
        return pts_b, reb_b, ast_b, min_b, notes

    out_df = team_players[team_players["PLAYER_NAME"].isin(out_names)]
    act_df = team_players[~team_players["PLAYER_NAME"].isin(out_names)]
    if out_df.empty or act_df.empty:
        return pts_b, reb_b, ast_b, min_b, notes

    for _, out_p in out_df.iterrows():
        o_pos = pos_bucket(out_p["POSITION"])
        notes.append(
            f"{out_p['PLAYER_NAME']} ({out_p['POSITION']}) OUT → frees {out_p['MIN']} MPG, {out_p['PTS']} PPG, {out_p['REB']} RPG, {out_p['AST']} APG"
        )
        same_p = act_df[act_df["POSITION"].apply(pos_bucket) == o_pos]
        other_p = act_df[act_df["POSITION"].apply(pos_bucket) != o_pos]
        s_min = same_p["MIN"].sum() if not same_p.empty else 0.0
        o_min = other_p["MIN"].sum() if not other_p.empty else 0.0

        for _, a_p in act_df.iterrows():
            aid = a_p["PLAYER_ID"]
            a_pos = pos_bucket(a_p["POSITION"])
            if a_pos == o_pos and s_min > 0:
                w = 0.70 * (a_p["MIN"] / s_min) + (0.30 * (a_p["MIN"] / o_min) if o_min > 0 else 0.0)
            elif o_min > 0:
                w = 0.30 * (a_p["MIN"] / o_min) + (0.70 * (a_p["MIN"] / s_min) if s_min > 0 else 0.0)
            else:
                w = a_p["MIN"] / act_df["MIN"].sum()

            # Scale vacancy minute gain gently and cap total vacancy minute boost at +2.5 min
            added_min = min(2.0, out_p["MIN"] * 0.14 * w)
            min_b[aid] = min(2.5, min_b[aid] + added_min)
            p_min = max(12.0, float(a_p["MIN"]))
            pts_b[aid] += (float(a_p["PTS"]) / p_min) * added_min + (out_p["PTS"] * 0.14 * w)
            reb_b[aid] += (float(a_p["REB"]) / p_min) * added_min + (out_p["REB"] * 0.14 * w)
            ast_b[aid] += (float(a_p["AST"]) / p_min) * added_min + (out_p["AST"] * 0.14 * w)

    return pts_b, reb_b, ast_b, min_b, notes


# ---------------------------------------------------------
# BETTING ENGINE (v2): minutes x per-minute rate -> NegBin distribution -> market blend -> EV / Kelly
# ---------------------------------------------------------
PRIOR_STATS = ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]


def collect_out_logs(players_df: pd.DataFrame, out_names: list, logs_map: dict) -> list:
    """[(name, game_log_df)] for OUT teammates - feeds the with/without-teammate splits."""
    res = []
    if players_df is None or players_df.empty or not out_names:
        return res
    for _, r in players_df[players_df["PLAYER_NAME"].isin(out_names)].iterrows():
        lg = logs_map.get(r["PLAYER_ID"])
        if lg is not None and not lg.empty:
            res.append((r["PLAYER_NAME"], lg))
    return res


@st.cache_data(ttl=3600)
def get_league_rate_priors() -> dict:
    """League per-minute production by (position bucket, stat) for rotation players; the shrinkage prior."""
    acc: dict = {}
    try:
        teams = fetch_espn_teams_and_standings()
        for _, t in teams.iterrows():
            roster = fetch_team_roster(t["TEAM_ID"])
            for _, r in roster.iterrows():
                lg = fetch_player_gamelog(r["PLAYER_ID"])
                if lg.empty or float(lg["MIN"].mean()) < 15.0:
                    continue
                pos = pos_bucket(r["POSITION"])
                mins = float(lg["MIN"].sum())
                for s in PRIOR_STATS:
                    a = acc.setdefault((pos, s), [0.0, 0.0])
                    a[0] += float(lg[s].sum()); a[1] += mins
    except Exception:
        pass
    return {k: v[0] / v[1] for k, v in acc.items() if v[1] > 0}


def _book_allowed(book: str) -> bool:
    mine = BETTING_CFG.get("my_books") or []
    return (not mine) or any(m in str(book).lower() for m in mine)


def _fnum(x):
    try:
        v = float(x)
        return v if v > 1.0 else None
    except Exception:
        return None


def evaluate_player_line_likelihood(
    player_row: pd.Series,
    logs: pd.DataFrame,
    stat_col: str,
    line: float,
    odds: float,
    def_team_row: pd.Series,
    pos_matrix_df: pd.DataFrame,
    game_ctx: dict,
    pts_boost: float,
    reb_boost: float,
    ast_boost: float,
    min_boost: float = 0.0,
    side: str = "Over",
    is_home_game: bool = True,
    team_spread: float = 0.0,
    minutes_cap: float = 0.0,
    rotowire_proj_min: float | None = None,
    rotowire_role_tag: str = "",
    out_teammates: list[str] | None = None,
    opp_recent_pos_hits: list[str] | None = None,
    opp_odds: float | None = None,
    offers: list[dict] | None = None,
    teammate_logs: list | None = None,
    game_date=None,
) -> dict:
    """
    v2 model. Probability = NegBin(mean = blend(model projection, de-vigged market-implied mean)).
    Without real sportsbook `offers` the result is ANALYSIS ONLY (no EV, no stake): grading a player
    against a line derived from his own history is circular.
    """
    cfg = BETTING_CFG
    p_pos = pos_bucket(player_row["POSITION"])
    opp_abbr = str(def_team_row["TEAM_ABBR"]).upper()
    arch = infer_player_archetype(player_row, logs)
    def_soft_rk = int(def_team_row["DEF_SOFTNESS_RK"])
    def_tough_rk = int(def_team_row["DEF_TOUGHNESS_RK"])
    is_over = side == "Over"

    # ---- positional matchup (ONE opponent factor, shrunk) ----
    pos_soft_rk, pos_alwd_val, league_pos_avg, opp_gp = 15, 0.0, 0.0, 0
    if not pos_matrix_df.empty:
        metric_map = {"PTS": ("PTS_ALWD", "PTS_ALWD_SOFT_RK"), "REB": ("REB_ALWD", "REB_ALWD_SOFT_RK"),
                      "AST": ("AST_ALWD", "AST_ALWD_SOFT_RK"), "FG3M": ("3PM_ALWD", "3PM_ALWD_SOFT_RK"),
                      "PRA": ("PRA_ALWD", "PRA_ALWD_SOFT_RK"), "PR": ("PR_ALWD", "PR_ALWD_SOFT_RK"),
                      "PA": ("PA_ALWD", "PA_ALWD_SOFT_RK"), "RA": ("RA_ALWD", "RA_ALWD_SOFT_RK")}
        val_col, rk_col = metric_map.get(stat_col, ("PTS_ALWD", "PTS_ALWD_SOFT_RK"))
        pos_all = pos_matrix_df[pos_matrix_df["POS_GROUP"] == p_pos]
        if not pos_all.empty:
            league_pos_avg = round(float(pos_all[val_col].mean()), 1)
        m_sub = pos_all[pos_all["OPP_ABBR"] == opp_abbr]
        if not m_sub.empty:
            mr = m_sub.iloc[0]
            pos_alwd_val, pos_soft_rk, opp_gp = float(mr[val_col]), int(mr[rk_col]), int(mr.get("DEF_GP", 0))
    pos_rel_diff = ((pos_alwd_val - league_pos_avg) / max(1.0, league_pos_avg)) if league_pos_avg > 0 else 0.0
    pos_rel_pct = round(pos_rel_diff * 100.0, 1)
    if league_pos_avg > 0 and opp_gp > 0:
        opp_mult = 1.0 + max(-0.05, min(0.05, 0.35 * pos_rel_diff * min(1.0, opp_gp / 20.0)))
    else:
        opp_mult = 1.0 + ((15.5 - def_soft_rk) / 14.5) * 0.02

    scheme_adj, scheme_reasons, detected_tags = compute_automated_scheme_fit(arch, def_team_row, pos_matrix_df)  # display only

    empty_extra = {"has_market": False, "has_real_odds": False, "p_model_pct": 0.0, "p_market_pct": 0.0,
                   "p_final_over": 0.5, "p_model_over": 0.5, "p_market_over": 0.5, "cons_line": float(line),
                   "over_best_odds": None, "under_best_odds": None, "kelly_pct": 0.0, "stake": 0.0,
                   "best_book": "", "n_books": 0, "line_spread": 0.0, "devig_mode": "", "lineup_confirmed": False,
                   "mu_model": 0.0, "mu_market": None, "mu_final": 0.0, "cv": 0.4, "dist": None,
                   "n_games": 0, "ww_notes": [], "over_desc": "", "under_desc": "",
                   "supporting_analysis": "No data available.", "card_stats": {}}
    if logs.empty or stat_col not in logs.columns:
        d = {"line_used": line, "odds_used": round(float(odds), 2), "implied_pct": round(100 / max(1.01, odds), 1),
             "ev_pct": 0.0, "edge_pct": 0.0, "season_hr_str": "0/0 (0.0%)", "l10_hr_str": "0/0 (0.0%)",
             "l5_hr_str": "0/0 (0.0%)", "l5_dots": "-----", "h2h_str": "0/0 (N/A)", "season_avg": 0.0,
             "median_val": 0.0, "floor_p25": 0.0, "ceil_p75": 0.0, "l5_avg": 0.0, "l5_delta": 0.0,
             "split_avg": 0.0, "home_avg": 0.0, "away_avg": 0.0, "pos_rel_pct": pos_rel_pct,
             "blowout_risk": False, "is_b2b": False, "proj_val": 0.0, "proj_min": 0.0, "low_min_flag": True,
             "likelihood_pct": 0.0, "grade": "N/A", "archetype": arch, "detected_tags": detected_tags,
             "def_soft_rk": def_soft_rk, "def_tough_rk": def_tough_rk, "pos_soft_rk": pos_soft_rk,
             "pos_alwd_val": pos_alwd_val, "verdict": "⚪ NO LOGS", "reason": "No game log data available",
             "one_line_reason": "No game log data available.",
             "why_bullets": ["No 2026–27 game logs available yet for this player."]}
        d.update(empty_extra)
        return d

    n_all = len(logs)
    played = logs[logs["MIN"].astype(float) >= 1.0]
    season_min = round(float(played["MIN"].mean()), 1) if not played.empty else 0.0
    l5_min = round(float(played.head(5)["MIN"].mean()), 1) if not played.empty else season_min

    # ---- rest / back-to-back, using the SCHEDULED game date (ET) not the server clock ----
    if game_date is None:
        game_date = get_target_slate_date_ph()[0]
    gd = pd.Timestamp(game_date).normalize()
    is_b2b, days_rest = False, None
    prev_games = logs[pd.to_datetime(logs["GAME_DATE"], errors="coerce") < gd]
    if not prev_games.empty:
        diff = int((gd - pd.to_datetime(prev_games["GAME_DATE"].iloc[0]).normalize()).days)
        days_rest, is_b2b = diff - 1, diff == 1

    # ---- minutes model + empirical with/without-teammate effect ----
    ww = pe.with_without_effect(logs, teammate_logs or [], stat_col)
    base_min = pe.project_minutes(logs, rotowire_proj_min)
    max_actual_min = max(season_min, l5_min, float(rotowire_proj_min or 0.0))
    realistic_ceiling = min(38.0, max(10.0, max_actual_min + (4.0 if ww["n_used"] else 2.5)))
    extra_min = ww["d_minutes"] if ww["n_used"] else max(0.0, min(float(min_boost), 2.5))
    raw_proj_min = max(4.0, min(realistic_ceiling, base_min + extra_min))

    abs_spread = abs(float(team_spread))
    blowout_risk = abs_spread >= 11.5
    blowout_min_cut = 0.0
    if blowout_risk and raw_proj_min >= 24.0:
        blowout_min_cut = min(3.5, (abs_spread - 10.5) * 0.45)
    elif blowout_risk and raw_proj_min < 18.0:
        blowout_min_cut = -min(1.5, (abs_spread - 10.5) * 0.2)
    proj_min = max(4.0, min(realistic_ceiling, raw_proj_min - blowout_min_cut - (0.4 if is_b2b else 0.0)))
    if float(minutes_cap) > 0:
        proj_min = min(proj_min, float(minutes_cap))
    proj_min = round(proj_min, 1)
    low_min_flag = proj_min < 20.0

    # ---- per-minute rate (shrunk to prior) x ONE opponent factor x ONE pace factor ----
    prior_rate = get_league_rate_priors().get((p_pos, stat_col))
    rate = pe.per_minute_rate(logs, stat_col, prior_rate)
    lg_total = float(cfg.get("league_total", 226.0))
    pace_mult = 1.0 + max(-0.04, min(0.04, 0.6 * (float(game_ctx["proj_total"]) - lg_total) / lg_total))
    mu_model = rate * proj_min * ww["rate_mult"] * opp_mult * pace_mult

    boost_val = {"PTS": pts_boost, "REB": reb_boost, "AST": ast_boost, "PRA": pts_boost + reb_boost + ast_boost,
                 "PR": pts_boost + reb_boost, "PA": pts_boost + ast_boost, "RA": reb_boost + ast_boost}.get(stat_col, 0.0)
    usage_extra = 0.0
    if not ww["n_used"] and boost_val > 0:  # fallback heuristic: usage part only (minutes part is already in proj_min)
        usage_extra = min(0.06 * mu_model, max(0.0, boost_val - rate * max(0.0, extra_min)) * 0.5)
        mu_model += usage_extra
    mu_model = max(0.05, mu_model)

    # ---- dispersion: player CV shrunk to a market prior ----
    prior_cv = pe.STAT_PRIOR_CV.get(stat_col, 0.45)
    vals = played[stat_col].astype(float)
    cv_p = float(vals.std(ddof=1) / vals.mean()) if len(vals) > 2 and vals.mean() > 0 else prior_cv
    cv = (len(vals) * cv_p + 8 * prior_cv) / (len(vals) + 8)
    if blowout_risk:
        cv *= 1.05

    # ---- market: de-vig every book, take weighted median implied mean ----
    offs = []
    for o in offers or []:
        try:
            ln = float(o["line"])
        except Exception:
            continue
        offs.append({"book": o.get("book", ""), "line": ln, "over_odds": _fnum(o.get("over_odds")),
                     "under_odds": _fnum(o.get("under_odds")), "assumed": bool(o.get("assumed", False))})
    mkt = pe.market_mean(offs, cv) if offs else None
    has_market = mkt is not None
    n_played = len(vals)
    w_eff = (float(cfg["model_weight"]) * min(1.0, n_played / 20.0)) if has_market else 1.0
    mu_mkt = mkt["mu"] if has_market else None
    mu_final = (w_eff * mu_model + (1 - w_eff) * mu_mkt) if has_market else mu_model

    # ---- choose the best price (line shopping) ----
    def _side_probs(mu, ln):
        po, pu, _ = pe.prob_dist(mu, cv, ln)
        return (po, pu) if is_over else (pu, po)

    best, best_ev = None, -1e9
    for o in offs:
        px = o["over_odds"] if is_over else o["under_odds"]
        if not px or o["assumed"] or not _book_allowed(o["book"]):
            continue
        pw, pl = _side_probs(mu_final, o["line"])
        e = pe.ev_pct(pw, pl, px)
        if e > best_ev:
            best, best_ev = {"line": o["line"], "odds": px, "book": o["book"]}, e
    has_real_odds = best is not None
    if has_real_odds:
        line_used, odds_used, best_book = best["line"], float(best["odds"]), best["book"]
    else:
        line_used, odds_used, best_book = float(line), float(odds), ""
    p_w, p_l = _side_probs(mu_final, line_used)
    p_model_w, _ = _side_probs(mu_model, line_used)
    p_mkt_w = _side_probs(mu_mkt, line_used)[0] if has_market else p_model_w
    if has_real_odds:
        ev_pct = round(pe.ev_pct(p_w, p_l, odds_used), 2)
        edge_pct = round((p_w - p_mkt_w) * 100.0, 1)
    else:
        ev_pct, edge_pct = 0.0, 0.0
    implied_pct = round(100.0 / max(1.01, odds_used), 1)
    likelihood_pct = round(max(1.0, min(99.0, p_w * 100.0)), 1)
    grade = pe.grade_from_ev(ev_pct, has_real_odds)

    cons_line = mkt["cons_line"] if has_market else float(line)
    p_over_c = lambda mu: round(pe.p_over_cond(mu, cv, cons_line), 4)
    best_over = max([o["over_odds"] for o in offs if o["over_odds"] and abs(o["line"] - cons_line) < 1e-9 and not o["assumed"]] or [0]) or None
    best_under = max([o["under_odds"] for o in offs if o["under_odds"] and abs(o["line"] - cons_line) < 1e-9 and not o["assumed"]] or [0]) or None

    # ---- staking ----
    lineup_confirmed = "confirm" in str(rotowire_role_tag).lower()
    kelly_pct, stake = 0.0, 0.0
    if has_real_odds and ev_pct >= float(cfg["min_ev_pct"]) and n_played >= int(cfg["min_games"]):
        f = min(pe.kelly_fraction(p_w, p_l, odds_used) * float(cfg["kelly_frac"]), float(cfg["max_bet_pct"]) / 100.0)
        mult = (1.0 if lineup_confirmed else 0.5) * (0.5 if low_min_flag else 1.0)
        kelly_pct = round(f * mult * 100.0, 2)
        stake = round(float(cfg["bankroll"]) * kelly_pct / 100.0, 2)

    if not has_market:
        verdict = "⚪ NO MARKET (analysis only)"
    elif not has_real_odds:
        verdict = "⚪ NO PRICE AT YOUR BOOKS" if cfg.get("my_books") else "⚪ NO REAL PRICE"
    elif n_played < int(cfg["min_games"]):
        verdict = "⚪ SMALL SAMPLE"
    elif ev_pct >= float(cfg["min_ev_pct"]) and p_model_w >= p_mkt_w:
        verdict = "🟢 BET"
    elif ev_pct >= float(cfg["min_ev_pct"]):
        verdict = "🟡 LINE-SHOP EDGE (model disagrees)"
    elif ev_pct > 0:
        verdict = "🟡 MARGINAL"
    else:
        verdict = "🔴 PASS"

    # ---- display-only history (NOT used in the probability) ----
    hit_series = (logs[stat_col] > line_used) if is_over else (logs[stat_col] < line_used)
    l10, l5 = logs.head(10), logs.head(5)
    l10_series = (l10[stat_col] > line_used) if is_over else (l10[stat_col] < line_used)
    l5_series = (l5[stat_col] > line_used) if is_over else (l5[stat_col] < line_used)
    hits_all = int(hit_series.sum()); s_rate = hits_all / n_all
    l10_rate = int(l10_series.sum()) / max(1, len(l10))
    l5_hits = int(l5_series.sum()); l5_rate = l5_hits / max(1, len(l5))
    l5_dots = "".join(["🟢" if bool(x) else "🔴" for x in l5_series.tolist()])
    h2h_logs = logs[logs["OPP_ABBR"] == opp_abbr]
    if not h2h_logs.empty:
        h2h_hits = int(((h2h_logs[stat_col] > line_used) if is_over else (h2h_logs[stat_col] < line_used)).sum())
        h2h_str = f"{h2h_hits}/{len(h2h_logs)} ({h2h_hits / len(h2h_logs) * 100:.0f}%)"
    else:
        h2h_str = "0/0 (First H2H)"
    season_avg = round(float(logs[stat_col].mean()), 1)
    median_val = round(float(logs[stat_col].median()), 1)
    floor_p25 = round(float(logs[stat_col].quantile(0.25)), 1)
    ceil_p75 = round(float(logs[stat_col].quantile(0.75)), 1)
    l5_avg = round(float(l5[stat_col].mean()), 1)
    l5_delta = round(l5_avg - season_avg, 1)
    home_logs = logs[logs["MATCHUP"].astype(str).str.contains("vs", case=False, na=False)]
    away_logs = logs[logs["MATCHUP"].astype(str).str.contains("@", case=False, na=False)]
    home_avg = round(float(home_logs[stat_col].mean()), 1) if not home_logs.empty else season_avg
    away_avg = round(float(away_logs[stat_col].mean()), 1) if not away_logs.empty else season_avg
    split_avg = home_avg if is_home_game else away_avg
    proj_val = round(mu_model, 1)

    if has_real_odds and has_market and mkt["n_books"] >= 3:
        if abs(line_used - cons_line) >= 1.0:
            verdict += " ⚠️ outlier line (confirm it is live, not stale)"
        if ev_pct >= 15.0:
            verdict += " ⚠️ EV unusually high - verify the price"

    tags_disp = ", ".join(detected_tags) if detected_tags else "Neutral / Balanced ESPN Profile"
    venue_tag = "Home" if is_home_game else "Away"
    mkt_txt = (f"market-implied **{mu_mkt:.1f}** ({mkt['n_books']} books, {mkt['mode']}, line spread {mkt['line_spread']:.1f})"
               if has_market else "**no market**")
    why_bullets = [
        f"**Projection:** {proj_min:.1f} min × {rate:.3f}/min × matchup {opp_mult:.3f} × pace {pace_mult:.3f}"
        + (f" × with/without {ww['rate_mult']:.3f}" if ww["n_used"] else "")
        + f" = **{mu_model:.1f}** (model) | {mkt_txt} | blended **{mu_final:.1f}** at {w_eff * 100:.0f}% model weight vs line **{line_used}**.",
        f"**Probability & price ({side}):** model **{p_model_w * 100:.1f}%** | market (de-vigged) **{p_mkt_w * 100:.1f}%** | final **{p_w * 100:.1f}%** "
        + (f"@ `{odds_used:.2f}` ({best_book}) → EV **{ev_pct:+.1f}%**, edge vs fair **{edge_pct:+.1f}%**, stake **{kelly_pct:.2f}%** of bankroll (${stake:,.0f})."
           if has_real_odds else "(no bettable price)."),
        f"**History (reference only, not in the probability):** Season **{hits_all}/{n_all} ({s_rate * 100:.0f}%)**, L10 **{int(l10_series.sum())}/{len(l10)} ({l10_rate * 100:.0f}%)**, "
        f"L5 {l5_dots}, H2H vs `{opp_abbr}` **{h2h_str}** | Avg **{season_avg}** / Median **{median_val}** / P25–P75 **{floor_p25}–{ceil_p75}** / L5 **{l5_avg}** | {venue_tag} avg **{split_avg}**.",
        f"**Matchup ({p_pos} vs `{opp_abbr}`):** #{pos_soft_rk} softest, {pos_alwd_val} {stat_col} allowed vs {league_pos_avg} lg avg ({pos_rel_pct:+.1f}%) → shrunk factor **{opp_mult:.3f}**. {game_ctx['tempo_label']} → pace factor **{pace_mult:.3f}**."
        + (f" 🚨 Blowout risk ({team_spread:+.1f})." if blowout_risk else "") + (" 🔋 Back-to-back (−0.4 min)." if is_b2b else ""),
        f"**Minutes:** projected **{proj_min:.1f}** (season {season_min:.1f} / L5 {l5_min:.1f}"
        + (f" / cap {float(minutes_cap):.0f}" if float(minutes_cap) > 0 else "") + ")"
        + (" ⚠️ low-minute variance — stake halved." if low_min_flag else "")
        + ("" if lineup_confirmed else " Lineup not confirmed — stake halved."),
        f"**Style tags (display only, not applied):** {arch} | {tags_disp}.",
    ]
    if ww["n_used"]:
        why_bullets.append("**With/without OUT teammates (empirical):** " + "; ".join(ww["notes"]) + f" → {ww['d_minutes']:+.1f} min, rate ×{ww['rate_mult']:.3f}.")
    elif boost_val >= 0.6 or min_boost >= 0.8:
        why_bullets.append(f"**Vacancy (heuristic fallback, <4 games without):** +{extra_min:.1f} min, usage +{usage_extra:.1f} {stat_col}.")

    short_reasons = [f"Proj {proj_val} vs {line_used}", f"EV {ev_pct:+.1f}%", f"#{pos_soft_rk} Soft vs {p_pos}", f"{proj_min:.0f}m" + ("⚠️" if low_min_flag else "")]
    one_line_reason = (f"Proj {proj_val} / Mkt {mu_mkt:.1f} vs {line_used} ({proj_min:.0f}m) • #{pos_soft_rk} soft vs {p_pos} • {game_ctx['tempo_label'].split('(')[0].strip()}"
                       if has_market else f"Proj {proj_val} vs {line_used} ({proj_min:.0f}m) • #{pos_soft_rk} soft vs {p_pos} (no market)")

    out_dict = {
        "line_used": line_used, "odds_used": round(odds_used, 2), "implied_pct": implied_pct, "ev_pct": ev_pct,
        "edge_pct": edge_pct, "season_hr_str": f"{hits_all}/{n_all} ({s_rate * 100:.1f}%)",
        "l10_hr_str": f"{int(l10_series.sum())}/{len(l10)} ({l10_rate * 100:.0f}%)",
        "l5_hr_str": f"{l5_hits}/{len(l5)} ({l5_rate * 100:.0f}%)", "l5_dots": l5_dots, "h2h_str": h2h_str,
        "season_avg": season_avg, "median_val": median_val, "floor_p25": floor_p25, "ceil_p75": ceil_p75,
        "l5_avg": l5_avg, "l5_delta": l5_delta, "split_avg": split_avg, "home_avg": home_avg, "away_avg": away_avg,
        "pos_rel_pct": pos_rel_pct, "blowout_risk": blowout_risk, "is_b2b": is_b2b, "proj_val": proj_val,
        "proj_min": proj_min, "low_min_flag": low_min_flag, "likelihood_pct": likelihood_pct, "grade": grade,
        "archetype": arch, "detected_tags": detected_tags, "def_soft_rk": def_soft_rk, "def_tough_rk": def_tough_rk,
        "pos_soft_rk": pos_soft_rk, "pos_alwd_val": pos_alwd_val, "verdict": verdict,
        "reason": " • ".join(short_reasons), "one_line_reason": one_line_reason, "why_bullets": why_bullets,
        # v2 fields
        "has_market": has_market, "has_real_odds": has_real_odds,
        "p_model_pct": round(p_model_w * 100, 1), "p_market_pct": round(p_mkt_w * 100, 1),
        "p_final_over": p_over_c(mu_final), "p_model_over": p_over_c(mu_model),
        "p_market_over": p_over_c(mu_mkt) if has_market else p_over_c(mu_model),
        "cons_line": cons_line, "over_best_odds": best_over, "under_best_odds": best_under,
        "kelly_pct": kelly_pct, "stake": stake, "best_book": best_book,
        "n_books": mkt["n_books"] if has_market else 0, "line_spread": mkt["line_spread"] if has_market else 0.0,
        "devig_mode": mkt["mode"] if has_market else "", "lineup_confirmed": lineup_confirmed,
        "mu_model": round(mu_model, 2), "mu_market": round(mu_mkt, 2) if has_market else None,
        "mu_final": round(mu_final, 2), "cv": round(cv, 3), "n_games": n_played, "ww_notes": ww["notes"],
        "dist": {"mu_final": mu_final, "cv": cv, "stat": stat_col},
    }
    over_desc, under_desc = build_over_under_descriptions(
        player_name=str(player_row.get("PLAYER_NAME", "Player")), stat_col=stat_col, line=line_used, logs=logs,
        def_team_row=def_team_row, pos_matrix_df=pos_matrix_df, game_ctx=game_ctx, proj_val=proj_val,
        proj_min=proj_min, p_pos=p_pos)
    out_dict["over_desc"], out_dict["under_desc"] = over_desc, under_desc
    out_dict["supporting_analysis"] = build_supporting_analysis_card(
        player_row=player_row, stat_col=stat_col, line=line_used, side=side, logs=logs, def_team_row=def_team_row,
        pos_matrix_df=pos_matrix_df, game_ctx=game_ctx, proj_val=proj_val, proj_min=proj_min, p_pos=p_pos,
        team_spread=team_spread, out_teammates=out_teammates or [], opp_recent_pos_hits=opp_recent_pos_hits or [],
        detected_tags=detected_tags)
    out_dict["card_stats"] = compute_prop_card_stats(
        player_row=player_row, stat_col=stat_col, line=line_used, side=side, logs=logs, def_team_row=def_team_row,
        pos_matrix_df=pos_matrix_df, proj_min=proj_min)
    return out_dict


def make_eval_record(game_date, game_tag: str, player_row, opp_abbr: str, stat: str, d: dict) -> dict | None:
    """One calibration-dataset row per (date, player, stat). Only real-market evaluations are logged."""
    if not d.get("has_market") or d.get("n_games", 0) < 5:
        return None
    return {"date": pd.Timestamp(game_date).strftime("%Y-%m-%d"), "player_id": str(player_row["PLAYER_ID"]),
            "stat": stat, "player": player_row["PLAYER_NAME"], "team": player_row["TEAM_ABBR"], "opp": opp_abbr,
            "game": game_tag, "line_first": d["cons_line"], "over_odds_last": d["over_best_odds"],
            "under_odds_last": d["under_best_odds"], "p_model_first": d["p_model_over"],
            "p_market_first": d["p_market_over"], "p_final_first": d["p_final_over"], "proj": d["mu_model"],
            "proj_min": d["proj_min"], "n_games": d["n_games"], "n_books": d["n_books"], "book": d["best_book"]}


def build_over_under_descriptions(
    player_name: str,
    stat_col: str,
    line: float,
    logs: pd.DataFrame,
    def_team_row: pd.Series,
    pos_matrix_df: pd.DataFrame,
    game_ctx: dict,
    proj_val: float,
    proj_min: float,
    p_pos: str,
) -> tuple[str, str]:
    """
    Generates concise scout-style narrative descriptions explaining why a player is
    a good candidate for OVER and why a player is a good candidate for UNDER,
    grounded in recent vs season averages, home/away splits, opponent matchup, and minutes.
    """
    opp_abbr = str(def_team_row.get("TEAM_ABBR", "OPP")).upper()
    opp_ppg = float(def_team_row.get("OPP_PTS", 112.0))
    def_soft_rk = int(def_team_row.get("DEF_SOFTNESS_RK", 15))
    def_tough_rk = int(def_team_row.get("DEF_TOUGHNESS_RK", 15))

    pos_soft_rk = 15
    pos_alwd_val = 0.0
    if not pos_matrix_df.empty:
        metric_map = {
            "PTS": ("PTS_ALWD", "PTS_ALWD_SOFT_RK"),
            "REB": ("REB_ALWD", "REB_ALWD_SOFT_RK"),
            "AST": ("AST_ALWD", "AST_ALWD_SOFT_RK"),
            "FG3M": ("3PM_ALWD", "3PM_ALWD_SOFT_RK"),
            "PRA": ("PRA_ALWD", "PRA_ALWD_SOFT_RK"),
            "PR": ("PR_ALWD", "PR_ALWD_SOFT_RK"),
            "PA": ("PA_ALWD", "PA_ALWD_SOFT_RK"),
            "RA": ("RA_ALWD", "RA_ALWD_SOFT_RK"),
        }
        val_col, rk_col = metric_map.get(stat_col, ("PTS_ALWD", "PTS_ALWD_SOFT_RK"))
        m_sub = pos_matrix_df[
            (pos_matrix_df["OPP_ABBR"] == opp_abbr) & (pos_matrix_df["POS_GROUP"] == p_pos)
        ]
        if not m_sub.empty:
            pos_alwd_val = float(m_sub.iloc[0][val_col])
            pos_soft_rk = int(m_sub.iloc[0][rk_col])

    if logs.empty or stat_col not in logs.columns:
        return (
            f"Not enough 2026–27 game log data yet to confirm an OVER trend for {player_name} ({stat_col} vs {line}).",
            f"Not enough 2026–27 game log data yet to confirm an UNDER trend for {player_name} ({stat_col} vs {line}).",
        )

    n_all = len(logs)
    s_avg = round(float(logs[stat_col].mean()), 1)
    l10 = logs.head(10)
    l5 = logs.head(5)
    l10_avg = round(float(l10[stat_col].mean()), 1)
    l5_avg = round(float(l5[stat_col].mean()), 1)
    s_hits = int((logs[stat_col] > line).sum())
    l10_hits = int((l10[stat_col] > line).sum())

    home_logs = logs[logs["MATCHUP"].astype(str).str.contains("vs", case=False, na=False)]
    away_logs = logs[logs["MATCHUP"].astype(str).str.contains("@", case=False, na=False)]
    home_avg = round(float(home_logs[stat_col].mean()), 1) if not home_logs.empty else s_avg
    away_avg = round(float(away_logs[stat_col].mean()), 1) if not away_logs.empty else s_avg

    over_parts = [
        f"{player_name} is averaging {l10_avg} {stat_col} over his last {len(l10)} games (L5: {l5_avg}) compared to {s_avg} across {n_all} games this season, hitting over {line} in {l10_hits}/{len(l10)} recent and {s_hits}/{n_all} overall."
    ]
    if pos_alwd_val > 0 and pos_soft_rk <= 12:
        over_parts.append(
            f"He faces a favorable spot against {opp_abbr}, which ranks #{pos_soft_rk} softest vs {p_pos} ({pos_alwd_val} {stat_col}/G allowed) with a projection of {proj_val} and {game_ctx['tempo_label'].split('(')[0].strip().lower()}."
        )
    else:
        over_parts.append(
            f"Current model projection sits at {proj_val} in {proj_min:.1f} projected minutes alongside {game_ctx['tempo_label'].split('(')[0].strip().lower()}."
        )
    if not home_logs.empty and not away_logs.empty and abs(home_avg - away_avg) >= 1.5:
        over_parts.append(f"Splits show {home_avg} {stat_col}/G at home vs {away_avg} on the road.")

    under_parts = [
        f"For an UNDER on {line}, {player_name} has a {s_avg} season average (L10: {l10_avg}, L5: {l5_avg}) and is projected at {proj_val} in {proj_min:.1f} minutes."
    ]
    if def_tough_rk <= 10 or pos_soft_rk >= 21:
        under_parts.append(
            f"{opp_abbr} presents resistance (#{def_tough_rk} toughest overall at {opp_ppg} OPP PPG; #{pos_soft_rk} softest / #{31 - pos_soft_rk} toughest vs {p_pos} at {pos_alwd_val} allowed)."
        )
    if not home_logs.empty and not away_logs.empty and abs(home_avg - away_avg) >= 1.5:
        under_parts.append(f"Home/away splits also differ ({home_avg} home vs {away_avg} away).")

    return " ".join(over_parts), " ".join(under_parts)


def compute_prop_card_stats(
    player_row: pd.Series,
    stat_col: str,
    line: float,
    side: str,
    logs: pd.DataFrame,
    def_team_row: pd.Series,
    pos_matrix_df: pd.DataFrame,
    proj_min: float,
) -> dict:
    """
    Computes structured hit-rate and stat-split metrics (H2H vs opponent, vs bottom-10/top-10 defenses,
    and PRA/PTS/AST/REB/MINS/FGA averages + deltas) for accurate pre-game prop evaluation.
    """
    p_name = str(player_row.get("PLAYER_NAME", "Player"))
    opp_abbr = str(def_team_row.get("TEAM_ABBR", "OPP")).upper()
    p_pos = pos_bucket(player_row.get("POSITION", "F"))
    is_over = side == "Over"

    if logs.empty or stat_col not in logs.columns:
        return {
            "h2h_hits": 0,
            "h2h_total": 0,
            "h2h_pct": 0.0,
            "opp_tier_label": f"vs {opp_abbr}",
            "opp_tier_hits": 0,
            "opp_tier_total": 0,
            "opp_tier_pct": 0.0,
            "split_table": [],
            "badges": [],
        }

    hit_s = (logs[stat_col] > line) if is_over else (logs[stat_col] < line)
    h2h_mask = logs["OPP_ABBR"].astype(str).str.upper() == opp_abbr
    h2h_total = int(h2h_mask.sum())
    h2h_hits = int(hit_s[h2h_mask].sum()) if h2h_total > 0 else 0
    h2h_pct = round((h2h_hits / h2h_total) * 100.0, 1) if h2h_total > 0 else 0.0

    # Classify opponent defense tier (#1 = softest / most allowed, #30 = toughest / least allowed)
    metric_rk_map = {
        "PTS": "PTS_ALWD_SOFT_RK",
        "REB": "REB_ALWD_SOFT_RK",
        "AST": "AST_ALWD_SOFT_RK",
        "FG3M": "3PM_ALWD_SOFT_RK",
        "PRA": "PRA_ALWD_SOFT_RK",
        "PR": "PR_ALWD_SOFT_RK",
        "PA": "PA_ALWD_SOFT_RK",
        "RA": "RA_ALWD_SOFT_RK",
    }
    rk_col = metric_rk_map.get(stat_col, "PTS_ALWD_SOFT_RK")
    opp_soft_rk = int(def_team_row.get("DEF_SOFTNESS_RK", 15))
    if not pos_matrix_df.empty:
        sub_p = pos_matrix_df[
            (pos_matrix_df["POS_GROUP"] == p_pos) & (pos_matrix_df["OPP_ABBR"] == opp_abbr)
        ]
        if not sub_p.empty and rk_col in sub_p.columns:
            opp_soft_rk = int(sub_p.iloc[0][rk_col])

    # Softest 10 defenses (ranks 1..10) vs Toughest 10 defenses (ranks 21..30)
    soft_opps = set()
    tough_opps = set()
    if not pos_matrix_df.empty:
        pos_only = pos_matrix_df[pos_matrix_df["POS_GROUP"] == p_pos]
        if not pos_only.empty and rk_col in pos_only.columns:
            soft_opps = set(pos_only[pos_only[rk_col] <= 10]["OPP_ABBR"].astype(str).str.upper().tolist())
            tough_opps = set(pos_only[pos_only[rk_col] >= 21]["OPP_ABBR"].astype(str).str.upper().tolist())

    if opp_soft_rk <= 10 and soft_opps:
        tier_mask = logs["OPP_ABBR"].astype(str).str.upper().isin(soft_opps)
        opp_tier_label = f"vs Soft/Bottom-10 Defenses vs {p_pos}"
    elif opp_soft_rk >= 21 and tough_opps:
        tier_mask = logs["OPP_ABBR"].astype(str).str.upper().isin(tough_opps)
        opp_tier_label = f"vs Tough/Top-10 Defenses vs {p_pos}"
    else:
        tier_mask = pd.Series([True] * len(logs), index=logs.index)
        opp_tier_label = f"vs Mid-Tier Defenses vs {p_pos}"

    opp_tier_total = int(tier_mask.sum())
    opp_tier_hits = int(hit_s[tier_mask].sum()) if opp_tier_total > 0 else 0
    opp_tier_pct = round((opp_tier_hits / opp_tier_total) * 100.0, 1) if opp_tier_total > 0 else 0.0

    # Key stat averages + recent/projected delta (PRA, PTS, AST, REB, MINS)
    l5 = logs.head(5)
    stat_specs = [
        ("PRA", "PRA", round(float(logs["PRA"].mean()), 1), round(float(l5["PRA"].mean()), 1)),
        ("PTS", "PTS", round(float(logs["PTS"].mean()), 1), round(float(l5["PTS"].mean()), 1)),
        ("AST", "AST", round(float(logs["AST"].mean()), 1), round(float(l5["AST"].mean()), 1)),
        ("REB", "REB", round(float(logs["REB"].mean()), 1), round(float(l5["REB"].mean()), 1)),
        ("MINS", "MIN", round(float(logs["MIN"].mean()), 1), round(float(proj_min), 1)),
    ]
    split_table = []
    for disp_k, col_k, base_v, comp_v in stat_specs:
        if col_k in logs.columns:
            diff_v = round(comp_v - base_v, 1)
            comp_lbl = "Proj" if disp_k == "MINS" else "L5 Avg"
            split_table.append({
                "Metric": disp_k,
                "Season Avg": base_v,
                comp_lbl: comp_v,
                "Diff": f"{diff_v:+.1f}",
            })

    badges = []
    if h2h_total > 0:
        badges.append(f"✓ {h2h_hits}/{h2h_total} ({h2h_pct:.0f}%) {'OVER' if is_over else 'UNDER'} vs {opp_abbr}")
    if opp_tier_total > 0:
        badges.append(f"✓ {opp_tier_hits}/{opp_tier_total} ({opp_tier_pct:.0f}%) {opp_tier_label}")

    return {
        "h2h_hits": h2h_hits,
        "h2h_total": h2h_total,
        "h2h_pct": h2h_pct,
        "opp_tier_label": opp_tier_label,
        "opp_tier_hits": opp_tier_hits,
        "opp_tier_total": opp_tier_total,
        "opp_tier_pct": opp_tier_pct,
        "split_table": split_table,
        "badges": badges,
    }


def build_supporting_analysis_card(
    player_row: pd.Series,
    stat_col: str,
    line: float,
    side: str,
    logs: pd.DataFrame,
    def_team_row: pd.Series,
    pos_matrix_df: pd.DataFrame,
    game_ctx: dict,
    proj_val: float,
    proj_min: float,
    p_pos: str,
    team_spread: float,
    out_teammates: list[str],
    opp_recent_pos_hits: list[str],
    detected_tags: list[str],
) -> str:
    """
    Builds a scout-grade multi-bullet Supporting Analysis block covering:
    1) Teammate vacancy & rotation minutes context
    2) Spread & competitive game script
    3) Conditional minute-threshold + defense-filtered hit rate (e.g., 6/7 = 85.7%)
    4) Last 2–3 games production breakdown
    5) Opponent defense vs position + recent opposing players at that position who cleared lines
    6) Similar game-total environment filter & H2H history
    """
    p_name = str(player_row.get("PLAYER_NAME", "Player"))
    team_abbr = str(player_row.get("TEAM_ABBR", "TEAM")).upper()
    opp_abbr = str(def_team_row.get("TEAM_ABBR", "OPP")).upper()
    opp_name = str(def_team_row.get("TEAM_NAME", opp_abbr))
    is_over = side == "Over"
    milestone = math.floor(line) + 1
    target_label = f"{milestone}+ {stat_col}" if is_over else f"Under {line} {stat_col}"

    pos_name_map = {"G": "guards", "F": "forwards", "C": "centers"}
    pos_plural = pos_name_map.get(p_pos, "players")

    pos_soft_rk = 15
    pos_alwd_val = 0.0
    if not pos_matrix_df.empty:
        metric_map = {
            "PTS": ("PTS_ALWD", "PTS_ALWD_SOFT_RK"),
            "REB": ("REB_ALWD", "REB_ALWD_SOFT_RK"),
            "AST": ("AST_ALWD", "AST_ALWD_SOFT_RK"),
            "FG3M": ("3PM_ALWD", "3PM_ALWD_SOFT_RK"),
            "PRA": ("PRA_ALWD", "PRA_ALWD_SOFT_RK"),
            "PR": ("PR_ALWD", "PR_ALWD_SOFT_RK"),
            "PA": ("PA_ALWD", "PA_ALWD_SOFT_RK"),
            "RA": ("RA_ALWD", "RA_ALWD_SOFT_RK"),
        }
        val_col, rk_col = metric_map.get(stat_col, ("PTS_ALWD", "PTS_ALWD_SOFT_RK"))
        m_sub = pos_matrix_df[
            (pos_matrix_df["OPP_ABBR"] == opp_abbr) & (pos_matrix_df["POS_GROUP"] == p_pos)
        ]
        if not m_sub.empty:
            pos_alwd_val = float(m_sub.iloc[0][val_col])
            pos_soft_rk = int(m_sub.iloc[0][rk_col])

    # Identify top-12 toughest defenses vs this position for this stat so we can run conditional hit-rate filters
    top12_tough_opps = set()
    if not pos_matrix_df.empty:
        metric_map_rk = {
            "PTS": "PTS_ALWD_TOUGH_RK",
            "REB": "REB_ALWD_TOUGH_RK",
            "AST": "AST_ALWD_TOUGH_RK",
            "FG3M": "3PM_ALWD_TOUGH_RK",
            "PRA": "PRA_ALWD_TOUGH_RK",
            "PR": "PR_ALWD_TOUGH_RK",
            "PA": "PA_ALWD_TOUGH_RK",
            "RA": "RA_ALWD_TOUGH_RK",
        }
        t_rk_col = metric_map_rk.get(stat_col, "PTS_ALWD_TOUGH_RK")
        sub_p = pos_matrix_df[pos_matrix_df["POS_GROUP"] == p_pos]
        if not sub_p.empty and t_rk_col in sub_p.columns:
            top12_tough_opps = set(sub_p[sub_p[t_rk_col] <= 12]["OPP_ABBR"].astype(str).str.upper().tolist())

    lines_out = [f"🎯 **{p_name} {target_label}** 🎯", "📊 **Supporting Analysis:**"]

    # 1) Minutes & Out Teammates Context
    if not logs.empty and "MIN" in logs.columns:
        l5_min = round(float(logs.head(5)["MIN"].mean()), 1)
        s_min = round(float(logs["MIN"].mean()), 1)
        if out_teammates:
            out_str = ", ".join(out_teammates[:3])
            lines_out.append(
                f"⏱️ {p_name} is projected for **{proj_min:.1f} minutes** (L5 avg: **{l5_min} MPG**, season: **{s_min} MPG**) with **{out_str}** out of the lineup."
            )
        else:
            lines_out.append(
                f"⏱️ {p_name} is averaging **{l5_min} minutes** over his last 5 games (season: **{s_min} MPG**; projected **{proj_min:.1f} MIN** tonight)."
            )

    # 2) Spread & Competitive Game Script
    sp_val = float(team_spread)
    if abs(sp_val) <= 6.5:
        role_word = "underdogs" if sp_val > 0 else ("favorites" if sp_val < 0 else "pick'em")
        lines_out.append(
            f"⚔️ With **{team_abbr}** listed at **{sp_val:+.1f}** ({role_word}), we're expecting a competitive matchup against **{opp_name}**, which helps {p_name} maintain full rotation minutes."
        )
    elif sp_val <= -11.5:
        lines_out.append(
            f"⚠️ **{team_abbr}** is a heavy **{sp_val:+.1f}** favorite against **{opp_name}**—monitor Q4 blowout bench risk if the margin stretches early."
        )
    else:
        lines_out.append(
            f"⚔️ **{team_abbr}** enters at **{sp_val:+.1f}** vs **{opp_name}** (projected game total: **{game_ctx['proj_total']}**)."
        )

    if logs.empty or stat_col not in logs.columns:
        lines_out.append("ℹ️ Insufficient 2026–27 game logs to compute conditional minute and matchup splits.")
        return "\n\n".join(lines_out)

    # 3) Conditional Minute-Threshold + Excluding Top-12 Defenses vs Position Hit Rate
    min_thresh = max(18, int(round(proj_min - 3.0)))
    cond_logs = logs[logs["MIN"] >= min_thresh].copy()
    if top12_tough_opps:
        cond_non_top12 = cond_logs[~cond_logs["OPP_ABBR"].astype(str).str.upper().isin(top12_tough_opps)]
    else:
        cond_non_top12 = cond_logs

    target_df = cond_non_top12 if len(cond_non_top12) >= 3 else cond_logs
    if not target_df.empty:
        c_hits = int(((target_df[stat_col] > line) if is_over else (target_df[stat_col] < line)).sum())
        c_tot = len(target_df)
        c_pct = (c_hits / c_tot) * 100.0
        excl_note = (
            f", excluding matchups against top-12 defenses vs {pos_plural} in {stat_col}"
            if (len(cond_non_top12) >= 3 and top12_tough_opps)
            else ""
        )
        lines_out.append(
            f"✅ When playing at least **{min_thresh} minutes**, {p_name} has recorded **{target_label}** in **{c_hits}/{c_tot} games ({c_pct:.1f}%)**{excl_note}."
        )

    # 4) Last 2–3 Games Production Breakdown
    recent_g = logs.head(3)
    if not recent_g.empty:
        rec_bullets = []
        for _, gr in recent_g.iterrows():
            rec_bullets.append(f"  • {gr['MATCHUP']} ({gr['GAME_DATE']}) — **{int(gr[stat_col])} {stat_col}** in {int(gr['MIN'])} min")
        lines_out.append("🔥 **Recent game-by-game form:**\n" + "\n".join(rec_bullets))

    # 5) Opponent Defense vs Position + Recent Opposing Players at Position
    if pos_alwd_val > 0:
        if pos_soft_rk <= 12:
            lines_out.append(
                f"🛡️ **{opp_name}** ranks **#{pos_soft_rk} softest** in the NBA against {pos_plural}, allowing **{pos_alwd_val:.1f} {stat_col}/G** to the position."
            )
        else:
            lines_out.append(
                f"🛡️ **{opp_name}** ranks **#{pos_soft_rk} softest** (#{31 - pos_soft_rk} toughest) vs {pos_plural}, allowing **{pos_alwd_val:.1f} {stat_col}/G**."
            )

    if opp_recent_pos_hits:
        bullets_opp = "\n".join([f"  • {x}" for x in opp_recent_pos_hits[:6]])
        lines_out.append(f"📋 **Recent {pos_plural.title()} vs {opp_abbr}:**\n" + bullets_opp)

    card_stats = compute_prop_card_stats(
        player_row=player_row,
        stat_col=stat_col,
        line=line,
        side=side,
        logs=logs,
        def_team_row=def_team_row,
        pos_matrix_df=pos_matrix_df,
        proj_min=proj_min,
    )
    if card_stats["badges"]:
        lines_out.append("📌 **Split & Matchup Hit Rates:** " + " | ".join(card_stats["badges"]))

    # 6) Scheme Vulnerability & H2H / Similar Game Environment Filter
    if detected_tags:
        lines_out.append(f"🎯 **Matchup Profile Tags:** {', '.join(detected_tags)}.")

    h2h_logs = logs[logs["OPP_ABBR"].astype(str).str.upper() == opp_abbr]
    if not h2h_logs.empty:
        last_h2h = h2h_logs.iloc[0]
        lines_out.append(
            f"📈 **Previous H2H vs {opp_abbr}:** Recorded **{int(last_h2h[stat_col])} {stat_col}** in {int(last_h2h['MIN'])} min on {last_h2h['GAME_DATE']}."
        )
    else:
        tot_low = int(round(game_ctx["proj_total"] - 8))
        tot_high = int(round(game_ctx["proj_total"] + 8))
        lines_out.append(
            f"📈 **Game Environment Filter:** Projected total sits around **{game_ctx['proj_total']}** (similar **{tot_low}–{tot_high}** game script) with model projection at **{proj_val} {stat_col}**."
        )

    return "\n\n".join(lines_out)



def build_ladder_table(stat_col: str, base_line: float, logs: pd.DataFrame, base_odds: float = 1.91,
                       dist: dict | None = None, alt_offers: list | None = None, base_is_real: bool = False) -> pd.DataFrame:
    """
    Ladder rungs priced from the v2 distribution. Odds are REAL only for the main line (if it is a real book
    price) and for alternate lines returned by the Odds API; every other rung gets an ESTIMATED price and
    shows EV as N/A, because EV against an invented price is meaningless.
    """
    step = LADDER_STEP_MAP.get(stat_col, 1.0)
    lines = [("Rung 1: Safe Floor", max(0.5, base_line - step)), ("Rung 2: Main Line", base_line),
             ("Rung 3: Stretch (+1 Step)", base_line + step), ("Rung 4: Ceiling (+2 Steps)", base_line + 2 * step)]
    alt = {round(float(o["line"]), 2): o for o in (alt_offers or [])}
    rows = []
    for label, lv in lines:
        if logs.empty or stat_col not in logs.columns:
            s_rate = l10_rate = l5_rate = 0.0
            s_str = l10_str = l5_str = "0/0 (0.0%)"
        else:
            s_hits = int((logs[stat_col] > lv).sum()); s_rate = s_hits / len(logs)
            s_str = f"{s_hits}/{len(logs)} ({s_rate * 100:.1f}%)"
            l10 = logs.head(10); h10 = int((l10[stat_col] > lv).sum()); l10_rate = h10 / max(1, len(l10))
            l10_str = f"{h10}/{len(l10)} ({l10_rate * 100:.0f}%)"
            l5 = logs.head(5); h5 = int((l5[stat_col] > lv).sum()); l5_rate = h5 / max(1, len(l5))
            l5_str = f"{h5}/{len(l5)} ({l5_rate * 100:.0f}%)"
        if dist:
            p_over, p_under, _ = pe.prob_dist(dist["mu_final"], dist["cv"], lv)
        else:
            p_over, p_under = s_rate, 1.0 - s_rate
        if abs(lv - base_line) < 1e-9 and base_is_real:
            odds, src, real = round(float(base_odds), 2), "Book (main line)", True
        elif round(lv, 2) in alt:
            a = alt[round(lv, 2)]
            odds, src, real = round(float(a["over_odds"]), 2), f"Alt: {a['book']}", True
        else:
            odds, src, real = round(max(1.01, 0.93 / max(0.02, p_over)), 2), "Estimated (no market)", False
        ev = pe.ev_pct(p_over, p_under, odds) if real else None
        rows.append({
            "Ladder Tier": label, "Target": f"{math.floor(lv) + 1}+ {stat_col} (Over {lv})", "Line": lv,
            "Odds": odds, "Odds Source": src, "Model Hit %": f"{p_over * 100:.1f}%",
            "Season Hit Rate": s_str, "Last 10 Hit Rate": l10_str, "Last 5 Hit Rate": l5_str,
            "EV % (Model)": f"{ev:+.1f}%" if ev is not None else "N/A (no real price)",
            "Fair Odds (Model)": prob_to_decimal_odds(p_over),
            "Season Rate Raw": s_rate, "L10 Rate Raw": l10_rate, "Model Prob Raw": p_over,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# PERSISTENCE, AUTO-GRADING & CLV
# ---------------------------------------------------------
def load_bet_log() -> pd.DataFrame:
    store.init()
    return store.load_bets()


def _outcome_vs_line(actual: float, line: float) -> str:
    return "Over" if actual > line else ("Under" if actual < line else "Push")


def autograde_pending() -> dict:
    """Grade logged props (calibration dataset) and pending bets from ESPN box scores."""
    from concurrent.futures import ThreadPoolExecutor
    store.init()
    today_et = datetime.now(ZoneInfo("America/New_York")).date()
    ev = store.pending_evals(today_et.strftime("%Y-%m-%d"))
    bets = store.load_bets()
    pend = bets[(bets["result"] == "Pending") & bets["player_id"].notna()] if not bets.empty else bets
    pids = list(dict.fromkeys(list(ev["player_id"].astype(str)) + (list(pend["player_id"].astype(str)) if not pend.empty else [])))
    logs_by: dict = {}

    def _get(pid):
        try:
            return pid, _fetch_player_gamelog_raw(pid)
        except Exception:
            return pid, pd.DataFrame()

    with ThreadPoolExecutor(8) as ex:
        for pid, lg in ex.map(_get, pids):
            logs_by[pid] = lg

    def _find(pid, opp, date_s, stat):
        lg = logs_by.get(str(pid))
        if lg is None or lg.empty or stat not in lg.columns:
            return None
        m = lg[(lg["OPP_ABBR"].astype(str).str.upper() == str(opp).upper()) & (lg["GAME_DATE"] == date_s)]
        return None if m.empty else float(m.iloc[0][stat])

    n_ev = n_bet = 0
    for _, r in ev.iterrows():
        act = _find(r["player_id"], r["opp"], r["date"], r["stat"])
        age = (today_et - pd.Timestamp(r["date"]).date()).days
        if act is not None:
            store.set_eval_result(r["date"], r["player_id"], r["stat"], act, _outcome_vs_line(act, float(r["line_first"]))); n_ev += 1
        elif age >= 2 and str(r["player_id"]) in logs_by and not logs_by[str(r["player_id"])].empty:
            store.set_eval_result(r["date"], r["player_id"], r["stat"], None, "DNP"); n_ev += 1
    for _, b in pend.iterrows():
        act = _find(b["player_id"], b["opp"], b["date"], b["market"])
        age = (today_et - pd.Timestamp(b["date"]).date()).days
        if act is not None:
            oc = _outcome_vs_line(act, float(b["line"]))
            res = "Push" if oc == "Push" else ("Win" if oc == b["side"] else "Loss")
            store.update_bet(b["id"], result=res, actual=act); n_bet += 1
        elif age >= 2 and not logs_by.get(str(b["player_id"]), pd.DataFrame()).empty:
            store.update_bet(b["id"], result="Void"); n_bet += 1
    return {"props": n_ev, "bets": n_bet}


def bet_close_prob_side(b: pd.Series, evals_df: pd.DataFrame):
    """Fair closing probability of the bet's side, re-expressed at the bet's line."""
    cv = pe.STAT_PRIOR_CV.get(b["market"], 0.45)
    bet_line = float(b["line"])
    p_over, c_line = None, bet_line
    co, cu = b.get("closing_over_odds"), b.get("closing_under_odds")
    if pd.notna(co) and pd.notna(cu) and co and cu:
        p_over = pe.devig_two_way(float(co), float(cu))[0]
        if pd.notna(b.get("closing_line")) and b.get("closing_line"):
            c_line = float(b["closing_line"])
    elif evals_df is not None and not evals_df.empty and pd.notna(b.get("player_id")):
        m = evals_df[(evals_df["date"] == b["date"]) & (evals_df["player_id"].astype(str) == str(b["player_id"])) & (evals_df["stat"] == b["market"])]
        if not m.empty and pd.notna(m.iloc[0]["p_market_last"]):
            p_over, c_line = float(m.iloc[0]["p_market_last"]), float(m.iloc[0]["line_last"] or bet_line)
    if p_over is None:
        return None
    p_over = pe.shift_prob(p_over, c_line, bet_line, cv)
    return p_over if b["side"] == "Over" else 1.0 - p_over


def inject_modern_dashboard_ui():
    """Applies a clean, high-contrast dark slate sports-analytics UI theme without altering functionality."""
    st.markdown(
        """
        <style>
        /* Main canvas & typography */
        .stApp {
            background: radial-gradient(circle at 12% 8%, #131c2e 0%, #0b0f19 52%, #080b12 100%);
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f1624 0%, #0a0e17 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        /* Hero banner */
        .hero-card {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.82) 0%, rgba(15, 23, 42, 0.92) 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 16px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #f8fafc 0%, #38bdf8 55%, #34d399 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 0 0.25rem 0;
        }
        .hero-sub {
            color: #94a3b8;
            font-size: 0.88rem;
            margin: 0;
        }
        .source-pill {
            display: inline-block;
            padding: 2px 9px;
            margin-right: 6px;
            margin-top: 6px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background: rgba(56, 189, 248, 0.12);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.28);
        }
        /* Metric cards */
        [data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 0.75rem 0.95rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
        }
        [data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
            font-size: 0.78rem !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        [data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-weight: 700 !important;
        }
        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: rgba(15, 23, 42, 0.65);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.14);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 8px 14px;
            font-weight: 600;
            color: #94a3b8;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, rgba(14, 165, 233, 0.22), rgba(16, 185, 129, 0.22)) !important;
            color: #f8fafc !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
        }
        /* Dataframes & expanders */
        [data-testid="stDataFrame"], [data-testid="stExpander"] {
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.16);
            overflow: hidden;
        }
        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid rgba(56, 189, 248, 0.35);
            transition: all 0.15s ease;
        }
        .stButton > button:hover {
            border-color: #38bdf8;
            transform: translateY(-1px);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_app():
    inject_modern_dashboard_ui()
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🏀 NBA Pre-Game Prop, Ladder & Parlay Command Center</div>
            <p class="hero-sub">Full-slate high-probability prop filter & pre-game matchup command center — surfaces only the top high-hit-rate straight picks per game.</p>
            <div>
                <span class="source-pill">ESPN Live Logs</span>
                <span class="source-pill">RotoWire Lineups & Injuries</span>
                <span class="source-pill">StatMuse Split Queries</span>
                <span class="source-pill">Odds API & CLV Tracker</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("Loading 2026–27 NBA standings and team stats from ESPN..."):
        try:
            teams_df = fetch_espn_teams_and_standings()
        except Exception as e:
            st.error(f"Could not load NBA standings from ESPN: {e}")
            return

    if teams_df.empty:
        st.error("No NBA teams returned from ESPN.")
        return

    team_names = teams_df["TEAM_NAME"].tolist()
    team_map = {r["TEAM_NAME"]: r for _, r in teams_df.iterrows()}

    def_idx = team_names.index("Atlanta Hawks") if "Atlanta Hawks" in team_names else 0
    bos_idx = team_names.index("Boston Celtics") if "Boston Celtics" in team_names else min(1, len(team_names) - 1)

    with st.sidebar:
        st.header("⚙️ Matchup Setup")
        if st.button("🔄 Refresh Live ESPN Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        away_name = st.selectbox("Away Team", team_names, index=def_idx)
        home_name = st.selectbox("Home Team", team_names, index=bos_idx)
        st.markdown("---")
        st.markdown("### 📡 Live Market Odds Feed")
        odds_api_key = st.text_input(
            "The-Odds-API Key (Optional)",
            value=os.environ.get("ODDS_API_KEY", ""),
            type="password",
            help="Fetches real-time sportsbook player prop main lines (e.g., 21.5 PTS Over/Under) and decimal odds.",
        )
        with st.expander("💰 Betting Engine Settings", expanded=False):
            BETTING_CFG["bankroll"] = st.number_input("Bankroll", min_value=0.0, value=float(BETTING_CFG["bankroll"]), step=50.0, key="cfg_bankroll")
            BETTING_CFG["model_weight"] = st.slider("Model weight vs market (%)", 0, 100, int(BETTING_CFG["model_weight"] * 100), 5, key="cfg_w",
                                                    help="Final mean = w × model + (1−w) × market-implied. Keep low (20–35) until the Calibration tab shows the model beats the market.") / 100.0
            BETTING_CFG["min_ev_pct"] = st.slider("Min EV to bet (%)", 0.0, 10.0, float(BETTING_CFG["min_ev_pct"]), 0.5, key="cfg_ev")
            BETTING_CFG["kelly_frac"] = st.slider("Kelly fraction", 0.05, 0.5, float(BETTING_CFG["kelly_frac"]), 0.05, key="cfg_kelly")
            BETTING_CFG["max_bet_pct"] = st.slider("Max stake (% of bankroll)", 0.25, 5.0, float(BETTING_CFG["max_bet_pct"]), 0.25, key="cfg_max")
            BETTING_CFG["regions"] = st.text_input("Odds API regions", value=BETTING_CFG["regions"], key="cfg_regions",
                                                   help="Each region × market costs API credits. e.g. us,eu or us,us2,eu,uk,au")
            my_books_txt = st.text_input("Books I can bet at (comma-separated, blank = all)", value=", ".join(BETTING_CFG["my_books"]), key="cfg_books")
            BETTING_CFG["my_books"] = [b.strip().lower() for b in my_books_txt.split(",") if b.strip()]
            BETTING_CFG["log_evals"] = st.checkbox("Log every evaluated market for calibration", value=BETTING_CFG["log_evals"], key="cfg_log")
            mkt_total_in = st.number_input("Game total override (0 = ESPN-derived)", min_value=0.0, max_value=300.0, value=0.0, step=0.5, key="cfg_total")
        BETTING_CFG["league_total"] = float(teams_df["PTS"].astype(float).mean() * 2.0)

    if away_name == home_name:
        st.warning("Select two different teams to analyze a matchup.")
        return

    away_row = team_map[away_name]
    home_row = team_map[home_name]
    game_ctx = compute_game_pace_total_context(away_row, home_row, market_total=(mkt_total_in or None))

    with st.spinner(f"Fetching real 2026–27 game logs for all players on {away_name} and {home_name}..."):
        away_players, away_logs_map = build_team_player_summary(away_row["TEAM_ID"], away_row["TEAM_ABBR"])
        home_players, home_logs_map = build_team_player_summary(home_row["TEAM_ID"], home_row["TEAM_ABBR"])

    all_logs_map = {**away_logs_map, **home_logs_map}

    rw_lineup_map, rw_out_list, rw_status_msg = fetch_rotowire_lineups_and_minutes(
        away_row["TEAM_ABBR"], home_row["TEAM_ABBR"]
    )
    rw_out_norm = {_norm_player_name(n) for n in rw_out_list}

    default_out_away = (
        away_players[
            (away_players["INJURY"].astype(str).str.upper() == "OUT")
            | (away_players["PLAYER_NAME"].apply(_norm_player_name).isin(rw_out_norm))
        ]["PLAYER_NAME"].tolist()
        if not away_players.empty and "INJURY" in away_players.columns
        else []
    )
    default_out_home = (
        home_players[
            (home_players["INJURY"].astype(str).str.upper() == "OUT")
            | (home_players["PLAYER_NAME"].apply(_norm_player_name).isin(rw_out_norm))
        ]["PLAYER_NAME"].tolist()
        if not home_players.empty and "INJURY" in home_players.columns
        else []
    )

    with st.sidebar:
        st.markdown("### 📉 Spread & Blowout Risk")
        home_spread = st.number_input(
            f"{home_row['TEAM_ABBR']} Home Point Spread",
            min_value=-35.0,
            max_value=35.0,
            value=-4.5,
            step=0.5,
            help="Negative means Home is favored (e.g., -13.5 triggers Q4 blowout bench risk for regulars).",
        )
        if abs(home_spread) >= 11.5:
            st.warning(f"🚨 Blowout alert ({home_spread:+.1f} spread): starters/regulars face Q4 bench risk.")

        st.markdown("### 🏥 Ruled OUT & Minutes Caps")
        out_away = st.multiselect(
            f"{away_name} OUT",
            away_players["PLAYER_NAME"].tolist() if not away_players.empty else [],
            default=default_out_away,
        )
        out_home = st.multiselect(
            f"{home_name} OUT",
            home_players["PLAYER_NAME"].tolist() if not home_players.empty else [],
            default=default_out_home,
        )

        st.markdown("---")
        st.markdown(f"### 🎟️ Active Parlay Slip ({len(st.session_state.parlay_legs)} Legs)")
        if st.session_state.parlay_legs:
            teams_in_slip = [leg["team"] for leg in st.session_state.parlay_legs]
            games_in_slip = [leg.get("game", "") for leg in st.session_state.parlay_legs]
            if len(games_in_slip) > len(set(games_in_slip)):
                st.warning("🚨 Correlated same-game legs! Parlays multiply vig—lean toward straight bets.")
            elif len(teams_in_slip) > len(set(teams_in_slip)):
                st.warning("⚠️ Same-team legs share shot/stat volume; verify correlation.")
            for i, leg in enumerate(st.session_state.parlay_legs):
                st.caption(f"{i + 1}. {leg['player']} {leg.get('side', 'Over')} {leg['line']} {leg['stat_col']} (@{float(leg.get('odds', 1.91)):.2f})")
            if st.button("🗑️ Clear Slip", use_container_width=True):
                st.session_state.parlay_legs = []
                st.rerun()
        else:
            st.caption("No legs added yet.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{away_row['TEAM_ABBR']} Record & PPG", f"{away_row['W']}-{away_row['L']} | {away_row['PTS']} PPG")
    k2.metric(f"{home_row['TEAM_ABBR']} Record & PPG", f"{home_row['W']}-{home_row['L']} | {home_row['PTS']} PPG")
    k3.metric("Game Total & Pace", f"{game_ctx['proj_total']} | #{game_ctx['avg_pace_rk']:.0f} Pace")
    k4.metric("Over Pace/Total Shift", f"{game_ctx['over_prob_adj'] * 100:+.1f}% ({game_ctx['over_mult']:.3f}x)")

    active_away = away_players[~away_players["PLAYER_NAME"].isin(out_away)].copy() if not away_players.empty else pd.DataFrame()
    active_home = home_players[~home_players["PLAYER_NAME"].isin(out_home)].copy() if not home_players.empty else pd.DataFrame()
    all_active_df = pd.concat([active_away, active_home], ignore_index=True)

    with st.sidebar:
        if not all_active_df.empty:
            with st.expander("⏱️ Set Player Minutes Cap (Return from Injury)", expanded=False):
                cap_p = st.selectbox("Player", all_active_df["PLAYER_NAME"].tolist(), key="cap_p_sel")
                cap_pid = all_active_df[all_active_df["PLAYER_NAME"] == cap_p].iloc[0]["PLAYER_ID"]
                cur_cap = float(st.session_state.minutes_caps_map.get(cap_pid, 0.0))
                new_cap = st.number_input("Max Minutes Cap (0 = None)", min_value=0.0, max_value=42.0, value=cur_cap, step=1.0, key="cap_val_inp")
                if st.button("Apply Minutes Cap", key="apply_cap_btn", use_container_width=True):
                    st.session_state.minutes_caps_map[cap_pid] = float(new_cap)
                    st.rerun()

    def eval_selected(p_row, stat, line, odds, opp_odds=None, side="Over", manual_real=False):
        """Evaluate one selected player with the same inputs as the boards (used by Ladder + Deep Dive tabs)."""
        pos_m = build_league_position_allowed_matrix(teams_df)
        is_away_s = p_row["TEAM_ABBR"] == away_row["TEAM_ABBR"]
        opp_row_s = home_row if is_away_s else away_row
        own_df = away_players if is_away_s else home_players
        outs = out_away if is_away_s else out_home
        pb, rb, ab, mb, _ = compute_vacancy_boosts(own_df, outs)
        pid_s = p_row["PLAYER_ID"]
        rw_s = rw_lineup_map.get(_norm_player_name(p_row["PLAYER_NAME"]), {})
        lm, _ = fetch_live_market_player_props(away_name, home_name, away_row["TEAM_ABBR"], home_row["TEAM_ABBR"], odds_api_key=odds_api_key)
        live_s = lm.get((_norm_player_name(p_row["PLAYER_NAME"]), stat))
        offers_s = None
        if live_s and abs(float(live_s["line"]) - float(line)) < 1e-9:
            offers_s = live_s.get("offers")
        elif manual_real:
            offers_s = [{"book": "Manual", "line": float(line), "over_odds": float(odds) if side == "Over" else opp_odds,
                         "under_odds": float(odds) if side == "Under" else opp_odds, "assumed": False}]
        return evaluate_player_line_likelihood(
            p_row, all_logs_map.get(pid_s, pd.DataFrame()), stat, float(line), float(odds), opp_row_s, pos_m, game_ctx,
            pb.get(pid_s, 0.0), rb.get(pid_s, 0.0), ab.get(pid_s, 0.0), mb.get(pid_s, 0.0), side=side,
            is_home_game=(not is_away_s), team_spread=(-float(home_spread) if is_away_s else float(home_spread)),
            minutes_cap=float(st.session_state.minutes_caps_map.get(pid_s, 0.0)),
            rotowire_proj_min=rw_s.get("rw_proj_min"), rotowire_role_tag=rw_s.get("status", ""),
            out_teammates=outs, opp_odds=opp_odds, offers=offers_s,
            teammate_logs=collect_out_logs(own_df, outs, all_logs_map),
        )

    tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔥 Best Picks Per Game (Full Slate)",
        "🎯 Single-Game Matchup Board",
        "🛡️ Defense / Offense Board",
        "🪜 Ladder & Parlay Builder",
        "👤 Per-Person Deep Dive",
        "📈 Bet Tracker & Calibration",
    ])

    with tab0:
        st.subheader("🔥 Today's NBA Slate — Highest-Probability Straight Picks Per Game")
        st.caption(
            "Scans every game on today's NBA slate across PTS, REB, AST, PRA, PR, PA, RA, and 3PM, "
            "filtering out low-minute (<24 MIN), blowout-risk, and negative-EV plays to surface only the top high-confidence straight picks per game."
        )

        sc_c1, sc_c2, sc_c3, sc_c4 = st.columns([1.4, 1.4, 1.4, 1.8])
        with sc_c1:
            slate_picks_per_game = st.slider("Max Top Picks Per Game", min_value=1, max_value=5, value=3, step=1, key="slate_ppg")
        with sc_c2:
            slate_min_ev = st.slider("Min EV (%)", min_value=0.0, max_value=15.0, value=float(BETTING_CFG["min_ev_pct"]), step=0.5, key="slate_min_ev")
        with sc_c3:
            slate_min_mins = st.slider("Min Proj Minutes", min_value=18, max_value=32, value=24, step=1, key="slate_min_mins")
        with sc_c4:
            slate_markets_sel = st.multiselect(
                "Markets to Scan",
                list(PROP_STAT_MAP.values()),
                default=["PTS", "REB", "AST", "PRA", "PR", "PA", "RA", "FG3M"],
                key="slate_mkts_sel",
            )

        target_slate_dt, now_ph = get_target_slate_date_ph()
        slate_code = target_slate_dt.strftime("%Y%m%d")
        st.caption(
            f"PH Slate Cutoff: **11:00 PM PHT** (currently **{now_ph.strftime('%I:%M %p PHT')}** · querying US slate date **{target_slate_dt.strftime('%b %d, %Y')}**)"
        )
        todays_games = fetch_todays_nba_scoreboard(slate_code)
        if not todays_games:
            st.info("No active NBA slate returned from ESPN right now. Use **🎯 Single-Game Matchup Board** to analyze any custom matchup.")
        else:
            with st.spinner("Scanning all games on today's NBA slate for highest-edge straight props..."):
                pos_matrix_slate = build_league_position_allowed_matrix(teams_df)
                team_by_abbr = {str(r["TEAM_ABBR"]).upper(): r for _, r in teams_df.iterrows()}

                for g_idx, g_info in enumerate(todays_games):
                    a_abbr = g_info["away_abbr"].upper()
                    h_abbr = g_info["home_abbr"].upper()
                    a_trow = team_by_abbr.get(a_abbr)
                    h_trow = team_by_abbr.get(h_abbr)
                    if a_trow is None or h_trow is None:
                        continue

                    g_ctx = compute_game_pace_total_context(a_trow, h_trow, market_total=(g_info.get("total") or None))
                    g_spread = float(g_info.get("home_spread", 0.0))

                    a_sum, a_logs = build_team_player_summary(str(a_trow["TEAM_ID"]), a_abbr)
                    h_sum, h_logs = build_team_player_summary(str(h_trow["TEAM_ID"]), h_abbr)
                    g_logs_map = {**a_logs, **h_logs}

                    rw_g_map, rw_g_out, _ = fetch_rotowire_lineups_and_minutes(a_abbr, h_abbr)
                    rw_g_out_norm = {_norm_player_name(n) for n in rw_g_out}

                    g_out_a = (
                        a_sum[
                            (a_sum["INJURY"].astype(str).str.upper() == "OUT")
                            | (a_sum["PLAYER_NAME"].apply(_norm_player_name).isin(rw_g_out_norm))
                        ]["PLAYER_NAME"].tolist()
                        if not a_sum.empty
                        else []
                    )
                    g_out_h = (
                        h_sum[
                            (h_sum["INJURY"].astype(str).str.upper() == "OUT")
                            | (h_sum["PLAYER_NAME"].apply(_norm_player_name).isin(rw_g_out_norm))
                        ]["PLAYER_NAME"].tolist()
                        if not h_sum.empty
                        else []
                    )

                    a_act = a_sum[~a_sum["PLAYER_NAME"].isin(g_out_a)].copy() if not a_sum.empty else pd.DataFrame()
                    h_act = h_sum[~h_sum["PLAYER_NAME"].isin(g_out_h)].copy() if not h_sum.empty else pd.DataFrame()

                    ap_b, ar_b, aa_b, am_b, _ = compute_vacancy_boosts(a_sum, g_out_a)
                    hp_b, hr_b, ha_b, hm_b, _ = compute_vacancy_boosts(h_sum, g_out_h)

                    mkt_g_map, _ = fetch_live_market_player_props(
                        g_info["away_name"], g_info["home_name"], a_abbr, h_abbr, odds_api_key=odds_api_key
                    )

                    game_candidates = []
                    game_eval_rows = []
                    batches_g = [
                        (a_act, h_trow, ap_b, ar_b, aa_b, am_b, False, -g_spread, g_out_a),
                        (h_act, a_trow, hp_b, hr_b, ha_b, hm_b, True, g_spread, g_out_h),
                    ]
                    for r_df, opp_r, pb, rb, ab, mb, is_h, t_sp, out_tm in batches_g:
                        for _, pr in r_df.iterrows():
                            pid = pr["PLAYER_ID"]
                            plogs = g_logs_map.get(pid, pd.DataFrame())
                            if plogs.empty or len(plogs) < 5:
                                continue
                            rw_info = rw_g_map.get(_norm_player_name(pr["PLAYER_NAME"]), {})
                            for m_code in (slate_markets_sel or ["PTS", "REB", "AST", "PRA"]):
                                live_e = mkt_g_map.get((_norm_player_name(pr["PLAYER_NAME"]), m_code))
                                if not live_e:
                                    continue  # no real market line -> nothing to bet against
                                line_v = float(live_e["line"])
                                if line_v <= 0.5 and m_code in ("PTS", "PRA", "PR", "PA"):
                                    continue
                                own_df_g = a_sum if not is_h else h_sum
                                tm_logs_g = collect_out_logs(own_df_g, out_tm, g_logs_map)
                                for side_opt in ("Over", "Under"):
                                    odds_v = float(live_e["over_odds"] if side_opt == "Over" else live_e["under_odds"])
                                    opp_v = float(live_e["under_odds"] if side_opt == "Over" else live_e["over_odds"])
                                    ev_d = evaluate_player_line_likelihood(
                                        pr,
                                        plogs,
                                        m_code,
                                        line_v,
                                        odds_v,
                                        opp_r,
                                        pos_matrix_slate,
                                        g_ctx,
                                        pb.get(pid, 0.0),
                                        rb.get(pid, 0.0),
                                        ab.get(pid, 0.0),
                                        mb.get(pid, 0.0),
                                        side=side_opt,
                                        is_home_game=is_h,
                                        team_spread=t_sp,
                                        rotowire_proj_min=rw_info.get("rw_proj_min"),
                                        rotowire_role_tag=rw_info.get("status", ""),
                                        out_teammates=out_tm,
                                        opp_odds=opp_v,
                                        offers=live_e.get("offers"),
                                        teammate_logs=tm_logs_g,
                                        game_date=target_slate_dt,
                                    )
                                    if side_opt == "Over" and BETTING_CFG["log_evals"]:
                                        rec = make_eval_record(target_slate_dt, f"{a_abbr}@{h_abbr}", pr, opp_r["TEAM_ABBR"], m_code, ev_d)
                                        if rec:
                                            game_eval_rows.append(rec)
                                    if (
                                        ev_d["proj_min"] >= float(slate_min_mins)
                                        and ev_d["has_real_odds"]
                                        and ev_d["ev_pct"] >= float(slate_min_ev)
                                        and not (ev_d.get("blowout_risk") and side_opt == "Over")
                                    ):
                                        game_candidates.append((pr, opp_r, m_code, side_opt, ev_d))

                    if game_eval_rows and BETTING_CFG["log_evals"]:
                        store.upsert_evals(game_eval_rows)
                    # Keep at most 1 best market per player in this game to avoid redundant picks
                    game_candidates.sort(key=lambda x: (x[4]["ev_pct"], x[4]["likelihood_pct"]), reverse=True)
                    dedup_picks = []
                    seen_players = set()
                    for item in game_candidates:
                        p_nm = item[0]["PLAYER_NAME"]
                        if p_nm in seen_players:
                            continue
                        seen_players.add(p_nm)
                        dedup_picks.append(item)
                        if len(dedup_picks) >= slate_picks_per_game:
                            break

                    st.markdown(
                        f"### 🏀 {g_info['away_name']} (`{a_abbr}`) @ {g_info['home_name']} (`{h_abbr}`) "
                        f"— `{g_info['status']}` • Proj Total: **{g_ctx['proj_total']}** • Spread: `{h_abbr} {g_spread:+.1f}`"
                    )
                    if dedup_picks:
                        g_table = pd.DataFrame([
                            {
                                "Player": f"{pr['PLAYER_NAME']} ({pr['TEAM_ABBR']})",
                                "Prop Pick": f"{side_o} {d['line_used']} {m_c}",
                                "Book": d["best_book"],
                                "Odds": f"{d['odds_used']:.2f}",
                                "Hit %": f"{d['likelihood_pct']:.1f}% ({d['grade']})",
                                "Model | Mkt": f"{d['p_model_pct']:.0f}% | {d['p_market_pct']:.0f}%",
                                "Stake": f"{d['kelly_pct']:.2f}% (${d['stake']:,.0f})",
                                "EV %": f"{d['ev_pct']:+.1f}%",
                                "Proj | Avg | L5": f"{d['proj_val']} | {d['season_avg']} | {d['l5_avg']}",
                                "Season HR": d["season_hr_str"],
                                "L10 HR": d["l10_hr_str"],
                                "Why It Hits": d["one_line_reason"],
                            }
                            for pr, _, m_c, side_o, d in dedup_picks
                        ])
                        st.dataframe(g_table, use_container_width=True, hide_index=True)
                    else:
                        st.warning(
                            f"No props with a real sportsbook price cleared {slate_min_ev:.1f}%+ EV & {slate_min_mins}+ min for {a_abbr} @ {h_abbr} — PASS (add an Odds API key if no lines are loading)."
                        )

    with tab1:
        with st.spinner("Computing league-wide positional points/rebounds/assists/3PM given up from ESPN..."):
            pos_matrix_df = build_league_position_allowed_matrix(teams_df)

        # Controls row: quick market filter (instant without re-fetching), line/odds mode, min minutes, confidence slider
        c1, c2, c3, c4, c5 = st.columns([1.8, 1.5, 1.5, 1.5, 1.7])
        with c1:
            board_market_label = st.selectbox("Prop Market", list(PROP_STAT_MAP.keys()), key="board_mkt")
        with c2:
            board_side = st.selectbox("Side", ["Over", "Under"], key="board_side")
        with c3:
            line_source_mode = st.selectbox(
                "Line & Odds Source",
                ["Live Market + Custom Override", "Auto Model Line (analysis only - not bettable)"],
                key="line_src_mode",
            )
        with c4:
            min_proj_mins = st.slider("Min Proj Minutes", min_value=0, max_value=36, value=20, step=1, key="min_mins_slider")
        with c5:
            min_conf_pct = st.slider("Min Confidence (%)", min_value=0, max_value=85, value=50, step=1, key="min_conf_slider")

        board_stat = PROP_STAT_MAP[board_market_label]

        # Optional compact real sportsbook line/odds editor for selected player
        if line_source_mode.startswith("Live Market") and not all_active_df.empty:
            with st.expander("📝 Enter Real Sportsbook Line & Odds for Any Player", expanded=False):
                e1, e2, e3, e4, e5 = st.columns([2.0, 1.1, 1.1, 1.1, 1.1])
                with e1:
                    edit_p_name = st.selectbox("Player", all_active_df["PLAYER_NAME"].tolist(), key="line_edit_p")
                ep_row = all_active_df[all_active_df["PLAYER_NAME"] == edit_p_name].iloc[0]
                ep_logs = all_logs_map.get(ep_row["PLAYER_ID"], pd.DataFrame())
                def_line_val = float(smart_player_line(ep_logs, board_stat))
                cache_key = f"{ep_row['PLAYER_ID']}_{board_stat}"
                saved_entry = st.session_state.book_lines_map.get(cache_key, {"line": def_line_val, "odds": 1.91, "closing_line": None})
                with e2:
                    ed_line = st.number_input("Book Line", min_value=0.5, max_value=75.0, value=float(saved_entry["line"]), step=0.5, key="ed_line_inp")
                with e3:
                    ed_over = st.number_input("Over Odds", min_value=1.01, max_value=50.0, value=float(saved_entry.get("over_odds") or saved_entry.get("odds") or 1.91), step=0.01, format="%.2f", key="ed_over_inp")
                with e4:
                    ed_under = st.number_input("Under Odds (0=unknown)", min_value=0.0, max_value=50.0, value=float(saved_entry.get("under_odds") or 0.0), step=0.01, format="%.2f", key="ed_under_inp")
                with e5:
                    ed_close = st.number_input("Closing Line (Opt)", min_value=0.0, max_value=75.0, value=float(saved_entry.get("closing_line") or 0.0), step=0.5, key="ed_close_inp")
                if st.button("💾 Save Line & Odds", key="save_book_line_btn"):
                    st.session_state.book_lines_map[cache_key] = {
                        "line": float(ed_line),
                        "odds": round(float(ed_over), 2),
                        "over_odds": round(float(ed_over), 2),
                        "under_odds": round(float(ed_under), 2) if ed_under > 1.0 else None,
                        "closing_line": float(ed_close) if ed_close > 0 else None,
                    }
                    st.success(f"Saved {edit_p_name} {board_stat}: Line {ed_line} | Over {float(ed_over):.2f} | Under {float(ed_under):.2f}")

        away_pts_b, away_reb_b, away_ast_b, away_min_b, _ = compute_vacancy_boosts(away_players, out_away)
        home_pts_b, home_reb_b, home_ast_b, home_min_b, _ = compute_vacancy_boosts(home_players, out_home)

        eval_batches = [
            (active_away, home_row, away_pts_b, away_reb_b, away_ast_b, away_min_b, False, -float(home_spread)),
            (active_home, away_row, home_pts_b, home_reb_b, home_ast_b, home_min_b, True, float(home_spread)),
        ]

        live_market_map, live_market_status = fetch_live_market_player_props(
            away_name,
            home_name,
            away_row["TEAM_ABBR"],
            home_row["TEAM_ABBR"],
            odds_api_key=odds_api_key,
        )
        st.caption(f"{rw_status_msg} • {live_market_status}")

        # Build recent opposing player logs by position against Home & Away defenses from current matchup rosters
        def get_recent_opp_pos_hits(def_abbr: str, opp_roster: pd.DataFrame, pos_grp: str, stat_c: str) -> list[str]:
            hits_txt = []
            for _, op_r in opp_roster.iterrows():
                if pos_bucket(op_r["POSITION"]) != pos_grp:
                    continue
                op_logs = all_logs_map.get(op_r["PLAYER_ID"], pd.DataFrame())
                if op_logs.empty or stat_c not in op_logs.columns:
                    continue
                vs_def = op_logs[op_logs["OPP_ABBR"].astype(str).str.upper() == def_abbr.upper()]
                for _, vr in vs_def.head(2).iterrows():
                    hits_txt.append(f"{op_r['PLAYER_NAME']} — **{int(vr[stat_c])} {stat_c}** ({vr['GAME_DATE']})")
            return hits_txt

        all_evaluated = []
        for roster_df, opp_def_row, pts_b, reb_b, ast_b, min_b, is_home_flag, t_spread in eval_batches:
            team_out_list = out_home if is_home_flag else out_away
            opp_roster_ref = away_players if is_home_flag else home_players
            for _, p_row in roster_df.iterrows():
                pid = p_row["PLAYER_ID"]
                p_logs = all_logs_map.get(pid, pd.DataFrame())
                auto_l = smart_player_line(p_logs, board_stat)
                saved = st.session_state.book_lines_map.get(f"{pid}_{board_stat}")
                live_entry = live_market_map.get((_norm_player_name(p_row["PLAYER_NAME"]), board_stat))
                offers_p, opp_odds_p = None, None

                if line_source_mode.startswith("Live Market") and saved:
                    p_line = float(saved["line"])
                    ov_s = float(saved.get("over_odds") or saved.get("odds") or 0.0)
                    un_s = float(saved.get("under_odds") or 0.0)
                    p_odds = (ov_s if board_side == "Over" else un_s) or ov_s or 1.91
                    opp_odds_p = (un_s if board_side == "Over" else ov_s) or None
                    offers_p = [{"book": "Manual", "line": p_line, "over_odds": ov_s or None, "under_odds": un_s or None, "assumed": False}]
                elif line_source_mode.startswith("Live Market") and live_entry:
                    p_line = float(live_entry["line"])
                    p_odds = float(live_entry["over_odds"] if board_side == "Over" else live_entry["under_odds"])
                    opp_odds_p = float(live_entry["under_odds"] if board_side == "Over" else live_entry["over_odds"])
                    offers_p = live_entry.get("offers")
                else:
                    p_line = auto_l  # analysis-only: line derived from the player's own history, NOT bettable
                    p_odds = 1.91

                rw_p_info = rw_lineup_map.get(_norm_player_name(p_row["PLAYER_NAME"]), {})
                recent_opp_hits = get_recent_opp_pos_hits(
                    opp_def_row["TEAM_ABBR"], opp_roster_ref, pos_bucket(p_row["POSITION"]), board_stat
                )
                own_players_df = home_players if is_home_flag else away_players
                res = evaluate_player_line_likelihood(
                    p_row,
                    p_logs,
                    board_stat,
                    p_line,
                    p_odds,
                    opp_def_row,
                    pos_matrix_df,
                    game_ctx,
                    pts_b.get(pid, 0.0),
                    reb_b.get(pid, 0.0),
                    ast_b.get(pid, 0.0),
                    min_b.get(pid, 0.0),
                    side=board_side,
                    is_home_game=is_home_flag,
                    team_spread=t_spread,
                    minutes_cap=float(st.session_state.minutes_caps_map.get(pid, 0.0)),
                    rotowire_proj_min=rw_p_info.get("rw_proj_min"),
                    rotowire_role_tag=rw_p_info.get("status", ""),
                    out_teammates=team_out_list,
                    opp_recent_pos_hits=recent_opp_hits,
                    opp_odds=opp_odds_p,
                    offers=offers_p,
                    teammate_logs=collect_out_logs(own_players_df, team_out_list, all_logs_map),
                )
                all_evaluated.append((p_row, opp_def_row, res))

        if BETTING_CFG["log_evals"]:
            _slate_d, _ = get_target_slate_date_ph()
            _recs = [make_eval_record(_slate_d, f"{away_row['TEAM_ABBR']}@{home_row['TEAM_ABBR']}", pr_, odr_["TEAM_ABBR"], board_stat, d_)
                     for pr_, odr_, d_ in all_evaluated]
            store.upsert_evals([r_ for r_ in _recs if r_])


        # Apply minimum minutes & confidence slider filters
        filtered_eval = [
            (pr, odr, d)
            for (pr, odr, d) in all_evaluated
            if d["proj_min"] >= float(min_proj_mins) and d["likelihood_pct"] >= float(min_conf_pct)
        ]

        # ---------------- TOP 5 PICKS PANEL ----------------
        st.subheader("🏆 Top 5 Picks (Sorted by Hit Likelihood & Edge)")
        favorable_pool = [
            item for item in (filtered_eval if filtered_eval else all_evaluated)
            if "FADE" not in item[2]["verdict"] and item[2]["ev_pct"] > 0
        ]
        top5_candidates = sorted(
            favorable_pool,
            key=lambda item: (item[2]["ev_pct"], item[2]["likelihood_pct"]),
            reverse=True,
        )[:5]

        if top5_candidates:
            top5_df = pd.DataFrame([
                {
                    "Player": f"{pr['PLAYER_NAME']} ({pr['TEAM_ABBR']})" + (" ⚠️<20m" if d["low_min_flag"] else ""),
                    "Side": board_side,
                    "Line": d["line_used"],
                    "Odds": f"{d['odds_used']:.2f}",
                    "Hit %": f"{d['likelihood_pct']:.1f}% ({d['grade']})",
                    "Edge": f"{d['edge_pct']:+.1f}%",
                    "Book": d["best_book"],
                    "Model | Mkt": f"{d['p_model_pct']:.0f}% | {d['p_market_pct']:.0f}%",
                    "Stake": f"{d['kelly_pct']:.2f}% (${d['stake']:,.0f})",
                    "EV": f"{d['ev_pct']:+.1f}%",
                    "Reason": d["one_line_reason"],
                }
                for pr, _, d in top5_candidates
            ])
            st.dataframe(top5_df, use_container_width=True, hide_index=True)
        else:
            st.info("No players match the current minimum minutes and confidence filters.")

        # Balanced Side-by-Side Away vs Home Best Matchup Edges
        pool_both = filtered_eval if filtered_eval else all_evaluated
        away_best = sorted(
            [x for x in pool_both if x[0]["TEAM_ABBR"] == away_row["TEAM_ABBR"]],
            key=lambda item: (item[2]["ev_pct"], item[2]["likelihood_pct"]),
            reverse=True,
        )[:3]
        home_best = sorted(
            [x for x in pool_both if x[0]["TEAM_ABBR"] == home_row["TEAM_ABBR"]],
            key=lambda item: (item[2]["ev_pct"], item[2]["likelihood_pct"]),
            reverse=True,
        )[:3]
        if away_best or home_best:
            st.markdown("#### ⚖️ Best Matchup Edges by Team (Away vs Home)")
            sc_away, sc_home = st.columns(2)
            with sc_away:
                st.caption(f"✈️ **{away_name} (`{away_row['TEAM_ABBR']}`)** vs `{home_row['TEAM_ABBR']}` Defense")
                if away_best:
                    st.dataframe(
                        pd.DataFrame([
                            {
                                "Player": pr["PLAYER_NAME"],
                                "Line": f"{board_side} {d['line_used']}",
                                "Hit %": f"{d['likelihood_pct']:.1f}% ({d['grade']})",
                                "EV": f"{d['ev_pct']:+.1f}%",
                                "Matchup": f"#{d['pos_soft_rk']} soft vs {pos_bucket(pr['POSITION'])}",
                            }
                            for pr, _, d in away_best
                        ]),
                        use_container_width=True,
                        hide_index=True,
                    )
            with sc_home:
                st.caption(f"🏠 **{home_name} (`{home_row['TEAM_ABBR']}`)** vs `{away_row['TEAM_ABBR']}` Defense")
                if home_best:
                    st.dataframe(
                        pd.DataFrame([
                            {
                                "Player": pr["PLAYER_NAME"],
                                "Line": f"{board_side} {d['line_used']}",
                                "Hit %": f"{d['likelihood_pct']:.1f}% ({d['grade']})",
                                "EV": f"{d['ev_pct']:+.1f}%",
                                "Matchup": f"#{d['pos_soft_rk']} soft vs {pos_bucket(pr['POSITION'])}",
                            }
                            for pr, _, d in home_best
                        ]),
                        use_container_width=True,
                        hide_index=True,
                    )

        # ---------------- MAIN BOARD (VERDICT FIRST) ----------------
        st.markdown("---")
        b_hdr1, b_hdr2 = st.columns([2.5, 1.5])
        with b_hdr1:
            st.subheader(f"📊 Active Props Board — {board_side} {board_stat}")
        with b_hdr2:
            hide_blowout_risk = st.checkbox("Hide Blowout-Risk Regulars (Spread ≥11.5)", value=False, key="hide_blowout_cb")

        board_rows = []
        for pr, odr, d in sorted(filtered_eval, key=lambda x: x[2]["likelihood_pct"], reverse=True):
            if hide_blowout_risk and d.get("blowout_risk") and d["proj_min"] >= 22.0:
                continue
            flags = []
            if d["low_min_flag"]:
                flags.append("⚠️<20m")
            if d.get("blowout_risk"):
                flags.append("🚨Blowout")
            if d.get("is_b2b"):
                flags.append("🔋B2B")
            venue_lbl = "H" if pr["TEAM_ABBR"] == home_row["TEAM_ABBR"] else "A"
            board_rows.append({
                "Verdict": d["verdict"],
                "Player": pr["PLAYER_NAME"],
                "Team": f"{pr['TEAM_ABBR']} vs {odr['TEAM_ABBR']}",
                "Pos": f"{pr['POSITION']} ({pos_bucket(pr['POSITION'])})",
                "Proj Min": f"{d['proj_min']:.1f}",
                "Flags": " ".join(flags) if flags else "OK",
                "Side": board_side,
                "Line": d["line_used"],
                "Odds": f"{d['odds_used']:.2f}",
                "Hit %": d["likelihood_pct"],
                "Model %": d["p_model_pct"],
                "Mkt %": d["p_market_pct"],
                "Book": d["best_book"],
                "Stake $": d["stake"],
                "EV %": f"{d['ev_pct']:+.1f}%",
                "Grade": d["grade"],
                "Avg | Med | Proj": f"{d['season_avg']} | {d['median_val']} | {d['proj_val']}",
                "Floor–Ceil (P25–75)": f"{d['floor_p25']}–{d['ceil_p75']}",
                "L5 Δ | Split": f"{d['l5_delta']:+.1f} | {venue_lbl}:{d['split_avg']}",
                "Pos vs Lg": f"#{d['pos_soft_rk']} ({d['pos_rel_pct']:+.0f}%)",
                "Season HR": d["season_hr_str"],
                "L10 HR": d["l10_hr_str"],
            })

        if board_rows:
            board_df = pd.DataFrame(board_rows)
            st.dataframe(
                board_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Hit %": st.column_config.ProgressColumn(
                        "Hit %", min_value=0, max_value=100, format="%.1f%%"
                    )
                },
            )
        else:
            st.warning("No active players pass your current filters. Lower Min Proj Minutes or Min Confidence (%) to view more.")

        # ---------------- SINGLE-PLAYER OVER / UNDER REASONING SELECTOR ----------------
        eval_lookup = {pr["PLAYER_NAME"]: (pr, odr, d) for pr, odr, d in (filtered_eval if filtered_eval else all_evaluated)}
        if eval_lookup:
            st.markdown("#### 🔍 Player Over / Under Reasoning")
            sel_reason_player = st.selectbox(
                "Select a player from the board to read full Over & Under reasoning:",
                list(eval_lookup.keys()),
                key="board_reason_player_sel",
            )
            r_pr, r_odr, r_d = eval_lookup[sel_reason_player]
            st.caption(
                f"**{r_pr['PLAYER_NAME']}** (`{r_pr['TEAM_ABBR']}` vs `{r_odr['TEAM_ABBR']}`) • Verdict: **{r_d['verdict']}** • Line: **{r_d['line_used']} {board_stat}** @ `{r_d['odds_used']:.2f}` • Hit %: **{r_d['likelihood_pct']:.1f}% ({r_d['grade']})** • EV: **{r_d['ev_pct']:+.1f}%**"
            )
            st.success(r_d["supporting_analysis"])
            if r_d.get("card_stats", {}).get("split_table"):
                st.dataframe(pd.DataFrame(r_d["card_stats"]["split_table"]), use_container_width=True, hide_index=True)
            rc1, rc2 = st.columns(2)
            with rc1:
                st.info(f"**Why Bet Over ({board_stat} {r_d['line_used']}):**\n\n{r_d['over_desc']}")
            with rc2:
                st.warning(f"**Why Bet Under ({board_stat} {r_d['line_used']}):**\n\n{r_d['under_desc']}")
            sm_info = fetch_statmuse_player_snapshot(r_pr["PLAYER_NAME"], r_odr["TEAM_ABBR"], board_stat)
            if sm_info.get("summary"):
                st.caption(f"📊 **StatMuse Snapshot:** {sm_info['summary']}")
            st.markdown(
                f"🔗 **Verify on StatMuse & RotoWire:** [StatMuse Season Stats]({sm_info['season_url']}) • "
                f"[StatMuse {board_stat} Gamelog]({sm_info['gamelog_url']}) • "
                f"[StatMuse vs {r_odr['TEAM_ABBR']}]({sm_info['vs_opp_url']}) • "
                f"[RotoWire NBA Lineups](https://www.rotowire.com/basketball/nba-lineups.php)"
            )

        # ---------------- COLLAPSIBLE WEAKNESSES & BEST POSITION BY STAT ----------------
        st.markdown("---")
        show_weaknesses = st.toggle("🚨 Show Team Weaknesses & Best Position by Stat (Collapsed by default)", value=False, key="toggle_weaknesses")
        if show_weaknesses:
            wk1, wk2 = st.columns(2)
            with wk1:
                h_tags, h_weaknesses = infer_team_tendencies_from_stats(home_row, pos_matrix_df)
                st.markdown(f"#### 🛡️ {home_name} (`{home_row['TEAM_ABBR']}`) Weaknesses")
                st.caption(f"Tags: {', '.join(h_tags) if h_tags else 'Balanced / Tough ESPN Profile'}")
                for w_txt in h_weaknesses:
                    st.markdown(f"* {w_txt}")
                st.markdown(f"**🎯 Best Position vs `{home_row['TEAM_ABBR']}` (For {away_row['TEAM_ABBR']}):**")
                st.dataframe(best_position_by_stat_against_opp(home_row, pos_matrix_df), use_container_width=True, hide_index=True)

            with wk2:
                a_tags, a_weaknesses = infer_team_tendencies_from_stats(away_row, pos_matrix_df)
                st.markdown(f"#### 🛡️ {away_name} (`{away_row['TEAM_ABBR']}`) Weaknesses")
                st.caption(f"Tags: {', '.join(a_tags) if a_tags else 'Balanced / Tough ESPN Profile'}")
                for w_txt in a_weaknesses:
                    st.markdown(f"* {w_txt}")
                st.markdown(f"**🎯 Best Position vs `{away_row['TEAM_ABBR']}` (For {home_row['TEAM_ABBR']}):**")
                st.dataframe(best_position_by_stat_against_opp(away_row, pos_matrix_df), use_container_width=True, hide_index=True)

    with tab2:
        with st.spinner("Computing league-wide positional points/rebounds/assists given up from ESPN..."):
            pos_matrix_df = build_league_position_allowed_matrix(teams_df)

        st.subheader("🛡️ Defense & Offense Rankings")
        board_metric = st.radio(
            "Select Team Board",
            [
                "Defense: Worst-to-Best (Most Points Allowed First)",
                "Defense: Best-to-Worst (Fewest Points Allowed First)",
                "Offense: Highest-to-Lowest Scoring (Most PPG First)",
            ],
            horizontal=True,
        )

        if board_metric.startswith("Defense: Worst"):
            t_board = teams_df.sort_values("OPP_PTS", ascending=False).reset_index(drop=True)
        elif board_metric.startswith("Defense: Best"):
            t_board = teams_df.sort_values("OPP_PTS", ascending=True).reset_index(drop=True)
        else:
            t_board = teams_df.sort_values("PTS", ascending=False).reset_index(drop=True)

        t_board.insert(0, "Rank #", [f"#{i + 1}" for i in range(len(t_board))])
        t_board["Auto ESPN Tendencies"] = t_board.apply(
            lambda r: ", ".join(infer_team_tendencies_from_stats(r, pos_matrix_df)[0]) or "Balanced",
            axis=1,
        )
        st.dataframe(
            t_board[[
                "Rank #",
                "TEAM_NAME",
                "TEAM_ABBR",
                "W",
                "L",
                "PTS",
                "OPP_PTS",
                "DEF_SOFTNESS_RK",
                "DEF_TOUGHNESS_RK",
                "Auto ESPN Tendencies",
            ]],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        st.subheader("🎯 Points / Rebounds / Assists / 3PM Given Up by Position (G / F / C)")
        c_sel1, c_sel2, c_sel3 = st.columns(3)
        with c_sel1:
            pos_filter = st.selectbox("Position Bucket", ["G (Guards)", "F (Forwards)", "C (Centers)"])
        with c_sel2:
            stat_alwd_choice = st.selectbox(
                "Stat Given Up",
                [
                    "Points (PTS_ALWD)",
                    "Rebounds (REB_ALWD)",
                    "Assists (AST_ALWD)",
                    "3-Pointers (3PM_ALWD)",
                    "PRA (PRA_ALWD)",
                    "PR (PR_ALWD)",
                    "PA (PA_ALWD)",
                    "RA (RA_ALWD)",
                ],
            )
        with c_sel3:
            rank_order = st.selectbox("Order", ["Most Given Up First (#30 Softest → #1)", "Least Given Up First (#1 Toughest → #30)"])

        pg_code = pos_filter.split(" ")[0]
        col_code = stat_alwd_choice.split("(")[1].replace(")", "")
        rk_col_soft = f"{col_code}_SOFT_RK"
        rk_col_tough = f"{col_code}_TOUGH_RK"

        if not pos_matrix_df.empty:
            pm_view = pos_matrix_df[pos_matrix_df["POS_GROUP"] == pg_code].copy()
            pm_view = pm_view.sort_values(col_code, ascending=rank_order.startswith("Least")).reset_index(drop=True)
            pm_view.insert(0, "Order #", [f"#{i + 1}" for i in range(len(pm_view))])
            st.dataframe(
                pm_view[[
                    "Order #",
                    "TEAM_NAME",
                    "TEAM_ABBR",
                    "DEF_GP",
                    "PTS_ALWD",
                    "REB_ALWD",
                    "AST_ALWD",
                    "3PM_ALWD",
                    "PRA_ALWD",
                    rk_col_soft,
                    rk_col_tough,
                ]],
                use_container_width=True,
                hide_index=True,
            )

    with tab3:
        st.subheader("🪜 Multi-Rung Ladder & Parlay Builder (Straight Bets Recommended)")
        st.caption("Parlays multiply bookmaker vig—use straight bets as your core and treat parlays as low-stake upside.")
        if all_active_df.empty:
            st.warning("No active players available.")
        else:
            active_names = all_active_df["PLAYER_NAME"].tolist()
            l1, l2, l3, l4 = st.columns([2, 2, 1, 1])
            with l1:
                lad_p_name = st.selectbox("Select Player", active_names, key="lad_p")
            with l2:
                lad_m_label = st.selectbox("Select Market", list(PROP_STAT_MAP.keys()), key="lad_m")

            p_info = all_active_df[all_active_df["PLAYER_NAME"] == lad_p_name].iloc[0]
            l_stat = PROP_STAT_MAP[lad_m_label]
            p_logs = all_logs_map.get(p_info["PLAYER_ID"], pd.DataFrame())
            auto_lad_line = smart_player_line(p_logs, l_stat)
            saved_l = st.session_state.book_lines_map.get(f"{p_info['PLAYER_ID']}_{l_stat}", {})

            with l3:
                lad_base = st.number_input(
                    "Base Line",
                    min_value=0.5,
                    max_value=75.0,
                    value=float(saved_l.get("line", auto_lad_line)),
                    step=0.5,
                    key=f"lad_b_{p_info['PLAYER_ID']}_{l_stat}",
                )
            with l4:
                lad_odds = st.number_input(
                    "Base Odds",
                    min_value=1.01,
                    max_value=50.0,
                    value=float(saved_l.get("odds", 1.91)),
                    step=0.01,
                    format="%.2f",
                    key=f"lad_o_{p_info['PLAYER_ID']}_{l_stat}",
                )

            lad_real = st.checkbox("Base line/odds are real sportsbook prices", value=bool(saved_l), key=f"lad_real_{p_info['PLAYER_ID']}_{l_stat}")
            lad_eval = eval_selected(p_info, l_stat, lad_base, lad_odds, side="Over", manual_real=lad_real)
            alt_rungs = []
            if odds_api_key and st.checkbox("Fetch REAL alternate-line prices (uses extra Odds API credits)", key=f"lad_alt_{l_stat}"):
                alt_rungs = fetch_alt_ladder(away_name, home_name, odds_api_key, l_stat, BETTING_CFG["regions"]).get(_norm_player_name(lad_p_name), [])
                st.caption(f"{len(alt_rungs)} alternate lines found for {lad_p_name}.")
            lad_table = build_ladder_table(
                l_stat, lad_base, p_logs, base_odds=lad_odds, dist=lad_eval.get("dist"),
                alt_offers=alt_rungs, base_is_real=bool(lad_eval.get("has_real_odds") or lad_real),
            )

            st.dataframe(
                lad_table[["Ladder Tier", "Target", "Odds", "Odds Source", "Model Hit %", "Season Hit Rate", "Last 10 Hit Rate", "Last 5 Hit Rate", "EV % (Model)", "Fair Odds (Model)"]],
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("**Add Rung to Parlay Slip:**")
            add_cols = st.columns(4)
            game_tag = f"{away_row['TEAM_ABBR']}@{home_row['TEAM_ABBR']}"
            for i, r in lad_table.iterrows():
                with add_cols[i]:
                    if st.button(f"➕ {r['Target']}", key=f"btn_{i}_{p_info['PLAYER_ID']}_{l_stat}_{r['Line']}", use_container_width=True):
                        st.session_state.parlay_legs.append({
                            "player": lad_p_name,
                            "team": p_info["TEAM_ABBR"],
                            "game": game_tag,
                            "side": "Over",
                            "stat_col": l_stat,
                            "line": float(r["Line"]),
                            "odds": round(float(r["Odds"]), 2),
                            "target_label": r["Target"],
                            "season_rate": float(r["Season Rate Raw"]),
                            "p_model": float(r["Model Prob Raw"]),
                            "odds_src": r["Odds Source"],
                            "l10_rate": float(r["L10 Rate Raw"]),
                            "season_str": r["Season Hit Rate"],
                            "l10_str": r["Last 10 Hit Rate"],
                        })
                        st.rerun()

        st.markdown("---")
        st.subheader("🎟️ Parlay Slip Hit-Rate & Combined EV")
        if not st.session_state.parlay_legs:
            st.info("No legs in your slip yet.")
        else:
            games_in_slip = [leg.get("game", "") for leg in st.session_state.parlay_legs]
            teams_in_slip = [leg["team"] for leg in st.session_state.parlay_legs]
            if len(games_in_slip) > len(set(games_in_slip)):
                st.error("🚨 **Same-Game Correlation Warning:** Multiple legs come from the same game. Correlated outcomes and multiplied bookmaker vig reduce true parlay value—consider playing these as straight bets.")
            elif len(teams_in_slip) > len(set(teams_in_slip)):
                st.warning("⚠️ **Same-Team Warning:** Multiple legs from the same team share usage/possessions.")

            st.dataframe(
                pd.DataFrame([
                    {
                        "Leg": idx + 1,
                        "Player": leg["player"],
                        "Team": leg["team"],
                        "Game": leg.get("game", ""),
                        "Pick": leg["target_label"],
                        "Odds": f"{float(leg.get('odds', 1.91)):.2f}",
                        "Season HR": leg["season_str"],
                        "L10 HR": leg["l10_str"],
                    }
                    for idx, leg in enumerate(st.session_state.parlay_legs)
                ]),
                use_container_width=True,
                hide_index=True,
            )

            legs_now = st.session_state.parlay_legs
            n_legs = len(legs_now)
            corr_m = np.eye(n_legs)
            for i_ in range(n_legs):
                for j_ in range(i_ + 1, n_legs):
                    corr_m[i_, j_] = corr_m[j_, i_] = pe.leg_corr(legs_now[i_], legs_now[j_])
            p_legs = [float(l_.get("p_model", l_["season_rate"])) for l_ in legs_now]
            pj = pe.parlay_joint_prob(p_legs, corr_m)
            c_dec = 1.0
            for leg in legs_now:
                c_dec *= max(1.01, float(leg.get("odds", 1.91)))
            est_legs = [l_ for l_ in legs_now if "Estimated" in str(l_.get("odds_src", ""))]
            parlay_ev = (pj["joint"] * c_dec - 1.0) * 100.0
            best_single_ev = max([(float(l_.get("p_model", l_["season_rate"])) * float(l_.get("odds", 1.91)) - 1.0) * 100.0 for l_ in legs_now])

            pm1, pm2, pm3, pm4 = st.columns(4)
            pm1.metric("Joint prob (correlated)", f"{pj['joint'] * 100:.1f}%", help=f"Independent product would be {pj['independent'] * 100:.1f}%. Correlations are heuristic priors (same-player combos are computed).")
            pm2.metric("Parlay odds (product)", f"{c_dec:.2f}")
            pm3.metric("Parlay EV %", f"{parlay_ev:+.1f}%")
            pm4.metric("Best single-leg EV %", f"{best_single_ev:+.1f}%")
            if est_legs:
                st.warning(f"{len(est_legs)} leg(s) use ESTIMATED odds, so the parlay EV above is not real. Use real alternate-line prices.")
            st.caption("Books price same-game parlays with their own correlation model (often harsher than yours) - always compare against the book's actual SGP quote.")

    with tab4:
        with st.spinner("Computing league-wide positional points/rebounds/assists given up from ESPN..."):
            pos_matrix_df = build_league_position_allowed_matrix(teams_df)

        st.subheader("👤 Per-Person Deep Dive & Why")
        if all_active_df.empty:
            st.warning("No active players available.")
        else:
            s1, s2, s3, s4 = st.columns([2, 1.8, 1, 1])
            with s1:
                person_name = st.selectbox("Pick Player", all_active_df["PLAYER_NAME"].tolist(), key="person_sel")
            with s2:
                person_mkt_label = st.selectbox("Prop Market", list(PROP_STAT_MAP.keys()), key="person_mkt")

            p_row = all_active_df[all_active_df["PLAYER_NAME"] == person_name].iloc[0]
            p_stat = PROP_STAT_MAP[person_mkt_label]
            p_logs = all_logs_map.get(p_row["PLAYER_ID"], pd.DataFrame()).copy()
            auto_p_line = smart_player_line(p_logs, p_stat)
            saved_p = st.session_state.book_lines_map.get(f"{p_row['PLAYER_ID']}_{p_stat}", {})

            with s3:
                person_line = st.number_input(
                    "Line",
                    min_value=0.5,
                    max_value=75.0,
                    value=float(saved_p.get("line", auto_p_line)),
                    step=0.5,
                    key=f"person_line_{p_row['PLAYER_ID']}_{p_stat}",
                )
            with s4:
                person_odds = st.number_input(
                    "Odds",
                    min_value=1.01,
                    max_value=50.0,
                    value=float(saved_p.get("odds", 1.91)),
                    step=0.01,
                    format="%.2f",
                    key=f"person_odds_{p_row['PLAYER_ID']}_{p_stat}",
                )

            is_away_p = p_row["TEAM_ABBR"] == away_row["TEAM_ABBR"]
            opp_row_p = home_row if is_away_p else away_row

            person_real = st.checkbox("Line/odds are real sportsbook prices", value=bool(saved_p), key=f"person_real_{p_row['PLAYER_ID']}_{p_stat}")
            person_opp = st.number_input("Under odds (0 = unknown)", min_value=0.0, max_value=50.0, value=float(saved_p.get("under_odds") or 0.0), step=0.01, format="%.2f", key=f"person_opp_{p_row['PLAYER_ID']}_{p_stat}")
            detail = eval_selected(p_row, p_stat, person_line, person_odds, opp_odds=(person_opp if person_opp > 1.0 else None), side="Over", manual_real=person_real)

            st.markdown(
                f"### {person_name} (`{p_row['TEAM_ABBR']}` • `{p_row['POSITION']}` • `{detail['archetype']}`) — {detail['verdict']} ({detail['likelihood_pct']}% | Grade `{detail['grade']}` | EV `{detail['ev_pct']:+.1f}%`)"
            )
            st.success(detail["supporting_analysis"])
            if detail.get("card_stats", {}).get("split_table"):
                st.dataframe(pd.DataFrame(detail["card_stats"]["split_table"]), use_container_width=True, hide_index=True)
            for b in detail["why_bullets"]:
                st.markdown(f"* {b}")
            ou_c1, ou_c2 = st.columns(2)
            with ou_c1:
                st.info(f"**Why Bet Over ({p_stat} {person_line}):** {detail['over_desc']}")
            with ou_c2:
                st.warning(f"**Why Bet Under ({p_stat} {person_line}):** {detail['under_desc']}")
            sm_p = fetch_statmuse_player_snapshot(person_name, opp_row_p["TEAM_ABBR"], p_stat)
            if sm_p.get("summary"):
                st.caption(f"📊 **StatMuse Snapshot:** {sm_p['summary']}")
            st.markdown(
                f"🔗 **External Verification:** [StatMuse Season Stats]({sm_p['season_url']}) • "
                f"[StatMuse {p_stat} Gamelog]({sm_p['gamelog_url']}) • "
                f"[StatMuse vs {opp_row_p['TEAM_ABBR']}]({sm_p['vs_opp_url']}) • "
                f"[RotoWire Daily Lineups](https://www.rotowire.com/basketball/nba-lineups.php)"
            )

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Beat-Line Likelihood", f"{detail['likelihood_pct']}%")
            m2.metric("Expected Value (EV)", f"{detail['ev_pct']:+.1f}%")
            m3.metric("Proj Minutes", f"{detail['proj_min']:.1f}" + (" ⚠️" if detail["low_min_flag"] else ""))
            m4.metric(f"H2H vs {opp_row_p['TEAM_ABBR']}", detail["h2h_str"])
            m5.metric(f"{p_stat} Avg | Med | L5", f"{detail['season_avg']} | {detail['median_val']} | {detail['l5_avg']}")

            if not p_logs.empty and p_stat in p_logs.columns:
                p_logs["Result"] = p_logs[p_stat].apply(lambda v: "✅ HIT OVER" if v > person_line else "❌ MISSED")
                base_cols = ["GAME_DATE", "MATCHUP", "MIN", "PTS", "REB", "AST", "FG3M", "PRA"]
                extra_cols = [p_stat] if p_stat not in base_cols else []
                st.dataframe(p_logs[base_cols + extra_cols + ["Result"]], use_container_width=True, hide_index=True)

    with tab5:
        store.init()
        st.subheader("📈 Bets, Model Calibration & Closing Line Value")
        bets_df = store.load_bets()
        evals_all = store.load_evals()
        t5a, t5b, t5c = st.tabs(["📒 Bet Log & ROI", "🎯 Model Calibration (does it beat the market?)", "🧰 Data & Export"])

        # ------------------------------------------------------------------ bet log
        with t5a:
            gr1, gr2 = st.columns([3, 1])
            gr1.caption("Every bet is stored in SQLite. Auto-grade pulls final box scores from ESPN for pending bets AND for every logged market.")
            if gr2.button("⚙️ Auto-grade pending", use_container_width=True, key="autograde_btn"):
                with st.spinner("Fetching final box scores from ESPN..."):
                    g_res = autograde_pending()
                st.success(f"Graded {g_res['bets']} bets and {g_res['props']} logged props.")
                st.rerun()

            slate_dt_t5, _ = get_target_slate_date_ph()
            with st.form("add_bet_form"):
                b1, b2, b3, b4, b5 = st.columns([2, 1.3, 1, 1, 1.2])
                names_t5 = all_active_df["PLAYER_NAME"].tolist() if not all_active_df.empty else []
                with b1:
                    bet_player = st.selectbox("Player", names_t5) if names_t5 else st.text_input("Player")
                with b2:
                    bet_market_lbl = st.selectbox("Market", list(PROP_STAT_MAP.keys()))
                with b3:
                    bet_side = st.selectbox("Side", ["Over", "Under"])
                with b4:
                    bet_line = st.number_input("Line", min_value=0.5, max_value=75.0, value=20.5, step=0.5)
                with b5:
                    bet_odds = st.number_input("Odds (decimal)", min_value=1.01, max_value=50.0, value=1.91, step=0.01, format="%.2f")
                c1, c2, c3, c4 = st.columns([1.2, 1.4, 1.2, 1.2])
                with c1:
                    bet_stake = st.number_input("Stake", min_value=0.0, value=10.0, step=1.0)
                with c2:
                    bet_book = st.text_input("Book", value="")
                with c3:
                    bet_model_p = st.number_input("Model win % (opt)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
                with c4:
                    bet_grade = st.selectbox("Grade", ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "N/A"], index=4)
                with st.expander("Closing data (optional - auto-filled from logged snapshots when missing)"):
                    k1, k2, k3 = st.columns(3)
                    cl_line = k1.number_input("Closing line", min_value=0.0, max_value=75.0, value=0.0, step=0.5)
                    cl_over = k2.number_input("Closing Over odds", min_value=0.0, max_value=50.0, value=0.0, step=0.01)
                    cl_under = k3.number_input("Closing Under odds", min_value=0.0, max_value=50.0, value=0.0, step=0.01)
                if st.form_submit_button("➕ Log Bet"):
                    prow = all_active_df[all_active_df["PLAYER_NAME"] == bet_player]
                    pid_b = str(prow.iloc[0]["PLAYER_ID"]) if not prow.empty else None
                    team_b = str(prow.iloc[0]["TEAM_ABBR"]) if not prow.empty else ""
                    opp_b = home_row["TEAM_ABBR"] if team_b == away_row["TEAM_ABBR"] else away_row["TEAM_ABBR"]
                    store.add_bet({
                        "date": slate_dt_t5.strftime("%Y-%m-%d"), "matchup": f"{away_row['TEAM_ABBR']}@{home_row['TEAM_ABBR']}",
                        "player_id": pid_b, "player": bet_player, "team": team_b, "opp": opp_b,
                        "market": PROP_STAT_MAP[bet_market_lbl], "side": bet_side, "line": float(bet_line), "odds": float(bet_odds),
                        "stake": float(bet_stake), "book": bet_book, "grade": bet_grade,
                        "model_prob": (bet_model_p / 100.0) if bet_model_p > 0 else None,
                        "closing_line": cl_line or None, "closing_over_odds": cl_over or None, "closing_under_odds": cl_under or None,
                    })
                    st.success("Bet logged.")
                    st.rerun()

            bets_df = store.load_bets()
            if bets_df.empty:
                st.info("No bets logged yet.")
            else:
                pend_b = bets_df[bets_df["result"] == "Pending"]
                if not pend_b.empty:
                    with st.expander(f"Settle manually ({len(pend_b)} pending)"):
                        sel_id = st.selectbox("Bet", pend_b["id"].tolist(),
                                              format_func=lambda i: f"#{i} {pend_b[pend_b['id'] == i].iloc[0]['player']} {pend_b[pend_b['id'] == i].iloc[0]['side']} {pend_b[pend_b['id'] == i].iloc[0]['line']} {pend_b[pend_b['id'] == i].iloc[0]['market']}")
                        sel_res = st.selectbox("Result", ["Win", "Loss", "Push", "Void"])
                        if st.button("Save result"):
                            store.update_bet(sel_id, result=sel_res); st.rerun()

                show = bets_df.copy()
                clv_ev, clv_ln = [], []
                for _, b in show.iterrows():
                    p_c = bet_close_prob_side(b, evals_all)
                    clv_ev.append(round((p_c * float(b["odds"]) - 1.0) * 100.0, 2) if p_c is not None else None)
                    cl_l = b["closing_line"] if pd.notna(b["closing_line"]) and b["closing_line"] else None
                    if cl_l is None and not evals_all.empty and pd.notna(b["player_id"]):
                        mm = evals_all[(evals_all["date"] == b["date"]) & (evals_all["player_id"].astype(str) == str(b["player_id"])) & (evals_all["stat"] == b["market"])]
                        cl_l = float(mm.iloc[0]["line_last"]) if not mm.empty and pd.notna(mm.iloc[0]["line_last"]) else None
                    clv_ln.append(round(compute_clv_pct(float(b["line"]), float(cl_l), b["side"]), 2) if cl_l else None)
                show["CLV EV %"], show["CLV line %"] = clv_ev, clv_ln
                settled = show[show["result"].isin(["Win", "Loss", "Push"])].copy()
                if not settled.empty:
                    settled["profit"] = settled.apply(lambda r: r["stake"] * (r["odds"] - 1) if r["result"] == "Win" else (-r["stake"] if r["result"] == "Loss" else 0.0), axis=1)
                    risked = float(settled["stake"].sum())
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Settled bets", len(settled))
                    m2.metric("Win rate", f"{(settled['result'] == 'Win').sum() / max(1, (settled['result'] != 'Push').sum()) * 100:.1f}%")
                    m3.metric("Net P&L", f"{settled['profit'].sum():+,.2f}")
                    m4.metric("ROI", f"{settled['profit'].sum() / risked * 100:+.1f}%" if risked else "n/a")
                    m5.metric("Avg CLV (EV %)", f"{show['CLV EV %'].dropna().mean():+.2f}%" if show["CLV EV %"].notna().any() else "n/a")
                    if len(settled) < 200:
                        st.caption("⚠️ Under ~200 settled bets, ROI is mostly noise. Average CLV converges much faster - watch that first.")
                    for dim, ttl in [("grade", "Grade"), ("market", "Market"), ("side", "Side")]:
                        g = settled.groupby(dim).agg(Bets=("result", "size"), Wins=("result", lambda s: int((s == "Win").sum())),
                                                     Staked=("stake", "sum"), Profit=("profit", "sum")).reset_index()
                        g["ROI %"] = (g["Profit"] / g["Staked"] * 100).round(1)
                        st.markdown(f"**By {ttl}**")
                        st.dataframe(g, use_container_width=True, hide_index=True)
                st.dataframe(show.drop(columns=["player_id", "created_at"], errors="ignore"), use_container_width=True, hide_index=True)
                del_id = st.number_input("Delete bet id", min_value=0, value=0, step=1)
                if st.button("🗑️ Delete") and del_id:
                    store.delete_bet(int(del_id)); st.rerun()

        # ------------------------------------------------------------------ calibration
        with t5b:
            st.caption("Every real-market prop the app evaluates is logged (first snapshot + last snapshot) and auto-graded. "
                       "The only honest test of this model: does its probability beat the de-vigged market's probability on props nobody bet?")
            graded = evals_all[evals_all["outcome"].isin(["Over", "Under"])].copy() if not evals_all.empty else pd.DataFrame()
            c_a, c_b, c_c = st.columns(3)
            c_a.metric("Props logged", len(evals_all))
            c_b.metric("Graded (excl. push/DNP)", len(graded))
            c_c.metric("Awaiting result", int(evals_all["outcome"].isna().sum()) if not evals_all.empty else 0)
            if graded.empty:
                st.info("No graded props yet. Keep the app open on game days (props are logged automatically), then press **Auto-grade pending** the next day.")
            else:
                graded["y"] = (graded["outcome"] == "Over").astype(int)
                rep = pe.calibration_report(graded.rename(columns={"p_model_first": "p_model", "p_market_first": "p_market", "p_final_first": "p_final"}))
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Brier - market", f"{rep['brier_market']:.4f}")
                r2.metric("Brier - model only", f"{rep['brier_model']:.4f}")
                r3.metric("Brier - final (blend)", f"{rep['brier_final']:.4f}")
                r4.metric("Skill vs market", f"{rep['skill_vs_market'] * 100:+.2f}%")
                d_i = ((graded["p_market_first"].clip(.001, .999) - graded["y"]) ** 2) - ((graded["p_final_first"].clip(.001, .999) - graded["y"]) ** 2)
                z = float(d_i.mean() / (d_i.std(ddof=1) / math.sqrt(len(d_i)))) if len(d_i) > 2 and d_i.std(ddof=1) > 0 else 0.0
                if len(graded) < 300:
                    st.warning(f"Only {len(graded)} graded props - need ~300+ before trusting any conclusion (paired z = {z:+.2f}).")
                elif z > 2:
                    st.success(f"On this sample the blended model is better calibrated than the market (paired z = {z:+.2f}).")
                elif z < -2:
                    st.error(f"The blend is WORSE than the market (paired z = {z:+.2f}). Lower the model weight (sidebar) toward 0 and fix the projection before betting model-only edges.")
                else:
                    st.info(f"No statistically detectable difference from the market (paired z = {z:+.2f}). Edges from line shopping may still be real; model-only edges are unproven.")
                st.markdown("**Reliability (final P(over) vs actual over rate)**")
                st.dataframe(rep["reliability"], use_container_width=True, hide_index=True)
                bys = []
                for s_name, gg in graded.groupby("stat"):
                    if len(gg) >= 10:
                        rr = pe.calibration_report(gg.rename(columns={"p_model_first": "p_model", "p_market_first": "p_market", "p_final_first": "p_final"}))
                        bys.append({"Market": s_name, "n": rr["n"], "Brier market": round(rr["brier_market"], 4),
                                    "Brier model": round(rr["brier_model"], 4), "Brier final": round(rr["brier_final"], 4)})
                if bys:
                    st.markdown("**By market**")
                    st.dataframe(pd.DataFrame(bys), use_container_width=True, hide_index=True)
                mv = evals_all.dropna(subset=["p_model_first", "p_market_first", "p_market_last"]).copy()
                mv = mv[(mv["p_model_first"] - mv["p_market_first"]).abs() > 0.02]
                mv = mv[(mv["p_market_last"] - mv["p_market_first"]).abs() > 0.005]
                if len(mv) >= 20:
                    agree = (((mv["p_model_first"] - mv["p_market_first"]) > 0) == ((mv["p_market_last"] - mv["p_market_first"]) > 0)).mean()
                    st.metric("Market moved toward the model (CLV signal)", f"{agree * 100:.1f}%", help=f"{len(mv)} props where both the model disagreed with the market and the market then moved. >55% is encouraging.")
            sb = bets_df[bets_df["result"].isin(["Win", "Loss"]) & bets_df["model_prob"].notna()] if not bets_df.empty else pd.DataFrame()
            if len(sb) >= 10:
                yb = (sb["result"] == "Win").astype(int)
                st.markdown(f"**Your logged bets:** avg stated model win prob **{sb['model_prob'].mean() * 100:.1f}%** vs actual win rate **{yb.mean() * 100:.1f}%** over {len(sb)} bets.")

        # ------------------------------------------------------------------ data
        with t5c:
            st.caption(f"Database file: `{store.DB_PATH}`")
            st.warning("Hosting note: on Streamlit Community Cloud the local disk is wiped on every redeploy/restart. Download backups below regularly, "
                       "or set the PROPS_DB_PATH environment variable to a persistent volume (Fly.io/Render disk, VPS, or a mounted drive).")
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ Download bets (CSV)", store.load_bets().to_csv(index=False).encode(), "bets.csv", "text/csv", use_container_width=True)
            d2.download_button("⬇️ Download logged props (CSV)", store.load_evals().to_csv(index=False).encode(), "logged_props.csv", "text/csv", use_container_width=True)


if __name__ == "__main__":
    render_app()