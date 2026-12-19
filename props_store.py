"""props_store.py - SQLite persistence for bets and every evaluated market (calibration dataset)."""
from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime

import pandas as pd

DB_PATH = os.environ.get("PROPS_DB_PATH", "nba_props.db")
_lock = threading.Lock()

EVAL_COLS = ["date", "player_id", "stat", "player", "team", "opp", "game", "line_first", "line_last",
             "over_odds_last", "under_odds_last", "p_model_first", "p_market_first", "p_final_first",
             "p_market_last", "proj", "proj_min", "n_games", "n_books", "book"]

BET_COLS = ["date", "matchup", "player_id", "player", "team", "opp", "market", "side", "line", "odds", "stake",
            "book", "grade", "model_prob", "market_prob", "closing_line", "closing_over_odds",
            "closing_under_odds", "result", "actual", "notes"]


def _conn():
    c = sqlite3.connect(DB_PATH, timeout=20)
    c.row_factory = sqlite3.Row
    return c


def init() -> None:
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS evals(
            date TEXT, player_id TEXT, stat TEXT, player TEXT, team TEXT, opp TEXT, game TEXT,
            line_first REAL, line_last REAL, over_odds_last REAL, under_odds_last REAL,
            p_model_first REAL, p_market_first REAL, p_final_first REAL, p_market_last REAL,
            proj REAL, proj_min REAL, n_games INTEGER, n_books INTEGER, book TEXT,
            first_seen TEXT, last_seen TEXT, actual REAL, outcome TEXT, graded_at TEXT,
            PRIMARY KEY(date, player_id, stat))""")
        c.execute("""CREATE TABLE IF NOT EXISTS bets(
            id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, matchup TEXT, player_id TEXT, player TEXT,
            team TEXT, opp TEXT, market TEXT, side TEXT, line REAL, odds REAL, stake REAL, book TEXT,
            grade TEXT, model_prob REAL, market_prob REAL, closing_line REAL, closing_over_odds REAL,
            closing_under_odds REAL, result TEXT DEFAULT 'Pending', actual REAL, notes TEXT, created_at TEXT)""")


def upsert_evals(rows: list[dict]) -> int:
    """Insert first snapshot; on repeat only the *_last fields move (and only until graded)."""
    if not rows:
        return 0
    now = datetime.utcnow().isoformat(timespec="seconds")
    sql = f"""INSERT INTO evals({",".join(EVAL_COLS)}, first_seen, last_seen)
        VALUES({",".join("?" * len(EVAL_COLS))}, ?, ?)
        ON CONFLICT(date, player_id, stat) DO UPDATE SET
            line_last=excluded.line_first, over_odds_last=excluded.over_odds_last,
            under_odds_last=excluded.under_odds_last, p_market_last=excluded.p_market_first,
            proj=excluded.proj, proj_min=excluded.proj_min, last_seen=excluded.last_seen
        WHERE evals.outcome IS NULL"""
    data = []
    for r in rows:
        r = dict(r)
        r.setdefault("line_last", r.get("line_first"))
        r.setdefault("p_market_last", r.get("p_market_first"))
        data.append([r.get(k) for k in EVAL_COLS] + [now, now])
    with _lock, _conn() as c:
        c.executemany(sql, data)
    return len(data)


def load_evals(graded_only: bool = False) -> pd.DataFrame:
    q = "SELECT * FROM evals" + (" WHERE outcome IN ('Over','Under','Push')" if graded_only else "")
    with _lock, _conn() as c:
        return pd.read_sql_query(q, c)


def pending_evals(before_date: str) -> pd.DataFrame:
    with _lock, _conn() as c:
        return pd.read_sql_query("SELECT * FROM evals WHERE outcome IS NULL AND date <= ?", c, params=(before_date,))


def set_eval_result(date: str, player_id: str, stat: str, actual, outcome: str) -> None:
    with _lock, _conn() as c:
        c.execute("UPDATE evals SET actual=?, outcome=?, graded_at=? WHERE date=? AND player_id=? AND stat=?",
                  (actual, outcome, datetime.utcnow().isoformat(timespec="seconds"), date, str(player_id), stat))


def add_bet(b: dict) -> int:
    b = dict(b)
    cols = [k for k in BET_COLS if k in b]
    with _lock, _conn() as c:
        cur = c.execute(f"INSERT INTO bets({','.join(cols)}, created_at) VALUES({','.join('?' * len(cols))}, ?)",
                        [b[k] for k in cols] + [datetime.utcnow().isoformat(timespec="seconds")])
        return int(cur.lastrowid)


def load_bets() -> pd.DataFrame:
    with _lock, _conn() as c:
        return pd.read_sql_query("SELECT * FROM bets ORDER BY date DESC, id DESC", c)


def update_bet(bet_id: int, **fields) -> None:
    if not fields:
        return
    with _lock, _conn() as c:
        c.execute(f"UPDATE bets SET {','.join(f'{k}=?' for k in fields)} WHERE id=?", list(fields.values()) + [int(bet_id)])


def delete_bet(bet_id: int) -> None:
    with _lock, _conn() as c:
        c.execute("DELETE FROM bets WHERE id=?", (int(bet_id),))


def migrate_legacy_csv(path: str) -> int:
    """One-time import of the old nba_bet_tracker.csv (only when the bets table is empty)."""
    if not os.path.exists(path) or not load_bets().empty:
        return 0
    try:
        old = pd.read_csv(path)
    except Exception:
        return 0
    n = 0
    ren = {"Date": "date", "Matchup": "matchup", "Player": "player", "Market": "market", "Side": "side",
           "Line": "line", "Odds": "odds", "Stake": "stake", "Grade": "grade", "Result": "result",
           "Closing_Line": "closing_line", "Team": "team", "Model_Prob": "model_prob"}
    for _, r in old.iterrows():
        row = {v: r[k] for k, v in ren.items() if k in old.columns and pd.notna(r[k])}
        if row.get("player"):
            add_bet(row); n += 1
    return n
