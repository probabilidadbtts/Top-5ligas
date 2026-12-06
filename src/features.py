import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TARGET_MAP = {"home": 0, "draw": 1, "away": 2, "H": 0, "D": 1, "A": 2}


def parse_winner(m: dict) -> Optional[int]:
    score = m.get("score") or {}
    w = score.get("winner")
    if w in TARGET_MAP:
        return TARGET_MAP[w]
    h, a = score.get("home"), score.get("away")
    if h is None or a is None:
        return None
    if h > a: return 0
    if h == a: return 1
    return 2


def extract_xg(stats: dict, side: str) -> Optional[float]:
    if not stats:
        return None
    if f"{side}_xg" in stats:
        try:
            return float(stats[f"{side}_xg"])
        except (TypeError, ValueError):
            return None
    for k in ("stats", "data", "expected_goals"):
        v = stats.get(k)
        if isinstance(v, dict) and side in v:
            sv = v[side]
            if isinstance(sv, dict):
                for kk in ("expected_goals", "xg", "value"):
                    if kk in sv:
                        try:
                            return float(sv[kk])
                        except (TypeError, ValueError):
                            return None
    return None


def extract_odds_1x2(odds: dict) -> Optional[dict]:
    if not odds or not isinstance(odds, dict):
        return None
    candidates = []
    if "1x2" in odds:
        candidates.append(odds["1x2"])
    for bk in ("pinnacle", "bet365", "betfair", "kambi", "closing", "opening"):
        v = odds.get(bk)
        if isinstance(v, dict) and "1x2" in v:
            candidates.append(v["1x2"])
    for c in candidates:
        try:
            h = float(c.get("home") or c.get("1"))
            d = float(c.get("draw") or c.get("X"))
            a = float(c.get("away") or c.get("2"))
            if h > 1 and d > 1 and a > 1:
                return {"home": h, "draw": d, "away": a}
        except (TypeError, ValueError):
            continue
    return None


def implied_probs(o: dict) -> dict:
    inv = [1 / o["home"], 1 / o["draw"], 1 / o["away"]]
    s = sum(inv)
    return {"p_home_market": inv[0] / s, "p_draw_market": inv[1] / s, "p_away_market": inv[2] / s}


def flatten_match(m: dict) -> dict:
    score = m.get("score") or {}
    row = {
        "match_id": m.get("match_id") or m.get("id"),
        "competition_id": m.get("_competition_id") or m.get("competition_id"),
        "season_id": m.get("_season_id") or m.get("season_id"),
        "league": m.get("_league"),
        "date": m.get("date") or m.get("kickoff") or m.get("utc_date"),
        "home_team_id": (m.get("home_team") or {}).get("id") or m.get("home_team_id"),
        "away_team_id": (m.get("away_team") or {}).get("id") or m.get("away_team_id"),
        "home_goals": score.get("home"),
        "away_goals": score.get("away"),
        "result": parse_winner(m),
        "home_xg": extract_xg(m.get("_stats") or {}, "home"),
        "away_xg": extract_xg(m.get("_stats") or {}, "away"),
        "odds_home": None, "odds_draw": None, "odds_away": None,
        "p_home_market": np.nan, "p_draw_market": np.nan, "p_away_market": np.nan,
    }
    o = extract_odds_1x2(m.get("_odds") or {})
    if o:
        row["odds_home"], row["odds_draw"], row["odds_away"] = o["home"], o["draw"], o["away"]
        row.update(implied_probs(o))
    return row


def build_dataframe(enriched: list) -> pd.DataFrame:
    rows = [flatten_match(m) for m in enriched]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_convert(None)
    df = df.dropna(subset=["date", "result", "home_goals", "away_goals"]).copy()
    df["result"] = df["result"].astype(int)
    df["home_goals"] = df["home_goals"].astype(int)
    df["away_goals"] = df["away_goals"].astype(int)
    return df.sort_values("date").reset_index(drop=True)


def _rolling_team(g: pd.DataFrame, window: int) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    g["pts_avg_5"] = g["points"].shift(1).rolling(window, min_periods=1).mean()
    g["gf_avg_5"] = g["goals_for"].shift(1).rolling(window, min_periods=1).mean()
    g["ga_avg_5"] = g["goals_against"].shift(1).rolling(window, min_periods=1).mean()
    g["xg_avg_5"] = g["xg_for"].shift(1).rolling(window, min_periods=1).mean()
    g["xga_avg_5"] = g["xg_against"].shift(1).rolling(window, min_periods=1).mean()
    g["win_rate_5"] = g["win"].shift(1).rolling(window, min_periods=1).mean()
    g["last_match_date"] = g["date"].shift(1)
    return g


def compute_point_in_time_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    df = df.copy()

    home = df[["match_id", "date", "home_team_id", "home_goals", "away_goals", "home_xg", "away_xg", "result"]].copy()
    home.columns = ["match_id", "date", "team_id", "goals_for", "goals_against", "xg_for", "xg_against", "result"]
    home["is_home"] = 1
    home["points"] = home["result"].map({0: 3, 1: 1, 2: 0})
    home["win"] = (home["result"] == 0).astype(int)

    away = df[["match_id", "date", "away_team_id", "away_goals", "home_goals", "away_xg", "home_xg", "result"]].copy()
    away.columns = ["match_id", "date", "team_id", "goals_for", "goals_against", "xg_for", "xg_against", "result"]
    away["is_home"] = 0
    away["points"] = away["result"].map({0: 0, 1: 1, 2: 3})
    away["win"] = (away["result"] == 2).astype(int)

    long = pd.concat([home, away], ignore_index=True)
    pieces = [_rolling_team(g, window) for _, g in long.groupby("team_id", sort=False)]
    long = pd.concat(pieces, ignore_index=True)
    long["rest_days"] = (long["date"] - long["last_match_date"]).dt.days.clip(lower=0, upper=30).fillna(7)

    cols = ["match_id", "pts_avg_5", "gf_avg_5", "ga_avg_5", "xg_avg_5", "xga_avg_5", "win_rate_5", "rest_days"]
    h_feat = long[long["is_home"] == 1][cols].rename(columns={c: f"home_{c}" for c in cols[1:]})
    a_feat = long[long["is_home"] == 0][cols].rename(columns={c: f"away_{c}" for c in cols[1:]})
    df = df.merge(h_feat, on="match_id", how="left").merge(a_feat, on="match_id", how="left")

    df["diff_pts_5"] = df["home_pts_avg_5"] - df["away_pts_avg_5"]
    df["diff_xg_5"] = df["home_xg_avg_5"] - df["away_xg_avg_5"]
    df["diff_xga_5"] = df["home_xga_avg_5"] - df["away_xga_avg_5"]
    df["diff_rest"] = df["home_rest_days"] - df["away_rest_days"]
    return df


def add_h2h_features(df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True).copy()
    hw, dr, aw = [], [], []
    hist: dict = {}
    for _, r in df.iterrows():
        key = tuple(sorted([r["home_team_id"], r["away_team_id"]]))
        past = hist.get(key, [])[-window:]
        h = d = a = 0
        for team_a, res in past:
            if res == "draw":
                d += 1
            elif (res == "win") == (team_a == r["home_team_id"]):
                h += 1
            else:
                a += 1
        hw.append(h); dr.append(d); aw.append(a)
        if r["result"] == 0:
            team_a, res = r["home_team_id"], "win"
        elif r["result"] == 1:
            team_a, res = r["home_team_id"], "draw"
        else:
            team_a, res = r["away_team_id"], "win"
        hist.setdefault(key, []).append((team_a, res))
    df["h2h_home_wins_3"] = hw
    df["h2h_draws_3"] = dr
    df["h2h_away_wins_3"] = aw
    return df


def add_standings_features(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruye la tabla punto-en-el-tiempo (solo con partidos previos)."""
    df = df.sort_values("date").reset_index(drop=True).copy()
    pos_h, pos_a = [], []
    for _, g in df.groupby("competition_id", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        team_pts: dict = {}
        for _, day in g.groupby("date", sort=True):
            snap = dict(team_pts)
            ranked = sorted(snap.items(), key=lambda kv: (-kv[1], kv[0]))
            team_pos = {t: i + 1 for i, (t, _) in enumerate(ranked)}
            for _, r in day.iterrows():
                pos_h.append((r["match_id"], team_pos.get(r["home_team_id"], 10)))
                pos_a.append((r["match_id"], team_pos.get(r["away_team_id"], 10)))
            for _, r in day.iterrows():
                h, a = int(r["home_goals"]), int(r["away_goals"])
                if h > a:
                    team_pts[r["home_team_id"]] = team_pts.get(r["home_team_id"], 0) + 3
                elif h < a:
                    team_pts[r["away_team_id"]] = team_pts.get(r["away_team_id"], 0) + 3
                else:
                    team_pts[r["home_team_id"]] = team_pts.get(r["home_team_id"], 0) + 1
                    team_pts[r["away_team_id"]] = team_pts.get(r["away_team_id"], 0) + 1
    ph = pd.DataFrame(pos_h, columns=["match_id", "home_position"]).drop_duplicates("match_id")
    pa = pd.DataFrame(pos_a, columns=["match_id", "away_position"]).drop_duplicates("match_id")
    df = df.merge(ph, on="match_id", how="left").merge(pa, on="match_id", how="left")
    df["diff_position"] = df["home_position"] - df["away_position"]
    return df


def build_feature_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = compute_point_in_time_features(df)
    df = add_h2h_features(df)
    df = add_standings_features(df)
    return df
