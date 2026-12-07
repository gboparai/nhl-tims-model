"""Pre-game feature engineering for the Player Goal Scorer Model (zero data leakage)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tims_model.config import DATA_DIR


GOAL_SCORER_FEATURE_COLUMNS = [
    # Skater L5
    "sk_l5_xg_per_60",
    "sk_l5_xg_5v5_per_60",
    "sk_l5_xg_pp_per_60",
    "sk_l5_goals_per_60",
    "sk_l5_sog_per_60",
    "sk_l5_fenwick_per_60",
    "sk_l5_corsi_per_60",
    "sk_l5_hd_per_60",
    "sk_l5_sc_per_60",
    "sk_l5_slot_per_60",
    "sk_l5_rush_per_60",
    "sk_l5_toi_min",
    "sk_l5_pp_toi_pct",
    # Skater L10
    "sk_l10_xg_per_60",
    "sk_l10_goals_per_60",
    "sk_l10_sog_per_60",
    "sk_l10_pp_toi_pct",
    "sk_l10_sog_2plus_rate",
    "sk_l10_sog_3plus_rate",
    "sk_l10_goal_rate",
    "sk_l10_finishing_resid",
    # Skater Season-to-date
    "sk_szn_games_played",
    "sk_szn_xg_per_60",
    "sk_szn_xg_5v5_per_60",
    "sk_szn_xg_pp_per_60",
    "sk_szn_goals_per_60",
    "sk_szn_sog_per_60",
    "sk_szn_pp_toi_pct",
    "sk_szn_toi_min",
    "sk_szn_finishing_resid",
    # Player Team Offense
    "team_l10_xg_for_per_game",
    "team_l10_goals_for_per_game",
    # Opponent Defense & Penalty Propensity
    "opp_l10_xga_per_game",
    "opp_szn_xga_per_game",
    "opp_l10_xga_5v5_per_game",
    "opp_l10_xga_pk_per_game",
    "opp_l10_ga_per_game",
    "opp_szn_ga_per_game",
    "opp_l10_hd_against_per_game",
    "opp_l10_save_resid_per_game",
    "opp_l10_penalties_taken_per_game",
    "opp_szn_penalties_taken_per_game",
    # Schedule Fatigue & Context
    "is_home",
    "team_days_rest",
    "team_is_b2b",
    "team_is_3_in_4",
    "team_games_last_4d",
    "team_games_last_7d",
    "opp_days_rest",
    "opp_is_b2b",
    "opp_is_3_in_4",
    "opp_games_last_4d",
    "opp_road_streak",
    "rest_diff",
    # Interactions & Bio
    "pp_opportunity_matchup",
    "pp_xg_x_opp_pk_xga",
    "xg_x_opp_xga",
    "linemate_l10_xg_per_60",
    "opp_goalie_l10_gsax",
    "opp_goalie_szn_gsax",
    "opp_goalie_l10_sv_pct",
    "pp_unit_rank",
    "game_over_under",
    "team_implied_total",
    "team_implied_prob",
    "is_pp1_proxy",
    "ev_line_rank",
    "is_f1_proxy",
    "is_top6_proxy",
    "pos_C",
    "pos_W",
    "pos_D",
    "player_age",
]


def _safe_per_60(numerator: pd.Series, toi_sec: pd.Series) -> pd.Series:
    return np.where(toi_sec > 0, (numerator * 3600.0) / toi_sec, np.nan)


def _compute_team_schedule_features(team_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-game lagged team rolling stats and schedule fatigue."""
    df = team_df.sort_values(["team_id", "game_date", "game_id"]).copy()
    dt = pd.to_datetime(df["game_date"])

    # Schedule rest & density per team
    prev_dt = df.groupby("team_id")["game_date"].shift(1)
    days_rest = (dt - pd.to_datetime(prev_dt)).dt.days.fillna(7).clip(lower=1, upper=7)
    df["days_rest"] = days_rest.astype(int)
    df["is_b2b"] = (df["days_rest"] == 1).astype(int)

    # Games played in prior 4 and 7 calendar days (excluding today)
    games_4d = np.zeros(len(df), dtype=int)
    games_7d = np.zeros(len(df), dtype=int)
    ts_days = (dt - pd.Timestamp("1970-01-01")).dt.days.to_numpy()
    for _, idx in df.groupby("team_id").groups.items():
        pos_idx = df.index.get_indexer(idx)
        d_arr = ts_days[pos_idx]
        for i in range(len(d_arr)):
            cur = d_arr[i]
            # Look backward while within 7 days
            c4 = 0
            c7 = 0
            j = i - 1
            while j >= 0:
                diff = cur - d_arr[j]
                if diff <= 4:
                    c4 += 1
                if diff <= 7:
                    c7 += 1
                else:
                    break
                j -= 1
            games_4d[pos_idx[i]] = c4
            games_7d[pos_idx[i]] = c7

    df["games_last_4d"] = games_4d
    df["games_last_7d"] = games_7d
    df["is_3_in_4"] = (df["games_last_4d"] >= 2).astype(int)

    # Consecutive away games (road trip length entering today)
    road_streaks = np.zeros(len(df), dtype=int)
    is_home_arr = df["is_home"].to_numpy()
    for _, idx in df.groupby("team_id").groups.items():
        pos_idx = df.index.get_indexer(idx)
        streak = 0
        for p in pos_idx:
            if is_home_arr[p] == 0:
                streak += 1
                road_streaks[p] = streak
            else:
                streak = 0
                road_streaks[p] = 0
    df["road_streak"] = road_streaks

    # Rolling L10 team offense & defense (strictly prior games)
    grp = df.groupby("team_id", group_keys=False)
    df["team_l10_xg_for_per_game"] = grp["xg_for"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    df["team_l10_goals_for_per_game"] = grp["goals_for"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )

    df["opp_l10_xga_per_game"] = grp["xg_against"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    df["opp_l10_xga_5v5_per_game"] = grp["xg_5v5_against"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    df["opp_l10_xga_pk_per_game"] = grp["xg_pk_against"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    df["opp_l10_ga_per_game"] = grp["goals_against"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    df["opp_l10_hd_against_per_game"] = grp["hd_against"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    df["save_resid"] = df["goals_against"] - df["xg_against"]
    df["opp_l10_save_resid_per_game"] = grp["save_resid"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    df["opp_l10_penalties_taken_per_game"] = grp["penalties_taken"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )

    # Season-to-date team defense & penalties (strictly prior games in same season)
    szn_grp = df.groupby(["team_id", "season"], group_keys=False)
    df["opp_szn_xga_per_game"] = szn_grp["xg_against"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    df["opp_szn_ga_per_game"] = szn_grp["goals_against"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    df["opp_szn_penalties_taken_per_game"] = szn_grp["penalties_taken"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )

    return df


def _compute_goalie_features(goalie_games: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-game lagged starting goalie GSAx and SV% per (game_id, team_id)."""
    if goalie_games is None or goalie_games.empty:
        return pd.DataFrame(
            columns=["game_id", "opponent_team_id", "opp_goalie_l10_gsax", "opp_goalie_szn_gsax", "opp_goalie_l10_sv_pct"]
        )

    gg = goalie_games.sort_values(["goalie_id", "game_date", "game_id"]).copy()
    gg["gsax"] = gg["xga_faced"] - gg["goals_allowed"]

    g_grp = gg.groupby("goalie_id", group_keys=False)
    gg["opp_goalie_l10_gsax"] = g_grp["gsax"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    l10_ga = g_grp["goals_allowed"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    l10_sf = g_grp["shots_faced"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    gg["opp_goalie_l10_sv_pct"] = np.where(l10_sf > 0, 1.0 - (l10_ga / l10_sf), np.nan)

    gs_grp = gg.groupby(["goalie_id", "season"], group_keys=False)
    gg["opp_goalie_szn_gsax"] = gs_grp["gsax"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())

    # Pick the starting goalie per (game_id, team_id) = highest shots_faced in that game
    starters = (
        gg.sort_values(["game_id", "team_id", "shots_faced"], ascending=[True, True, False])
        .drop_duplicates(["game_id", "team_id"])
        .rename(columns={"team_id": "opponent_team_id"})
    )
    return starters[
        ["game_id", "opponent_team_id", "opp_goalie_l10_gsax", "opp_goalie_szn_gsax", "opp_goalie_l10_sv_pct"]
    ]


def build_goal_scorer_feature_table(
    skater_games: pd.DataFrame,
    team_games: pd.DataFrame,
    players: pd.DataFrame,
    min_prior_games: int = 3,
    goalie_games: pd.DataFrame | None = None,
    game_odds: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build strictly pre-game Player Goal Scorer feature table from exported base datasets.

    Parameters
    ----------
    min_prior_games : int
        Minimum number of prior career games in the dataset required to keep a row.
    """
    sk = skater_games.sort_values(["player_id", "game_date", "game_id"]).copy()
    sk["sog_2plus"] = (sk["shots_on_goal"] >= 2).astype(float)
    sk["sog_3plus"] = (sk["shots_on_goal"] >= 3).astype(float)
    sk["finishing_resid"] = sk["goals"] - sk["xg"]

    p_grp = sk.groupby("player_id", group_keys=False)

    # L5 rolling sums (strictly shifted by 1 game)
    l5_toi = p_grp["toi_sec"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    l5_pp_toi = p_grp["pp_toi_sec"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    sk["sk_l5_toi_min"] = p_grp["toi_sec"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean()) / 60.0
    sk["sk_l5_pp_toi_pct"] = np.where(l5_toi > 0, l5_pp_toi / l5_toi, np.nan)

    for raw_col, feat_col in [
        ("xg", "sk_l5_xg_per_60"),
        ("xg_5v5", "sk_l5_xg_5v5_per_60"),
        ("xg_pp", "sk_l5_xg_pp_per_60"),
        ("goals", "sk_l5_goals_per_60"),
        ("shots_on_goal", "sk_l5_sog_per_60"),
        ("fenwick", "sk_l5_fenwick_per_60"),
        ("corsi", "sk_l5_corsi_per_60"),
        ("hd_chances", "sk_l5_hd_per_60"),
        ("sc_chances", "sk_l5_sc_per_60"),
        ("slot_chances", "sk_l5_slot_per_60"),
        ("rush_chances", "sk_l5_rush_per_60"),
    ]:
        l5_num = p_grp[raw_col].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
        sk[feat_col] = _safe_per_60(l5_num, l5_toi)

    # L10 rolling sums & consistency floor
    l10_toi = p_grp["toi_sec"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    l10_pp_toi = p_grp["pp_toi_sec"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    sk["sk_l10_pp_toi_pct"] = np.where(l10_toi > 0, l10_pp_toi / l10_toi, np.nan)

    for raw_col, feat_col in [
        ("xg", "sk_l10_xg_per_60"),
        ("goals", "sk_l10_goals_per_60"),
        ("shots_on_goal", "sk_l10_sog_per_60"),
    ]:
        l10_num = p_grp[raw_col].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
        sk[feat_col] = _safe_per_60(l10_num, l10_toi)

    sk["sk_l10_sog_2plus_rate"] = p_grp["sog_2plus"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    sk["sk_l10_sog_3plus_rate"] = p_grp["sog_3plus"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    sk["sk_l10_goal_rate"] = p_grp["scored"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    sk["sk_l10_finishing_resid"] = p_grp["finishing_resid"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )

    # Season-to-date rolling (strictly prior games in same season)
    szn_grp = sk.groupby(["player_id", "season"], group_keys=False)
    sk["sk_szn_games_played"] = szn_grp.cumcount()
    sk["career_prior_games"] = p_grp.cumcount()

    szn_toi = szn_grp["toi_sec"].transform(lambda s: s.shift(1).expanding(min_periods=1).sum())
    szn_pp_toi = szn_grp["pp_toi_sec"].transform(lambda s: s.shift(1).expanding(min_periods=1).sum())
    sk["sk_szn_toi_min"] = szn_grp["toi_sec"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean()) / 60.0
    sk["sk_szn_pp_toi_pct"] = np.where(szn_toi > 0, szn_pp_toi / szn_toi, np.nan)
    sk["sk_szn_finishing_resid"] = szn_grp["finishing_resid"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )

    for raw_col, feat_col in [
        ("xg", "sk_szn_xg_per_60"),
        ("xg_5v5", "sk_szn_xg_5v5_per_60"),
        ("xg_pp", "sk_szn_xg_pp_per_60"),
        ("goals", "sk_szn_goals_per_60"),
        ("shots_on_goal", "sk_szn_sog_per_60"),
    ]:
        szn_num = szn_grp[raw_col].transform(lambda s: s.shift(1).expanding(min_periods=1).sum())
        sk[feat_col] = _safe_per_60(szn_num, szn_toi)

    # Team & Opponent Pre-Game Features
    tg = _compute_team_schedule_features(team_games)

    own_team_cols = tg[
        [
            "game_id",
            "team_id",
            "days_rest",
            "is_b2b",
            "is_3_in_4",
            "games_last_4d",
            "games_last_7d",
            "team_l10_xg_for_per_game",
            "team_l10_goals_for_per_game",
        ]
    ].rename(
        columns={
            "days_rest": "team_days_rest",
            "is_b2b": "team_is_b2b",
            "is_3_in_4": "team_is_3_in_4",
            "games_last_4d": "team_games_last_4d",
            "games_last_7d": "team_games_last_7d",
        }
    )

    opp_team_cols = tg[
        [
            "game_id",
            "team_id",
            "days_rest",
            "is_b2b",
            "is_3_in_4",
            "games_last_4d",
            "road_streak",
            "opp_l10_xga_per_game",
            "opp_szn_xga_per_game",
            "opp_l10_xga_5v5_per_game",
            "opp_l10_xga_pk_per_game",
            "opp_l10_ga_per_game",
            "opp_szn_ga_per_game",
            "opp_l10_hd_against_per_game",
            "opp_l10_save_resid_per_game",
            "opp_l10_penalties_taken_per_game",
            "opp_szn_penalties_taken_per_game",
        ]
    ].rename(
        columns={
            "team_id": "opponent_team_id",
            "days_rest": "opp_days_rest",
            "is_b2b": "opp_is_b2b",
            "is_3_in_4": "opp_is_3_in_4",
            "games_last_4d": "opp_games_last_4d",
            "road_streak": "opp_road_streak",
        }
    )

    sk = sk.merge(own_team_cols, on=["game_id", "team_id"], how="left")
    sk = sk.merge(opp_team_cols, on=["game_id", "opponent_team_id"], how="left")
    sk["rest_diff"] = sk["team_days_rest"] - sk["opp_days_rest"]

    # Starting Goalie Pre-Game Features
    goalie_feats = _compute_goalie_features(goalie_games)
    if not goalie_feats.empty:
        sk = sk.merge(goalie_feats, on=["game_id", "opponent_team_id"], how="left")
    else:
        sk["opp_goalie_l10_gsax"] = np.nan
        sk["opp_goalie_szn_gsax"] = np.nan
        sk["opp_goalie_l10_sv_pct"] = np.nan

    # Market Odds Features (game O/U, team implied total, win prob)
    if game_odds is not None and not game_odds.empty:
        odds_by_gid = game_odds.dropna(subset=["game_id"]).drop_duplicates("game_id")
        if not odds_by_gid.empty:
            sk = sk.merge(
                odds_by_gid[
                    [
                        "game_id",
                        "over_under",
                        "home_implied_total",
                        "away_implied_total",
                        "home_implied_prob",
                        "away_implied_prob",
                    ]
                ],
                on="game_id",
                how="left",
            )
            sk["game_over_under"] = sk["over_under"]
            sk["team_implied_total"] = np.where(
                sk["is_home"] == 1, sk["home_implied_total"], sk["away_implied_total"]
            )
            sk["team_implied_prob"] = np.where(
                sk["is_home"] == 1, sk["home_implied_prob"], sk["away_implied_prob"]
            )
            sk.drop(
                columns=[
                    "over_under",
                    "home_implied_total",
                    "away_implied_total",
                    "home_implied_prob",
                    "away_implied_prob",
                ],
                inplace=True,
            )
        else:
            sk["game_over_under"] = np.nan
            sk["team_implied_total"] = np.nan
            sk["team_implied_prob"] = np.nan
    else:
        sk["game_over_under"] = np.nan
        sk["team_implied_total"] = np.nan
        sk["team_implied_prob"] = np.nan

    # Linemate Quality (lagged sk_l10_xg_per_60 of top-2 shift-overlap teammates)
    if "top_linemate_1_id" in sk.columns and "top_linemate_2_id" in sk.columns:
        lm_lookup = sk[["game_id", "player_id", "sk_l10_xg_per_60"]].rename(
            columns={"player_id": "lm_id", "sk_l10_xg_per_60": "lm_xg60"}
        )
        m1 = sk[["game_id", "top_linemate_1_id"]].merge(
            lm_lookup, left_on=["game_id", "top_linemate_1_id"], right_on=["game_id", "lm_id"], how="left"
        )["lm_xg60"].to_numpy()
        m2 = sk[["game_id", "top_linemate_2_id"]].merge(
            lm_lookup, left_on=["game_id", "top_linemate_2_id"], right_on=["game_id", "lm_id"], how="left"
        )["lm_xg60"].to_numpy()
        sk["linemate_l10_xg_per_60"] = np.nanmean(np.vstack([m1, m2]), axis=0)
    else:
        sk["linemate_l10_xg_per_60"] = np.nan

    # Interactions
    sk["pp_opportunity_matchup"] = sk["sk_l10_pp_toi_pct"] * sk["opp_l10_penalties_taken_per_game"]
    sk["pp_xg_x_opp_pk_xga"] = sk["sk_szn_xg_pp_per_60"] * sk["opp_l10_xga_pk_per_game"]
    sk["xg_x_opp_xga"] = sk["sk_l10_xg_per_60"] * sk["opp_l10_xga_per_game"]

    # Player bio
    bio = players[["player_id", "position", "birth_date"]].drop_duplicates("player_id")
    sk = sk.merge(bio, on="player_id", how="left")
    pos_upper = sk["position"].fillna("").str.upper()
    sk["pos_C"] = (pos_upper == "C").astype(int)
    sk["pos_W"] = pos_upper.isin(["L", "R", "LW", "RW", "W"]).astype(int)
    sk["pos_D"] = (pos_upper == "D").astype(int)

    game_dt = pd.to_datetime(sk["game_date"], errors="coerce")
    birth_dt = pd.to_datetime(sk["birth_date"], errors="coerce")
    sk["player_age"] = (game_dt - birth_dt).dt.days / 365.25

    # Proxy for ppLine (PP1 = top 5 in L5 PP TOI% on team) and line (F1-F4 = forward rank by L5 EV TOI)
    sk["_l5_pp_toi_for_rank"] = sk["sk_l5_pp_toi_pct"].fillna(-1.0)
    sk["pp_unit_rank"] = (
        sk.groupby(["game_id", "team_id"])["_l5_pp_toi_for_rank"]
        .rank(method="first", ascending=False)
        .astype("float32")
    )
    sk["is_pp1_proxy"] = ((sk["pp_unit_rank"] <= 5) & (sk["sk_l5_pp_toi_pct"].fillna(0) > 0)).astype(int)

    sk["_l5_ev_toi_for_rank"] = np.where(
        sk["pos_D"] == 0,
        (sk["sk_l5_toi_min"] * (1.0 - sk["sk_l5_pp_toi_pct"].fillna(0.0))).fillna(-1.0),
        -999.0,
    )
    fwd_rank = (
        sk.groupby(["game_id", "team_id"])["_l5_ev_toi_for_rank"]
        .rank(method="first", ascending=False)
    )
    sk["ev_line_rank"] = np.where(
        sk["pos_D"] == 0,
        np.ceil(fwd_rank / 3.0).clip(lower=1, upper=4),
        5.0,
    ).astype("float32")
    sk["is_f1_proxy"] = ((sk["pos_D"] == 0) & (sk["ev_line_rank"] == 1)).astype(int)
    sk["is_top6_proxy"] = ((sk["pos_D"] == 0) & (sk["ev_line_rank"] <= 2)).astype(int)

    if min_prior_games > 0:
        sk = sk[sk["career_prior_games"] >= min_prior_games].copy()

    keep_cols = [
        "game_id",
        "season",
        "game_date",
        "player_id",
        "team_id",
        "opponent_team_id",
        "goals",
        "scored",
        *GOAL_SCORER_FEATURE_COLUMNS,
    ]
    out = sk[keep_cols].sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    for col in GOAL_SCORER_FEATURE_COLUMNS:
        out[col] = out[col].astype("float32")
    return out


def run_feature_build(data_dir: Path = DATA_DIR, min_prior_games: int = 3) -> Path:
    """Read exported Parquet tables and write goal_scorer_dataset.parquet."""
    skater_games = pd.read_parquet(data_dir / "skater_games.parquet")
    team_games = pd.read_parquet(data_dir / "team_games.parquet")
    players = pd.read_parquet(data_dir / "players.parquet")
    goalie_path = data_dir / "goalie_games.parquet"
    goalie_games = pd.read_parquet(goalie_path) if goalie_path.exists() else None
    odds_path = data_dir / "game_odds.parquet"
    game_odds = pd.read_parquet(odds_path) if odds_path.exists() else None

    feat_df = build_goal_scorer_feature_table(
        skater_games=skater_games,
        team_games=team_games,
        players=players,
        min_prior_games=min_prior_games,
        goalie_games=goalie_games,
        game_odds=game_odds,
    )
    out_path = data_dir / "goal_scorer_dataset.parquet"
    feat_df.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    path = run_feature_build()
    print(f"Wrote Player Goal Scorer dataset to {path}")
