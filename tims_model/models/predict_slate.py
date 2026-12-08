"""Live slate inference using the Player Goal Scorer Model, Anytime Goal Scorer odds blend, and Lineup Streak Optimizer."""

from __future__ import annotations

import json
import pickle
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from tims_model.config import MODELS_DIR, get_database_url
from tims_model.data.export_from_db import _merge_intervals, _overlap_seconds, compute_pp_intervals_by_team
from tims_model.features.build_goal_scorer_features import GOAL_SCORER_FEATURE_COLUMNS, build_goal_scorer_feature_table
from tims_model.models.lineup_combinations import LINEUP_OPTIMIZER_FEATURE_COLUMNS, build_combinations_from_scored_slates


def _load_artifacts(models_dir: Path = MODELS_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    s1_path = models_dir / "goal_scorer_xgb_calibrated.pkl"
    s2_path = models_dir / "lineup_optimizer_mlp.pkl"
    if not s1_path.exists() or not s2_path.exists():
        raise FileNotFoundError(
            "Trained Player Goal Scorer / Lineup Streak Optimizer artifacts not found in nhl-tims-model/models/. "
            "Run train_pipeline.py first."
        )
    with open(s1_path, "rb") as fh:
        s1_art = pickle.load(fh)
    # Compatibility shim when unpickling sklearn 1.8 LogisticRegression on sklearn 1.7 (Python 3.10)
    base_est = s1_art.get("base_estimator")
    logit_pipe = getattr(base_est, "logit_model", None)
    if logit_pipe is not None and hasattr(logit_pipe, "steps"):
        lr = logit_pipe.steps[-1][1]
        if not hasattr(lr, "multi_class"):
            lr.multi_class = "auto"
    with open(s2_path, "rb") as fh:
        s2_art = pickle.load(fh)
    return s1_art, s2_art


def recommend_slate(
    tims_slate_rows: list[dict[str, Any]],
    slate_date: str,
    top_n: int = 10,
    models_dir: Path = MODELS_DIR,
    database_url: str | None = None,
) -> dict[str, Any]:
    """
    Score today's Tim Hortons Pick 1/2/3 pools and rank the top 3-player combinations.
    """
    s1_art, s2_art = _load_artifacts(models_dir=models_dir)
    if not tims_slate_rows:
        return {
            "slate_date": slate_date,
            "top_combinations": [],
            "tier_rankings": {"pick_1": [], "pick_2": [], "pick_3": []},
        }

    slate_df = pd.DataFrame(tims_slate_rows)
    slate_df = slate_df[slate_df["nhl_player_id"].notna()].copy()
    if slate_df.empty:
        return {
            "slate_date": slate_date,
            "top_combinations": [],
            "tier_rankings": {"pick_1": [], "pick_2": [], "pick_3": []},
        }

    slate_df["nhl_player_id"] = slate_df["nhl_player_id"].astype(int)
    slate_df["slate_date"] = slate_date
    slate_df["scored"] = 0

    player_ids = sorted(slate_df["nhl_player_id"].unique().tolist())
    lookback_start = (date.fromisoformat(slate_date) - timedelta(days=180)).isoformat()

    engine = create_engine(database_url or get_database_url(), future=True, pool_pre_ping=True)
    with engine.connect() as conn:
        teams_df = pd.read_sql(
            text("SELECT team_id, team_abbrev FROM teams"),
            conn,
        )
        players_df = pd.read_sql(
            text(
                "SELECT player_id, position, birth_date FROM players WHERE player_id = ANY(:pids)"
                if engine.dialect.name == "postgresql"
                else f"SELECT player_id, position, birth_date FROM players WHERE player_id IN ({','.join(map(str, player_ids))})"
            ),
            conn,
            params={"pids": player_ids} if engine.dialect.name == "postgresql" else None,
        )
        games_df = pd.read_sql(
            text(
                """
                SELECT game_id, season, game_date, home_team_id, away_team_id,
                       home_team, away_team, home_score, away_score
                FROM games
                WHERE game_date >= :start_date
                  AND game_date < :slate_date
                  AND game_state IN ('OFF', 'FINAL')
                ORDER BY game_date, game_id
                """
            ),
            conn,
            params={"start_date": lookback_start, "slate_date": slate_date},
        )

        if games_df.empty:
            raise ValueError(f"No historical games found before {slate_date} for live feature computation.")

        game_ids = games_df["game_id"].astype(int).tolist()
        if engine.dialect.name == "postgresql":
            sk_shots = pd.read_sql(
                text(
                    """
                    SELECT
                        s.game_id, s.season, s.game_date,
                        COALESCE(s.shooting_player_id, s.scoring_player_id) AS player_id,
                        s.team_id, s.side,
                        SUM(CASE WHEN s.shot_made = 1 THEN 1 ELSE 0 END) AS goals,
                        SUM(CASE WHEN s.type_desc_key IN ('shot-on-goal', 'goal') THEN 1 ELSE 0 END) AS shots_on_goal,
                        SUM(CASE WHEN s.type_desc_key IN ('shot-on-goal', 'goal', 'missed-shot') THEN 1 ELSE 0 END) AS fenwick,
                        SUM(CASE WHEN s.type_desc_key IN ('shot-on-goal', 'goal', 'missed-shot', 'blocked-shot') THEN 1 ELSE 0 END) AS corsi,
                        SUM(COALESCE(s.xg, 0.0)) AS xg,
                        SUM(CASE WHEN s.is_5v5 = 1 THEN COALESCE(s.xg, 0.0) ELSE 0.0 END) AS xg_5v5,
                        SUM(CASE WHEN
                            (s.side = 'home' AND CAST(SUBSTR(s.situation_code, 3, 1) AS INTEGER) > CAST(SUBSTR(s.situation_code, 2, 1) AS INTEGER)) OR
                            (s.side = 'away' AND CAST(SUBSTR(s.situation_code, 2, 1) AS INTEGER) > CAST(SUBSTR(s.situation_code, 3, 1) AS INTEGER))
                            THEN COALESCE(s.xg, 0.0) ELSE 0.0 END) AS xg_pp,
                        SUM(CASE WHEN s.is_hd = 1 THEN 1 ELSE 0 END) AS hd_chances,
                        SUM(CASE WHEN s.is_sc = 1 THEN 1 ELSE 0 END) AS sc_chances,
                        SUM(CASE WHEN s.is_slot = 1 THEN 1 ELSE 0 END) AS slot_chances,
                        SUM(CASE WHEN s.is_home_plate = 1 THEN 1 ELSE 0 END) AS home_plate_chances,
                        SUM(CASE WHEN s.is_rush = 1 THEN 1 ELSE 0 END) AS rush_chances
                    FROM shots s
                    WHERE s.game_id = ANY(:gids)
                      AND COALESCE(s.shooting_player_id, s.scoring_player_id) = ANY(:pids)
                    GROUP BY s.game_id, s.season, s.game_date, COALESCE(s.shooting_player_id, s.scoring_player_id), s.team_id, s.side
                    """
                ),
                conn,
                params={"gids": game_ids, "pids": player_ids},
            )
            shifts_df = pd.read_sql(
                text(
                    """
                    SELECT game_id, player_id, team_id, period, start_seconds, end_seconds, duration_sec
                    FROM shifts
                    WHERE game_id = ANY(:gids)
                      AND player_id = ANY(:pids)
                      AND duration_sec > 0
                    """
                ),
                conn,
                params={"gids": game_ids, "pids": player_ids},
            )
            team_shots = pd.read_sql(
                text(
                    """
                    SELECT
                        s.game_id, s.team_id,
                        SUM(CASE WHEN s.type_desc_key IN ('shot-on-goal', 'goal') THEN 1 ELSE 0 END) AS sog_for,
                        SUM(COALESCE(s.xg, 0.0)) AS xg_for,
                        SUM(CASE WHEN s.is_5v5 = 1 THEN COALESCE(s.xg, 0.0) ELSE 0.0 END) AS xg_5v5_for,
                        SUM(CASE WHEN
                            (s.side = 'home' AND CAST(SUBSTR(s.situation_code, 3, 1) AS INTEGER) > CAST(SUBSTR(s.situation_code, 2, 1) AS INTEGER)) OR
                            (s.side = 'away' AND CAST(SUBSTR(s.situation_code, 2, 1) AS INTEGER) > CAST(SUBSTR(s.situation_code, 3, 1) AS INTEGER))
                            THEN COALESCE(s.xg, 0.0) ELSE 0.0 END) AS xg_pp_for,
                        SUM(CASE WHEN s.is_hd = 1 THEN 1 ELSE 0 END) AS hd_for,
                        SUM(CASE WHEN s.is_sc = 1 THEN 1 ELSE 0 END) AS sc_for
                    FROM shots s
                    WHERE s.game_id = ANY(:gids)
                    GROUP BY s.game_id, s.team_id
                    """
                ),
                conn,
                params={"gids": game_ids},
            )
            pbp_df = pd.read_sql(
                text(
                    """
                    SELECT game_id, event_owner_team_id, period_number, time_in_period, type_desc_key, payload_json
                    FROM nhl_playbyplay
                    WHERE game_id = ANY(:gids)
                      AND type_desc_key IN ('penalty', 'goal')
                    """
                ),
                conn,
                params={"gids": game_ids},
            )
            goalie_hist = pd.read_sql(
                text(
                    """
                    SELECT
                        s.game_id,
                        g.season,
                        g.game_date,
                        CASE WHEN s.team_id = g.home_team_id THEN g.away_team_id ELSE g.home_team_id END AS team_id,
                        CAST(p.payload_json::jsonb -> 'details' ->> 'goalieInNetId' AS INTEGER) AS goalie_id,
                        COUNT(*) AS shots_faced,
                        SUM(CASE WHEN s.shot_made = 1 THEN 1 ELSE 0 END) AS goals_allowed,
                        SUM(COALESCE(s.xg, 0.0)) AS xga_faced
                    FROM shots s
                    JOIN nhl_playbyplay p
                      ON s.game_id = p.game_id
                     AND s.nhl_event_id = p.event_id
                    JOIN games g ON g.game_id = s.game_id
                    WHERE s.game_id = ANY(:gids)
                      AND s.type_desc_key IN ('shot-on-goal', 'goal')
                      AND (p.payload_json::jsonb -> 'details' ->> 'goalieInNetId') IS NOT NULL
                    GROUP BY s.game_id, g.season, g.game_date,
                             CASE WHEN s.team_id = g.home_team_id THEN g.away_team_id ELSE g.home_team_id END,
                             CAST(p.payload_json::jsonb -> 'details' ->> 'goalieInNetId' AS INTEGER)
                    """
                ),
                conn,
                params={"gids": game_ids},
            )
        else:
            raise NotImplementedError("Live inference expects PostgreSQL backend.")

    # Compute skater TOI & PP TOI
    game_teams_map = {
        int(r.game_id): (int(r.home_team_id), int(r.away_team_id))
        for r in games_df.itertuples(index=False)
    }
    pbp_by_game = {gid: grp for gid, grp in pbp_df.groupby("game_id")}
    toi_agg = (
        shifts_df.groupby(["game_id", "player_id", "team_id"], as_index=False)["duration_sec"]
        .sum()
        .rename(columns={"duration_sec": "toi_sec"})
    )
    pp_records: list[tuple[int, int, int, int]] = []
    for gid, g_shifts in shifts_df.groupby("game_id"):
        gid_int = int(gid)
        pair = game_teams_map.get(gid_int)
        g_pbp = pbp_by_game.get(gid_int)
        if not pair or g_pbp is None or g_pbp.empty:
            continue
        pp_map = compute_pp_intervals_by_team(g_pbp, pair[0], pair[1])
        for (pid, tid, period), p_shifts in g_shifts.groupby(["player_id", "team_id", "period"]):
            pp_iv = pp_map.get((int(tid), int(period)))
            if not pp_iv:
                continue
            sh_iv = _merge_intervals(list(zip(p_shifts["start_seconds"].astype(int), p_shifts["end_seconds"].astype(int))))
            ov = _overlap_seconds(sh_iv, pp_iv)
            if ov > 0:
                pp_records.append((gid_int, int(pid), int(tid), ov))

    if pp_records:
        pp_df = (
            pd.DataFrame(pp_records, columns=["game_id", "player_id", "team_id", "pp_toi_sec"])
            .groupby(["game_id", "player_id", "team_id"], as_index=False)["pp_toi_sec"]
            .sum()
        )
        toi_agg = toi_agg.merge(pp_df, on=["game_id", "player_id", "team_id"], how="left")
        toi_agg["pp_toi_sec"] = toi_agg["pp_toi_sec"].fillna(0).astype(int)
    else:
        toi_agg["pp_toi_sec"] = 0

    skater_hist = toi_agg.merge(
        games_df[["game_id", "season", "game_date", "home_team_id", "away_team_id"]],
        on="game_id",
        how="inner",
    )
    skater_hist["is_home"] = (skater_hist["team_id"] == skater_hist["home_team_id"]).astype(int)
    skater_hist["opponent_team_id"] = np.where(
        skater_hist["is_home"] == 1, skater_hist["away_team_id"], skater_hist["home_team_id"]
    )
    metric_cols = [
        "goals", "shots_on_goal", "fenwick", "corsi",
        "xg", "xg_5v5", "xg_pp", "hd_chances", "sc_chances",
        "slot_chances", "home_plate_chances", "rush_chances",
    ]
    if not sk_shots.empty:
        skater_hist = skater_hist.merge(
            sk_shots[["game_id", "player_id", "team_id", *metric_cols]],
            on=["game_id", "player_id", "team_id"],
            how="left",
        )
    for c in metric_cols:
        if c not in skater_hist.columns:
            skater_hist[c] = 0
        skater_hist[c] = skater_hist[c].fillna(0)
    skater_hist["scored"] = (skater_hist["goals"] >= 1).astype(int)
    skater_hist.drop(columns=["home_team_id", "away_team_id"], inplace=True)

    # Build team_games history
    home_rows = games_df[["game_id", "season", "game_date", "home_team_id", "away_team_id", "home_team", "home_score", "away_score"]].rename(
        columns={"home_team_id": "team_id", "away_team_id": "opponent_team_id", "home_team": "team_abbrev", "home_score": "goals_for", "away_score": "goals_against"}
    )
    home_rows["is_home"] = 1
    away_rows = games_df[["game_id", "season", "game_date", "away_team_id", "home_team_id", "away_team", "away_score", "home_score"]].rename(
        columns={"away_team_id": "team_id", "home_team_id": "opponent_team_id", "away_team": "team_abbrev", "away_score": "goals_for", "home_score": "goals_against"}
    )
    away_rows["is_home"] = 0
    team_hist = pd.concat([home_rows, away_rows], ignore_index=True)

    if not team_shots.empty:
        team_hist = team_hist.merge(team_shots, on=["game_id", "team_id"], how="left")
        opp_shots = team_shots.rename(
            columns={
                "team_id": "opponent_team_id",
                "sog_for": "sog_against",
                "xg_for": "xg_against",
                "xg_5v5_for": "xg_5v5_against",
                "xg_pp_for": "xg_pk_against",
                "hd_for": "hd_against",
                "sc_for": "sc_against",
            }
        )
        team_hist = team_hist.merge(opp_shots, on=["game_id", "opponent_team_id"], how="left")

    pen_only = pbp_df[pbp_df["type_desc_key"] == "penalty"].copy()
    if not pen_only.empty:
        pen_only["pen_min"] = pen_only["payload_json"].apply(
            lambda s: int((json.loads(s).get("details") or {}).get("duration") or 0) if s else 0
        )
        team_pens = (
            pen_only.dropna(subset=["event_owner_team_id"])
            .groupby(["game_id", "event_owner_team_id"], as_index=False)
            .agg(penalties_taken=("pen_min", "count"))
            .rename(columns={"event_owner_team_id": "team_id"})
        )
        team_pens["team_id"] = team_pens["team_id"].astype(int)
        team_hist = team_hist.merge(team_pens, on=["game_id", "team_id"], how="left")
    else:
        team_hist["penalties_taken"] = 0

    for c in team_hist.columns:
        if c not in ("game_id", "season", "game_date", "team_id", "opponent_team_id", "team_abbrev", "is_home"):
            team_hist[c] = team_hist[c].fillna(0)

    # Append synthetic placeholder rows for today's slate_date
    abbrev_to_id = {str(r.team_abbrev).upper(): int(r.team_id) for r in teams_df.itertuples(index=False) if r.team_abbrev}
    latest_season = str(games_df["season"].max())
    synth_game_base = 999_000_000

    synth_sk_rows = []
    synth_team_rows = []
    seen_teams = set()
    for idx, r in enumerate(slate_df.itertuples(index=False)):
        tid = abbrev_to_id.get(str(r.team_abbrev or "").upper())
        oid = abbrev_to_id.get(str(r.opponent_abbrev or "").upper())
        if tid is None or oid is None:
            continue
        gid = synth_game_base + min(tid, oid) * 100 + max(tid, oid)
        is_home = 1 if str(r.home_away or "").upper() == "HOME" else 0
        synth_sk_rows.append(
            {
                "game_id": gid,
                "season": latest_season,
                "game_date": slate_date,
                "player_id": int(r.nhl_player_id),
                "team_id": tid,
                "opponent_team_id": oid,
                "is_home": is_home,
                "toi_sec": 0,
                "pp_toi_sec": 0,
                **{c: 0 for c in metric_cols},
                "scored": 0,
            }
        )
        if tid not in seen_teams:
            seen_teams.add(tid)
            synth_team_rows.append(
                {
                    "game_id": gid,
                    "season": latest_season,
                    "game_date": slate_date,
                    "team_id": tid,
                    "opponent_team_id": oid,
                    "team_abbrev": str(r.team_abbrev).upper(),
                    "is_home": is_home,
                    "goals_for": 0,
                    "goals_against": 0,
                    "sog_for": 0,
                    "xg_for": 0.0,
                    "xg_5v5_for": 0.0,
                    "xg_pp_for": 0.0,
                    "hd_for": 0,
                    "sc_for": 0,
                    "sog_against": 0,
                    "xg_against": 0.0,
                    "xg_5v5_against": 0.0,
                    "xg_pk_against": 0.0,
                    "hd_against": 0,
                    "sc_against": 0,
                    "penalties_taken": 0,
                }
            )
        if oid not in seen_teams:
            seen_teams.add(oid)
            synth_team_rows.append(
                {
                    "game_id": gid,
                    "season": latest_season,
                    "game_date": slate_date,
                    "team_id": oid,
                    "opponent_team_id": tid,
                    "team_abbrev": str(r.opponent_abbrev).upper(),
                    "is_home": 1 - is_home,
                    "goals_for": 0,
                    "goals_against": 0,
                    "sog_for": 0,
                    "xg_for": 0.0,
                    "xg_5v5_for": 0.0,
                    "xg_pp_for": 0.0,
                    "hd_for": 0,
                    "sc_for": 0,
                    "sog_against": 0,
                    "xg_against": 0.0,
                    "xg_5v5_against": 0.0,
                    "xg_pk_against": 0.0,
                    "hd_against": 0,
                    "sc_against": 0,
                    "penalties_taken": 0,
                }
            )

    if not synth_sk_rows:
        return {
            "slate_date": slate_date,
            "top_combinations": [],
            "tier_rankings": {"pick_1": [], "pick_2": [], "pick_3": []},
        }

    full_sk = pd.concat([skater_hist, pd.DataFrame(synth_sk_rows)], ignore_index=True)
    full_tg = pd.concat([team_hist, pd.DataFrame(synth_team_rows)], ignore_index=True)

    # Projected-starter heuristic for today's slate:
    # Use team's most recent starter when rested, or secondary/backup goalie on a back-to-back.
    synth_goalie_rows = []
    if not goalie_hist.empty:
        starters_hist = (
            goalie_hist.sort_values(["game_id", "team_id", "shots_faced"], ascending=[True, True, False])
            .drop_duplicates(["game_id", "team_id"])
        )
        yesterday_iso = (date.fromisoformat(slate_date) - timedelta(days=1)).isoformat()
        for t_row in synth_team_rows:
            oid = int(t_row["team_id"])
            gid = int(t_row["game_id"])
            t_starters = starters_hist[starters_hist["team_id"] == oid].sort_values(
                ["game_date", "game_id"], ascending=False
            )
            if t_starters.empty:
                continue
            recent_gid = int(t_starters.iloc[0]["goalie_id"])
            is_b2b = str(t_starters.iloc[0]["game_date"]) == yesterday_iso
            proj_gid = recent_gid
            if is_b2b:
                alt = t_starters[t_starters["goalie_id"] != recent_gid]
                if not alt.empty:
                    proj_gid = int(alt.iloc[0]["goalie_id"])
            synth_goalie_rows.append(
                {
                    "game_id": gid,
                    "season": latest_season,
                    "game_date": slate_date,
                    "team_id": oid,
                    "goalie_id": proj_gid,
                    "shots_faced": 1,
                    "goals_allowed": 0,
                    "xga_faced": 0.0,
                }
            )

    full_gg = (
        pd.concat([goalie_hist, pd.DataFrame(synth_goalie_rows)], ignore_index=True)
        if synth_goalie_rows
        else goalie_hist
    )

    # Fetch / load live ESPN DraftKings odds for today's slate
    synth_odds_rows = []
    try:
        with engine.connect() as conn:
            odds_db = pd.read_sql(
                text(
                    "SELECT home_team_abbrev, away_team_abbrev, over_under, "
                    "home_implied_total, away_implied_total, home_implied_prob, away_implied_prob "
                    "FROM game_odds WHERE game_date = :gd"
                ),
                conn,
                params={"gd": slate_date},
            )
    except Exception:
        odds_db = pd.DataFrame()

    if odds_db.empty:
        try:
            from routers.services.odds_service import fetch_espn_live_odds, save_game_odds

            live_recs = fetch_espn_live_odds(slate_date=slate_date)
            if live_recs:
                save_game_odds(live_recs)
                odds_db = pd.DataFrame(live_recs)
        except Exception:
            odds_db = pd.DataFrame()

    if not odds_db.empty:
        odds_lookup = {
            (str(r.home_team_abbrev).upper(), str(r.away_team_abbrev).upper()): r
            for r in odds_db.itertuples(index=False)
        }
        seen_gids = set()
        for t_row in synth_team_rows:
            if t_row["is_home"] != 1:
                continue
            gid = int(t_row["game_id"])
            if gid in seen_gids:
                continue
            h_abbr = str(t_row["team_abbrev"]).upper()
            opp_row = next((x for x in synth_team_rows if int(x["game_id"]) == gid and x["is_home"] == 0), None)
            if not opp_row:
                continue
            a_abbr = str(opp_row["team_abbrev"]).upper()
            match = odds_lookup.get((h_abbr, a_abbr))
            if match is not None:
                seen_gids.add(gid)
                synth_odds_rows.append(
                    {
                        "game_id": gid,
                        "over_under": match.over_under,
                        "home_implied_total": match.home_implied_total,
                        "away_implied_total": match.away_implied_total,
                        "home_implied_prob": match.home_implied_prob,
                        "away_implied_prob": match.away_implied_prob,
                    }
                )

    synth_odds_df = pd.DataFrame(synth_odds_rows) if synth_odds_rows else None

    feat_all = build_goal_scorer_feature_table(
        full_sk,
        full_tg,
        players_df,
        min_prior_games=0,
        goalie_games=full_gg,
        game_odds=synth_odds_df,
    )
    today_feats = feat_all[feat_all["game_date"] == slate_date].copy()

    # Predict Player Goal Scorer probabilities (using per-tier calibrators when available)
    tier_cals = s1_art.get("tier_calibrators") or {}
    base_est = s1_art.get("base_estimator")
    today_feats["p_score"] = s1_art["calibrator"].predict_proba(today_feats[GOAL_SCORER_FEATURE_COLUMNS])[:, 1]
    if tier_cals and base_est is not None:
        today_feats["raw_p_score"] = base_est.predict_proba(today_feats[GOAL_SCORER_FEATURE_COLUMNS])[:, 1]
        scored_slates = slate_df.merge(
            today_feats[
                [
                    "player_id",
                    "p_score",
                    "raw_p_score",
                    "is_pp1_proxy",
                    "sk_l10_pp_toi_pct",
                    "opp_is_b2b",
                    "opp_l10_xga_per_game",
                    "team_l10_xg_for_per_game",
                    "opp_l10_save_resid_per_game",
                    "opp_l10_hd_against_per_game",
                    "opp_l10_penalties_taken_per_game",
                ]
            ],
            left_on="nhl_player_id",
            right_on="player_id",
            how="inner",
        )
        scored_slates["p_score"] = [
            float(tier_cals[int(r.pick_tier)].predict([r.raw_p_score])[0])
            if int(r.pick_tier) in tier_cals
            else float(r.p_score)
            for r in scored_slates.itertuples(index=False)
        ]
    else:
        scored_slates = slate_df.merge(
            today_feats[
                [
                    "player_id",
                    "p_score",
                    "is_pp1_proxy",
                    "sk_l10_pp_toi_pct",
                    "opp_is_b2b",
                    "opp_l10_xga_per_game",
                    "team_l10_xg_for_per_game",
                    "opp_l10_save_resid_per_game",
                    "opp_l10_hd_against_per_game",
                    "opp_l10_penalties_taken_per_game",
                ]
            ],
            left_on="nhl_player_id",
            right_on="player_id",
            how="inner",
        )

    # Blend Player Goal Scorer probabilities with live/cached Anytime Goal Scorer market odds (50/50)
    _PLAYER_ODDS_BLEND_WEIGHT = 0.50
    _ONE_WAY_DEVIG_FACTOR = 0.9280
    sportsbook_odds_map: dict[int, str] = {}
    try:
        with engine.connect() as conn:
            pgo_db = pd.read_sql(
                text(
                    "SELECT player_id, over_odds, raw_implied_prob, novig_implied_prob "
                    "FROM player_goal_odds WHERE game_date = :gd AND player_id IS NOT NULL"
                ),
                conn,
                params={"gd": slate_date},
            )
    except Exception:
        pgo_db = pd.DataFrame()

    need_live_pgo = pgo_db.empty
    if not need_live_pgo and slate_date >= date.today().isoformat():
        existing_pids = set(pgo_db["player_id"].dropna().astype(int).tolist())
        slate_pids = set(scored_slates["nhl_player_id"].dropna().astype(int).tolist())
        if len(slate_pids - existing_pids) > len(slate_pids) * 0.5:
            need_live_pgo = True

    if need_live_pgo:
        try:
            from routers.services.odds_service import (
                fetch_espn_live_player_goal_odds,
                save_player_goal_odds,
            )

            live_pgo = fetch_espn_live_player_goal_odds(slate_date=slate_date)
            if live_pgo:
                save_player_goal_odds(live_pgo)
                pgo_db = pd.DataFrame(live_pgo)
                pgo_db = pgo_db[pgo_db["player_id"].notna()]
        except Exception:
            if pgo_db.empty:
                pgo_db = pd.DataFrame()

    if not pgo_db.empty:
        pgo_db["market_p_goal"] = pgo_db["novig_implied_prob"].fillna(
            pgo_db["raw_implied_prob"] * _ONE_WAY_DEVIG_FACTOR
        )
        pgo_map = (
            pgo_db.dropna(subset=["player_id", "market_p_goal"])
            .drop_duplicates("player_id")
            .set_index("player_id")["market_p_goal"]
            .to_dict()
        )
        if "over_odds" in pgo_db.columns:
            for r_pgo in pgo_db.dropna(subset=["player_id", "over_odds"]).drop_duplicates("player_id").itertuples(index=False):
                ov_val = int(round(float(r_pgo.over_odds)))
                sportsbook_odds_map[int(r_pgo.player_id)] = f"+{ov_val}" if ov_val > 0 else str(ov_val)
        scored_slates["p_score"] = [
            float(
                (1.0 - _PLAYER_ODDS_BLEND_WEIGHT) * float(r.p_score)
                + _PLAYER_ODDS_BLEND_WEIGHT * float(pgo_map[int(r.player_id)])
            )
            if int(r.player_id) in pgo_map
            else float(r.p_score)
            for r in scored_slates.itertuples(index=False)
        ]

    combos = build_combinations_from_scored_slates(scored_slates, max_per_tier=None)
    if combos.empty:
        top_combos: list[dict[str, Any]] = []
    else:
        if s2_art.get("backend") == "keras_residual":
            import keras

            keras_path = models_dir / "lineup_optimizer_residual.keras"
            if not keras_path.exists():
                keras_path = Path(s2_art["keras_model_path"])
            try:
                k_model = keras.models.load_model(keras_path)
            except (TypeError, ValueError):
                from tims_model.models.lineup_optimizer_mlp import build_keras_residual_model

                k_model = build_keras_residual_model(
                    n_features=len(LINEUP_OPTIMIZER_FEATURE_COLUMNS),
                    **s2_art["keras_best_params"],
                )
                k_model.load_weights(keras_path)
            X_s = s2_art["keras_scaler"].transform(combos[LINEUP_OPTIMIZER_FEATURE_COLUMNS].to_numpy(dtype=np.float32)).astype(np.float32)
            L_in = combos[["logit_p_indep"]].to_numpy(dtype=np.float32)
            combos["mlp_prob"] = k_model.predict([L_in, X_s], batch_size=4096, verbose=0).ravel()
        else:
            model_obj = s2_art.get("sklearn_model") or s2_art.get("model")
            combos["mlp_prob"] = model_obj.predict_proba(combos[LINEUP_OPTIMIZER_FEATURE_COLUMNS].to_numpy(dtype=np.float32))[:, 1]
        combos.sort_values(["mlp_prob", "p_indep_any"], ascending=False, inplace=True)
        top_combos = [
            {
                "rank": rank_idx,
                "pick_1": {
                    "nhl_player_id": int(r.p1_id),
                    "player_name": r.p1_name,
                    "goal_probability": round(float(r.P1_prob), 4),
                    "sportsbook_goal_odds": sportsbook_odds_map.get(int(r.p1_id)),
                },
                "pick_2": {
                    "nhl_player_id": int(r.p2_id),
                    "player_name": r.p2_name,
                    "goal_probability": round(float(r.P2_prob), 4),
                    "sportsbook_goal_odds": sportsbook_odds_map.get(int(r.p2_id)),
                },
                "pick_3": {
                    "nhl_player_id": int(r.p3_id),
                    "player_name": r.p3_name,
                    "goal_probability": round(float(r.P3_prob), 4),
                    "sportsbook_goal_odds": sportsbook_odds_map.get(int(r.p3_id)),
                },
                "lineup_hit_probability": round(float(r.mlp_prob), 4),
                "independent_hit_probability": round(float(r.p_indep_any), 4),
            }
            for rank_idx, r in enumerate(combos.head(top_n).itertuples(index=False), start=1)
        ]

    tier_rankings: dict[str, list[dict[str, Any]]] = {"pick_1": [], "pick_2": [], "pick_3": []}
    for tier in (1, 2, 3):
        sub = scored_slates[scored_slates["pick_tier"] == tier].sort_values("p_score", ascending=False)
        tier_rankings[f"pick_{tier}"] = [
            {
                "nhl_player_id": int(r.nhl_player_id),
                "player_name": r.player_name,
                "team_abbrev": r.team_abbrev,
                "opponent_abbrev": r.opponent_abbrev,
                "goal_probability": round(float(r.p_score), 4),
                "sportsbook_goal_odds": sportsbook_odds_map.get(int(r.nhl_player_id)),
            }
            for r in sub.itertuples(index=False)
        ]

    return {
        "slate_date": slate_date,
        "top_combinations": top_combos,
        "tier_rankings": tier_rankings,
    }
