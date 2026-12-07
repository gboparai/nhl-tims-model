"""Export self-contained training snapshots from PostgreSQL into nhl-tims-model/data/."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from tqdm import tqdm

from tims_model.config import DATA_DIR, DEFAULT_MIN_SEASON, ensure_directories, get_database_url


def _mmss_to_sec(val: str | None) -> int:
    if not val or ":" not in str(val):
        return 0
    parts = str(val).split(":")
    try:
        return int(parts[0]) * 60 + int(parts[1])
    except ValueError:
        return 0


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    sorted_iv = sorted(intervals)
    merged: list[tuple[int, int]] = [sorted_iv[0]]
    for start, end in sorted_iv[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _overlap_seconds(
    a_intervals: list[tuple[int, int]],
    b_intervals: list[tuple[int, int]],
) -> int:
    """Compute total overlapping seconds between two sorted/merged interval lists."""
    total = 0
    i = j = 0
    while i < len(a_intervals) and j < len(b_intervals):
        a0, a1 = a_intervals[i]
        b0, b1 = b_intervals[j]
        start = max(a0, b0)
        end = min(a1, b1)
        if end > start:
            total += end - start
        if a1 < b1:
            i += 1
        else:
            j += 1
    return total


def compute_pp_intervals_by_team(
    pbp_df: pd.DataFrame,
    home_team_id: int,
    away_team_id: int,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """
    Build approximate power-play intervals per (team_id, period) from penalty & goal events.

    Returns mapping: (benefiting_team_id, period) -> merged [(start_sec, end_sec), ...]
    """
    # Track active minor/major penalty end times per (penalized_team_id, period)
    raw_pp: dict[tuple[int, int], list[tuple[int, int]]] = {}
    if pbp_df.empty:
        return {}

    penalties = pbp_df[pbp_df["type_desc_key"] == "penalty"]
    goals = pbp_df[pbp_df["type_desc_key"] == "goal"]

    # Index goal timestamps by (scoring_team_id, period) to truncate minor penalties
    goal_times: dict[tuple[int, int], list[int]] = {}
    for row in goals.itertuples(index=False):
        if pd.isna(row.event_owner_team_id) or pd.isna(row.period_number):
            continue
        key = (int(row.event_owner_team_id), int(row.period_number))
        goal_times.setdefault(key, []).append(_mmss_to_sec(row.time_in_period))
    for key in goal_times:
        goal_times[key].sort()

    for row in penalties.itertuples(index=False):
        if pd.isna(row.event_owner_team_id) or pd.isna(row.period_number):
            continue
        penalized_team = int(row.event_owner_team_id)
        if penalized_team not in (home_team_id, away_team_id):
            continue
        benefiting_team = away_team_id if penalized_team == home_team_id else home_team_id
        period = int(row.period_number)
        start_sec = _mmss_to_sec(row.time_in_period)

        try:
            if hasattr(row, "pen_type_code") and hasattr(row, "pen_duration"):
                type_code = str(row.pen_type_code or "").upper()
                duration_min = int(row.pen_duration or 0)
            else:
                payload = json.loads(row.payload_json) if row.payload_json else {}
                details = payload.get("details") or {}
                type_code = str(details.get("typeCode") or "").upper()
                duration_min = int(details.get("duration") or 0)
        except (TypeError, ValueError):
            type_code = ""
            duration_min = 0

        # Skip personal/game misconducts that don't create a manpower advantage
        if type_code in {"MIS", "GAM", "GM", "MP"} or duration_min not in (2, 4, 5):
            continue

        period_cap = 300 if period == 4 else 1200
        end_sec = min(period_cap, start_sec + duration_min * 60)

        # If opposing team scores during a minor (or first half of double minor), truncate
        if duration_min in (2, 4):
            for g_sec in goal_times.get((benefiting_team, period), []):
                if start_sec < g_sec < end_sec:
                    if duration_min == 2:
                        end_sec = g_sec
                        break
                    else:
                        first_half_end = min(period_cap, start_sec + 120)
                        if g_sec <= first_half_end:
                            end_sec = min(period_cap, g_sec + 120)
                            break
                        else:
                            end_sec = g_sec
                            break

        if end_sec > start_sec:
            raw_pp.setdefault((benefiting_team, period), []).append((start_sec, end_sec))

    return {k: _merge_intervals(v) for k, v in raw_pp.items()}


def export_tables(
    min_season: str = DEFAULT_MIN_SEASON,
    out_dir: Path = DATA_DIR,
    database_url: str | None = None,
) -> dict[str, int]:
    """Export games, players, tims_picks, team_games, and skater_games to Parquet."""
    ensure_directories()
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = create_engine(database_url or get_database_url(), future=True, pool_pre_ping=True)

    counts: dict[str, int] = {}

    with engine.connect() as conn:
        # 1. Tims Picks
        tims_df = pd.read_sql(
            text(
                """
                SELECT
                    slate_date, pick_tier, player_name, team_abbrev,
                    nhl_player_id, matched_by, match_score,
                    opponent_abbrev, home_away, position, season,
                    scored, unavailable, source
                FROM tims_picks
                ORDER BY slate_date, pick_tier, player_name
                """
            ),
            conn,
        )
        tims_df.to_parquet(out_dir / "tims_picks.parquet", index=False)
        counts["tims_picks"] = len(tims_df)

        # 2. Players
        players_df = pd.read_sql(
            text(
                """
                SELECT
                    player_id, first_name, last_name, full_name,
                    position, shoots_catches, birth_date,
                    current_team_id, current_team_abbrev, active
                FROM players
                ORDER BY player_id
                """
            ),
            conn,
        )
        players_df.to_parquet(out_dir / "players.parquet", index=False)
        counts["players"] = len(players_df)

        # 3. Teams
        teams_df = pd.read_sql(
            text("SELECT team_id, team_abbrev, team_name FROM teams ORDER BY team_id"),
            conn,
        )
        teams_df.to_parquet(out_dir / "teams.parquet", index=False)
        counts["teams"] = len(teams_df)

        # 3b. Game Odds (optional if table exists)
        try:
            odds_df = pd.read_sql(
                text(
                    """
                    SELECT
                        game_date, home_team_abbrev, away_team_abbrev, game_id,
                        over_under, home_spread, home_moneyline, away_moneyline,
                        home_implied_prob, away_implied_prob,
                        home_implied_total, away_implied_total, source
                    FROM game_odds
                    ORDER BY game_date, home_team_abbrev
                    """
                ),
                conn,
            )
        except Exception:
            odds_df = pd.DataFrame()
        odds_df.to_parquet(out_dir / "game_odds.parquet", index=False)
        counts["game_odds"] = len(odds_df)

        # 4. Completed Games (regular season + playoffs, season >= min_season)
        games_df = pd.read_sql(
            text(
                """
                SELECT
                    game_id, season, game_date,
                    home_team_id, away_team_id,
                    home_team, away_team,
                    home_score, away_score, game_state
                FROM games
                WHERE season >= :min_season
                  AND game_state IN ('OFF', 'FINAL')
                ORDER BY game_date, game_id
                """
            ),
            conn,
            params={"min_season": min_season},
        )
        games_df.to_parquet(out_dir / "games.parquet", index=False)
        counts["games"] = len(games_df)

        seasons = sorted(games_df["season"].dropna().unique().tolist())

        # 5. Assemble skater_games, team_games, and goalie_games season-by-season
        skater_season_chunks: list[pd.DataFrame] = []
        team_season_chunks: list[pd.DataFrame] = []
        goalie_season_chunks: list[pd.DataFrame] = []
        goalie_ids = sorted(int(x) for x in players_df.loc[players_df["position"] == "G", "player_id"])
        goalie_id_set = set(goalie_ids)
        shot_metric_cols = [
            "goals", "shots_on_goal", "fenwick", "corsi",
            "xg", "xg_5v5", "xg_pp", "hd_chances", "sc_chances",
            "slot_chances", "home_plate_chances", "rush_chances",
        ]

        for season in tqdm(seasons, desc="Exporting seasons from Postgres"):
            skater_shots = pd.read_sql(
                text(
                    """
                    SELECT
                        s.game_id,
                        COALESCE(s.shooting_player_id, s.scoring_player_id) AS player_id,
                        s.team_id,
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
                    JOIN games g ON g.game_id = s.game_id
                    WHERE g.season = :season
                      AND g.game_state IN ('OFF', 'FINAL')
                      AND COALESCE(s.shooting_player_id, s.scoring_player_id) IS NOT NULL
                    GROUP BY s.game_id, COALESCE(s.shooting_player_id, s.scoring_player_id), s.team_id
                    """
                ),
                conn,
                params={"season": season},
            )

            team_shots = pd.read_sql(
                text(
                    """
                    SELECT
                        s.game_id,
                        s.team_id,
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
                    JOIN games g ON g.game_id = s.game_id
                    WHERE g.season = :season
                      AND g.game_state IN ('OFF', 'FINAL')
                    GROUP BY s.game_id, s.team_id
                    """
                ),
                conn,
                params={"season": season},
            )

            # Aggregate total TOI in SQL (compact: ~45k rows/season)
            toi_agg = pd.read_sql(
                text(
                    """
                    SELECT
                        sh.game_id,
                        sh.player_id,
                        sh.team_id,
                        SUM(sh.duration_sec) AS toi_sec
                    FROM shifts sh
                    JOIN games g ON g.game_id = sh.game_id
                    WHERE g.season = :season
                      AND g.game_state IN ('OFF', 'FINAL')
                      AND sh.duration_sec > 0
                    GROUP BY sh.game_id, sh.player_id, sh.team_id
                    """
                ),
                conn,
                params={"season": season},
            )

            # Pull penalty & goal PBP without dragging full goal JSON strings
            if engine.dialect.name == "postgresql":
                pbp_df = pd.read_sql(
                    text(
                        """
                        SELECT
                            p.game_id,
                            p.event_owner_team_id,
                            p.period_number,
                            p.time_in_period,
                            p.type_desc_key,
                            CASE WHEN p.type_desc_key = 'penalty'
                                THEN (p.payload_json::jsonb -> 'details' ->> 'typeCode')
                                ELSE NULL END AS pen_type_code,
                            CASE WHEN p.type_desc_key = 'penalty'
                                THEN COALESCE(NULLIF(p.payload_json::jsonb -> 'details' ->> 'duration', ''), '0')::INTEGER
                                ELSE 0 END AS pen_duration
                        FROM nhl_playbyplay p
                        JOIN games g ON g.game_id = p.game_id
                        WHERE g.season = :season
                          AND g.game_state IN ('OFF', 'FINAL')
                          AND p.type_desc_key IN ('penalty', 'goal')
                        """
                    ),
                    conn,
                    params={"season": season},
                )
            else:
                pbp_df = pd.read_sql(
                    text(
                        """
                        SELECT
                            p.game_id,
                            p.event_owner_team_id,
                            p.period_number,
                            p.time_in_period,
                            p.type_desc_key,
                            p.payload_json
                        FROM nhl_playbyplay p
                        JOIN games g ON g.game_id = p.game_id
                        WHERE g.season = :season
                          AND g.game_state IN ('OFF', 'FINAL')
                          AND p.type_desc_key IN ('penalty', 'goal')
                        """
                    ),
                    conn,
                    params={"season": season},
                )

            # Compute per-game team penalties taken
            pen_only = pbp_df[pbp_df["type_desc_key"] == "penalty"].copy()
            if not pen_only.empty:
                if "pen_duration" in pen_only.columns:
                    pen_only["pen_min"] = pen_only["pen_duration"].fillna(0).astype(int)
                else:
                    pen_only["pen_min"] = pen_only["payload_json"].apply(
                        lambda s: int((json.loads(s).get("details") or {}).get("duration") or 0) if s else 0
                    )
                team_pens = (
                    pen_only.dropna(subset=["event_owner_team_id"])
                    .groupby(["game_id", "event_owner_team_id"], as_index=False)
                    .agg(penalties_taken=("pen_min", "count"), penalty_minutes_taken=("pen_min", "sum"))
                    .rename(columns={"event_owner_team_id": "team_id"})
                )
                team_pens["team_id"] = team_pens["team_id"].astype(int)
            else:
                team_pens = pd.DataFrame(columns=["game_id", "team_id", "penalties_taken", "penalty_minutes_taken"])

            # Compute PP TOI in PostgreSQL via temp table of PP intervals
            season_games = games_df[games_df["season"] == season]
            game_teams_map = {
                int(r.game_id): (int(r.home_team_id), int(r.away_team_id))
                for r in season_games.itertuples(index=False)
            }
            pbp_by_game = {gid: grp for gid, grp in pbp_df.groupby("game_id")}

            pp_interval_rows: list[tuple[int, int, int, int, int]] = []
            for gid_int, teams_pair in game_teams_map.items():
                g_pbp = pbp_by_game.get(gid_int)
                if g_pbp is None or g_pbp.empty:
                    continue
                pp_map = compute_pp_intervals_by_team(g_pbp, teams_pair[0], teams_pair[1])
                for (tid, period), intervals in pp_map.items():
                    for pp_start, pp_end in intervals:
                        pp_interval_rows.append((gid_int, tid, period, pp_start, pp_end))

            if pp_interval_rows and engine.dialect.name == "postgresql":
                conn.exec_driver_sql("DROP TABLE IF EXISTS tmp_pp_intervals")
                conn.exec_driver_sql(
                    """
                    CREATE TEMP TABLE tmp_pp_intervals (
                        game_id BIGINT NOT NULL,
                        team_id INTEGER NOT NULL,
                        period INTEGER NOT NULL,
                        pp_start INTEGER NOT NULL,
                        pp_end INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    text(
                        "INSERT INTO tmp_pp_intervals (game_id, team_id, period, pp_start, pp_end) "
                        "VALUES (:gid, :tid, :period, :s, :e)"
                    ),
                    [
                        {"gid": r[0], "tid": r[1], "period": r[2], "s": r[3], "e": r[4]}
                        for r in pp_interval_rows
                    ],
                )
                conn.exec_driver_sql(
                    "CREATE INDEX idx_tmp_pp_g_t_p ON tmp_pp_intervals (game_id, team_id, period)"
                )
                pp_df = pd.read_sql(
                    text(
                        """
                        SELECT
                            sh.game_id,
                            sh.player_id,
                            sh.team_id,
                            SUM(
                                GREATEST(0, LEAST(sh.end_seconds, pp.pp_end) - GREATEST(sh.start_seconds, pp.pp_start))
                            ) AS pp_toi_sec
                        FROM shifts sh
                        JOIN tmp_pp_intervals pp
                          ON sh.game_id = pp.game_id
                         AND sh.team_id = pp.team_id
                         AND sh.period = pp.period
                         AND sh.start_seconds < pp.pp_end
                         AND sh.end_seconds > pp.pp_start
                        WHERE sh.duration_sec > 0
                        GROUP BY sh.game_id, sh.player_id, sh.team_id
                        """
                    ),
                    conn,
                )
                conn.exec_driver_sql("DROP TABLE IF EXISTS tmp_pp_intervals")
                toi_merged = toi_agg.merge(pp_df, on=["game_id", "player_id", "team_id"], how="left")
                toi_merged["pp_toi_sec"] = toi_merged["pp_toi_sec"].fillna(0).astype(int)
            elif pp_interval_rows:
                season_gids = list(game_teams_map.keys())
                gid_csv = ",".join(map(str, season_gids))
                shifts_batch = pd.read_sql(
                    text(
                        f"SELECT game_id, player_id, team_id, period, start_seconds, end_seconds "
                        f"FROM shifts WHERE game_id IN ({gid_csv}) AND duration_sec > 0"
                    ),
                    conn,
                )
                pp_records: list[tuple[int, int, int, int]] = []
                pp_lookup: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
                for gid_int, tid, period, pp_s, pp_e in pp_interval_rows:
                    pp_lookup.setdefault((gid_int, tid, period), []).append((pp_s, pp_e))
                for (gid, pid, tid, period), p_shifts in shifts_batch.groupby(["game_id", "player_id", "team_id", "period"]):
                    pp_iv = pp_lookup.get((int(gid), int(tid), int(period)))
                    if not pp_iv:
                        continue
                    sh_iv = _merge_intervals(list(zip(p_shifts["start_seconds"].astype(int), p_shifts["end_seconds"].astype(int))))
                    ov = _overlap_seconds(sh_iv, pp_iv)
                    if ov > 0:
                        pp_records.append((int(gid), int(pid), int(tid), ov))
                if pp_records:
                    pp_df = (
                        pd.DataFrame(pp_records, columns=["game_id", "player_id", "team_id", "pp_toi_sec"])
                        .groupby(["game_id", "player_id", "team_id"], as_index=False)["pp_toi_sec"]
                        .sum()
                    )
                    toi_merged = toi_agg.merge(pp_df, on=["game_id", "player_id", "team_id"], how="left")
                    toi_merged["pp_toi_sec"] = toi_merged["pp_toi_sec"].fillna(0).astype(int)
                else:
                    toi_agg["pp_toi_sec"] = 0
                    toi_merged = toi_agg
            else:
                toi_agg["pp_toi_sec"] = 0
                toi_merged = toi_agg

            # Build this season's skater_games (~40k rows) immediately
            sk_szn = toi_merged.merge(
                season_games[["game_id", "season", "game_date", "home_team_id", "away_team_id"]],
                on="game_id",
                how="inner",
            )
            sk_szn = sk_szn[~sk_szn["player_id"].isin(goalie_id_set)].copy()

            # Goalie per-game stats (GSAx = xga_faced - goals_allowed) & top-2 skater linemates
            if engine.dialect.name == "postgresql":
                g_shots = pd.read_sql(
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
                        WHERE g.season = :season
                          AND g.game_state IN ('OFF', 'FINAL')
                          AND s.type_desc_key IN ('shot-on-goal', 'goal')
                          AND (p.payload_json::jsonb -> 'details' ->> 'goalieInNetId') IS NOT NULL
                        GROUP BY s.game_id, g.season, g.game_date,
                                 CASE WHEN s.team_id = g.home_team_id THEN g.away_team_id ELSE g.home_team_id END,
                                 CAST(p.payload_json::jsonb -> 'details' ->> 'goalieInNetId' AS INTEGER)
                        """
                    ),
                    conn,
                    params={"season": season},
                )
                if not g_shots.empty:
                    goalie_season_chunks.append(g_shots)

                linemates_df = pd.read_sql(
                    text(
                        """
                        SELECT game_id, player_id, teammate_id, rn
                        FROM (
                            SELECT
                                s1.game_id,
                                s1.player_id,
                                s2.player_id AS teammate_id,
                                ROW_NUMBER() OVER (
                                    PARTITION BY s1.game_id, s1.player_id
                                    ORDER BY SUM(
                                        LEAST(s1.end_seconds, s2.end_seconds) - GREATEST(s1.start_seconds, s2.start_seconds)
                                    ) DESC
                                ) AS rn
                            FROM shifts s1
                            JOIN shifts s2
                              ON s1.game_id = s2.game_id
                             AND s1.team_id = s2.team_id
                             AND s1.period = s2.period
                             AND s1.player_id <> s2.player_id
                             AND s1.start_seconds < s2.end_seconds
                             AND s2.start_seconds < s1.end_seconds
                            JOIN games g ON g.game_id = s1.game_id
                            WHERE g.season = :season
                              AND g.game_state IN ('OFF', 'FINAL')
                              AND s1.duration_sec > 0 AND s2.duration_sec > 0
                              AND NOT (s1.player_id = ANY(:goalies))
                              AND NOT (s2.player_id = ANY(:goalies))
                            GROUP BY s1.game_id, s1.player_id, s2.player_id
                        ) ranked
                        WHERE rn <= 2
                        """
                    ),
                    conn,
                    params={"season": season, "goalies": goalie_ids or [-1]},
                )
                if not linemates_df.empty:
                    lm_piv = linemates_df.pivot(index=["game_id", "player_id"], columns="rn", values="teammate_id").reset_index()
                    lm_piv.columns = ["game_id", "player_id"] + [f"top_linemate_{int(c)}_id" for c in lm_piv.columns[2:]]
                    sk_szn = sk_szn.merge(lm_piv, on=["game_id", "player_id"], how="left")
            for lm_col in ("top_linemate_1_id", "top_linemate_2_id"):
                if lm_col not in sk_szn.columns:
                    sk_szn[lm_col] = -1
                sk_szn[lm_col] = sk_szn[lm_col].fillna(-1).astype("int32")
            sk_szn["is_home"] = (sk_szn["team_id"] == sk_szn["home_team_id"]).astype("int8")
            sk_szn["opponent_team_id"] = np.where(
                sk_szn["is_home"] == 1, sk_szn["away_team_id"], sk_szn["home_team_id"]
            ).astype("int32")
            if not skater_shots.empty:
                sk_szn = sk_szn.merge(
                    skater_shots[["game_id", "player_id", "team_id", *shot_metric_cols]],
                    on=["game_id", "player_id", "team_id"],
                    how="left",
                )
            for col in shot_metric_cols:
                if col not in sk_szn.columns:
                    sk_szn[col] = 0
                sk_szn[col] = sk_szn[col].fillna(0)
                if col not in ("xg", "xg_5v5", "xg_pp"):
                    sk_szn[col] = sk_szn[col].astype("int32")
                else:
                    sk_szn[col] = sk_szn[col].astype("float32")
            sk_szn["toi_sec"] = sk_szn["toi_sec"].astype("int32")
            sk_szn["pp_toi_sec"] = sk_szn["pp_toi_sec"].astype("int32")
            sk_szn["pp_toi_pct"] = np.where(
                sk_szn["toi_sec"] > 0, sk_szn["pp_toi_sec"] / sk_szn["toi_sec"], 0.0
            ).astype("float32")
            sk_szn["scored"] = (sk_szn["goals"] >= 1).astype("int8")
            sk_szn.drop(columns=["home_team_id", "away_team_id"], inplace=True)
            skater_season_chunks.append(sk_szn)

            # Build this season's team_games (~3k rows)
            home_rows = season_games[
                ["game_id", "season", "game_date", "home_team_id", "away_team_id", "home_team", "home_score", "away_score"]
            ].rename(
                columns={
                    "home_team_id": "team_id",
                    "away_team_id": "opponent_team_id",
                    "home_team": "team_abbrev",
                    "home_score": "goals_for",
                    "away_score": "goals_against",
                }
            )
            home_rows["is_home"] = 1
            away_rows = season_games[
                ["game_id", "season", "game_date", "away_team_id", "home_team_id", "away_team", "away_score", "home_score"]
            ].rename(
                columns={
                    "away_team_id": "team_id",
                    "home_team_id": "opponent_team_id",
                    "away_team": "team_abbrev",
                    "away_score": "goals_for",
                    "home_score": "goals_against",
                }
            )
            away_rows["is_home"] = 0
            tg_szn = pd.concat([home_rows, away_rows], ignore_index=True)
            if not team_shots.empty:
                tg_szn = tg_szn.merge(team_shots, on=["game_id", "team_id"], how="left")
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
                tg_szn = tg_szn.merge(opp_shots, on=["game_id", "opponent_team_id"], how="left")
            if not team_pens.empty:
                tg_szn = tg_szn.merge(team_pens, on=["game_id", "team_id"], how="left")
                opp_pens = team_pens.rename(
                    columns={
                        "team_id": "opponent_team_id",
                        "penalties_taken": "penalties_drawn",
                        "penalty_minutes_taken": "opp_penalty_minutes",
                    }
                )
                tg_szn = tg_szn.merge(opp_pens, on=["game_id", "opponent_team_id"], how="left")
            for col in tg_szn.columns:
                if col not in ("game_id", "season", "game_date", "team_id", "opponent_team_id", "team_abbrev", "is_home"):
                    tg_szn[col] = tg_szn[col].fillna(0)
            team_season_chunks.append(tg_szn)

            del skater_shots, team_shots, toi_agg, pbp_df, pen_only, team_pens, pbp_by_game, toi_merged
            gc.collect()

    skater_games = pd.concat(skater_season_chunks, ignore_index=True) if skater_season_chunks else pd.DataFrame()
    if not skater_games.empty:
        skater_games.sort_values(["game_date", "game_id", "player_id"], inplace=True)
    skater_games.to_parquet(out_dir / "skater_games.parquet", index=False)
    counts["skater_games"] = len(skater_games)

    team_games = pd.concat(team_season_chunks, ignore_index=True) if team_season_chunks else pd.DataFrame()
    if not team_games.empty:
        team_games.sort_values(["game_date", "game_id", "team_id"], inplace=True)
    team_games.to_parquet(out_dir / "team_games.parquet", index=False)
    counts["team_games"] = len(team_games)

    goalie_games = pd.concat(goalie_season_chunks, ignore_index=True) if goalie_season_chunks else pd.DataFrame()
    if not goalie_games.empty:
        goalie_games.sort_values(["game_date", "game_id", "team_id", "shots_faced"], ascending=[True, True, True, False], inplace=True)
    goalie_games.to_parquet(out_dir / "goalie_games.parquet", index=False)
    counts["goalie_games"] = len(goalie_games)

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PostgreSQL data snapshots to Parquet.")
    parser.add_argument("--min-season", default=DEFAULT_MIN_SEASON, help="Earliest season (e.g. 20202021)")
    args = parser.parse_args()
    summary = export_tables(min_season=args.min_season)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
