"""Unit tests for Player Goal Scorer leakage prevention and Lineup Streak Optimizer combination/streak logic."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

MODEL_ROOT = Path(__file__).resolve().parents[1]
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from tims_model.data.export_from_db import compute_pp_intervals_by_team
from tims_model.features.build_goal_scorer_features import build_goal_scorer_feature_table
from tims_model.models.lineup_combinations import LINEUP_OPTIMIZER_FEATURE_COLUMNS, build_combinations_from_scored_slates
from tims_model.models.lineup_optimizer_mlp import build_keras_residual_model, simulate_streak_windows


def test_goal_scorer_features_have_zero_future_leakage():
    # 5 games for player 1 on team 10 vs team 20
    dates = ["2024-10-01", "2024-10-03", "2024-10-05", "2024-10-07", "2024-10-09"]
    sk_rows = []
    tg_rows = []
    for idx, d in enumerate(dates, start=1):
        sk_rows.append(
            {
                "game_id": idx,
                "season": "20242025",
                "game_date": d,
                "player_id": 1001,
                "team_id": 10,
                "opponent_team_id": 20,
                "is_home": 1,
                "toi_sec": 1200,
                "pp_toi_sec": 240,
                "goals": 0 if idx < 5 else 3,
                "shots_on_goal": 2 if idx < 5 else 9,
                "fenwick": 3,
                "corsi": 4,
                "xg": 0.25 if idx < 5 else 2.5,
                "xg_5v5": 0.15,
                "xg_pp": 0.10,
                "hd_chances": 1,
                "sc_chances": 2,
                "slot_chances": 1,
                "home_plate_chances": 1,
                "rush_chances": 0,
                "scored": 0 if idx < 5 else 1,
            }
        )
        tg_rows.append(
            {
                "game_id": idx,
                "season": "20242025",
                "game_date": d,
                "team_id": 10,
                "opponent_team_id": 20,
                "team_abbrev": "EDM",
                "is_home": 1,
                "goals_for": 3,
                "goals_against": 2,
                "xg_for": 3.0,
                "xg_against": 2.0,
                "xg_5v5_against": 1.5,
                "xg_pk_against": 0.5,
                "hd_against": 5,
                "penalties_taken": 3,
            }
        )
        tg_rows.append(
            {
                "game_id": idx,
                "season": "20242025",
                "game_date": d,
                "team_id": 20,
                "opponent_team_id": 10,
                "team_abbrev": "CGY",
                "is_home": 0,
                "goals_for": 2,
                "goals_against": 3,
                "xg_for": 2.0,
                "xg_against": 3.0,
                "xg_5v5_against": 2.2,
                "xg_pk_against": 0.8,
                "hd_against": 7,
                "penalties_taken": 4,
            }
        )

    players_df = pd.DataFrame(
        [{"player_id": 1001, "position": "C", "birth_date": "1997-01-13"}]
    )

    feats_orig = build_goal_scorer_feature_table(
        pd.DataFrame(sk_rows),
        pd.DataFrame(tg_rows),
        players_df,
        min_prior_games=3,
    )
    # Row for game_id=4 (4th game) should be identical even if game 5 explodes
    row_g4 = feats_orig[feats_orig["game_id"] == 4].iloc[0]
    row_g5 = feats_orig[feats_orig["game_id"] == 5].iloc[0]

    assert row_g4["sk_szn_games_played"] == 3
    assert row_g5["sk_szn_games_played"] == 4
    # Game 5 had 3 goals and 2.5 xG, but pre-game features for Game 5 only see Games 1..4 (0 goals, 0.25 xG each)
    assert row_g5["sk_l5_goals_per_60"] == 0.0
    assert abs(row_g5["sk_l5_xg_per_60"] - (0.25 * 3600 / 1200)) < 1e-6


def test_compute_pp_intervals_truncates_on_pp_goal():
    pbp = pd.DataFrame(
        [
            {
                "event_owner_team_id": 20,  # away penalized -> home (10) on PP
                "period_number": 1,
                "time_in_period": "05:00",
                "type_desc_key": "penalty",
                "payload_json": json.dumps({"details": {"typeCode": "MIN", "duration": 2}}),
            },
            {
                "event_owner_team_id": 10,  # home scores 45s into PP
                "period_number": 1,
                "time_in_period": "05:45",
                "type_desc_key": "goal",
                "payload_json": "{}",
            },
        ]
    )
    pp = compute_pp_intervals_by_team(pbp, home_team_id=10, away_team_id=20)
    assert pp[(10, 1)] == [(300, 345)]


def test_lineup_combinations_and_streak_windows():
    slates = pd.DataFrame(
        [
            {
                "slate_date": "2025-01-10",
                "season": "20242025",
                "pick_tier": 1,
                "nhl_player_id": 1,
                "player_name": "P1A",
                "team_abbrev": "EDM",
                "opponent_abbrev": "CGY",
                "p_score": 0.40,
                "scored": 1,
                "opp_is_b2b": 1,
                "sk_l10_pp_toi_pct": 0.18,
                "opp_l10_xga_per_game": 3.4,
                "team_l10_xg_for_per_game": 3.5,
                "opp_l10_penalties_taken_per_game": 4.0,
            },
            {
                "slate_date": "2025-01-10",
                "season": "20242025",
                "pick_tier": 2,
                "nhl_player_id": 2,
                "player_name": "P2A",
                "team_abbrev": "EDM",
                "opponent_abbrev": "CGY",
                "p_score": 0.25,
                "scored": 0,
                "opp_is_b2b": 1,
                "sk_l10_pp_toi_pct": 0.16,
                "opp_l10_xga_per_game": 3.4,
                "team_l10_xg_for_per_game": 3.5,
                "opp_l10_penalties_taken_per_game": 4.0,
            },
            {
                "slate_date": "2025-01-10",
                "season": "20242025",
                "pick_tier": 3,
                "nhl_player_id": 3,
                "player_name": "P3A",
                "team_abbrev": "CGY",
                "opponent_abbrev": "EDM",
                "p_score": 0.15,
                "scored": 0,
                "opp_is_b2b": 0,
                "sk_l10_pp_toi_pct": 0.05,
                "opp_l10_xga_per_game": 2.9,
                "team_l10_xg_for_per_game": 2.8,
                "opp_l10_penalties_taken_per_game": 3.0,
            },
        ]
    )
    combos = build_combinations_from_scored_slates(slates)
    assert len(combos) == 1
    row = combos.iloc[0]
    assert row["same_team_1_2"] == 1
    assert row["same_team_both_pp1_1_2"] == 1
    assert row["same_game_1_3"] == 1
    assert row["same_game_2_3"] == 1
    assert row["opp_b2b_count"] == 2
    assert row["any_scored"] == 1
    assert abs(row["p_indep_any"] - (1 - 0.60 * 0.75 * 0.85)) < 1e-6

    hits = pd.Series([1, 1, 1, 1, 1, 1, 1, 1, 0, 1])
    streak = simulate_streak_windows(hits, streak_len=7)
    assert streak["windows_7d"] == 4
    assert streak["streak_7d_wins"] == 2
    assert streak["streak_7d_completed"] == 1

    hits_14 = pd.Series([1] * 14)
    assert simulate_streak_windows(hits_14, streak_len=7)["streak_7d_completed"] == 2


def test_keras_residual_model_forward_shape():
    import numpy as np

    model = build_keras_residual_model(n_features=len(LINEUP_OPTIMIZER_FEATURE_COLUMNS), n_layers=2, units=32)
    L = np.array([[0.2], [-0.5]], dtype=np.float32)
    X = np.zeros((2, len(LINEUP_OPTIMIZER_FEATURE_COLUMNS)), dtype=np.float32)
    preds = model.predict([L, X], verbose=0)
    assert preds.shape == (2, 1)
    assert np.all((preds > 0.0) & (preds < 1.0))
