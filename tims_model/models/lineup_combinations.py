"""Historical Pick 1 x Pick 2 x Pick 3 lineup combination generator with clean NHL goal labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from tims_model.config import DATA_DIR, MODELS_DIR, GOAL_SCORER_BASELINE_XGB_PARAMS
from tims_model.features.build_goal_scorer_features import GOAL_SCORER_FEATURE_COLUMNS


LINEUP_OPTIMIZER_FEATURE_COLUMNS = [
    "P1_prob",
    "P2_prob",
    "P3_prob",
    "p_indep_any",
    "logit_p_indep",
    "sum_probs",
    "max_prob",
    "min_prob",
    "prob_spread",
    "same_team_1_2",
    "same_team_2_3",
    "same_team_1_3",
    "same_team_both_pp1_1_2",
    "same_team_both_pp1_2_3",
    "same_team_both_pp1_1_3",
    "same_game_1_2",
    "same_game_2_3",
    "same_game_1_3",
    "opp_b2b_count",
    "avg_opp_xga",
    "avg_team_xg",
    "avg_game_total_xg",
    "avg_opp_save_resid",
    "avg_opp_hd_against",
    "avg_opp_penalties",
]


def _game_pair_key(team_a: str, team_b: str) -> str:
    a = str(team_a or "").upper()
    b = str(team_b or "").upper()
    return f"{a}_{b}" if a <= b else f"{b}_{a}"


def compute_oof_goal_scorer_probs_for_slates(
    goal_scorer_df: pd.DataFrame,
    tims_df: pd.DataFrame,
    xgb_params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Produce strictly out-of-sample Player Goal Scorer P(score) probabilities for every Tims pick row.

    Always prefers ground-truth `scored_s1` from NHL play-by-play shots over HCH's
    historical `scored` flag (which was missing/incomplete in 2021-2022).
    """
    params = dict(xgb_params or GOAL_SCORER_BASELINE_XGB_PARAMS)
    params.pop("early_stopping_rounds", None)
    params.setdefault("max_depth", 4)
    params.setdefault("min_child_weight", 30)

    tims = tims_df.dropna(subset=["nhl_player_id"]).copy()
    tims["nhl_player_id"] = tims["nhl_player_id"].astype(int)
    tims = tims[tims["pick_tier"].isin([1, 2, 3])].copy()

    merged = tims.merge(
        goal_scorer_df,
        left_on=["slate_date", "nhl_player_id"],
        right_on=["game_date", "player_id"],
        how="inner",
        suffixes=("_tims", "_s1"),
    )
    if merged.empty:
        return pd.DataFrame()

    # Prefer verified NHL play-by-play scored_s1 (fixes 2021-2022 HCH missing-goal labels)
    if "scored_s1" in merged.columns:
        fallback = merged["scored_tims"] if "scored_tims" in merged.columns else 0
        merged["scored"] = merged["scored_s1"].fillna(fallback).astype("int8")
    elif "scored_tims" in merged.columns:
        merged["scored"] = merged["scored_tims"].astype("int8")
    else:
        merged["scored"] = merged["scored"].astype("int8")

    seasons = goal_scorer_df["season"].unique()
    n_splits = min(5, len(seasons))
    if n_splits < 2:
        raise ValueError("Need at least 2 seasons to generate out-of-sample Player Goal Scorer probabilities.")

    gkf = GroupKFold(n_splits=n_splits)
    merged["p_score"] = np.nan

    for train_idx, val_idx in gkf.split(goal_scorer_df, goal_scorer_df["scored"], groups=goal_scorer_df["season"]):
        val_seasons = set(goal_scorer_df.iloc[val_idx]["season"].unique())
        season_col = "season_s1" if "season_s1" in merged.columns else "season"
        mask = merged[season_col].isin(val_seasons)
        if not mask.any():
            continue

        tr_df = goal_scorer_df.iloc[train_idx].sort_values(["game_date", "game_id"])
        split_pt = int(len(tr_df) * 0.85)
        fit_part = tr_df.iloc[:split_pt]
        cal_part = tr_df.iloc[split_pt:]

        clf = XGBClassifier(**params)
        clf.fit(fit_part[GOAL_SCORER_FEATURE_COLUMNS], fit_part["scored"].to_numpy())
        cal = CalibratedClassifierCV(FrozenEstimator(clf), method="isotonic")
        cal.fit(cal_part[GOAL_SCORER_FEATURE_COLUMNS], cal_part["scored"].to_numpy())

        scored_sub = merged.loc[mask, GOAL_SCORER_FEATURE_COLUMNS]
        merged.loc[mask, "p_score"] = cal.predict_proba(scored_sub)[:, 1]

    return merged.dropna(subset=["p_score"]).copy()


def _safe_col(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col in df.columns:
        return df[col].fillna(default).to_numpy(dtype=np.float32)
    return np.full(len(df), default, dtype=np.float32)


def build_combinations_from_scored_slates(
    scored_slates: pd.DataFrame,
    max_per_tier: int | None = 10,
) -> pd.DataFrame:
    """
    Generate valid Pick 1 x Pick 2 x Pick 3 combinations per slate_date using NumPy broadcasting.
    """
    chunks: list[pd.DataFrame] = []

    for slate_date, day_df in scored_slates.groupby("slate_date", sort=True):
        tiers: dict[int, pd.DataFrame] = {}
        for tier in (1, 2, 3):
            sub = day_df[day_df["pick_tier"] == tier].sort_values("p_score", ascending=False)
            if max_per_tier is not None and len(sub) > max_per_tier:
                sub = sub.head(max_per_tier)
            if sub.empty:
                break
            tiers[tier] = sub.reset_index(drop=True)

        if len(tiers) < 3:
            continue

        t1, t2, t3 = tiers[1], tiers[2], tiers[3]
        n1, n2, n3 = len(t1), len(t2), len(t3)

        i1, i2, i3 = np.meshgrid(np.arange(n1), np.arange(n2), np.arange(n3), indexing="ij")
        i1 = i1.ravel()
        i2 = i2.ravel()
        i3 = i3.ravel()

        id1 = t1["nhl_player_id"].to_numpy(dtype=np.int32)[i1]
        id2 = t2["nhl_player_id"].to_numpy(dtype=np.int32)[i2]
        id3 = t3["nhl_player_id"].to_numpy(dtype=np.int32)[i3]
        valid = (id1 != id2) & (id2 != id3) & (id1 != id3)
        if not np.any(valid):
            continue

        i1, i2, i3 = i1[valid], i2[valid], i3[valid]
        id1, id2, id3 = id1[valid], id2[valid], id3[valid]

        p1 = t1["p_score"].to_numpy(dtype=np.float32)[i1]
        p2 = t2["p_score"].to_numpy(dtype=np.float32)[i2]
        p3 = t3["p_score"].to_numpy(dtype=np.float32)[i3]
        p_indep = np.clip(1.0 - (1.0 - p1) * (1.0 - p2) * (1.0 - p3), 1e-5, 1.0 - 1e-5).astype(np.float32)
        logit_p_indep = np.log(p_indep / (1.0 - p_indep)).astype(np.float32)

        stacked_p = np.stack([p1, p2, p3], axis=1)
        sum_probs = (p1 + p2 + p3).astype(np.float32)
        max_prob = np.max(stacked_p, axis=1).astype(np.float32)
        min_prob = np.min(stacked_p, axis=1).astype(np.float32)
        prob_spread = (max_prob - min_prob).astype(np.float32)

        team1 = t1["team_abbrev"].fillna("").str.upper().to_numpy()[i1]
        team2 = t2["team_abbrev"].fillna("").str.upper().to_numpy()[i2]
        team3 = t3["team_abbrev"].fillna("").str.upper().to_numpy()[i3]

        same_t_12 = ((team1 != "") & (team1 == team2)).astype(np.int8)
        same_t_23 = ((team2 != "") & (team2 == team3)).astype(np.int8)
        same_t_13 = ((team1 != "") & (team1 == team3)).astype(np.int8)

        if "is_pp1_proxy" in t1.columns:
            pp1_1 = _safe_col(t1, "is_pp1_proxy")[i1].astype(np.int8)
            pp1_2 = _safe_col(t2, "is_pp1_proxy")[i2].astype(np.int8)
            pp1_3 = _safe_col(t3, "is_pp1_proxy")[i3].astype(np.int8)
        else:
            pp1_1 = (_safe_col(t1, "sk_l10_pp_toi_pct")[i1] >= 0.12).astype(np.int8)
            pp1_2 = (_safe_col(t2, "sk_l10_pp_toi_pct")[i2] >= 0.12).astype(np.int8)
            pp1_3 = (_safe_col(t3, "sk_l10_pp_toi_pct")[i3] >= 0.12).astype(np.int8)

        g1 = np.array([_game_pair_key(a, b) for a, b in zip(t1["team_abbrev"], t1["opponent_abbrev"])])[i1]
        g2 = np.array([_game_pair_key(a, b) for a, b in zip(t2["team_abbrev"], t2["opponent_abbrev"])])[i2]
        g3 = np.array([_game_pair_key(a, b) for a, b in zip(t3["team_abbrev"], t3["opponent_abbrev"])])[i3]

        b1 = _safe_col(t1, "opp_is_b2b")[i1].astype(np.int8)
        b2 = _safe_col(t2, "opp_is_b2b")[i2].astype(np.int8)
        b3 = _safe_col(t3, "opp_is_b2b")[i3].astype(np.int8)

        xga1 = _safe_col(t1, "opp_l10_xga_per_game")[i1]
        xga2 = _safe_col(t2, "opp_l10_xga_per_game")[i2]
        xga3 = _safe_col(t3, "opp_l10_xga_per_game")[i3]

        txg1 = _safe_col(t1, "team_l10_xg_for_per_game")[i1]
        txg2 = _safe_col(t2, "team_l10_xg_for_per_game")[i2]
        txg3 = _safe_col(t3, "team_l10_xg_for_per_game")[i3]

        sr1 = _safe_col(t1, "opp_l10_save_resid_per_game")[i1]
        sr2 = _safe_col(t2, "opp_l10_save_resid_per_game")[i2]
        sr3 = _safe_col(t3, "opp_l10_save_resid_per_game")[i3]

        hd1 = _safe_col(t1, "opp_l10_hd_against_per_game")[i1]
        hd2 = _safe_col(t2, "opp_l10_hd_against_per_game")[i2]
        hd3 = _safe_col(t3, "opp_l10_hd_against_per_game")[i3]

        pen1 = _safe_col(t1, "opp_l10_penalties_taken_per_game")[i1]
        pen2 = _safe_col(t2, "opp_l10_penalties_taken_per_game")[i2]
        pen3 = _safe_col(t3, "opp_l10_penalties_taken_per_game")[i3]

        avg_opp_xga = ((xga1 + xga2 + xga3) / 3.0).astype(np.float32)
        avg_team_xg = ((txg1 + txg2 + txg3) / 3.0).astype(np.float32)

        s1 = t1["scored"].to_numpy(dtype=np.int8)[i1]
        s2 = t2["scored"].to_numpy(dtype=np.int8)[i2]
        s3 = t3["scored"].to_numpy(dtype=np.int8)[i3]

        season_val = t1["season_s1"].iloc[0] if "season_s1" in t1.columns else t1["season"].iloc[0]

        chunks.append(
            pd.DataFrame(
                {
                    "slate_date": slate_date,
                    "season": season_val,
                    "p1_id": id1,
                    "p2_id": id2,
                    "p3_id": id3,
                    "p1_name": t1["player_name"].to_numpy()[i1],
                    "p2_name": t2["player_name"].to_numpy()[i2],
                    "p3_name": t3["player_name"].to_numpy()[i3],
                    "P1_prob": p1,
                    "P2_prob": p2,
                    "P3_prob": p3,
                    "p_indep_any": p_indep,
                    "logit_p_indep": logit_p_indep,
                    "sum_probs": sum_probs,
                    "max_prob": max_prob,
                    "min_prob": min_prob,
                    "prob_spread": prob_spread,
                    "same_team_1_2": same_t_12,
                    "same_team_2_3": same_t_23,
                    "same_team_1_3": same_t_13,
                    "same_team_both_pp1_1_2": (same_t_12 & (pp1_1 == 1) & (pp1_2 == 1)).astype(np.int8),
                    "same_team_both_pp1_2_3": (same_t_23 & (pp1_2 == 1) & (pp1_3 == 1)).astype(np.int8),
                    "same_team_both_pp1_1_3": (same_t_13 & (pp1_1 == 1) & (pp1_3 == 1)).astype(np.int8),
                    "same_game_1_2": (g1 == g2).astype(np.int8),
                    "same_game_2_3": (g2 == g3).astype(np.int8),
                    "same_game_1_3": (g1 == g3).astype(np.int8),
                    "opp_b2b_count": (b1 + b2 + b3).astype(np.int8),
                    "avg_opp_xga": avg_opp_xga,
                    "avg_team_xg": avg_team_xg,
                    "avg_game_total_xg": (avg_opp_xga + avg_team_xg).astype(np.float32),
                    "avg_opp_save_resid": ((sr1 + sr2 + sr3) / 3.0).astype(np.float32),
                    "avg_opp_hd_against": ((hd1 + hd2 + hd3) / 3.0).astype(np.float32),
                    "avg_opp_penalties": ((pen1 + pen2 + pen3) / 3.0).astype(np.float32),
                    "any_scored": ((s1 == 1) | (s2 == 1) | (s3 == 1)).astype(np.int8),
                }
            )
        )

    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def run_lineup_combination_build(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    max_per_tier: int | None = 10,
) -> Path:
    """Build and save Lineup Streak Optimizer combinations dataset (data/lineup_combos.parquet)."""
    goal_scorer_df = pd.read_parquet(data_dir / "goal_scorer_dataset.parquet")
    tims_df = pd.read_parquet(data_dir / "tims_picks.parquet")

    best_params_file = models_dir / "goal_scorer_best_params.json"
    xgb_params = None
    if best_params_file.exists():
        with open(best_params_file, encoding="utf-8") as fh:
            xgb_params = json.load(fh)
        xgb_params.pop("early_stopping_rounds", None)

    scored_slates = compute_oof_goal_scorer_probs_for_slates(goal_scorer_df, tims_df, xgb_params=xgb_params)
    combos_df = build_combinations_from_scored_slates(scored_slates, max_per_tier=max_per_tier)
    out_path = data_dir / "lineup_combos.parquet"
    combos_df.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    path = run_lineup_combination_build()
    print(f"Wrote lineup combinations to {path}")
