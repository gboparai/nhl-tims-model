"""End-to-end training & export pipeline for nhl-tims-model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from tims_model.config import DEFAULT_MIN_SEASON
from tims_model.data.export_from_db import export_tables
from tims_model.features.build_goal_scorer_features import run_feature_build
from tims_model.models.goal_scorer_xgb import train_goal_scorer
from tims_model.models.lineup_combinations import run_lineup_combination_build
from tims_model.models.lineup_optimizer_mlp import train_lineup_optimizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Player Goal Scorer + Lineup Streak Optimizer pipeline.")
    parser.add_argument("--min-season", default=DEFAULT_MIN_SEASON)
    parser.add_argument("--holdout-season", default="20242025")
    parser.add_argument("--tune-trials", type=int, default=25)
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Train directly from existing Parquet snapshots in data/ without querying DB.",
    )
    args = parser.parse_args()

    if not args.skip_export:
        print("[1/5] Exporting self-contained training snapshots to data/*.parquet ...")
        export_counts = export_tables(min_season=args.min_season)
        print("Export summary:", json.dumps(export_counts))

    print("[2/5] Building pre-game Player Goal Scorer feature dataset ...")
    gs_path = run_feature_build()
    print(f"Saved: {gs_path}")

    print("[3/5] Training & calibrating Player Goal Scorer Model ...")
    gs_summary = train_goal_scorer(
        holdout_start_season=args.holdout_season,
        tune_trials=args.tune_trials,
    )
    print("Player Goal Scorer selected:", gs_summary["selected_model"])

    print("[4/5] Building zero-leakage P1 x P2 x P3 lineup combinations ...")
    lc_path = run_lineup_combination_build()
    print(f"Saved: {lc_path}")

    print("[5/5] Training Lineup Streak Optimizer (GroupKFold by Date) ...")
    lo_summary = train_lineup_optimizer()
    print(json.dumps(lo_summary, indent=2))


if __name__ == "__main__":
    main()
