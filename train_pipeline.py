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
from tims_model.features.build_stage1_features import run_feature_build
from tims_model.models.stage1_xgb import train_stage1
from tims_model.models.stage2_combinations import run_stage2_combination_build
from tims_model.models.stage2_mlp import train_stage2


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Stage 1 + Stage 2 Tims Challenge pipeline.")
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

    print("[2/5] Building pre-game Stage 1 feature dataset ...")
    s1_path = run_feature_build()
    print(f"Saved: {s1_path}")

    print("[3/5] Training & calibrating Stage 1 XGBoost classifier ...")
    s1_summary = train_stage1(
        holdout_start_season=args.holdout_season,
        tune_trials=args.tune_trials,
    )
    print("Stage 1 selected:", s1_summary["selected_model"])

    print("[4/5] Building zero-leakage Stage 2 P1 x P2 x P3 combinations ...")
    s2_path = run_stage2_combination_build()
    print(f"Saved: {s2_path}")

    print("[5/5] Training Stage 2 MLP streak optimizer (GroupKFold by Date) ...")
    s2_summary = train_stage2()
    print(json.dumps(s2_summary, indent=2))


if __name__ == "__main__":
    main()
