"""Configuration, paths, and baseline hyperparameters for nhl-tims-model."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

MODEL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_ROOT.parent

DATA_DIR = MODEL_ROOT / "data"
MODELS_DIR = MODEL_ROOT / "models"
RESULTS_DIR = MODEL_ROOT / "results"
PLOTS_DIR = MODEL_ROOT / "plots"

# Reused baseline hyperparameters from nhl-xg-model/models/xgb_combined_gpu_random.pkl
GOAL_SCORER_BASELINE_XGB_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "n_estimators": 351,
    "learning_rate": 0.05356856407384761,
    "max_depth": 10,
    "min_child_weight": 9,
    "subsample": 0.8996299988646628,
    "colsample_bytree": 0.8309636708846471,
    "gamma": 3.1365442035122157,
    "reg_alpha": 0.7194629559509368,
    "reg_lambda": 1.5802325994377593,
    "random_state": 42,
}

DEFAULT_MIN_SEASON = "20202021"
HOLDOUT_SEASONS = ("20242025", "20252026", "20262027")


def get_database_url() -> str:
    """Resolve DATABASE_URL from env or parent repo .env, falling back to SQLite."""
    for candidate in (MODEL_ROOT / ".env", REPO_ROOT / ".env"):
        if candidate.exists():
            load_dotenv(candidate)
    url = os.getenv("DATABASE_URL")
    if url:
        return url
    sqlite_path = REPO_ROOT / "data" / "api.db"
    return f"sqlite:///{sqlite_path.as_posix()}"


def ensure_directories() -> None:
    """Create standard output directories if missing."""
    for directory in (DATA_DIR, MODELS_DIR, RESULTS_DIR, PLOTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
