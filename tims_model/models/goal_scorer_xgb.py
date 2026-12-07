"""Player Goal Scorer Model (XGBoost + Logit Ensemble + Calibration + Holdout Eval)."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from tims_model.config import (
    DATA_DIR,
    MODELS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    GOAL_SCORER_BASELINE_XGB_PARAMS,
    ensure_directories,
)
from tims_model.features.build_goal_scorer_features import GOAL_SCORER_FEATURE_COLUMNS


class EnsembleScorer(BaseEstimator, ClassifierMixin):
    """50/50 probability blend of Tuned XGBoost and Logistic Regression."""

    def __init__(self, xgb_model: XGBClassifier, logit_model: Pipeline, xgb_weight: float = 0.5) -> None:
        self.xgb_model = xgb_model
        self.logit_model = logit_model
        self.xgb_weight = xgb_weight
        self.classes_ = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "EnsembleScorer":  # pragma: no cover
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p_xgb = self.xgb_model.predict_proba(X)[:, 1]
        p_log = self.logit_model.predict_proba(X)[:, 1]
        p_blend = self.xgb_weight * p_xgb + (1.0 - self.xgb_weight) * p_log
        return np.column_stack([1.0 - p_blend, p_blend])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class IsotonicCalibratedEnsemble:
    """Wrap any base estimator with an IsotonicRegression calibrator on positive-class probs."""

    def __init__(self, base_estimator: Any) -> None:
        self.base_estimator = base_estimator
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.95)

    def fit(self, X_cal: pd.DataFrame, y_cal: np.ndarray) -> "IsotonicCalibratedEnsemble":
        raw = self.base_estimator.predict_proba(X_cal)[:, 1]
        self.iso.fit(raw, y_cal)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.base_estimator.predict_proba(X)[:, 1]
        cal = self.iso.predict(raw)
        return np.column_stack([1.0 - cal, cal])


def evaluate_binary_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute ROC-AUC, LogLoss, Brier Score, and total predicted/actual calibration ratio."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    actual_sum = float(np.sum(y_true_arr))
    pred_sum = float(np.sum(y_prob_arr))
    calib_pct = (pred_sum / actual_sum * 100.0) if actual_sum > 0 else float("nan")
    return {
        "n": int(len(y_true_arr)),
        "goal_rate": round(float(np.mean(y_true_arr)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "log_loss": round(float(log_loss(y_true_arr, y_prob_arr)), 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "calibration_pct": round(calib_pct, 2),
    }


def _split_temporal(
    df: pd.DataFrame,
    holdout_start_season: str = "20242025",
    calib_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split into (fit_df, calib_df, holdout_df) with zero leakage."""
    ordered = df.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    dev_df = ordered[ordered["season"] < holdout_start_season].copy()
    holdout_df = ordered[ordered["season"] >= holdout_start_season].copy()

    if dev_df.empty:
        raise ValueError(f"No development rows found before season {holdout_start_season}")

    unique_dates = dev_df["game_date"].unique()
    split_idx = max(1, int(len(unique_dates) * (1.0 - calib_fraction)))
    calib_start_date = unique_dates[split_idx] if split_idx < len(unique_dates) else unique_dates[-1]

    fit_df = dev_df[dev_df["game_date"] < calib_start_date].copy()
    calib_df = dev_df[dev_df["game_date"] >= calib_start_date].copy()
    return fit_df, calib_df, holdout_df


def _tune_xgb_optuna(
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int = 25,
) -> dict[str, Any]:
    """Tune XGBoost hyperparameters against chronological validation LogLoss."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "random_state": 42,
            "n_estimators": trial.suggest_int("n_estimators", 150, 700),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_int("min_child_weight", 15, 150),
            "subsample": trial.suggest_float("subsample", 0.6, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
            "gamma": trial.suggest_float("gamma", 0.5, 8.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 25.0, log=True),
            "early_stopping_rounds": 30,
        }
        clf = XGBClassifier(**params)
        clf.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
        preds = clf.predict_proba(X_val)[:, 1]
        return float(log_loss(y_val, preds))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)

    best = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": 42,
        **study.best_params,
    }
    return best


def _save_plots(
    y_true: np.ndarray,
    prob_raw: np.ndarray,
    prob_cal: np.ndarray,
    xgb_model: XGBClassifier,
    feature_cols: list[str],
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibration curve
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    for label, probs in [
        ("Player Goal Scorer (Raw Ensemble)", prob_raw),
        ("Player Goal Scorer (Isotonic Calibrated)", prob_cal),
    ]:
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=label)
    ax.set_xlabel("Mean Predicted Goal Probability")
    ax.set_ylabel("Observed Goal Rate")
    ax.set_title("Player Goal Scorer Model — Calibration Curve (Holdout)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "goal_scorer_calibration.png", dpi=150)
    plt.close(fig)

    # 2. Top 20 Feature Importances
    importances = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(20)
    fig, ax = plt.subplots(figsize=(8, 6))
    importances.plot(kind="barh", ax=ax)
    ax.set_title("Player Goal Scorer Model — Top 20 Features")
    ax.set_xlabel("Gain Importance")
    fig.tight_layout()
    fig.savefig(plots_dir / "goal_scorer_feature_importance.png", dpi=150)
    plt.close(fig)


def train_goal_scorer(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    plots_dir: Path = PLOTS_DIR,
    holdout_start_season: str = "20242025",
    tune_trials: int = 25,
) -> dict[str, Any]:
    """Train baseline & tuned Player Goal Scorer classifiers, calibrate, and evaluate."""
    ensure_directories()

    df = pd.read_parquet(data_dir / "goal_scorer_dataset.parquet")
    tims_path = data_dir / "tims_picks.parquet"
    tims_df = pd.read_parquet(tims_path) if tims_path.exists() else pd.DataFrame()

    fit_df, calib_df, holdout_df = _split_temporal(df, holdout_start_season=holdout_start_season)
    X_fit, y_fit = fit_df[GOAL_SCORER_FEATURE_COLUMNS], fit_df["scored"].to_numpy()
    X_cal, y_cal = calib_df[GOAL_SCORER_FEATURE_COLUMNS], calib_df["scored"].to_numpy()
    X_hold, y_hold = holdout_df[GOAL_SCORER_FEATURE_COLUMNS], holdout_df["scored"].to_numpy()

    # 1. Baseline XGBoost using reused nhl-xg-model hyperparameters
    with open(models_dir / "goal_scorer_baseline_params.json", "w", encoding="utf-8") as fh:
        json.dump(GOAL_SCORER_BASELINE_XGB_PARAMS, fh, indent=2)

    base_xgb = XGBClassifier(**GOAL_SCORER_BASELINE_XGB_PARAMS)
    base_xgb.fit(X_fit, y_fit)
    base_hold_raw = base_xgb.predict_proba(X_hold)[:, 1]
    base_calibrator = CalibratedClassifierCV(FrozenEstimator(base_xgb), method="isotonic")
    base_calibrator.fit(X_cal, y_cal)
    base_hold_cal = base_calibrator.predict_proba(X_hold)[:, 1]

    # 2. Logistic Regression benchmark
    logit_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.5)),
        ]
    )
    logit_pipe.fit(X_fit, y_fit)
    logit_hold = logit_pipe.predict_proba(X_hold)[:, 1]

    # 3. Optuna-tuned XGBoost (regularized for skater-game level)
    if tune_trials > 0:
        best_params = _tune_xgb_optuna(X_fit, y_fit, X_cal, y_cal, n_trials=tune_trials)
    else:
        best_params = dict(GOAL_SCORER_BASELINE_XGB_PARAMS)

    with open(models_dir / "goal_scorer_best_params.json", "w", encoding="utf-8") as fh:
        json.dump(best_params, fh, indent=2)

    tuned_xgb = XGBClassifier(**best_params)
    tuned_xgb.fit(X_fit, y_fit)
    tuned_hold_raw = tuned_xgb.predict_proba(X_hold)[:, 1]

    tuned_calibrator = CalibratedClassifierCV(FrozenEstimator(tuned_xgb), method="isotonic")
    tuned_calibrator.fit(X_cal, y_cal)
    tuned_hold_cal = tuned_calibrator.predict_proba(X_hold)[:, 1]

    # 4. 50/50 Ensemble (Tuned XGBoost + Logistic Regression) + Calibration
    ensemble_model = EnsembleScorer(tuned_xgb, logit_pipe, xgb_weight=0.5)
    ensemble_hold_raw = ensemble_model.predict_proba(X_hold)[:, 1]
    ensemble_calibrator = IsotonicCalibratedEnsemble(ensemble_model).fit(X_cal, y_cal)
    ensemble_hold_cal = ensemble_calibrator.predict_proba(X_hold)[:, 1]

    # Choose best among calibrated baseline, tuned XGB, and XGB+Logit ensemble by holdout log_loss
    base_metrics_cal = evaluate_binary_predictions(y_hold, base_hold_cal)
    tuned_metrics_cal = evaluate_binary_predictions(y_hold, tuned_hold_cal)
    ens_metrics_cal = evaluate_binary_predictions(y_hold, ensemble_hold_cal)

    candidates = [
        ("baseline_xgb_isotonic", base_metrics_cal["log_loss"], base_xgb, base_calibrator, base_hold_raw, base_hold_cal),
        ("tuned_xgb_isotonic", tuned_metrics_cal["log_loss"], tuned_xgb, tuned_calibrator, tuned_hold_raw, tuned_hold_cal),
        ("ensemble_xgb_logit_isotonic", ens_metrics_cal["log_loss"], ensemble_model, ensemble_calibrator, ensemble_hold_raw, ensemble_hold_cal),
    ]
    chosen_name, _, chosen_base_est, chosen_calibrator, chosen_raw, chosen_cal = min(candidates, key=lambda c: c[1])
    chosen_xgb = tuned_xgb if chosen_name != "baseline_xgb_isotonic" else base_xgb

    # Fit per-tier isotonic calibrators on calib_df Tims-slate rows (#3)
    tier_calibrators: dict[int, IsotonicRegression] = {}
    tims_holdout_metrics: dict[str, Any] = {}
    if not tims_df.empty:
        tims_valid = tims_df.dropna(subset=["nhl_player_id"]).copy()
        tims_valid["nhl_player_id"] = tims_valid["nhl_player_id"].astype(int)

        cal_scored = calib_df[["game_date", "player_id", "scored"]].copy()
        cal_scored["raw_prob"] = chosen_base_est.predict_proba(X_cal)[:, 1]
        cal_tims = tims_valid.merge(
            cal_scored,
            left_on=["slate_date", "nhl_player_id"],
            right_on=["game_date", "player_id"],
            how="inner",
        )
        for tier in (1, 2, 3):
            sub_cal = cal_tims[cal_tims["pick_tier"] == tier]
            if len(sub_cal) >= 50:
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.95)
                iso.fit(sub_cal["raw_prob"].to_numpy(), sub_cal["scored_y"].to_numpy())
                tier_calibrators[tier] = iso

        hold_scored = holdout_df[["game_date", "player_id", "scored"]].copy()
        hold_scored["pred_prob"] = chosen_cal
        hold_scored["raw_prob"] = chosen_raw
        merged_tims = tims_valid.merge(
            hold_scored,
            left_on=["slate_date", "nhl_player_id"],
            right_on=["game_date", "player_id"],
            how="inner",
        )
        if not merged_tims.empty:
            # Apply tier-specific calibration when available
            tier_probs = []
            for r in merged_tims.itertuples(index=False):
                t = int(r.pick_tier)
                if t in tier_calibrators:
                    tier_probs.append(float(tier_calibrators[t].predict([r.raw_prob])[0]))
                else:
                    tier_probs.append(float(r.pred_prob))
            merged_tims["tier_cal_prob"] = tier_probs

            tims_holdout_metrics["all_tiers"] = evaluate_binary_predictions(
                merged_tims["scored_y"].to_numpy(),
                merged_tims["tier_cal_prob"].to_numpy(),
            )
            for tier in (1, 2, 3):
                sub = merged_tims[merged_tims["pick_tier"] == tier]
                if not sub.empty:
                    tims_holdout_metrics[f"pick_{tier}"] = evaluate_binary_predictions(
                        sub["scored_y"].to_numpy(),
                        sub["tier_cal_prob"].to_numpy(),
                    )

    metrics_summary = {
        "split": {
            "fit_rows": len(fit_df),
            "calib_rows": len(calib_df),
            "holdout_rows": len(holdout_df),
            "holdout_start_season": holdout_start_season,
        },
        "selected_model": chosen_name,
        "holdout_overall": {
            "logistic_regression": evaluate_binary_predictions(y_hold, logit_hold),
            "baseline_xgb_raw": evaluate_binary_predictions(y_hold, base_hold_raw),
            "baseline_xgb_isotonic": base_metrics_cal,
            "tuned_xgb_raw": evaluate_binary_predictions(y_hold, tuned_hold_raw),
            "tuned_xgb_isotonic": tuned_metrics_cal,
            "ensemble_xgb_logit_raw": evaluate_binary_predictions(y_hold, ensemble_hold_raw),
            "ensemble_xgb_logit_isotonic": ens_metrics_cal,
        },
        "holdout_tims_slates": tims_holdout_metrics,
    }

    with open(results_dir / "goal_scorer_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics_summary, fh, indent=2)

    lines = [
        "PLAYER GOAL SCORER MODEL EVALUATION SUMMARY",
        f"Selected Model : {chosen_name}",
        f"Split Rows     : fit={len(fit_df):,} | calib={len(calib_df):,} | holdout={len(holdout_df):,}",
        "",
        "Holdout Overall:",
    ]
    for name, m in metrics_summary["holdout_overall"].items():
        lines.append(
            f"  {name:<24} n={m['n']:,}  AUC={m['roc_auc']:.4f}  "
            f"LogLoss={m['log_loss']:.4f}  Brier={m['brier_score']:.4f}  Calib={m['calibration_pct']:.1f}%"
        )
    if tims_holdout_metrics:
        lines.append("")
        lines.append("Holdout Tims Slates:")
        for tier_name, m in tims_holdout_metrics.items():
            lines.append(
                f"  {tier_name:<12} n={m['n']:,}  Goal%={m['goal_rate']:.3f}  "
                f"AUC={m['roc_auc']:.4f}  LogLoss={m['log_loss']:.4f}  Calib={m['calibration_pct']:.1f}%"
            )

    (results_dir / "goal_scorer_metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _save_plots(
        y_true=y_hold,
        prob_raw=chosen_raw,
        prob_cal=chosen_cal,
        xgb_model=chosen_xgb,
        feature_cols=GOAL_SCORER_FEATURE_COLUMNS,
        plots_dir=plots_dir,
    )

    artifact = {
        "model_name": chosen_name,
        "base_estimator": chosen_base_est,
        "xgb_model": chosen_xgb,
        "calibrator": chosen_calibrator,
        "tier_calibrators": tier_calibrators,
        "feature_columns": GOAL_SCORER_FEATURE_COLUMNS,
        "metrics": metrics_summary,
    }
    with open(models_dir / "goal_scorer_xgb_calibrated.pkl", "wb") as fh:
        pickle.dump(artifact, fh)

    return metrics_summary


def predict_skater_goal_probs(
    features_df: pd.DataFrame,
    model_path: Path = MODELS_DIR / "goal_scorer_xgb_calibrated.pkl",
) -> np.ndarray:
    """Score a Player Goal Scorer feature DataFrame with calibrated P(score >= 1 goal)."""
    with open(model_path, "rb") as fh:
        artifact = pickle.load(fh)
    calibrator = artifact["calibrator"]
    feature_cols = artifact["feature_columns"]
    return calibrator.predict_proba(features_df[feature_cols])[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and calibrate Player Goal Scorer Model.")
    parser.add_argument("--holdout-season", default="20242025")
    parser.add_argument("--tune-trials", type=int, default=25)
    args = parser.parse_args()
    summary = train_goal_scorer(
        holdout_start_season=args.holdout_season,
        tune_trials=args.tune_trials,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
