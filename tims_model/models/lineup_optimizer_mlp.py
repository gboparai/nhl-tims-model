"""Lineup Streak Optimizer (Anchored Neural Net + Optuna Scan + GroupKFold by Date)."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from tims_model.config import DATA_DIR, MODELS_DIR, PLOTS_DIR, RESULTS_DIR, ensure_directories
from tims_model.models.lineup_combinations import LINEUP_OPTIMIZER_FEATURE_COLUMNS


def simulate_streak_windows(daily_hits: pd.Series, streak_len: int = 7) -> dict[str, Any]:
    """Compute daily hit rate, rolling N-day windows, and reset-on-N completed streaks."""
    hits = daily_hits.astype(int).to_numpy()
    n_days = len(hits)
    if n_days == 0:
        return {
            "days": 0,
            "daily_hit_rate": 0.0,
            "windows_7d": 0,
            "streak_7d_wins": 0,
            "streak_7d_rate": 0.0,
            "streak_7d_completed": 0,
        }

    daily_rate = float(np.mean(hits))
    if n_days < streak_len:
        return {
            "days": n_days,
            "daily_hit_rate": round(daily_rate, 4),
            "windows_7d": 0,
            "streak_7d_wins": 0,
            "streak_7d_rate": 0.0,
            "streak_7d_completed": 0,
        }

    window_wins = [
        int(np.all(hits[i : i + streak_len] == 1))
        for i in range(n_days - streak_len + 1)
    ]
    completed = 0
    cur_run = 0
    for h in hits:
        if h == 1:
            cur_run += 1
            if cur_run == streak_len:
                completed += 1
                cur_run = 0
        else:
            cur_run = 0

    return {
        "days": n_days,
        "daily_hit_rate": round(daily_rate, 4),
        "windows_7d": len(window_wins),
        "streak_7d_wins": int(sum(window_wins)),
        "streak_7d_rate": round(float(np.mean(window_wins)), 4),
        "streak_7d_completed": completed,
    }


def _select_top_combo_per_day(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Pick the single highest-scoring 3-player combination on each slate_date."""
    idx = df.groupby("slate_date", sort=True)[score_col].idxmax()
    return df.loc[idx].sort_values("slate_date").reset_index(drop=True)


def build_keras_residual_model(
    n_features: int,
    n_layers: int = 2,
    units: int = 64,
    activation: str = "relu",
    dropout: float = 0.15,
    l2_reg: float = 1e-3,
    learning_rate: float = 1e-3,
    delta_scale: float = 0.4,
) -> keras.Model:
    """
    Build a Keras residual classifier anchored on Player Goal Scorer's logit(p_indep_any).

    Output = sigmoid(w * logit_p_indep + b + delta_scale * tanh(MLP(features)))
    """
    logit_in = keras.Input(shape=(1,), name="logit_p_indep")
    ctx_in = keras.Input(shape=(n_features,), name="context_features")

    # Anchor starts at identity on Player Goal Scorer logit so strong individual priors are preserved
    anchor = keras.layers.Dense(
        1,
        kernel_initializer=keras.initializers.Constant(1.0),
        bias_initializer=keras.initializers.Zeros(),
        name="goal_scorer_anchor",
    )(logit_in)

    x = ctx_in
    reg = keras.regularizers.l2(l2_reg) if l2_reg > 0 else None
    for idx in range(n_layers):
        layer_units = max(16, units // (2**idx))
        x = keras.layers.Dense(
            layer_units,
            activation=activation,
            kernel_regularizer=reg,
            name=f"res_dense_{idx}",
        )(x)
        if dropout > 0:
            x = keras.layers.Dropout(dropout, name=f"res_drop_{idx}")(x)

    raw_delta = keras.layers.Dense(1, kernel_regularizer=reg, name="raw_delta")(x)
    tanh_delta = keras.layers.Activation("tanh", name="tanh_delta")(raw_delta)
    bounded_delta = keras.layers.Rescaling(scale=delta_scale, name="bounded_delta")(tanh_delta)

    combined_logit = keras.layers.Add(name="combined_logit")([anchor, bounded_delta])
    prob_out = keras.layers.Activation("sigmoid", name="prob_out")(combined_logit)

    model = keras.Model(inputs=[logit_in, ctx_in], outputs=prob_out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
    )
    return model


def build_listnet_slate_tensors(
    combos_df: pd.DataFrame,
    X_scaled: np.ndarray,
    max_combos_per_slate: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Pack combination rows into padded (n_slates, M, ...) tensors for within-slate ListNet ranking.
    """
    slate_dates = sorted(combos_df["slate_date"].unique().tolist())
    n_slates = len(slate_dates)
    n_features = X_scaled.shape[1]

    L_pad = np.zeros((n_slates, max_combos_per_slate, 1), dtype=np.float32)
    X_pad = np.zeros((n_slates, max_combos_per_slate, n_features), dtype=np.float32)
    Y_dist = np.zeros((n_slates, max_combos_per_slate), dtype=np.float32)
    M_pad = np.zeros((n_slates, max_combos_per_slate), dtype=np.float32)

    df_idx = combos_df.copy()
    df_idx["_row_pos"] = np.arange(len(combos_df))

    date_to_idx = {d: i for i, d in enumerate(slate_dates)}
    for d, grp in df_idx.groupby("slate_date", sort=True):
        s_i = date_to_idx[d]
        top_grp = grp.sort_values("p_indep_any", ascending=False).head(max_combos_per_slate)
        pos = top_grp["_row_pos"].to_numpy()
        k = len(pos)
        L_pad[s_i, :k, 0] = top_grp["logit_p_indep"].to_numpy(dtype=np.float32)
        X_pad[s_i, :k, :] = X_scaled[pos]
        M_pad[s_i, :k] = 1.0
        y_vec = top_grp["any_scored"].to_numpy(dtype=np.float32)
        y_sum = float(np.sum(y_vec))
        if y_sum > 0:
            Y_dist[s_i, :k] = y_vec / y_sum

    return L_pad, X_pad, Y_dist, M_pad, slate_dates


def train_listnet_residual_fold(
    L_tr: np.ndarray,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    M_tr: np.ndarray,
    L_va: np.ndarray,
    X_va: np.ndarray,
    M_va: np.ndarray,
    params: dict[str, Any],
) -> tuple[keras.Model, np.ndarray]:
    """Train a residual scorer directly with within-slate masked ListNet softmax loss."""
    n_features = X_tr.shape[-1]
    scorer = build_keras_residual_model(n_features=n_features, **params)
    # Extract the pre-sigmoid logit model so we can apply masked softmax across the slate
    logit_model = keras.Model(inputs=scorer.inputs, outputs=scorer.get_layer("combined_logit").output)

    optimizer = keras.optimizers.Adam(learning_rate=params["learning_rate"])
    epochs = 25
    batch_size = 64

    # Filter training slates that have at least 1 positive combo
    has_pos = np.sum(Y_tr, axis=1) > 0
    L_tr_p, X_tr_p, Y_tr_p, M_tr_p = L_tr[has_pos], X_tr[has_pos], Y_tr[has_pos], M_tr[has_pos]

    import tensorflow as tf

    @tf.function
    def _train_step(lb, xb, yb, mb):
        with tf.GradientTape() as tape:
            flat_l = tf.reshape(lb, (-1, 1))
            flat_x = tf.reshape(xb, (-1, n_features))
            logits = logit_model([flat_l, flat_x], training=True)
            logits = tf.reshape(logits, tf.shape(mb))
            masked_logits = logits + (1.0 - mb) * (-1e9)
            log_probs = tf.nn.log_softmax(masked_logits, axis=-1)
            loss = -tf.reduce_mean(tf.reduce_sum(yb * log_probs, axis=-1))
            if logit_model.losses:
                loss += tf.add_n(logit_model.losses)
        grads = tape.gradient(loss, logit_model.trainable_variables)
        optimizer.apply_gradients(zip(grads, logit_model.trainable_variables))
        return loss

    n_train = len(L_tr_p)
    rng = np.random.default_rng(42)
    for _ in range(epochs):
        perm = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            _train_step(L_tr_p[idx], X_tr_p[idx], Y_tr_p[idx], M_tr_p[idx])

    # Score validation slates -> return (n_val_slates, M) logits
    val_logits = logit_model.predict(
        [L_va.reshape(-1, 1), X_va.reshape(-1, n_features)],
        batch_size=8192,
        verbose=0,
    ).reshape(L_va.shape[0], L_va.shape[1])
    val_logits = np.where(M_va > 0, val_logits, -1e9)
    return scorer, val_logits


def _tune_keras_optuna(
    X_scaled: np.ndarray,
    logit_indep: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_trials: int = 12,
) -> dict[str, Any]:
    """Scan Keras residual MLP hyperparameters via Optuna on a GroupShuffleSplit by slate_date."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(gss.split(X_scaled, y, groups=groups))

    X_tr, X_val = X_scaled[train_idx], X_scaled[val_idx]
    L_tr, L_val = logit_indep[train_idx], logit_indep[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    def objective(trial: optuna.Trial) -> float:
        keras.utils.set_random_seed(42)
        params = {
            "n_layers": trial.suggest_int("n_layers", 1, 3),
            "units": trial.suggest_categorical("units", [32, 64, 128]),
            "activation": trial.suggest_categorical("activation", ["relu", "gelu", "silu"]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.35),
            "l2_reg": trial.suggest_float("l2_reg", 1e-5, 1e-2, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 3e-4, 5e-3, log=True),
            "delta_scale": trial.suggest_float("delta_scale", 0.15, 0.8),
        }
        model = build_keras_residual_model(n_features=X_scaled.shape[1], **params)
        cb = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
        model.fit(
            [L_tr, X_tr],
            y_tr,
            validation_data=([L_val, X_val], y_val),
            epochs=20,
            batch_size=4096,
            callbacks=[cb],
            verbose=0,
        )
        preds = model.predict([L_val, X_val], batch_size=8192, verbose=0).ravel()
        score = float(log_loss(y_val, np.clip(preds, 1e-6, 1.0 - 1e-6)))
        keras.backend.clear_session()
        return score

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params)


def _save_streak_plot(
    series_map: dict[str, pd.Series],
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    ks = list(range(1, 8))
    markers = ["o", "s", "^", "d"]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for (label, hits), marker in zip(series_map.items(), markers):
        rates = [simulate_streak_windows(hits, streak_len=k)["streak_7d_rate"] * 100 for k in ks]
        ax.plot(ks, rates, marker=marker, label=label)

    ax.set_xlabel("Consecutive Days (Streak Length)")
    ax.set_ylabel("Rolling Streak Survival Rate (%)")
    ax.set_title("Lineup Streak Optimizer — 1–7 Day Streak Survival Rate (OOF)")
    ax.set_xticks(ks)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "lineup_streak_survival.png", dpi=150)
    plt.close(fig)


def train_lineup_optimizer(
    data_dir: Path = DATA_DIR,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    plots_dir: Path = PLOTS_DIR,
    n_splits: int = 5,
    tune_trials: int = 12,
) -> dict[str, Any]:
    """Train & compare Lineup Streak Optimizer models with GroupKFold(slate_date) and simulate 7-day streaks."""
    ensure_directories()
    combos = pd.read_parquet(data_dir / "lineup_combos.parquet")
    if combos.empty:
        raise ValueError("lineup_combos.parquet is empty.")

    X_df = combos[LINEUP_OPTIMIZER_FEATURE_COLUMNS]
    X_np = X_df.to_numpy(dtype=np.float32)
    logit_np = combos[["logit_p_indep"]].to_numpy(dtype=np.float32)
    y = combos["any_scored"].to_numpy(dtype=np.int32)
    groups = combos["slate_date"].to_numpy()

    unique_dates = combos["slate_date"].nunique()
    splits = min(n_splits, unique_dates)
    if splits < 2:
        raise ValueError("Need at least 2 distinct slate_date values for GroupKFold.")

    # 1. Tune Keras Residual MLP hyperparameters with Optuna
    if tune_trials > 0:
        scaler_tune = StandardScaler()
        X_scaled_tune = scaler_tune.fit_transform(X_np).astype(np.float32)
        best_keras_params = _tune_keras_optuna(
            X_scaled=X_scaled_tune,
            logit_indep=logit_np,
            y=y,
            groups=groups,
            n_trials=tune_trials,
        )
    else:
        best_keras_params = {
            "n_layers": 2,
            "units": 64,
            "activation": "relu",
            "dropout": 0.15,
            "l2_reg": 1e-3,
            "learning_rate": 1e-3,
            "delta_scale": 0.4,
        }

    with open(models_dir / "lineup_optimizer_best_params.json", "w", encoding="utf-8") as fh:
        json.dump(best_keras_params, fh, indent=2)

    # 2. 5-Fold GroupKFold OOF Evaluation: Keras Residual (BCE) + Keras Residual (ListNet Ranking)
    gkf = GroupKFold(n_splits=splits)
    oof_keras_res = np.zeros(len(combos), dtype=float)

    # Prepare within-slate tensors for ListNet ranking
    scaler_ln = StandardScaler()
    X_all_ln = scaler_ln.fit_transform(X_np).astype(np.float32)
    L_slates, X_slates, Y_slates, M_slates, slate_dates_list = build_listnet_slate_tensors(
        combos, X_all_ln, max_combos_per_slate=128
    )
    slate_date_arr = np.array(slate_dates_list)
    oof_listnet_top_hits: dict[str, int] = {}

    for train_idx, val_idx in gkf.split(X_np, y, groups=groups):
        # Tuned Keras Residual MLP (BCE)
        keras.utils.set_random_seed(42)
        fold_scaler = StandardScaler()
        X_tr_s = fold_scaler.fit_transform(X_np[train_idx]).astype(np.float32)
        X_va_s = fold_scaler.transform(X_np[val_idx]).astype(np.float32)
        k_model = build_keras_residual_model(n_features=X_np.shape[1], **best_keras_params)
        cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
        k_model.fit(
            [logit_np[train_idx], X_tr_s],
            y[train_idx],
            validation_data=([logit_np[val_idx], X_va_s], y[val_idx]),
            epochs=25,
            batch_size=4096,
            callbacks=[cb],
            verbose=0,
        )
        oof_keras_res[val_idx] = k_model.predict([logit_np[val_idx], X_va_s], batch_size=8192, verbose=0).ravel()
        keras.backend.clear_session()

        # ListNet Within-Slate Ranking on exact same date split
        val_date_set = set(groups[val_idx])
        is_val_slate = np.array([d in val_date_set for d in slate_date_arr])
        is_tr_slate = ~is_val_slate
        keras.utils.set_random_seed(42)
        _, val_logits = train_listnet_residual_fold(
            L_slates[is_tr_slate], X_slates[is_tr_slate], Y_slates[is_tr_slate], M_slates[is_tr_slate],
            L_slates[is_val_slate], X_slates[is_val_slate], M_slates[is_val_slate],
            best_keras_params,
        )
        best_pos_per_val_slate = np.argmax(val_logits, axis=1)
        for s_local_i, s_date in enumerate(slate_date_arr[is_val_slate]):
            best_k = int(best_pos_per_val_slate[s_local_i])
            sub_day = combos[combos["slate_date"] == s_date].sort_values("p_indep_any", ascending=False).head(128)
            oof_listnet_top_hits[s_date] = int(sub_day.iloc[best_k]["any_scored"])
        keras.backend.clear_session()

    combos["keras_res_prob"] = oof_keras_res

    def _eval(probs: np.ndarray) -> dict[str, float]:
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return {
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "log_loss": round(float(log_loss(y, p)), 4),
            "brier_score": round(float(brier_score_loss(y, p)), 4),
        }

    combo_metrics = {
        "n_combos": int(len(combos)),
        "n_slates": int(unique_dates),
        "base_any_scored_rate": round(float(np.mean(y)), 4),
        "analytical_indep": _eval(combos["p_indep_any"].to_numpy()),
        "keras_residual_oof": _eval(oof_keras_res),
    }

    top_indep = _select_top_combo_per_day(combos, "p_indep_any")
    top_keras_res = _select_top_combo_per_day(combos, "keras_res_prob")
    top_listnet_hits = pd.Series([oof_listnet_top_hits[d] for d in sorted(oof_listnet_top_hits.keys())])
    daily_random_ev = combos.groupby("slate_date")["any_scored"].mean().mean()

    streak_results = {
        "random_combo_expected_daily_hit": round(float(daily_random_ev), 4),
        "goal_scorer_indep_top1": simulate_streak_windows(top_indep["any_scored"], streak_len=7),
        "keras_residual_top1": simulate_streak_windows(top_keras_res["any_scored"], streak_len=7),
        "keras_listnet_top1": simulate_streak_windows(top_listnet_hits, streak_len=7),
    }

    # Fit final Keras Residual model on full dataset
    keras.utils.set_random_seed(42)
    final_scaler = StandardScaler()
    X_full_s = final_scaler.fit_transform(X_np).astype(np.float32)
    final_keras = build_keras_residual_model(n_features=X_np.shape[1], **best_keras_params)
    cb_final = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    final_keras.fit(
        [logit_np, X_full_s],
        y,
        validation_split=0.1,
        epochs=50,
        batch_size=4096,
        callbacks=[cb_final],
        verbose=0,
    )
    keras_model_path = models_dir / "lineup_optimizer_residual.keras"
    final_keras.save(keras_model_path)

    artifact = {
        "backend": "keras_residual",
        "keras_model_path": str(keras_model_path),
        "keras_scaler": final_scaler,
        "keras_best_params": best_keras_params,
        "feature_columns": LINEUP_OPTIMIZER_FEATURE_COLUMNS,
        "combo_metrics": combo_metrics,
        "streak_results": streak_results,
    }
    with open(models_dir / "lineup_optimizer_mlp.pkl", "wb") as fh:
        pickle.dump(artifact, fh)

    summary = {
        "keras_best_params": best_keras_params,
        "combo_metrics": combo_metrics,
        "streak_backtest": streak_results,
    }
    with open(results_dir / "lineup_streak_backtest.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    lines = [
        "LINEUP STREAK OPTIMIZER (ANCHORED NEURAL NET + OPTUNA) 7-DAY STREAK BACKTEST (GroupKFold by Date)",
        f"Slates: {unique_dates:,} | Total P1xP2xP3 Combos: {len(combos):,}",
        f"Best Keras Params: {best_keras_params}",
        "",
        "Combo-Level OOF Metrics:",
        f"  Analytical Indep  : AUC={combo_metrics['analytical_indep']['roc_auc']:.4f} "
        f"LogLoss={combo_metrics['analytical_indep']['log_loss']:.4f} "
        f"Brier={combo_metrics['analytical_indep']['brier_score']:.4f}",
        f"  Keras Residual OOF: AUC={combo_metrics['keras_residual_oof']['roc_auc']:.4f} "
        f"LogLoss={combo_metrics['keras_residual_oof']['log_loss']:.4f} "
        f"Brier={combo_metrics['keras_residual_oof']['brier_score']:.4f}",
        "",
        "Daily & 7-Day Rolling Streak Results:",
        f"  Random Combo Daily Hit : {streak_results['random_combo_expected_daily_hit']*100:.2f}%",
        f"  Goal Scorer Indep Top-1    : daily={streak_results['goal_scorer_indep_top1']['daily_hit_rate']*100:.2f}% | "
        f"7-day streak={streak_results['goal_scorer_indep_top1']['streak_7d_rate']*100:.2f}% "
        f"({streak_results['goal_scorer_indep_top1'].get('streak_7d_wins', 0)}/{streak_results['goal_scorer_indep_top1']['windows_7d']}, "
        f"completed={streak_results['goal_scorer_indep_top1'].get('streak_7d_completed', 0)})",
        f"  Keras Residual Top-1   : daily={streak_results['keras_residual_top1']['daily_hit_rate']*100:.2f}% | "
        f"7-day streak={streak_results['keras_residual_top1']['streak_7d_rate']*100:.2f}% "
        f"({streak_results['keras_residual_top1'].get('streak_7d_wins', 0)}/{streak_results['keras_residual_top1']['windows_7d']}, "
        f"completed={streak_results['keras_residual_top1'].get('streak_7d_completed', 0)})",
        f"  Keras ListNet Top-1    : daily={streak_results['keras_listnet_top1']['daily_hit_rate']*100:.2f}% | "
        f"7-day streak={streak_results['keras_listnet_top1']['streak_7d_rate']*100:.2f}% "
        f"({streak_results['keras_listnet_top1'].get('streak_7d_wins', 0)}/{streak_results['keras_listnet_top1']['windows_7d']}, "
        f"completed={streak_results['keras_listnet_top1'].get('streak_7d_completed', 0)})",
    ]
    (results_dir / "lineup_streak_backtest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _save_streak_plot(
        {
            "Player Goal Scorer (Analytical)": top_indep["any_scored"],
            "Lineup Streak Optimizer (Anchored Neural Net)": top_keras_res["any_scored"],
            "Lineup Streak Optimizer (ListNet)": top_listnet_hits,
        },
        plots_dir=plots_dir,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Lineup Streak Optimizer (Anchored Neural Net).")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--tune-trials", type=int, default=12)
    args = parser.parse_args()
    summary = train_lineup_optimizer(n_splits=args.splits, tune_trials=args.tune_trials)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
