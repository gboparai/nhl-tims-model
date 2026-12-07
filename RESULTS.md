# 🏒 Model Specifics & Results

**Active Production Models:**
- **Player Goal Scorer Model** *(Stage 1)*: **`ensemble_xgb_logit_isotonic`** (50/50 Optuna-tuned XGBoost + Logistic Regression Ensemble + Isotonic & Per-Tier Calibration)
- **Lineup Streak Optimizer** *(Stage 2)*: **Anchored Neural Net** (Keras Residual MLP, Optuna-tuned)

**Population:** NHL skaters (`2020-21` → `2026-27` YTD, `271,576` skater-games) & historical Tim Hortons slates (`2021-12-28` → `2026-12-06`, `941` matched slates / `923,101` combinations)  
**Player Goal Scorer Split:** `fit=158,543` (`2020–24`), `calib=22,993` (`2023–24` tail), `holdout=84,636` (`2024-25` → `2026-27`)  
**Lineup Streak Optimizer Validation:** 5-fold `GroupKFold` grouped by `slate_date` across `941` slates (`935` rolling 7-day windows)

---

## Stage 1 Feature Set (59 Pre-Game Columns)

All rolling features are strictly lagged (`< game_date`) to guarantee zero data leakage:

| Group | Features | Rationale |
| :--- | :--- | :--- |
| **Skater L5 / L10** | `sk_l5_xg_per_60`, `sk_l5_xg_5v5_per_60`, `sk_l5_xg_pp_per_60`, `sk_l5_goals_per_60`, `sk_l5_sog_per_60`, `sk_l5_fenwick_per_60`, `sk_l5_corsi_per_60`, `sk_l5_hd_per_60`, `sk_l5_sc_per_60`, `sk_l5_slot_per_60`, `sk_l5_rush_per_60`, `sk_l5_toi_min`, `sk_l5_pp_toi_pct`, `sk_l10_xg_per_60`, `sk_l10_goals_per_60`, `sk_l10_sog_per_60`, `sk_l10_pp_toi_pct`, `sk_l10_sog_2plus_rate`, `sk_l10_sog_3plus_rate`, `sk_l10_goal_rate`, `sk_l10_finishing_resid` | Captures recent scoring form, shot volume floor, PP1 usage, and finishing over/under-performance. |
| **Skater Season** | `sk_szn_games_played`, `sk_szn_xg_per_60`, `sk_szn_xg_5v5_per_60`, `sk_szn_xg_pp_per_60`, `sk_szn_goals_per_60`, `sk_szn_sog_per_60`, `sk_szn_pp_toi_pct`, `sk_szn_toi_min`, `sk_szn_finishing_resid` | Stabilizes player talent baseline across the current season. |
| **Team & Opponent** | `team_l10_xg_for_per_game`, `team_l10_goals_for_per_game`, `opp_l10_xga_per_game`, `opp_szn_xga_per_game`, `opp_l10_xga_5v5_per_game`, `opp_l10_xga_pk_per_game`, `opp_l10_ga_per_game`, `opp_szn_ga_per_game`, `opp_l10_hd_against_per_game`, `opp_l10_save_resid_per_game`, `opp_l10_penalties_taken_per_game`, `opp_szn_penalties_taken_per_game` | Measures opponent defensive weakness, goaltending/save residual, and penalty propensity. |
| **Schedule & Fatigue** | `is_home`, `team_days_rest`, `team_is_b2b`, `team_games_last_4d`, `team_games_last_7d`, `opp_days_rest`, `opp_is_b2b`, `opp_games_last_4d`, `rest_diff` | Captures back-to-backs and schedule density for both the skater's team and opponent. |
| **Interactions & Bio** | `pp_opportunity_matchup`, `xg_x_opp_xga`, `pos_C`, `pos_W`, `pos_D`, `player_age` | Combines PP usage with opponent penalty rate, and skater xG with opponent xGA. |

---

## Top 10 Stage 1 Features by XGBoost Importance

| Rank | Feature | % of Total Importance |
| :---: | :--- | :---: |
| 1 | `sk_szn_xg_pp_per_60` | 25.74% |
| 2 | `sk_szn_xg_per_60` | 13.04% |
| 3 | `sk_l10_xg_per_60` | 6.90% |
| 4 | `pos_D` | 5.93% |
| 5 | `xg_x_opp_xga` | 3.15% |
| 6 | `sk_szn_toi_min` | 2.79% |
| 7 | `sk_l10_sog_3plus_rate` | 2.68% |
| 8 | `sk_l5_toi_min` | 2.57% |
| 9 | `sk_l10_pp_toi_pct` | 2.18% |
| 10 | `sk_szn_goals_per_60` | 1.69% |

![Stage 1 Feature Importance](plots/stage1_feature_importance.png)

---

## Stage 1 Holdout Performance (`2024-25` to `2026-27`)

### Overall Skater-Games (`n = 84,636`, `goal_rate = 15.07%`)

| Model | ROC-AUC | LogLoss | Brier | Calib% |
| :--- | :---: | :---: | :---: | :---: |
| `logistic_regression` | 0.7016 | 0.3911 | 0.1195 | 98.54% |
| `baseline_xgb_raw` (`nhl-xg-model` params, `max_depth=10`) | 0.6926 | 0.3945 | 0.1205 | 96.91% |
| `baseline_xgb_isotonic` | 0.6917 | 0.3948 | 0.1205 | 97.16% |
| `tuned_xgb_raw` (Optuna) | 0.7007 | 0.3913 | 0.1196 | 98.00% |
| `tuned_xgb_isotonic` | 0.7000 | 0.3926 | 0.1197 | 96.54% |
| `ensemble_xgb_logit_raw` (50/50 XGB + Logit) | **0.7022** | **0.3908** | **0.1195** | **98.27%** |
| **`ensemble_xgb_logit_isotonic` *(Active Model)*** | **0.7017** | **0.3913** | **0.1196** | **96.47%** |

### Historical Tims Slates (`ensemble_xgb_logit_isotonic` + Per-Tier Calibration)

| Subset | `n` | Goal% | ROC-AUC | LogLoss | Brier | Calib% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `all_tiers` | 30,606 | 17.15% | 0.6905 | 0.4296 | 0.1341 | 97.77% |
| `pick_1` | 10,293 | 26.26% | 0.6090 | 0.5681 | 0.1891 | 98.11% |
| `pick_2` | 9,924 | 16.73% | 0.6263 | 0.4442 | 0.1375 | 89.27% |
| `pick_3` | 10,389 | 8.54% | 0.6816 | 0.2783 | 0.0762 | 112.62% |

![Stage 1 Calibration](plots/stage1_calibration.png)

---

## Lineup Streak Optimizer (Anchored Neural Net) & 7-Day Streak Backtest

### Stage 2 Feature Set (25 Columns)
- **Stage 1 Probabilities & Spread:** `P1_prob`, `P2_prob`, `P3_prob`, `p_indep_any`, `logit_p_indep`, `sum_probs`, `max_prob`, `min_prob`, `prob_spread`
- **Correlation Flags:** `same_team_1_2`, `same_team_2_3`, `same_team_1_3`, `same_team_both_pp1_1_2`, `same_team_both_pp1_2_3`, `same_team_both_pp1_1_3`, `same_game_1_2`, `same_game_2_3`, `same_game_1_3`
- **Matchup Environment:** `opp_b2b_count`, `avg_opp_xga`, `avg_team_xg`, `avg_game_total_xg`, `avg_opp_save_resid`, `avg_opp_hd_against`, `avg_opp_penalties`

**Optuna-Tuned Keras Residual Hyperparameters:** `n_layers=1`, `units=128`, `activation="silu"`, `dropout=0.0163`, `l2_reg=0.000665`, `learning_rate=0.000485`, `delta_scale=0.1923`.

### Combo-Level OOF Metrics (`923,101` combos, `base_any_scored_rate = 54.84%`)

| Model | ROC-AUC | LogLoss | Brier |
| :--- | :---: | :---: | :---: |
| Analytical Independence (`1 - (1-P1)(1-P2)(1-P3)`) | **0.5874** | 0.6769 | 0.2418 |
| **Keras Residual MLP (Optuna-tuned, BCE)** | 0.5868 | **0.6766** | **0.2417** |

### Top-1 Daily Selection & 7-Day Streak Backtest (`941` slates, `935` 7-day windows)

| Strategy | Daily Hit Rate | 7-Day Streak Wins | 7-Day Streak Rate |
| :--- | :---: | :---: | :---: |
| Random Combo Baseline | 54.50% | — | — |
| Player Goal Scorer Analytical (`p_indep_any`) | **64.93%** | 45 / 935 | 4.81% |
| **Lineup Streak Optimizer (Keras Residual BCE)** | 64.51% | **47 / 935** | **5.03%** |
| Lineup Streak Optimizer (Keras ListNet Ranking) | 61.64% | 29 / 935 | 3.10% |

![Stage 2 Streak Survival](plots/stage2_streak_survival.png)
