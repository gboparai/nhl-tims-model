# 🏒 Model Specifics & Results

## System Overview

```mermaid
flowchart LR
    A["Pre-Game Feature Pipeline (73 Cols)<br/>Skater L5/L10/Season xG,<br/>Lineup/PP1, Matchup, Game Odds"] --> B["Player Goal Scorer Model<br/>50/50 XGBoost + Logit<br/>+ Isotonic Calibration"]
    B --> C["Market Odds Blend (50/50)<br/>Model P(goal) + De-vigged<br/>Anytime Goal Scorer Odds"]
    C --> D["Lineup Streak Optimizer<br/>Anchored Neural Net (Keras Residual)<br/>over P1 x P2 x P3 Combos"]
    D --> E["Top-1 Daily 3-Pick Lineup<br/>Maximizing 7-Day Streak Survival"]
```

**Active Production Pipeline:**
- **Player Goal Scorer Model:** **`ensemble_xgb_logit_isotonic`** (50/50 Optuna-tuned XGBoost + Logistic Regression Ensemble + Isotonic & Per-Tier Calibration)
- **Market Odds Blend:** **50/50 Weighted Average** of Player Goal Scorer `P(goal)` + de-vigged **Anytime Goal Scorer** odds (`player_goal_odds`, empirical 1-way de-vig factor `0.9280`)
- **Lineup Streak Optimizer:** **Anchored Neural Net** (Keras Residual MLP, Optuna-tuned)

**Population:** NHL skaters (`2020-21` → `2026-27` YTD, `271,576` skater-games) & historical Tim Hortons slates (`2021-12-28` → `2026-12-06`, `941` matched slates / `923,101` combinations)  
**Player Goal Scorer Split:** `fit=158,543` (`2020–24`), `calib=22,993` (`2023–24` tail), `holdout=84,636` (`2024-25` → `2026-27`)  
**Lineup Streak Optimizer Validation:** 5-fold `GroupKFold` grouped by `slate_date` across `941` slates (`935` rolling 7-day windows)

---

## Pre-Game Feature Pipeline (73 Columns, incl. Lineup & Game Odds)

All rolling features are strictly lagged (`< game_date`) to guarantee zero data leakage:

| Group | Features | Rationale |
| :--- | :--- | :--- |
| **Skater L5 / L10** | `sk_l5_xg_per_60`, `sk_l5_xg_5v5_per_60`, `sk_l5_xg_pp_per_60`, `sk_l5_goals_per_60`, `sk_l5_sog_per_60`, `sk_l5_fenwick_per_60`, `sk_l5_corsi_per_60`, `sk_l5_hd_per_60`, `sk_l5_sc_per_60`, `sk_l5_slot_per_60`, `sk_l5_rush_per_60`, `sk_l5_toi_min`, `sk_l5_pp_toi_pct`, `sk_l10_xg_per_60`, `sk_l10_goals_per_60`, `sk_l10_sog_per_60`, `sk_l10_pp_toi_pct`, `sk_l10_sog_2plus_rate`, `sk_l10_sog_3plus_rate`, `sk_l10_goal_rate`, `sk_l10_finishing_resid` | Captures recent scoring form, shot volume floor, PP1 usage, and finishing over/under-performance. |
| **Skater Season** | `sk_szn_games_played`, `sk_szn_xg_per_60`, `sk_szn_xg_5v5_per_60`, `sk_szn_xg_pp_per_60`, `sk_szn_goals_per_60`, `sk_szn_sog_per_60`, `sk_szn_pp_toi_pct`, `sk_szn_toi_min`, `sk_szn_finishing_resid` | Stabilizes player talent baseline across the current season. |
| **Team & Opponent** | `team_l10_xg_for_per_game`, `team_l10_goals_for_per_game`, `opp_l10_xga_per_game`, `opp_szn_xga_per_game`, `opp_l10_xga_5v5_per_game`, `opp_l10_xga_pk_per_game`, `opp_l10_ga_per_game`, `opp_szn_ga_per_game`, `opp_l10_hd_against_per_game`, `opp_l10_save_resid_per_game`, `opp_l10_penalties_taken_per_game`, `opp_szn_penalties_taken_per_game` | Measures opponent defensive weakness, goaltending/save residual, and penalty propensity. |
| **Schedule & Fatigue** | `is_home`, `team_days_rest`, `team_is_b2b`, `team_games_last_4d`, `team_games_last_7d`, `opp_days_rest`, `opp_is_b2b`, `opp_games_last_4d`, `rest_diff` | Captures back-to-backs and schedule density for both the skater's team and opponent. |
| **Interactions & Bio** | `pp_opportunity_matchup`, `xg_x_opp_xga`, `pos_C`, `pos_W`, `pos_D`, `player_age` | Combines PP usage with opponent penalty rate, and skater xG with opponent xGA. |
| **Market Odds** | `game_over_under`, `team_implied_total`, `team_implied_prob` | Pre-game closing total & implied team goal total / win probability (93–100% coverage across all seasons via Kaggle, `jjerlee/nhl-analytics`, and ESPN core/live DraftKings). |

---

## Top 10 Player Goal Scorer Features by XGBoost Importance

| Rank | Feature | % of Total Importance |
| :---: | :--- | :---: |
| 1 | `sk_szn_xg_pp_per_60` | 17.08% |
| 2 | `is_top6_proxy` | 11.28% |
| 3 | `ev_line_rank` | 9.44% |
| 4 | `sk_szn_xg_per_60` | 8.92% |
| 5 | `pp_xg_x_opp_pk_xga` | 6.73% |
| 6 | `pos_D` | 4.05% |
| 7 | `sk_l10_xg_per_60` | 2.36% |
| 8 | `sk_szn_toi_min` | 1.82% |
| 9 | `is_pp1_proxy` | 1.82% |
| 10 | `xg_x_opp_xga` | 1.80% |

![Player Goal Scorer Feature Importance](plots/goal_scorer_feature_importance.png)

---

## Player Goal Scorer Holdout Performance (`2024-25` to `2026-27`)

### Overall Skater-Games (`n = 84,636`, `goal_rate = 15.07%`)

| Model | ROC-AUC | LogLoss | Brier | Calib% |
| :--- | :---: | :---: | :---: | :---: |
| `logistic_regression` | 0.7020 | 0.3909 | 0.1195 | 98.83% |
| `baseline_xgb_raw` (`nhl-xg-model` params, `max_depth=10`) | 0.6921 | 0.3945 | 0.1205 | 97.84% |
| `baseline_xgb_isotonic` | 0.6915 | 0.3950 | 0.1205 | 98.17% |
| `tuned_xgb_raw` (Optuna) | 0.7006 | 0.3913 | 0.1196 | 98.78% |
| `tuned_xgb_isotonic` | 0.7001 | 0.3923 | 0.1197 | 97.60% |
| `ensemble_xgb_logit_raw` (50/50 XGB + Logit) | **0.7025** | **0.3907** | **0.1194** | **98.80%** |
| **`ensemble_xgb_logit_isotonic` *(Active Model)*** | **0.7020** | **0.3911** | **0.1195** | **97.16%** |

### Historical Tims Slates (`ensemble_xgb_logit_isotonic` + Per-Tier Calibration)

| Subset | `n` | Goal% | ROC-AUC | LogLoss | Brier | Calib% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `all_tiers` | 30,606 | 17.15% | 0.6921 | 0.4287 | 0.1340 | 98.89% |
| `pick_1` | 10,293 | 26.26% | 0.6102 | 0.5647 | 0.1886 | 98.91% |
| `pick_2` | 9,924 | 16.73% | 0.6280 | 0.4435 | 0.1373 | 89.75% |
| `pick_3` | 10,389 | 8.54% | 0.6777 | 0.2800 | 0.0769 | 115.94% |

![Player Goal Scorer Calibration](plots/goal_scorer_calibration.png)

---

## Lineup Streak Optimizer (Anchored Neural Net) & 7-Day Streak Backtest

### Lineup Optimizer Feature Set (25 Columns)
- **Player Probabilities & Spread:** `P1_prob`, `P2_prob`, `P3_prob`, `p_indep_any`, `logit_p_indep`, `sum_probs`, `max_prob`, `min_prob`, `prob_spread`
- **Correlation Flags:** `same_team_1_2`, `same_team_2_3`, `same_team_1_3`, `same_team_both_pp1_1_2`, `same_team_both_pp1_2_3`, `same_team_both_pp1_1_3`, `same_game_1_2`, `same_game_2_3`, `same_game_1_3`
- **Matchup Environment:** `opp_b2b_count`, `avg_opp_xga`, `avg_team_xg`, `avg_game_total_xg`, `avg_opp_save_resid`, `avg_opp_hd_against`, `avg_opp_penalties`

**Optuna-Tuned Keras Residual Hyperparameters:** `n_layers=1`, `units=128`, `activation="relu"`, `dropout=0.2854`, `l2_reg=0.001320`, `learning_rate=0.002333`, `delta_scale=0.6513`.

### Combo-Level OOF Metrics (`923,101` combos, `base_any_scored_rate = 54.89%`)

| Model | ROC-AUC | LogLoss | Brier |
| :--- | :---: | :---: | :---: |
| Player Goal Scorer Analytical (`1 - (1-P1)(1-P2)(1-P3)`) | **0.5861** | 0.6786 | 0.2418 |
| **Lineup Streak Optimizer (Anchored Neural Net, OOF)** | 0.5860 | **0.6766** | **0.2417** |

### Top-1 Daily Selection & 7-Day Streak Backtest (`941` slates, `935` 7-day windows)

| Strategy | Daily Hit Rate | 7-Day Streak Wins | 7-Day Streak Rate |
| :--- | :---: | :---: | :---: |
| Random Combo Baseline | 54.66% | — | — |
| Player Goal Scorer (Analytical) | 64.08% | 44 / 935 | 4.71% |
| **Lineup Streak Optimizer (Anchored Neural Net)** | **64.19%** | **52 / 935** | **5.56%** |
| Lineup Streak Optimizer (ListNet Ranking) | 60.57% | 25 / 935 | 2.67% |

![Lineup Streak Optimizer 1-7 Day Survival](plots/lineup_streak_survival.png)

---

## Anytime Goal Scorer Market Odds Blend (`2024–27` Holdout)

Using ESPN `propBets` (`70,176` player-game Anytime Goal Scorer / Total Goals 0.5 rows across `2024–27`, empirical 1-way de-vig factor `0.9280`):

### Player Goal Scorer Matched Holdout (`n = 57,008` skater-games)

| Blend (`w_mkt`) | ROC-AUC | LogLoss | Brier | Calib% |
| :--- | :---: | :---: | :---: | :---: |
| `0.00` *(Pure Player Goal Scorer Model)* | 0.7054 | 0.3898 | 0.1192 | 98.32% |
| `0.30` | 0.7083 | **0.3891** | 0.1189 | 103.33% |
| **`0.50` *(Active 50/50 Blend)*** | **0.7091** | 0.3894 | **0.1188** | 106.66% |
| `1.00` *(Pure Sportsbook Market)* | 0.7086 | 0.3919 | 0.1193 | 115.00% |

### Lineup Selection Holdout (`330` Slates ≥ `2024-10-01`, `324` 7-Day Windows)

| Strategy (`w_mkt`) | Daily Hit Rate | Overlapping 7-Day Windows | Completed 7-Day Streaks (Reset-on-7) |
| :--- | :---: | :---: | :---: |
| Pure Player Goal Scorer Model (`0.00`) | 65.15% | 19 / 324 (5.86%) | 7 |
| Pure Sportsbook Market (`1.00`) | **68.79%** | 20 / 324 (6.17%) | 7 |
| **50/50 Blend (`0.50` Model + `0.50` Market)** | **67.27%** | **24 / 324 (7.41%)** | **9** |

![Holdout Player Goal Odds Blend](plots/lineup_player_odds_blend.png)
