# NHL Tim Hortons Hockey Challenge Model (`nhl-tims-model`)

A machine learning pipeline built on NHL play-by-play, shift, xG, and odds data to optimize daily 3-player picks for the **Tim Hortons NHL Hockey Challenge** (targeting the 7-day streak, where at least 1 of your 3 picks must score each day).

---

## Quick Start

```powershell
pip install -r requirements.txt
```

### Full Pipeline (Export from PostgreSQL + Train All Models)

```powershell
..\venv\Scripts\python.exe train_pipeline.py
```

### Retrain Purely from Saved Parquet Snapshots (`data/*.parquet`)

```powershell
..\venv\Scripts\python.exe train_pipeline.py --skip-export
```

### Run Individual Steps

```powershell
# 1. Export self-contained Parquet snapshots from PostgreSQL
$env:PYTHONPATH="."
..\venv\Scripts\python.exe -m tims_model.data.export_from_db --min-season 20202021

# 2. Build zero-leakage Player Goal Scorer pre-game features
..\venv\Scripts\python.exe -m tims_model.features.build_goal_scorer_features

# 3. Train & calibrate Player Goal Scorer Model
..\venv\Scripts\python.exe -m tims_model.models.goal_scorer_xgb --tune-trials 15

# 4. Build Pick 1 x Pick 2 x Pick 3 lineup combinations
..\venv\Scripts\python.exe -m tims_model.models.lineup_combinations

# 5. Tune & evaluate Lineup Streak Optimizer (GroupKFold by slate_date)
..\venv\Scripts\python.exe -m tims_model.models.lineup_optimizer_mlp --tune-trials 10
```

### Live Slate Recommendations

```python
from tims_model.models.predict_slate import recommend_slate

recs = recommend_slate(tims_slate_rows=rows, slate_date="2026-12-06", top_n=10)
print(recs["top_combinations"][0])
```

---

## Architecture: How the Pipeline Works

- **Player Goal Scorer Model** (`ensemble_xgb_logit_isotonic`): Predicts individual `P(score >= 1 goal)` for each skater before puck drop.
- **Market Odds Blend (`50/50`):** Blends Player Goal Scorer `P(goal)` with de-vigged live **Anytime Goal Scorer** odds (`player_goal_odds`).
- **Lineup Streak Optimizer** (Anchored Neural Net): Takes all `Pick 1 × Pick 2 × Pick 3` combinations, anchors on `1 - (1-P1)(1-P2)(1-P3)`, and applies a small bounded adjustment for team/PP1/game correlations.

```mermaid
flowchart LR
    DB["PostgreSQL / Parquet<br/>(shots, shifts, games, tims_picks, odds)"] --> F1["Pre-Game Player Features<br/>(73 Lagged Features)"]
    F1 --> M1["Player Goal Scorer Model<br/>(ensemble_xgb_logit_isotonic)"]
    M1 -->|"50/50 Blend with Anytime Goal Scorer Odds"| C["Daily Combo Builder<br/>(Pick 1 × Pick 2 × Pick 3)"]
    C -->|"p_indep = 1 - (1-P1)(1-P2)(1-P3)"| A["Goal Scorer Anchor<br/>(logit p_indep)"]
    C -->|"Same-Team, Same-PP1, Same-Game, Env"| N["Lineup Streak Optimizer<br/>(Bounded Neural Net Delta)"]
    A --> S["Combined Score<br/>sigmoid(Anchor + Delta)"]
    N --> S
    S --> OUT["GET /api/tims-picks/recommendations<br/>(Top Ranked 3-Player Lineups)"]
```

1. **Snapshot Export (`tims_model/data/export_from_db.py`)**
   - Extracts `tims_picks`, `players`, `teams`, `games`, `skater_games` (including shift-overlap PP TOI computed in PostgreSQL), and `team_games` into self-contained Parquet files under `data/`.
2. **Player Goal Scorer Model (`XGBoost` + Isotonic Calibration — `tuned_xgb_isotonic`)**
   - Engineers 59 strictly pre-game lagged features (`< game_date`) for every skater-game.
   - Trains a binary XGBoost classifier (`scored >= 1`) starting from `nhl-xg-model` baseline hyperparameters, tunes via Optuna, and calibrates `P(score)` with `CalibratedClassifierCV(FrozenEstimator(...), method="isotonic")`.
3. **Lineup Streak Optimizer (`Anchored Neural Net`)**
   - Generates valid `Pick 1 × Pick 2 × Pick 3` combinations per slate using out-of-sample Player Goal Scorer probabilities (`GroupKFold` by season) and verified NHL play-by-play goal labels.
   - Anchored on `logit(p_indep_any)`:
     $$\hat{y} = \sigma\big(w_0 \cdot \text{logit}(p_{\text{indep}}) + b + \delta_{\text{scale}} \cdot \tanh(\text{MLP}(\text{features}))\big)$$
   - Tuned via Optuna and evaluated with 5-fold `GroupKFold` grouped by `slate_date` + rolling 7-day streak simulation.

---

## Project Structure

```text
nhl-tims-model/
├── tims_model/
│   ├── config.py                         # Paths, DB URL, baseline XGBoost params
│   ├── data/
│   │   └── export_from_db.py             # Postgres -> self-contained data/*.parquet
│   ├── features/
│   │   └── build_goal_scorer_features.py # 73 strictly lagged pre-game features
│   └── models/
│       ├── goal_scorer_xgb.py            # Player Goal Scorer Model + Optuna + calibration
│       ├── lineup_combinations.py        # P1 x P2 x P3 combo generator (25 features)
│       ├── lineup_optimizer_mlp.py       # Lineup Streak Optimizer (Anchored NN + Optuna)
│       └── predict_slate.py              # Live slate inference for API endpoint
├── data/                                 # Self-contained Parquet training snapshots
├── models/                               # Saved Player Goal Scorer & Lineup Optimizer artifacts
├── results/                              # Holdout metrics & 7-day streak backtest
├── plots/                                # Calibration, importance, & streak survival plots
├── tests/                                # Zero-leakage, PP overlap, combo, & Keras tests
├── train_pipeline.py                     # End-to-end orchestrator
├── README.md
└── RESULTS.md                            # Experiment results & feature importance
```
