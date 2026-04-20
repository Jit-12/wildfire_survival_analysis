# WiDS Wildfire Survival Analysis

A survival analysis pipeline to predict calibrated probability forecasts of wildfires threatening evacuation zones across multiple time horizons — built for the WiDS (Women in Data Science) Datathon competition.

---

## Problem Statement

When a wildfire ignites, emergency managers must decide:
- **Which** communities to warn
- **When** to warn them
- **Where** to position scarce resources

These decisions happen before certainty is available. Traditional approaches reduce this to a binary "will this fire become dangerous?" question. Real response operations need more — they need **time-bound, calibrated probability estimates**.

This competition frames that operational need as a **right-censored survival analysis problem**:

> Given early-stage wildfire perimeter observations from the first 5 hours, predict the probability that a fire will threaten evacuation zones within 12, 24, 48, and 72 hours.

A fire "threatens" an evacuation zone when it comes within **5 km of any evacuation zone centroid**.

---

## Real-World Impact

The output directly supports two emergency response needs:
- **Triage / ranking**: Which fires should move to the front of the queue when crews, aircraft, and messaging capacity are limited? (C-index measures this)
- **Calibrated risk**: How likely is a specific fire to threaten zones within 24h? 48h? (Brier score measures this)

A model that ranks fires correctly but gives overconfident probabilities is as dangerous as a well-calibrated model that can't prioritize.

---

## Dataset

| Split | Rows | Columns | Notes |
|---|---|---|---|
| Train | 221 | 37 | Includes `time_to_hit_hours` and `event` targets |
| Test | 95 | 35 | No targets — submit 4 probabilities per fire |
| **Total** | **316** | — | All confirmed early-perimeter wildfire events |

**Why only 316 fires?** Most wildfires lack both requirements: early perimeter updates within the first 5 hours AND sufficient follow-up to confirm outcomes. This constraint is structural — it reflects how real incident data is collected.

### Target Variables
| Column | Meaning |
|---|---|
| `time_to_hit_hours` | Hours from t0+5h until fire comes within 5 km of an evac zone |
| `event` | 1 = fire hit within 72h window, 0 = censored (never hit or hit after window) |

### Event Rate
| Class | Count | Proportion |
|---|---|---|
| Censored (0) | 152 | 68.8% |
| Hit (1) | 69 | 31.2% |

### Feature Categories
| Category | Key Features |
|---|---|
| Temporal coverage | `num_perimeters_0_5h`, `dt_first_last_0_5h`, `low_temporal_resolution_0_5h` |
| Fire growth | `area_growth_rate_ha_per_h`, `radial_growth_m`, `relative_growth_0_5h` |
| Centroid kinematics | `centroid_speed_m_per_h`, `centroid_displacement_m` |
| Distance to evac zones | `dist_min_ci_0_5h`, `closing_speed_m_per_h`, `alignment_abs` |
| Directionality | `alignment_cos`, `along_track_speed`, `cross_track_component` |
| Temporal metadata | `event_start_hour`, `event_start_dayofweek`, `event_start_month` |

---

## Evaluation Metric

**Hybrid Score = 0.3 × C-index + 0.7 × (1 − Weighted Brier Score)**

| Component | Weight | Measures |
|---|---|---|
| C-index | 30% | Ranking — how well fires are ordered by urgency |
| Weighted Brier Score | 70% | Calibration — accuracy of probability estimates |

**Weighted Brier Score = 0.3 × Brier@24h + 0.4 × Brier@48h + 0.3 × Brier@72h**

Brier score at each horizon uses **censoring-aware evaluation**: fires censored before that horizon are excluded (neither penalized nor rewarded) — only fires that actually hit or survived past that horizon are evaluated.

48h is weighted highest because the 24–48h window is the strongest operational value zone for emergency response.

---

## Critical EDA Findings

Before modeling, exploratory analysis revealed the dominant structure of this dataset:

### 1. Structural Zeros — 72.9% of Rows Have No Dynamics
```
low_temporal_resolution_0_5h = 1 (no dynamics):  161 rows (72.9%)
low_temporal_resolution_0_5h = 0 (has dynamics):   60 rows (27.1%)
```
For 161 of 221 fires, there is only one perimeter snapshot in the first 5 hours. This means **all kinematic and growth features are zero** for these rows — the model has almost no motion information for 3/4 of the dataset.

### 2. Distance Dominates Everything
| Feature | Censored Mean | Hit Mean | Ratio |
|---|---|---|---|
| `dist_min_ci_0_5h` | 179,832 m | 2,286 m | **79x closer** |
| `closing_speed_m_per_h` | 0.082 | 6.294 | 76.8x higher |
| `area_growth_rate_ha_per_h` | 1.48 | 16.50 | 11.2x higher |
| `centroid_speed_m_per_h` | 3.66 | 30.22 | 8.3x higher |

**Fires that are already close to evacuation zones will almost always hit — and hit fast.**

### 3. Hits Happen Early
- Hit fires: median time-to-hit = **3.5 hours**
- Censored fires: median survival = **61 hours**

The hazard is highest in the first few hours. A fire threatening an evacuation zone does so almost immediately.

### 4. Heavy Right-Skew + High Multicollinearity
- 29 highly correlated feature pairs (|r| > 0.9)
- 1 perfectly identical pair (`relative_growth_0_5h` = `area_growth_rel_0_5h`)
- All growth and kinematic features are heavily right-skewed (skewness > 10)

---

## Approach — Step by Step

### Step 1: Exploratory Data Analysis (`01_eda.ipynb`)
- Verified data quality: zero nulls, zero duplicates
- Analyzed target distribution and Kaplan-Meier survival curve
- Identified `dist_min_ci_0_5h` as the dominant predictor (79x ratio)
- Documented 29 correlated feature pairs and structural zero issue
- Established KM baseline probabilities as benchmarks

### Step 2: Feature Engineering (`02_feature_engineering.ipynb`)

**Dropped 6 redundant columns:**
- `area_growth_rel_0_5h` — identical to `relative_growth_0_5h`
- `spread_bearing_deg` — redundant with sin/cos encoding
- `projected_advance_m` — r=0.998 with `closing_speed_m_per_h`
- `dist_change_ci_0_5h` — r=0.993 with `dist_slope_ci_0_5h`
- `log1p_growth`, `log_area_ratio_0_5h` — near-duplicates of other features

**Engineered 12 new features:**
| Feature | Formula | Rationale |
|---|---|---|
| `log_dist_min` | log1p(dist_min_ci_0_5h) | Compress 79x difference to log scale |
| `eta_hours` | dist / (closing_speed + 1e-6), clipped [0,200] | Time-to-contact estimate |
| `threat_score` | alignment × closing_speed / (dist + 1) | Combined directional threat |
| `closing_speed_norm` | closing_speed / (dist + 1) | Speed relative to distance |
| `growth_alignment` | area_growth_rate × alignment_abs | Fast-growing + aligned = most dangerous |
| `has_dynamics` | 1 − low_temporal_resolution_0_5h | Explicit flag for informative zeros |
| `hour_sin/cos` | Cyclical encoding of `event_start_hour` | Preserve circular time structure |
| `month_sin/cos` | Cyclical encoding of `event_start_month` | Preserve circular month structure |
| `dow_sin/cos` | Cyclical encoding of `event_start_dayofweek` | Day-of-week seasonality |

**Output:** 40 tree features + 40 linear features (with log1p transforms for linear models)

---

### Step 3: Baseline Models (`03_baseline_models.ipynb`)

Established classical survival analysis baselines using 5-fold stratified cross-validation.

| Model | Hybrid Score | C-index | WBS |
|---|---|---|---|
| KM Baseline | 0.6928 | 0.500 | 0.102 |
| LogNormal AFT | 0.9285 | 0.956 | 0.060 |
| LogLogistic AFT | 0.9304 | 0.958 | 0.057 |
| CoxPH | 0.9308 | 0.958 | 0.057 |
| **Weibull AFT** | **0.9365** | **0.960** | **0.052** |

All linear models used RobustScaler + L2 penalizer (0.1) to handle skewed features and small N.

**Key finding:** Weibull AFT was best among linear models. All linear models showed a ~0.05 WBS, suggesting systematic calibration bias that isotonic regression could potentially correct.

---

### Step 4: Advanced Models (`04_advanced_models.ipynb`)

Implemented tree-based survival models using **scikit-survival**, with Bayesian hyperparameter tuning via **Optuna** (50 trials, 5-fold CV).

| Model | Hybrid Score | C-index | WBS |
|---|---|---|---|
| RSF Default | 0.9514 | 0.960 | 0.031 |
| GBS Default | 0.9747 | 0.969 | 0.016 |
| RSF Tuned | 0.9763 | 0.971 | 0.015 |
| **GBS Tuned** | **0.9765** | **0.967** | **0.015** |

**Best hyperparameters (GBS Tuned — Optuna):**
| Parameter | Value | Notes |
|---|---|---|
| n_estimators | 302 | Moderate ensemble size |
| learning_rate | 0.0683 | Conservative learning |
| max_depth | 2 | Very shallow trees |
| subsample | 0.647 | Aggressive subsampling |
| min_samples_leaf | 11 | Large leaves — strong regularization |

Shallow, heavily regularized trees work best for N=221. Deep trees overfit immediately.

**Top features by GBS importance:**
1. `dist_min_ci_0_5h` — dominant predictor
2. `log_dist_min` — compressed distance
3. `eta_hours` — time-to-contact
4. `closing_speed_m_per_h` — approach speed
5. `threat_score` — engineered combined signal

**Technical challenge encountered:** sksurv step functions throw `ValueError: x must be within domain [0; 66.99]` when evaluated at t=72 because the maximum observed event time is 66.99h. Fixed by clamping: `t_eval = min(h, fn.domain[1])`.

---

### Step 5: Final Submission (`05_calibration_ensemble.ipynb`)

**Model selected: GBS Tuned**

Evaluated ensemble approaches (all 8 models with softmax weighting) but found:
- Ensemble weights were nearly equal (0.12–0.13 each) due to narrow CV score spread — effectively an unweighted average
- Isotonic calibration at H=72 was degenerate (all 69 training hits have outcome=1 at H=72 → calibrator maps every test prediction to 1.0)
- GBS alone (0.9765) outperformed the ensemble OOF (0.9687)

**Final pipeline:**
1. Retrain GBS Tuned on all 221 training rows
2. Extract survival function S(t) at 12, 24, 48, 72h with domain clamping
3. Convert to hit probabilities: P(hit by t) = 1 − S(t)
4. Enforce monotonicity: P(12h) ≤ P(24h) ≤ P(48h) ≤ P(72h)
5. Clip to [0.01, 0.99]
6. 9 sanity checks → save CSV

---

## Results

### Final Submission Statistics

| Horizon | Min | Max | Mean | Median |
|---|---|---|---|---|
| prob_12h | 0.010 | 0.990 | 0.217 | 0.010 |
| prob_24h | 0.013 | 0.990 | 0.287 | 0.023 |
| prob_48h | 0.018 | 0.990 | 0.302 | 0.032 |
| prob_72h | 0.047 | 0.990 | 0.349 | 0.083 |

### vs KM Benchmark

| Horizon | KM (uniform) | GBS (per-fire) | Improvement |
|---|---|---|---|
| 12h | 0.225 | 0.217 mean | Adds per-fire discrimination |
| 24h | 0.294 | 0.287 mean | Aligned with training rate |
| 48h | 0.313 | 0.302 mean | Aligned with training rate |
| 72h | 0.552 | 0.349 mean | **+20pp** — GBS correctly identifies safe fires |

The distribution is **strongly bimodal**: bottom 50% of fires have median prob_72h of 0.08 (safely predicted as non-threatening), top 25% have prob_72h of 0.99 (confidently predicted as threats). This reflects the dominant role of `dist_min_ci_0_5h` — fires far from evacuation zones are clearly safe, fires already close are clearly dangerous.

### Model Progression

```
KM Baseline    ████████████████████░░░░░░░░░░░░░░  0.6928
CoxPH          ██████████████████████████████████░  0.9308
Weibull AFT    ██████████████████████████████████░  0.9365
RSF Default    ██████████████████████████████████░  0.9514
GBS Default    █████████████████████████████████████  0.9747
RSF Tuned      █████████████████████████████████████  0.9763
GBS Tuned      █████████████████████████████████████  0.9765  ← submitted
```

---

## Project Structure

```
wids_survival_analysis/
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb  # Feature creation and selection
│   ├── 03_baseline_models.ipynb      # CoxPH, Weibull, LogNormal, LogLogistic AFT
│   ├── 04_advanced_models.ipynb      # RSF and GBS with Optuna tuning
│   ├── 05_calibration_ensemble.ipynb # Final submission (GBS Tuned)
│   └── EDA_FINDINGS.md               # Detailed EDA findings document
├── data/
│   ├── train.csv                     # Raw training data (221 rows)
│   ├── test.csv                      # Raw test data (95 rows)
│   ├── sample_submission.csv         # Submission format template
│   ├── processed/                    # Engineered feature sets
│   │   ├── train_engineered.csv
│   │   ├── test_engineered.csv
│   │   ├── X_train_tree.csv
│   │   ├── X_test_tree.csv
│   │   ├── X_train_linear.csv
│   │   ├── X_test_linear.csv
│   │   └── feature_sets.json
│   └── oof/                          # Out-of-fold predictions and tuning outputs
│       ├── all_oof.pkl               # OOF predictions for all 8 models
│       ├── best_params.json          # Optuna best params (RSF + GBS)
│       └── all_model_scores.csv      # CV scores for all models
├── submissions/
│   └── submission_v1.csv             # Final submission (GBS Tuned)
├── IMPLEMENTATION_PLAN.md
└── README.md
```

---

## Tech Stack

| Library | Use |
|---|---|
| `lifelines` | CoxPH, Weibull/LogNormal/LogLogistic AFT, Kaplan-Meier |
| `scikit-survival` | Random Survival Forest, Gradient Boosted Survival |
| `optuna` | Bayesian hyperparameter tuning |
| `scikit-learn` | RobustScaler, IsotonicRegression, cross-validation |
| `pandas` / `numpy` | Data manipulation |
| `matplotlib` | Visualization |

---

## Key Technical Decisions

| Decision | Rationale |
|---|---|
| Stratified 5-fold CV on `event` | Ensures each fold has representative hit/censored ratio (31/69 split) |
| RobustScaler for linear models | Robust to the heavy right-skew in growth/kinematic features |
| Tree models use raw features | Tree splits are scale-invariant; log transforms add no value |
| L2 penalizer=0.1 for linear models | N=221 is small; regularization prevents overfitting on 29 correlated pairs |
| min_samples_leaf=11 for trees | Strong regularization; Optuna consistently selected high values |
| Clip predictions to [0.01, 0.99] | Avoids boundary Brier score instability; reflects true uncertainty |
| Domain clamping at 72h | sksurv step functions undefined beyond max observed time (66.99h) |
| Censoring-aware Brier score | Fires censored before horizon H must be excluded — not counted as non-events |
