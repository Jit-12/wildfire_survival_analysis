# EDA Findings — 01_eda.ipynb

---

## Section 1: Data Quality

### Shape
- **Train:** 221 rows × 37 columns (34 features + `event_id`, `time_to_hit_hours`, `event`)
- **Test:** 95 rows × 35 columns (no `time_to_hit_hours`, no `event`)

### Dtypes
- 30 float64, 7 int64 — all numeric, no categorical encoding needed

### Missingness
- **Zero nulls** across all columns in train — no imputation required

### Duplicates
- **Zero duplicate rows**, zero duplicate `event_id`s

---

## Section 2: Target Analysis

### Event Rate
| Class | Count | Proportion |
|---|---|---|
| Censored (0) | 152 | 68.8% |
| Hit (1) | 69 | 31.2% |

Moderate imbalance — hits are the minority class. Standard survival models handle this naturally via the likelihood, but tree-based models may need class weighting.

### time_to_hit_hours Distribution
| Group | Mean | Median | Std | Min | Max |
|---|---|---|---|---|---|
| Hits (event=1) | 9.97h | 3.53h | 14.53h | 0.001h | 66.92h |
| Censored (event=0) | 50.10h | 61.17h | 19.40h | 0.37h | 66.99h |

**Key insight:** Hits happen very early — median of 3.5 hours. Censored fires run out the full 72-hour window (median 61h). The two distributions are well-separated, meaning the survival signal is strong if a fire does threaten evacuation zones, it tends to do so quickly.

### Kaplan-Meier Survival Curve
- **Median survival time: 66.92h** — the KM curve does not cross 50% until near the 72h boundary, meaning most fires never threaten evacuation zones within the observation window.

**Baseline probabilities (KM-derived — these are your floor benchmarks):**

| Horizon | S(t) | P(hit by t) |
|---|---|---|
| 12h | 0.7753 | **0.2247** |
| 24h | 0.7056 | **0.2944** |
| 48h | 0.6866 | **0.3134** |
| 72h | 0.4481 | **0.5519** |

Any model that performs worse than these uniform values for all test rows is worse than a naive KM baseline.

---

## Section 3: Feature Analysis

### Low Temporal Resolution Flag
```
low_temporal_resolution_0_5h = 1 (no dynamics):  161 rows (72.9%)
low_temporal_resolution_0_5h = 0 (has dynamics):  60 rows (27.1%)
```

**This is the single most important data quality finding.** 72.9% of training rows have only 1 perimeter or < 0.5h of data, meaning ALL dynamic features (growth, kinematics, distance change, closing speed, bearing) are zero for these rows. The model has almost no motion information for 3/4 of the dataset.

**Implication:** Most feature columns are structurally zero, not truly missing. This is not noise — it's an absence of signal. Treat these zeros as informative.

### Skewness (Top 10 Most Skewed Features)
| Feature | Skewness |
|---|---|
| relative_growth_0_5h | 11.95 |
| area_growth_rel_0_5h | 11.95 |
| dist_std_ci_0_5h | 11.59 |
| area_growth_abs_0_5h | 11.23 |
| projected_advance_m | 11.19 |
| closing_speed_abs_m_per_h | 11.15 |
| closing_speed_m_per_h | 10.99 |
| area_growth_rate_ha_per_h | 10.28 |
| centroid_speed_m_per_h | 6.96 |
| centroid_displacement_m | 6.75 |

All growth and kinematic features are heavily right-skewed. **Log1p transformation is mandatory** for these before using CoxPH or any distance-based model. Tree-based models are robust to skew but calibration will benefit from transformation.

### Zero-Heavy Features (>10% zeros)
Nearly all dynamic features have **>88% zeros**, directly caused by the 72.9% low-resolution rows. Notable:
- `closing_speed_*`, `projected_advance_m`, `dist_change_ci_0_5h`: **91.9% zeros**
- `dist_fit_r2_0_5h`, `dist_std_ci_0_5h`: **91.4% zeros**
- All growth + kinematics features: **88.7% zeros**

This is the dominant structure of the dataset. Any feature engineering must account for the near-binary nature of these columns (zero vs. non-zero).

---

## Section 4: Bivariate Analysis — Features vs. Event

### Key Feature Comparison (Censored vs. Hit means)
| Feature | Censored (0) | Hit (1) | Ratio (hit/censored) |
|---|---|---|---|
| dist_min_ci_0_5h | 179,832 m | 2,286 m | **0.013x** |
| closing_speed_m_per_h | 0.082 | 6.294 | **76.8x** |
| alignment_abs | 0.095 | 0.343 | **3.6x** |
| area_growth_rate_ha_per_h | 1.48 | 16.50 | **11.2x** |
| centroid_speed_m_per_h | 3.66 | 30.22 | **8.3x** |

**The most discriminative features are:**

1. **`dist_min_ci_0_5h`** — The single strongest predictor. Hit fires are on average 2,286m from an evac zone vs. 179,832m for censored fires. A 79x difference in mean distance. Fires that are already close will always dominate the signal.

2. **`closing_speed_m_per_h`** — 76.8x higher for hits. Fires actively closing toward evac zones are dramatically more likely to threaten them.

3. **`area_growth_rate_ha_per_h`** — 11.2x higher for hits. Fast-growing fires are far more dangerous.

4. **`centroid_speed_m_per_h`** — 8.3x higher for hits. Fast-moving fires threaten zones much more.

5. **`alignment_abs`** — 3.6x higher for hits. Fires moving directly toward evac zones are more dangerous than those moving sideways.

### Stratified KM Curves
KM curves by high/low `dist_min_ci_0_5h` (split at median) show clear separation — fires closer to evac zones have much faster and higher cumulative event probability. Distance is the dominant survival driver.

### Temporal Metadata
- `event_start_hour`, `event_start_dayofweek`, `event_start_month` all show some variation in hit rate by category but are weaker predictors compared to the distance/kinematic features. Still worth including as cyclically encoded features.

---

## Section 5: Multivariate Analysis

### Highly Correlated Feature Pairs (|r| > 0.9)
There are **29 highly correlated pairs**. The most critical redundancies:

| Feature 1 | Feature 2 | Correlation |
|---|---|---|
| relative_growth_0_5h | area_growth_rel_0_5h | **1.000** (identical) |
| projected_advance_m | closing_speed_m_per_h | 0.998 |
| closing_speed_abs_m_per_h | dist_std_ci_0_5h | 0.997 |
| dist_slope_ci_0_5h | dist_change_ci_0_5h | 0.993 |
| area_growth_rate_ha_per_h | area_growth_abs_0_5h | 0.991 |
| centroid_displacement_m | radial_growth_m | ~0.99 |

**`relative_growth_0_5h` and `area_growth_rel_0_5h` are perfectly identical** — one must be dropped.

Many other near-duplicates exist across growth, distance, and kinematic features. For CoxPH, this multicollinearity will cause numerical instability. For tree models it matters less, but feature selection / dimensionality reduction is still warranted.

---

## Section 6: Censoring Pattern

### Censoring Time Distribution
- Censored fires mostly survive the full 72h window (median 61h, IQR ~38–65h)
- **16.4% of censored fires (25 rows) were censored BEFORE 24h** — these must be excluded from Brier@24h computation

### Effective Sample Sizes for Brier Score
| Horizon | Included | Excluded (early censored) |
|---|---|---|
| Brier@24h | 196 | 25 |
| Brier@48h | 166 | 55 |
| Brier@72h | 69 | 152 |

**Critical:** Brier@72h has only 69 usable rows (all the actual hits) — the censoring-aware exclusion effectively reduces the dataset to just the events. This means the 72h Brier is very noisy. Calibration at 72h will be harder and more sensitive to individual predictions.

### Censoring Mechanism
The heavy right-concentration of censoring times (most clustered at 60–67h) suggests censoring is driven by the observation window, not by fire characteristics. This supports the **non-informative censoring** assumption required for valid survival analysis.

---

## Summary: Key Takeaways for Modeling

| Finding | Implication |
|---|---|
| 72.9% of rows have no dynamics (all zeros) | The "zero" state is informative; consider a flag feature for this group |
| `dist_min_ci_0_5h` is the dominant predictor (79x difference) | Log-transform this and create `eta_hours = dist / closing_speed` |
| 29 highly correlated pairs, 1 perfectly identical pair | Drop `area_growth_rel_0_5h`; reduce other redundant pairs |
| All growth/kinematic features heavily right-skewed | Apply log1p transforms for linear models |
| Brier@72h only uses 69 rows | 72h calibration will be noisy — rely on model-based S(t), not just raw predictions |
| Censoring is non-informative (window-driven) | Standard right-censored survival methods are valid |
| Hits happen early (median 3.5h) | The hazard is high early — Weibull/LogLogistic AFT may fit better than exponential |

---

## What to Do Next (Step 2: Feature Engineering)

Based on these findings, the feature engineering notebook should:

1. **Drop** `area_growth_rel_0_5h` (identical to `relative_growth_0_5h`)
2. **Drop** `spread_bearing_deg` (redundant with sin/cos encoding)
3. **Drop** `projected_advance_m` (r=0.998 with `closing_speed_m_per_h`)
4. **Drop** `dist_change_ci_0_5h` (r=0.993 with `dist_slope_ci_0_5h`)
5. **Create** `log_dist_min = log1p(dist_min_ci_0_5h)` — reduces 79x difference to log scale
6. **Create** `eta_hours = dist_min_ci_0_5h / (closing_speed_m_per_h + 1e-6)` clipped to [0, 200]
7. **Create** `threat_score = alignment_abs * closing_speed_m_per_h / (dist_min_ci_0_5h + 1)`
8. **Create** `closing_speed_norm = closing_speed_m_per_h / (dist_min_ci_0_5h + 1)`
9. **Create** `has_dynamics = 1 - low_temporal_resolution_0_5h` as explicit flag
10. **Apply cyclical encoding** to `event_start_hour` and `event_start_month`
11. **Log1p transform** all skewed growth and kinematic features for use in linear survival models
