# Household-Level Induction Classification — Clustering Investigation
[View Detailed Induction Clustering Work Documentation](https://flockenergy-my.sharepoint.com/:w:/g/personal/riya_flockenergy_co_uk/IQDrB0zmmucGTKpfrB8EaEdiAc9Z_grqZq67lGorzSwch5A?e=4ME3tT)

## Dataset
[Positive households](https://flockenergy-my.sharepoint.com/:x:/g/personal/riya_flockenergy_co_uk/IQCzPbatMwCfT6XjCwrRfw4sAX8tPUdDkF7pilU3deUW0vY?e=XuyGFs)
[Negative households](https://flockenergy-my.sharepoint.com/:x:/g/personal/riya_flockenergy_co_uk/IQCP4NkPzYJ4S5nFlSa42ZzrAWhWEz2Da7MDkwQQIg7HCb4?e=mr6twS)
## Overview
This repository documents the clustering-assisted investigation to classify households as induction-positive or induction-negative from smart-meter interval readings.

**Scope:** household-level classification.

**Current dataset:** 778 labelled households (235 positive, 543 negative). Smart-meter readings are aggregated into household-level electrical and behavioural features.

## Assigned workflow (preserved)
1. **Interval data preparation and household features:** summarise energy, power/current, time context, load-event and electrical behaviour.
2. **Stage 1 — consumption regime clustering:** group households using broad consumption descriptors, primarily median daily energy (`daily_kwh_median`) and daily energy variability (`daily_kwh_cv`).
3. **Stage 2 — behavioural clustering within Stage 1 regimes:** create finer household groupings from eligible behavioural/electrical features.
4. **Household scoring:** pass household-level features and cluster-derived evidence (e.g. centroid distance and training-fold smoothed cluster prevalence) to supervised Logistic Regression.
5. **Nested validation:** stratified household-level outer folds (5) and inner folds (up to 4). Preprocessing, clustering and model/threshold selection are training-fold only.

The cluster IDs are diagnostic/representational; KMeans is not the final label predictor.

## Work completed — stage-wise record
- **Data understanding:** reviewed class distribution, interval structure, electrical fields, timestamp/coverage, missingness and overlap in consumption signatures.
- **Workflow implementation:** implemented the two-stage clustering-assisted classification chain and household-level nested CV.
- **Feedback-driven corrections:** incorporated Chinmay’s review of current/phase validity, consistent current definition, missing-current handling, valid-current/valid-day denominators, one-interval event handling, current thresholds, zero-voltage phase handling, energy-share normalisation and interval-gap treatment.
- **Feature/configuration experiments:** compared meter-only and cluster-informed configurations, Stage 2 prevalence/distance representations and current-band variants; investigated threshold selection under an inner-fold recall floor.
- **Error investigation:** generated FP/FN review tables, class/error-group feature profiles, confidence-ranked review queues, threshold/recall trade-off outputs and clustering diagnostics.
- **Version 2 diagnostics:** added timestamp candidate audit and cadence summaries; consolidated best-configuration investigation outputs for review. These are diagnostics and do not themselves add new behavioural training features.

## Results summary (reported results; runs/configurations are distinct)
| Reference | F1 | Precision | Recall | Notes |
|---|---:|---:|---:|---|
| All-positive baseline | 0.4640 | 30.21% | 100.00% | Predicts every household positive |
| Experiment 15 | 0.4602 | 32.73% | 77.45% | Best reported two-stage current-band configuration; 182 TP, 374 FP, 169 TN, 53 FN |
| Experiment 16 | 0.4627 | 33.15% | 76.60% | 180 TP, 363 FP, 180 TN, 55 FN |
| Version 2 best reported configuration | 0.4745 | 32.59% | 87.23% | 205 TP, 424 FP, 119 TN, 30 FN |

Version 2 additional reported metrics: specificity 21.94%; accuracy 41.65%; mean outer-fold ROC-AUC 0.5735; mean outer-fold average precision 0.4090.

Version 2 confusion matrix:
| Actual / predicted | Positive | Negative |
|---|---:|---:|
| Positive | 205 | 30 |
| Negative | 424 | 119 |

The Version 2 F1 is modestly above the all-positive baseline, not a major performance breakthrough. Metrics are reported from different experiments/configurations; avoid comparing them as if all were the same exact model setup.

## Clustering findings
- Experiment 16 Stage 1 cluster positive prevalence was reported as approximately **28.43% vs 31.96%**.
- Stage 2 prevalence within the reported regime was approximately **27.8% vs 29.4%**.
- The groups may represent consumption/behaviour regimes, but positive prevalence is close across clusters. Stability or reproducibility of clusters does not imply induction-label separation.

## Error analysis and current blocker
The Version 2 selected configuration has **424 false positives** versus 205 true positives, with 30 false negatives. Positive and negative households show substantial overlap in daily energy, P95 power, maximum phase current, meal-time current bands and high-load event frequency. Coverage and missing-current patterns were broadly similar across error groups in the reviewed diagnostics, so basic coverage alone did not explain the false positives.

Likely technical limitation: many features are indirect proxies. Other appliances can produce similar aggregate electrical behaviour, and current cluster prevalence/distance signals are weak. Temporal features also require correct observation timestamps; audit outputs should be reviewed before interpreting time-of-day signals.

## Next investigation priorities
1. Verify timestamp field semantics and audit output.
2. Engineer event-shape, baseline-relative, rise/fall, stability and repeated-pattern features.
3. Review high-confidence FP and FN households with label verification where possible.
4. Run feature-group ablations and clustering comparisons strictly inside nested CV.
5. Explore alternatives to KMeans only as reviewed/approved experiments; preserve the assigned two-stage chain as the baseline workflow.
6. Evaluate precision/recall trade-offs and generalisation on a separate final holdout if available.

## Repository structure
```text
.
├── README.md
├── code/
│   └── household_induction_investigation_v2.py
└── docs/
    └── Induction_Clustering_Stagewise_Work_Document.docx
```

## Running the current script
Install dependencies in a project environment (pandas, numpy, scikit-learn; any other imports are listed in the script). Then run with your actual input paths:

```bash
python code/household_induction_investigation_v2.py \
  --positive-dir "/path/to/positive_houses.csv" \
  --negative-dir "/path/to/negative_houses.csv" \
  --output-dir "experiment_v2_results" \
  --cv-folds 5 \
  --recall-floor 0.72 \
  --seed 42
```

