# Phase 2 Baseline Model Development Report

- Winning Model Family (selected on `val.csv` Macro F1): `LinearSVC` (saved with `CalibratedClassifierCV` sigmoid wrapper)
- Saved Model Artifact: `models\baseline_supervised.joblib` (3938.76 KB)
- Winning Model Test Macro F1 (saved artifact): 0.5730 (Accuracy: 0.7469)

## Model Family Comparison (Validation & Test)

| Model Family | Features | Val Acc | Val Macro F1 | Test Acc | Test Macro P | Test Macro R | Test Macro F1 | Test Weighted F1 | Train CV Macro F1 | Latency (320 rows, ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MultinomialNB` | `word_char` | 0.7219 | 0.5393 | 0.6781 | 0.5308 | 0.4806 | 0.4833 | 0.6458 | 0.4888 ± 0.0474 | 99.43 |
| `LogisticRegression` | `word_char` | 0.7375 | 0.6668 | 0.6844 | 0.5777 | 0.5633 | 0.5538 | 0.6962 | 0.6101 ± 0.0415 | 96.73 |
| `LinearSVC` | `word_char` | 0.7937 | 0.6970 | 0.7156 | 0.5944 | 0.5789 | 0.5695 | 0.7092 | 0.6228 ± 0.0299 | 118.65 |
| `CalibratedLinearSVC` | `word_char` | 0.7969 | 0.6389 | 0.7469 | 0.6356 | 0.5521 | 0.5730 | 0.7275 | N/A | 301.21 |

## Feature Representation Comparison (`word` vs `word_char`)

| Model Family | Feature Set | Val Accuracy | Val Macro F1 |
| --- | --- | ---: | ---: |
| `MultinomialNB` | `word` | 0.7094 | 0.4339 |
| `MultinomialNB` | `word_char` | 0.7219 | 0.5393 |
| `LogisticRegression` | `word` | 0.7375 | 0.6664 |
| `LogisticRegression` | `word_char` | 0.7375 | 0.6668 |
| `LinearSVC` | `word` | 0.7875 | 0.6610 |
| `LinearSVC` | `word_char` | 0.7937 | 0.6970 |

## Per-Category Test Performance (Winning Model)

| Category | Support | Precision | Recall | F1 | Flag |
| --- | ---: | ---: | ---: | ---: | --- |
| `Mobile App Crashing/ Not Opening/ Hanging (In Mobile App)` | 1 | 0.0000 | 0.0000 | 0.0000 | Low Support (<=5) |
| `Meter Is Not Disconnecting Although Negative Balance` | 2 | 0.0000 | 0.0000 | 0.0000 | Low Support (<=5) |
| `Others` | 2 | 0.0000 | 0.0000 | 0.0000 | Low Support (<=5) |
| `Others (App Related)` | 5 | 0.3333 | 0.2000 | 0.2500 | Low Support (<=5) |
| `BALANCE POSITIVE BUT POWER not available in meter` | 14 | 0.5714 | 0.2857 | 0.3810 |  |
| `Loose Connection At Terminal/Meter Sparking` | 2 | 0.3333 | 0.5000 | 0.4000 | Low Support (<=5) |
| `No Light In Meter` | 7 | 0.3077 | 0.5714 | 0.4000 |  |
| `Power in meter but site disconnected` | 20 | 0.5833 | 0.3500 | 0.4375 |  |
| `Reconnection Related` | 26 | 0.6429 | 0.3462 | 0.4500 |  |
| `Meter Defective/ Faulty` | 11 | 0.8000 | 0.3636 | 0.5000 |  |
| `No Daily Deduction Happen` | 4 | 0.6667 | 0.5000 | 0.5714 | Low Support (<=5) |
| `Never Received Sms` | 2 | 1.0000 | 0.5000 | 0.6667 | Low Support (<=5) |
| `Meter Burnt` | 7 | 0.6250 | 0.7143 | 0.6667 |  |
| `Bill Not Generated` | 8 | 0.7500 | 0.7500 | 0.7500 |  |
| `BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)` | 88 | 0.6829 | 0.9545 | 0.7962 |  |
| `Login Issue(In Mobile App)` | 4 | 1.0000 | 0.7500 | 0.8571 | Low Support (<=5) |
| `No Display/Display Faulty` | 4 | 1.0000 | 0.7500 | 0.8571 | Low Support (<=5) |
| `Sudden Deduction Happen` | 8 | 1.0000 | 0.7500 | 0.8571 |  |
| `Meter Non-Communicating` | 25 | 0.8846 | 0.9200 | 0.9020 |  |
| `Excess/Less Charge Deduction Related` | 10 | 0.8333 | 1.0000 | 0.9091 |  |
| `Recharged But Balance Not Updated` | 66 | 0.9688 | 0.9394 | 0.9538 |  |
| `Load/Phase Change Request Not Completed` | 4 | 1.0000 | 1.0000 | 1.0000 | Low Support (<=5) |

## Top 10 Confused Category Pairs (Test Set)

| True Category | Predicted Category | Count |
| --- | --- | ---: |
| `Reconnection Related` | `BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)` | 16 |
| `BALANCE POSITIVE BUT POWER not available in meter` | `BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)` | 9 |
| `Power in meter but site disconnected` | `BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)` | 8 |
| `Power in meter but site disconnected` | `No Light In Meter` | 4 |
| `BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)` | `Reconnection Related` | 2 |
| `Meter Defective/ Faulty` | `Meter Burnt` | 2 |
| `No Daily Deduction Happen` | `Meter Non-Communicating` | 2 |
| `No Light In Meter` | `BALANCE POSITIVE BUT POWER not available in meter` | 2 |
| `Others (App Related)` | `No Light In Meter` | 2 |
| `BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)` | `Power in meter but site disconnected` | 1 |

## Probability Calibration & Confidence-Threshold Diagnostics

### `LogisticRegression`
- Validation Brier / ECE (10 bins): 0.4485 / 0.2579
- Test Brier / ECE (10 bins): 0.4739 / 0.2057

| Threshold | Val Count | Val Coverage % | Val Accuracy % | Test Count | Test Coverage % | Test Accuracy % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| >= 0.50 | 125 | 39.06% | 95.20% | 129 | 40.31% | 97.67% |
| >= 0.60 | 108 | 33.75% | 98.15% | 99 | 30.94% | 97.98% |
| >= 0.70 | 72 | 22.50% | 98.61% | 72 | 22.50% | 98.61% |
| >= 0.80 | 45 | 14.06% | 100.00% | 44 | 13.75% | 100.00% |
| >= 0.90 | 20 | 6.25% | 100.00% | 10 | 3.12% | 100.00% |

### `CalibratedLinearSVC`
- Validation Brier / ECE (10 bins): 0.3034 / 0.1777
- Test Brier / ECE (10 bins): 0.3809 / 0.1225

| Threshold | Val Count | Val Coverage % | Val Accuracy % | Test Count | Test Coverage % | Test Accuracy % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| >= 0.50 | 247 | 77.19% | 91.90% | 240 | 75.00% | 86.25% |
| >= 0.60 | 206 | 64.38% | 95.15% | 209 | 65.31% | 88.52% |
| >= 0.70 | 156 | 48.75% | 98.08% | 182 | 56.88% | 90.11% |
| >= 0.80 | 97 | 30.31% | 100.00% | 89 | 27.81% | 97.75% |
| >= 0.90 | 0 | 0.00% | N/A | 0 | 0.00% | N/A |

## Selection Rationale & Honest Limitations
- `LinearSVC` achieved the highest `val.csv` Macro F1 among the 3 linear/probabilistic families and maintains sub-second batch inference latency.
- Combining word (1,2)-grams with character `char_wb` (3,5)-grams helps capture Hinglish spelling variants and domain abbreviations.
- Limitations: Macro F1 is sensitive to low-support core categories (`support <= 5` in `test.csv`) and overlapping/ambiguous complaint subtypes (e.g., positive balance disconnected vs. power in meter but site disconnected) as well as the 30 conflicting normalized texts identified in Phase 1.
- Calibration diagnostics provide empirical confidence-coverage trade-offs for Phase 3 pseudo-labeling thresholds and Phase 4 novelty/unknown routing.
