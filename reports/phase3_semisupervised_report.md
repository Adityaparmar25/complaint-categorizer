# Phase 3 Semi-Supervised Learning Experiment Report

## Controlled Experiment Comparison (`train_semi_labeled.csv` + `train_semi_unlabeled.csv`)
- Seed Set: 799 labeled rows | **Unlabeled Pool:** 798 rows
- Selected Self-Training Config: `tau >= 0.75`, `margin >= 0.20`, `cap_mode = uncapped`, iterations = 2, accepted = 355 (44.49% of pool), pseudo-label purity = 90.42%

| Model | Split | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Rare-Class Macro F1 (<=5) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Supervised-50% (799 rows)` | Val | 0.7750 | 0.6368 | 0.5582 | 0.5773 | 0.7469 | 0.4920 |
| `Supervised-50% (799 rows)` | Test | 0.7156 | 0.6453 | 0.5233 | 0.5543 | 0.6852 | 0.4748 |
| `Self-Trained-50%+Pseudo (1154 rows)` | Val | 0.7812 | 0.6475 | 0.5670 | 0.5892 | 0.7591 | 0.4920 |
| `Self-Trained-50%+Pseudo (1154 rows)` | Test | 0.7250 | 0.6487 | 0.5376 | 0.5715 | 0.7017 | 0.4748 |
| `Full-Supervised-100% (1,597 rows)` | Val | 0.7969 | 0.6953 | 0.6186 | 0.6389 | 0.7769 | 0.5685 |
| `Full-Supervised-100% (1,597 rows)` | Test | 0.7469 | 0.6356 | 0.5521 | 0.5730 | 0.7275 | 0.4602 |

## Confidence Threshold & Class-Cap Sweep (`val.csv` Selection)

| Cap Mode | Tau | Iters | Accepted | Pool % | Purity % | Val Acc | Val Macro F1 | Val Rare F1 | Rare Guard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `uncapped` | 0.65 | 2 | 489 | 61.28% | 86.71% | 0.7500 | 0.5701 | 0.5053 | PASS |
| `uncapped` | 0.70 | 2 | 431 | 54.01% | 89.10% | 0.7500 | 0.5647 | 0.4520 | FAIL |
| `uncapped` | 0.75 | 2 | 355 | 44.49% | 90.42% | 0.7812 | 0.5892 | 0.4920 | PASS |
| `uncapped` | 0.80 | 2 | 230 | 28.82% | 94.78% | 0.7625 | 0.5565 | 0.4520 | FAIL |
| `capped_2x` | 0.65 | 2 | 489 | 61.28% | 86.71% | 0.7500 | 0.5701 | 0.5053 | PASS |
| `capped_2x` | 0.70 | 2 | 431 | 54.01% | 89.10% | 0.7500 | 0.5647 | 0.4520 | FAIL |
| `capped_2x` | 0.75 | 2 | 355 | 44.49% | 90.42% | 0.7812 | 0.5892 | 0.4920 | PASS |
| `capped_2x` | 0.80 | 2 | 230 | 28.82% | 94.78% | 0.7625 | 0.5565 | 0.4520 | FAIL |

## Pseudo-Label Class Distribution Check (Selected Config)
- Added to Non-Rare Core Categories: 346 | **Added to Rare Core Categories (test support <= 5):** 9

| Category | Seed (50%) Count | Pseudo-Labels Added | Group |
| --- | ---: | ---: | --- |
| `Recharged But Balance Not Updated` | 166 | 149 | Non-Rare Core |
| `BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)` | 219 | 128 | Non-Rare Core |
| `Meter Non-Communicating` | 63 | 38 | Non-Rare Core |
| `Bill Not Generated` | 17 | 12 | Non-Rare Core |
| `Meter Defective/ Faulty` | 29 | 8 | Non-Rare Core |
| `Meter Burnt` | 17 | 5 | Non-Rare Core |
| `Excess/Less Charge Deduction Related` | 25 | 4 | Non-Rare Core |
| `Login Issue(In Mobile App)` | 12 | 4 | Rare Core (<=5) |
| `No Daily Deduction Happen` | 10 | 3 | Rare Core (<=5) |
| `Load/Phase Change Request Not Completed` | 11 | 2 | Rare Core (<=5) |
| `Power in meter but site disconnected` | 49 | 2 | Non-Rare Core |
| `BALANCE POSITIVE BUT POWER not available in meter` | 34 | 0 | Non-Rare Core |
| `Loose Connection At Terminal/Meter Sparking` | 5 | 0 | Rare Core (<=5) |
| `Meter Is Not Disconnecting Although Negative Balance` | 4 | 0 | Rare Core (<=5) |
| `Mobile App Crashing/ Not Opening/ Hanging (In Mobile App)` | 4 | 0 | Rare Core (<=5) |
| `Never Received Sms` | 6 | 0 | Rare Core (<=5) |
| `No Display/Display Faulty` | 10 | 0 | Rare Core (<=5) |
| `No Light In Meter` | 15 | 0 | Non-Rare Core |
| `Others` | 4 | 0 | Rare Core (<=5) |
| `Others (App Related)` | 12 | 0 | Rare Core (<=5) |
| `Reconnection Related` | 66 | 0 | Non-Rare Core |
| `Sudden Deduction Happen` | 21 | 0 | Non-Rare Core |

## Retention Decision & Section 5.3 Safeguard Verdict
- Controlled 50% Experiment Result: Self-Training changed `test.csv` Macro F1 by `+0.0172` and Rare-Class Macro F1 by `+0.0000` vs `Supervised-50%` (improved_with_rare_safeguard = `True`).
- Retained Production Model (`models/final_classifier.joblib`): `Full-Supervised-100%` (1597 training rows, 3938.76 KB)
- Safeguard Verdict: Retained Full-Supervised-100% (1,597 verified rows) per Section 5.3 safeguard: no external --extra-unlabeled data was supplied, and the controlled 50% self-training experiment does not exceed full verified supervision.
