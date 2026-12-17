# Phase 1 Dataset Audit Report

## Dataset Overview
- Source File: `data\raw\Consumer Complain.xlsx`
- Sheet Names: `Complaint Details Report`
- Inspected Sheet: `Complaint Details Report`
- Raw Rows: 2318
- Raw Columns: 39 (PII & post-resolution columns excluded from modeling outputs)
- Short/Empty Descriptions (`word_count < 3`): 22
- Empty Category Rows: 0
- Valid Text Word Count (min / median / max): 3 / 19.0 / 283

## Duplicate & Label-Conflict Diagnostics
- Exact Normalized-Text Duplicate Rows: 384
- Unique Normalized Texts Appearing >1 Time: 191
- Conflicting Normalized Texts (mapped to >1 category): 30
- Total Rows Involved in Label Conflicts: 127

## Core vs. Rare Novelty Pool
- Core Labeled Rows (`>= 10` valid examples & `word_count >= 3`): 2237 across 22 categories
- Rare Novelty Pool Rows (`< 10` valid examples): 63 across 17 categories

## Grouped Stratified Split Summary & Leakage Verification
- Train (`train.csv`): 1597 rows (71.4%) , 22/22 core categories
- Validation (`val.csv`): 320 rows (14.3%) , 22/22 core categories
- Test (`test.csv`): 320 rows (14.3%) , 22/22 core categories
- Semi-Supervised Labeled (`train_semi_labeled.csv`): 799 rows
- Semi-Supervised Unlabeled (`train_semi_unlabeled.csv`): 798 rows
- Leakage Check (Overlapping Normalized Texts): train∩val=0, train∩test=0, val∩test=0

## Category Distribution

| Normalized Category | Total Rows | Valid Rows (`>=3` words) | Total % | Pool |
| --- | ---: | ---: | ---: | --- |
| `BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)` | 615 | 614 | 26.53% | Core |
| `Recharged But Balance Not Updated` | 469 | 464 | 20.23% | Core |
| `Reconnection Related` | 187 | 184 | 8.07% | Core |
| `Meter Non-Communicating` | 176 | 176 | 7.59% | Core |
| `Power in meter but site disconnected` | 141 | 139 | 6.08% | Core |
| `BALANCE POSITIVE BUT POWER not available in meter` | 96 | 96 | 4.14% | Core |
| `Meter Defective/ Faulty` | 82 | 81 | 3.54% | Core |
| `Excess/Less Charge Deduction Related` | 70 | 70 | 3.02% | Core |
| `Sudden Deduction Happen` | 57 | 57 | 2.46% | Core |
| `Bill Not Generated` | 50 | 50 | 2.16% | Core |
| `Meter Burnt` | 49 | 48 | 2.11% | Core |
| `No Light In Meter` | 44 | 44 | 1.90% | Core |
| `Others (App Related)` | 33 | 33 | 1.42% | Core |
| `Login Issue(In Mobile App)` | 31 | 31 | 1.34% | Core |
| `Load/Phase Change Request Not Completed` | 30 | 30 | 1.29% | Core |
| `No Daily Deduction Happen` | 28 | 28 | 1.21% | Core |
| `No Display/Display Faulty` | 26 | 26 | 1.12% | Core |
| `Never Received Sms` | 17 | 17 | 0.73% | Core |
| `Loose Connection At Terminal/Meter Sparking` | 17 | 16 | 0.73% | Core |
| `Meter Is Not Disconnecting Although Negative Balance` | 13 | 12 | 0.56% | Core |
| `Others` | 14 | 11 | 0.60% | Core |
| `Mobile App Crashing/ Not Opening/ Hanging (In Mobile App)` | 10 | 10 | 0.43% | Core |
| `MOBILE NUMBER CHANGE REQUEST NOT COMPLETED` | 9 | 8 | 0.39% | Rare (<10) |
| `Meter Shifting Request` | 7 | 7 | 0.30% | Rare (<10) |
| `Meter Seal Broken/Not Sealed` | 8 | 7 | 0.35% | Rare (<10) |
| `Final Bill Related` | 6 | 6 | 0.26% | Rare (<10) |
| `Mobile Number/Email Updation Related(In Mobile App)` | 6 | 5 | 0.26% | Rare (<10) |
| `Not Able To Pay/Recharge` | 4 | 4 | 0.17% | Rare (<10) |
| `Welcome Message Not Received` | 4 | 4 | 0.17% | Rare (<10) |
| `Wrong smart meter number/mismatch/no smart meter/Swapping of smart meter` | 3 | 3 | 0.13% | Rare (<10) |
| `Amount Of Old Meter Charged Wrongly` | 4 | 3 | 0.17% | Rare (<10) |
| `Low Voltage` | 3 | 3 | 0.13% | Rare (<10) |
| `Meter Not Installed/Commissioned Properly` | 2 | 2 | 0.09% | Rare (<10) |
| `Notification Received After Final Bill` | 2 | 2 | 0.09% | Rare (<10) |
| `Installment Related` | 1 | 1 | 0.04% | Rare (<10) |
| `Meter Not Installed (New Connection)` | 1 | 1 | 0.04% | Rare (<10) |
| `Meter ByPass` | 1 | 1 | 0.04% | Rare (<10) |
| `NAME CORRECTION REQUEST NOT COMPLETED` | 1 | 1 | 0.04% | Rare (<10) |
| `Registration Issue(In Mobile App)` | 1 | 1 | 0.04% | Rare (<10) |
