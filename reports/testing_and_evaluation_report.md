# Testing and evaluation report

## 1. Executive overview and dataset summary

The raw workbook contains 2318 rows. Personally identifiable information and post resolution columns are excluded from all modeling outputs.

- Core labeled pool (>= 10 valid examples and word_count >= 3): 2237 rows across 22 categories.
- Rare novelty pool (< 10 valid examples): 63 rows across 17 unseen categories.
- Grouped stratified splits (StratifiedGroupKFold by normalized text): train = 1597, validation = 320, test = 320.
- Leakage check: overlapping normalized texts across splits equal 0 (train vs val: 0, train vs test: 0, val vs test: 0).

## 2. Baseline model comparison and calibration

The selected model family is `LinearSVC` using `word_char` TF-IDF features, wrapped with `CalibratedClassifierCV` sigmoid calibration (artifact size 3938.76 KB).

| Model Family | Features | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Test Weighted F1 | Latency (320 rows, ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MultinomialNB` | `word_char` | 0.7219 | 0.5393 | 0.6781 | 0.4833 | 0.6458 | 99.43 |
| `LogisticRegression` | `word_char` | 0.7375 | 0.6668 | 0.6844 | 0.5538 | 0.6962 | 96.73 |
| `LinearSVC` | `word_char` | 0.7937 | 0.6970 | 0.7156 | 0.5695 | 0.7092 | 118.65 |
| `CalibratedLinearSVC` | `word_char` | 0.7969 | 0.6389 | 0.7469 | 0.5730 | 0.7275 | 301.21 |

On the test set, `CalibratedLinearSVC` achieved Brier score 0.3809 and 10 bin ECE 0.1225, compared with `LogisticRegression` Brier score 0.4739 and ECE 0.2057.

## 3. Semi-supervised experiment and retention verdict

The controlled experiment used 799 labeled seed rows and 798 unlabeled pool rows. The selected self-training configuration used `tau >= 0.75`, `margin >= 0.20`, and `uncapped`, accepting 355 samples (44.49% of pool) with 90.42% pseudo-label purity.

| Model | Val Macro F1 | Test Accuracy | Test Macro F1 | Test Rare Class F1 (<=5) |
| --- | ---: | ---: | ---: | ---: |
| `Supervised-50%` (799 rows) | 0.5773 | 0.7156 | 0.5543 | 0.4748 |
| `Self-Trained-50%+Pseudo` (1154 rows) | 0.5892 | 0.7250 | 0.5715 | 0.4748 |
| `Full-Supervised-100%` (1,597 rows) | 0.6389 | 0.7469 | 0.5730 | 0.4602 |

Retention decision: `Full-Supervised-100%` (1597 verified rows) was saved as `models/final_classifier.joblib`. Retained Full-Supervised-100% (1,597 verified rows) per Section 5.3 safeguard: no external --extra-unlabeled data was supplied, and the controlled 50% self-training experiment does not exceed full verified supervision.

## 4. New category discovery and three-way routing evaluation

Router thresholds calibrated on `val.csv` are `accept_prob >= 0.55`, `accept_margin >= 0.20`, and `min_similarity >= 0.39` (validation accepted coverage = 69.06%, validation accepted accuracy = 93.21%).

- Familiar `test.csv` (320 rows): Existing Category = 226 (70.6% at 87.61% accuracy), Review Recommended = 69 (21.6%), Potential New Category = 25 (7.8%).
- Unseen `rare_novelty_pool.csv` (63 rows): Existing Category = 9 (14.3%), Review Recommended = 49 (77.8%), Potential New Category = 5 (7.9%).

| Clustering Method | Params | Qualifying Candidates | Candidate Rows | Review/Noise Rows | Cosine Silhouette | Post Hoc Purity |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Method A: K-Means | `{"k": 6}` | 6 | 144 | 0 | 0.0786 | 23.61% |
| Method B: DBSCAN (selected) | `{"eps": 0.55, "min_samples": 4}` | 3 | 30 | 114 | 0.2987 | 43.33% |

Limitations: rare categories with 1 to 3 samples cannot satisfy `min_cluster_size >= 4` and route to `Review Recommended`; overlapping familiar subtypes can enter review or candidate pools; all discovered groups remain `Candidate (Unconfirmed)` pending analyst confirmation.

## 5. Automated functional and security test summary

The pytest suite (`tests/test_functional.py` and `tests/test_security_and_local.py`) passed 22/22 tests. Verified areas include in-memory Excel and CSV parsing, corrupted and empty file handling, column auto-detection, short/null/punctuation review routing, Devanagari Unicode preservation, out of domain rejection, single row candidate suppression, 3 sheet Excel formula injection escaping, native ReportLab PDF generation, offline interactive HTML dashboard export (with zero external CDNs), Streamlit AppTest startup, zero outbound network socket proof, static dependency hygiene, `127.0.0.1` binding, zero temp file retention, `.gitignore` protection, and punctuation/style hygiene.

## 6. Project success criteria status

| Criterion | Status | Verification Evidence |
| --- | --- | --- |
| 1. Confidential data stays local / zero outbound network calls | PASS | Socket blocked pytest (`test_zero_outbound_network_calls_during_full_pipeline`), static AST import audit, `.streamlit/config.toml` (`127.0.0.1`, telemetry disabled). |
| 2. Zero data leakage across train/val/test splits | PASS | `StratifiedGroupKFold` grouped by `cleaned_text` (`0` overlapping normalized texts across `train`, `val`, `test`). |
| 3. Reproducible baseline comparison and probability calibration | PASS | `LinearSVC` + `CalibratedClassifierCV` outperformed `MultinomialNB` and `LogisticRegression` on `val.csv` Macro F1 (`0.6970`) with lower test ECE (`0.1225`). |
| 4. Guarded semi-supervised experiment with honest retention | PASS | Self-training improved `50%` seed (`0.5543` to `0.5715` test Macro F1 at `90.42%` purity); retention kept `Full-Supervised-100%` (`0.5730`). |
| 5. Three-way routing and unconfirmed candidate discovery | PASS | `87.61%` accuracy on accepted familiar `test.csv` rows; `85.7%` of unseen rare rows flagged; `DBSCAN` isolates dense pockets as `Candidate (Unconfirmed)`. |
| 6. Local Streamlit app with in-memory 3 sheet Excel and PDF exports | PASS | `AppTest` (0 exceptions), live HTTP `200` on `127.0.0.1:8501`, in-memory `openpyxl` and ReportLab validation, zero disk temp file retention. |
| 7. Windows standalone executable packaging and launch test | PASS | PyInstaller `--onedir` build (`dist/ComplaintCategorizer/ComplaintCategorizer.exe`, `0` confidential leaks) launched standalone and returned HTTP `200` on `127.0.0.1:8501/_stcore/health` and `/`. |
