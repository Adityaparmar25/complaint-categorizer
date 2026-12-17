# Phase 4 New-Category Discovery & Three-Way Routing Report

## Calibrated Router Thresholds (Tuned Strictly on `val.csv`)
- Minimum Calibrated Confidence (`accept_prob`): >= 0.55
- Minimum Top-1 vs Top-2 Margin (`accept_margin`): >= 0.20
- Minimum Training Cosine Similarity (`min_similarity`): >= 0.39
- Validation Accepted Coverage / Accuracy: 69.06% / 93.21%

## Three-Way Routing Breakdown (`test.csv` Familiar vs `rare_novelty_pool.csv` Unseen)

| Evaluation Slice | Total | Existing Category | Review Recommended | Potential New Category | Existing-Category Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `test.csv` (Familiar) | 320 | 226 (70.6%) | 69 (21.6%) | 25 (7.8%) | 87.61% |
| `rare_novelty_pool.csv` (Unseen Rare) | 63 | 9 (14.3%) | 49 (77.8%) | 5 (7.9%) | N/A (unseen classes) |

## Candidate Discovery Comparison: Method A (K-Means) vs Method B (DBSCAN)
- Uncertain / Unfamiliar Pool Size: 144 rows
- Selected Production Method: `dbscan`
- Selection Rationale: DBSCAN cleanly isolated dense unfamiliar pockets into qualifying candidate clusters while leaving scattered ambiguous complaints in Review Recommended without forcing diffuse points into catch-all clusters.

| Method | Best Params | Raw Clusters | Qualifying Candidates | Rejected Clusters | Candidate Rows | Review/Noise Rows | Noise Ratio | Cosine Silhouette | Post-Hoc Purity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Method A: K-Means | `{"k": 6}` | 6 | 6 | 0 | 144 | 0 | 0.00 | 0.0786 | 23.61% |
| Method B: DBSCAN | `{"eps": 0.55, "min_samples": 4}` | 3 | 3 | 0 | 30 | 114 | 0.79 | 0.2987 | 43.33% |

## Qualifying Candidate Groups (Selected Method)

| Candidate ID | Status | Count | Cohesion | Top Keywords | Top Existing Predictions | Mean Conf / Sim |
| --- | --- | ---: | ---: | --- | --- | --- |
| `CAND-01` | Candidate (Unconfirmed) | 19 | 0.5971 | `light, meter, meter light, balance, positive` | `BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED); BALANCE POSITIVE BUT POWER not available in meter` | 0.445 / 0.725 |
| `CAND-02` | Candidate (Unconfirmed) | 7 | 0.6872 | `मीटर, मीटर line, line, लाइट, नही` | `No Light In Meter; Load/Phase Change Request Not Completed` | 0.268 / 0.729 |
| `CAND-03` | Candidate (Unconfirmed) | 4 | 0.8188 | `recharge, recharge bt, bt connected, bt, connected` | `Recharged But Balance Not Updated; Reconnection Related` | 0.341 / 0.484 |

## Honest Limitations & Safeguards (Section 6.5)
- Rare unseen categories with only 1 to 3 examples cannot satisfy `min_cluster_size >= 4` and are intentionally routed to `Review Recommended` rather than forced into synthetic clusters.
- Familiar but overlapping or ambiguously worded complaints (e.g., disconnection vs. reconnection subtypes) may enter `Review Recommended` or candidate pools when confidence margin is narrow.
- All discovered groups carry `Candidate (Unconfirmed)` status and require human analyst authorization before promotion to the official category taxonomy.
