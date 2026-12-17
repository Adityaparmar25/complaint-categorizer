# Intelligent Customer Complaint Categorizer user guide

## How to launch the app on Windows 11

1. Open the `ComplaintCategorizer` folder.
2. Double-click `ComplaintCategorizer.exe`.
3. A local console window opens and your default web browser opens at `http://127.0.0.1:8501` (or the next free port in `8501` to `8520` if `8501` is busy).
4. Keep the console window open while using the app, and close it when you are done.

All processing runs locally on `127.0.0.1`. Customer names, account numbers, and complaint descriptions never leave your computer.

## Step by step workflow

### 1. Upload a complaint file

Click Browse files or drag and drop a local `.xlsx` or `.csv` file. Files are read directly into memory (`io.BytesIO`) and are never written to disk. If your Excel workbook has multiple sheets, pick the target sheet from the dropdown (it defaults to `Complaint Details Report` when present).

### 2. Verify the complaint column

The app detects the complaint description column automatically (for example `COMPLAINT_DETAILS` or common aliases). Confirm the selected column or pick a different column from the dropdown if your file uses a custom header.

### 3. Start analysis

Click Start Analysis. The local calibrated classifier (`LinearSVC` with word and character TF-IDF) and cosine novelty index process all rows locally.

### 4. Review dashboard and download reports

Right below the KPI cards, three download buttons provide the full outputs:

- Download Categorized Excel (`.xlsx`) creates a 3 sheet workbook:
  1. `Categorized Complaints`: all original columns kept untouched plus `Predicted_Category`, `Classification_Status`, `Confidence_Score`, `Top_Existing_Category_Prediction`, `Review_Recommendation`, and `Candidate_Cluster_ID`.
  2. `Category Summary`: ranked counts and percentages separating `Confirmed Category`, `Candidate (Unconfirmed)`, and `Uncertain / Review`.
  3. `New-Category Candidates`: candidate cluster IDs, top keywords, up to 3 representative examples, closest existing predictions, and flagging evidence.
- Download PDF Summary Report (`.pdf`) creates an executive summary with a KPI table, a routing status chart, a vector horizontal bar chart of the top 10 categories, a top 15 categories table, candidate summaries, and review notes.
- Download Interactive Dashboard (`.html`) creates a standalone 100% offline HTML dashboard with interactive Plotly charts, client side status/search filtering, and KPI cards that open in any browser without internet access.

The interface organizes results across four tabs:

- Dashboard: interactive slicers, 5 KPI cards, 4 linked Plotly charts (category bar chart, routing donut chart, category hierarchy treemap, and confidence histogram), and a drill down complaint table.
- All categorized complaints: full table with status and category filters.
- Review and candidate groups: unconfirmed candidate clusters and the manual review queue.
- User guide: quick operational reference inside the app.

### 5. Clear session data

Click Clear Session Data in the left sidebar after downloading your reports to remove uploaded tables and generated exports from memory.

## Understanding the three outcomes

| Outcome | Meaning | Action Required |
| --- | --- | --- |
| Existing Category | Calibrated confidence >= 0.55, top 1 vs top 2 margin >= 0.20, and training similarity >= 0.39. | Ready for reporting. |
| Review Recommended | Text under 3 words, low confidence or narrow margin, or unclustered unfamiliar wording. | Manual analyst review recommended. |
| Potential New Category | Dense cluster (>= 4 complaints, cosine cohesion >= 0.25) of uncertain or unfamiliar complaints (`CAND-01`, `CAND-02`, etc.). | Marked `Candidate (Unconfirmed)`. Requires analyst authorization before promotion to the official taxonomy. |

## Data confidentiality and limitations

No external APIs, cloud models, databases, or usage telemetry are used, and no temporary complaint files are written to disk. Very short descriptions (under 3 words), blank cells, and punctuation only rows always route to `Review Recommended`. Overlapping complaint subtypes may also route to review when confidence margin is narrow, and rare novel issues with 1 to 3 examples in a batch cannot form a candidate cluster (`min_cluster_size = 4`).
