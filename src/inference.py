"""Stateless inference engine for Phase 4 three-way routing and Phase 5 UI/exports."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

from novelty_clustering import (
    ClusterGroupInfo,
    RouterThresholds,
    STATUS_EXISTING,
    STATUS_NEW_CANDIDATE,
    STATUS_REVIEW,
    compute_novelty_diagnostics,
    route_and_discover,
)
from paths import resource_path


TEXT_COL_ALIASES = (
    "complaint_details",
    "complaint_description",
    "description",
    "complaint",
    "details",
    "remarks",
    "issue",
    "narrative",
    "comment",
    "text",
)

EXCLUDED_COL_KEYWORDS = (
    "id",
    "no",
    "num",
    "name",
    "date",
    "time",
    "category",
    "subtype",
    "type",
    "status",
    "mobile",
    "phone",
    "account",
    "landmark",
    "zone",
    "circle",
    "division",
    "discom",
    "vendor",
    "role",
)


def detect_complaint_column(df: pd.DataFrame) -> tuple[Optional[str], list[str]]:
    """Auto-detect the complaint text column and return (detected_col, candidate_cols)."""
    columns = [str(c) for c in df.columns]
    lower_map = {c.strip().lower(): c for c in columns}

    candidate_cols: list[str] = []
    for col in columns:
        col_lower = col.strip().lower()
        series = df[col]
        is_text_like = pd.api.types.is_string_dtype(series) or series.dtype == object
        if is_text_like or col_lower in TEXT_COL_ALIASES:
            candidate_cols.append(col)

    for alias in TEXT_COL_ALIASES:
        if alias in lower_map:
            return lower_map[alias], candidate_cols

    for col in columns:
        col_lower = col.strip().lower()
        if any(alias in col_lower for alias in TEXT_COL_ALIASES) and not any(
            ex in col_lower for ex in ("subtype", "type", "status", "date", "no")
        ):
            return col, candidate_cols

    best_col: Optional[str] = None
    best_avg_words = 0.0
    for col in candidate_cols:
        col_lower = col.strip().lower()
        if any(ex in col_lower for ex in EXCLUDED_COL_KEYWORDS):
            continue
        non_empty = df[col].dropna().astype(str).str.strip()
        non_empty = non_empty[non_empty.ne("")]
        if non_empty.empty:
            continue
        avg_words = float(non_empty.str.split().str.len().mean())
        if avg_words > best_avg_words:
            best_avg_words = avg_words
            best_col = col

    if best_col is None and candidate_cols:
        best_col = candidate_cols[0]

    return best_col, candidate_cols


def _sanitize_example(raw_text: object, max_len: int = 120) -> str:
    """Truncate and normalize whitespace for a representative batch example."""
    text = " ".join(str("" if raw_text is None else raw_text).split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def _build_category_summary(categorized_df: pd.DataFrame) -> pd.DataFrame:
    """Build Sheet 2 category summary separating Confirmed, Uncertain, and Candidate groups."""
    total = max(len(categorized_df), 1)
    grouped = (
        categorized_df.groupby(["Predicted_Category", "Classification_Status"], dropna=False)
        .size()
        .reset_index(name="Complaint Count")
        .sort_values("Complaint Count", ascending=False)
        .reset_index(drop=True)
    )

    status_map = {
        STATUS_EXISTING: "Confirmed Category",
        STATUS_REVIEW: "Uncertain / Review",
        STATUS_NEW_CANDIDATE: "Candidate (Unconfirmed)",
    }

    grouped["Percentage"] = (grouped["Complaint Count"] / total * 100.0).round(2)
    grouped["Rank"] = np.arange(1, len(grouped) + 1)
    grouped["Category Status"] = grouped["Classification_Status"].map(status_map).fillna(
        "Uncertain / Review"
    )
    grouped = grouped.rename(columns={"Predicted_Category": "Category Name"})
    return grouped[
        ["Category Name", "Complaint Count", "Percentage", "Rank", "Category Status"]
    ]


def _build_candidates_df(
    categorized_df: pd.DataFrame,
    text_col: str,
    candidate_groups: list[ClusterGroupInfo],
) -> pd.DataFrame:
    """Build Sheet 3 candidate new-category summary table."""
    cols = [
        "Candidate_Cluster_ID",
        "Complaint_Count",
        "Top_Keywords",
        "Representative_Examples",
        "Existing_Category_Predictions",
        "Candidate_Status",
        "Flagging_Evidence",
        "Review_Notes",
    ]
    if not candidate_groups:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, Any]] = []
    for grp in candidate_groups:
        sub = categorized_df[categorized_df["Candidate_Cluster_ID"] == grp.candidate_id]
        examples = [
            _sanitize_example(val)
            for val in sub[text_col].dropna().head(3).tolist()
        ]
        evidence = (
            f"Cohesion={grp.mean_cohesion:.3f}, MeanConf={grp.mean_confidence:.3f}, "
            f"MeanTrainSim={grp.mean_similarity:.3f}"
        )
        rows.append(
            {
                "Candidate_Cluster_ID": grp.candidate_id,
                "Complaint_Count": grp.complaint_count,
                "Top_Keywords": ", ".join(grp.top_keywords),
                "Representative_Examples": " | ".join(examples),
                "Existing_Category_Predictions": "; ".join(grp.top_existing_predictions),
                "Candidate_Status": grp.candidate_status,
                "Flagging_Evidence": evidence,
                "Review_Notes": "Pending Analyst Confirmation",
            }
        )
    return pd.DataFrame(rows, columns=cols)


def analyze_complaints(
    df: pd.DataFrame,
    text_col: str,
    model_path: Optional[Path | str] = None,
    novelty_path: Optional[Path | str] = None,
    model: Any = None,
    novelty_artifacts: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run stateless categorization, novelty routing, and candidate discovery on df."""
    if text_col not in df.columns:
        raise ValueError(f"Text column '{text_col}' not found in dataframe.")

    t0 = time.perf_counter()
    resolved_model_path = (
        Path(model_path) if model_path is not None else resource_path("models/final_classifier.joblib")
    )
    resolved_novelty_path = (
        Path(novelty_path) if novelty_path is not None else resource_path("models/novelty_artifacts.joblib")
    )
    loaded_model = model if model is not None else joblib.load(resolved_model_path)
    loaded_novelty = (
        novelty_artifacts
        if novelty_artifacts is not None
        else joblib.load(resolved_novelty_path)
    )

    thresholds_dict = loaded_novelty["thresholds"]
    thresholds = RouterThresholds(
        accept_prob=float(thresholds_dict["accept_prob"]),
        accept_margin=float(thresholds_dict["accept_margin"]),
        min_similarity=float(thresholds_dict["min_similarity"]),
        val_accepted_coverage_pct=float(thresholds_dict["val_accepted_coverage_pct"]),
        val_accepted_accuracy_pct=float(thresholds_dict["val_accepted_accuracy_pct"]),
    )

    diag_df = compute_novelty_diagnostics(
        texts=df[text_col],
        model=loaded_model,
        feature_transformer=loaded_novelty["feature_transformer"],
        nn_index=loaded_novelty["nn_index"],
    )

    routed_df, candidate_groups = route_and_discover(
        diag_df=diag_df,
        thresholds=thresholds,
        selected_method=str(loaded_novelty["selected_method"]),
        method_params=dict(loaded_novelty["method_params"]),
    )

    # Preserve all original columns untouched
    categorized_df = df.copy()
    predicted_categories: list[str] = []
    for status, top_pred, cand_id in zip(
        routed_df["Classification_Status"],
        routed_df["top_existing_prediction"],
        routed_df["Candidate_Cluster_ID"],
    ):
        if status == STATUS_EXISTING:
            predicted_categories.append(str(top_pred))
        elif status == STATUS_NEW_CANDIDATE:
            predicted_categories.append(f"Potential New Category ({cand_id})")
        else:
            predicted_categories.append(STATUS_REVIEW)

    categorized_df["Predicted_Category"] = predicted_categories
    categorized_df["Top_Existing_Category_Prediction"] = routed_df[
        "top_existing_prediction"
    ].astype(str).to_numpy()
    categorized_df["Confidence_Score"] = np.round(
        routed_df["top1_prob"].to_numpy(dtype=float), 4
    )
    categorized_df["Classification_Status"] = routed_df[
        "Classification_Status"
    ].to_numpy()
    categorized_df["Review_Recommendation"] = routed_df[
        "Review_Recommendation"
    ].to_numpy()
    categorized_df["Candidate_Cluster_ID"] = routed_df[
        "Candidate_Cluster_ID"
    ].to_numpy()

    category_summary_df = _build_category_summary(categorized_df)
    candidates_df = _build_candidates_df(categorized_df, text_col, candidate_groups)

    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    total_rows = int(len(categorized_df))
    status_counts = {
        st: int((categorized_df["Classification_Status"] == st).sum())
        for st in (STATUS_EXISTING, STATUS_REVIEW, STATUS_NEW_CANDIDATE)
    }
    status_pcts = {
        st: round(status_counts[st] / max(total_rows, 1) * 100.0, 2)
        for st in (STATUS_EXISTING, STATUS_REVIEW, STATUS_NEW_CANDIDATE)
    }

    top_cats = (
        category_summary_df[
            category_summary_df["Category Status"] == "Confirmed Category"
        ]
        .head(5)[["Category Name", "Complaint Count", "Percentage"]]
        .to_dict(orient="records")
    )

    summary_stats = {
        "total_rows": total_rows,
        "text_column": text_col,
        "status_counts": status_counts,
        "status_pcts": status_pcts,
        "candidate_group_count": len(candidate_groups),
        "top_confirmed_categories": top_cats,
        "clustering_method": str(loaded_novelty["selected_method"]),
        "runtime_ms": runtime_ms,
    }

    return {
        "categorized_df": categorized_df,
        "category_summary_df": category_summary_df,
        "candidates_df": candidates_df,
        "summary_stats": summary_stats,
    }


def _load_input_table(input_path: Path) -> pd.DataFrame:
    """Load an Excel or CSV complaint file locally."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    suffix = input_path.suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        engine = "openpyxl" if suffix in {".xlsx", ".xlsm"} else None
        with pd.ExcelFile(input_path, engine=engine) as xf:
            sheet = (
                "Complaint Details Report"
                if "Complaint Details Report" in xf.sheet_names
                else xf.sheet_names[0]
            )
            return pd.read_excel(xf, sheet_name=sheet)
    if suffix == ".csv":
        return pd.read_csv(input_path)
    raise ValueError(f"Unsupported input extension: {suffix}")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for smoke-test inference."""
    parser = argparse.ArgumentParser(
        description="Run stateless complaint categorization and novelty discovery."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input Excel or CSV path.")
    parser.add_argument("--text-col", type=str, default=None, help="Optional text column name.")
    parser.add_argument("--model", type=Path, default=Path("models/final_classifier.joblib"))
    parser.add_argument("--novelty", type=Path, default=Path("models/novelty_artifacts.joblib"))
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI smoke test printing ONLY aggregated counts and candidate summaries."""
    args = build_parser().parse_args(argv)
    df = _load_input_table(args.input)
    detected_col, _ = detect_complaint_column(df)
    text_col = args.text_col if args.text_col is not None else detected_col
    if text_col is None:
        raise ValueError("Could not auto-detect complaint text column; pass --text-col.")

    result = analyze_complaints(
        df=df,
        text_col=text_col,
        model_path=args.model,
        novelty_path=args.novelty,
    )
    stats = result["summary_stats"]
    print(f"Input: {args.input} | Rows: {stats['total_rows']} | Text Col: {stats['text_column']}")
    print(
        f"Routing Counts: Existing={stats['status_counts'][STATUS_EXISTING]} ({stats['status_pcts'][STATUS_EXISTING]}%), "
        f"Review={stats['status_counts'][STATUS_REVIEW]} ({stats['status_pcts'][STATUS_REVIEW]}%), "
        f"PotentialNew={stats['status_counts'][STATUS_NEW_CANDIDATE]} ({stats['status_pcts'][STATUS_NEW_CANDIDATE]}%)"
    )
    print(
        f"Clustering Method: {stats['clustering_method']} | Candidate Groups: {stats['candidate_group_count']} | Runtime: {stats['runtime_ms']} ms"
    )
    cand_df = result["candidates_df"]
    if not cand_df.empty:
        print("Candidate Group Summaries:")
        for _, row in cand_df.iterrows():
            print(
                f"  - {row['Candidate_Cluster_ID']} ({row['Candidate_Status']}): "
                f"count={row['Complaint_Count']}, keywords=[{row['Top_Keywords']}], "
                f"evidence=[{row['Flagging_Evidence']}]"
            )
    else:
        print("Candidate Group Summaries: None qualified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
