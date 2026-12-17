"""Phase 1 data preparation, grouped stratified splitting, and confidential-safe audit."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Optional

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from text_utils import normalize_category, normalize_complaint_text, word_count


TARGET_SHEET = "Complaint Details Report"
RARE_CATEGORY_THRESHOLD = 10
SHORT_TEXT_WORD_THRESHOLD = 3
RANDOM_STATE = 42


@dataclass(frozen=True)
class AuditMetrics:
    """Aggregated, non-confidential metrics for the Phase 1 dataset audit."""

    input_path: str
    sheet_names: list[str]
    inspected_sheet: str
    raw_row_count: int
    raw_column_count: int
    short_or_empty_count: int
    empty_category_count: int
    exact_norm_duplicate_rows: int
    unique_norm_texts_with_duplicates: int
    conflict_text_groups: int
    conflict_rows: int
    core_row_count: int
    core_category_count: int
    rare_row_count: int
    rare_category_count: int
    train_count: int
    val_count: int
    test_count: int
    train_semi_labeled_count: int
    train_semi_unlabeled_count: int
    overlap_train_val: int
    overlap_train_test: int
    overlap_val_test: int
    train_core_categories: int
    val_core_categories: int
    test_core_categories: int
    min_words_valid: int
    median_words_valid: float
    max_words_valid: int


def load_raw_complaints(input_path: Path) -> tuple[pd.DataFrame, list[str], str]:
    """Load the target Excel sheet (or first sheet) using openpyxl."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with pd.ExcelFile(input_path, engine="openpyxl") as excel_file:
        sheet_names = [str(s) for s in excel_file.sheet_names]
        if not sheet_names:
            raise ValueError(f"Workbook contains no sheets: {input_path}")
        selected_sheet = TARGET_SHEET if TARGET_SHEET in sheet_names else sheet_names[0]
        df = pd.read_excel(excel_file, sheet_name=selected_sheet)

    required_cols = {"COMPLAINT_NO", "COMPLAINT_DETAILS", "COMPLAINT_SUBTYPE"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in '{selected_sheet}': {sorted(missing)}")

    return df, sheet_names, selected_sheet


def _pick_best_fold(
    df: pd.DataFrame,
    n_splits: int,
    label_col: str,
    group_col: str,
    target_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the StratifiedGroupKFold split closest to target_ratio with max label coverage."""
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
    )
    best_score: Optional[tuple[int, float]] = None
    best_indices: Optional[tuple[pd.Index, pd.Index]] = None

    total_rows = len(df)
    for train_idx, holdout_idx in splitter.split(df, df[label_col], df[group_col]):
        holdout_labels = df.iloc[holdout_idx][label_col].nunique()
        ratio_diff = abs((len(holdout_idx) / total_rows) - target_ratio)
        score = (holdout_labels, -ratio_diff)
        if best_score is None or score > best_score:
            best_score = score
            best_indices = (df.index[train_idx], df.index[holdout_idx])

    assert best_indices is not None
    main_idx, holdout_idx = best_indices
    return df.loc[main_idx].copy(), df.loc[holdout_idx].copy()


def run_data_prep(
    input_path: Path,
    out_dir: Path,
    report_path: Path,
) -> AuditMetrics:
    """Execute Phase 1 data cleaning, splitting, and non-confidential reporting."""
    raw_df, sheet_names, selected_sheet = load_raw_complaints(input_path)
    raw_row_count = int(len(raw_df))
    raw_col_count = int(len(raw_df.columns))

    # Build sanitized dataframe excluding all PII and post-resolution columns.
    clean_df = pd.DataFrame(
        {
            "COMPLAINT_NO": raw_df["COMPLAINT_NO"].astype(str).str.strip(),
            "cleaned_text": raw_df["COMPLAINT_DETAILS"].apply(normalize_complaint_text),
            "normalized_category": raw_df["COMPLAINT_SUBTYPE"].apply(normalize_category),
        }
    )
    clean_df["word_count"] = clean_df["cleaned_text"].apply(word_count)
    clean_df["is_short_or_empty"] = clean_df["word_count"] < SHORT_TEXT_WORD_THRESHOLD

    short_or_empty_count = int(clean_df["is_short_or_empty"].sum())
    empty_category_count = int(clean_df["normalized_category"].eq("").sum())

    # Duplicate and label-conflict diagnostics on non-empty normalized texts.
    non_empty_text_df = clean_df[clean_df["cleaned_text"].ne("")]
    exact_norm_dup_rows = int(non_empty_text_df["cleaned_text"].duplicated().sum())
    text_counts = non_empty_text_df["cleaned_text"].value_counts()
    unique_norm_texts_with_dups = int((text_counts > 1).sum())

    cat_per_text = non_empty_text_df.groupby("cleaned_text")["normalized_category"].nunique()
    conflicting_texts = cat_per_text[cat_per_text > 1].index
    conflict_text_groups = int(len(conflicting_texts))
    conflict_rows = int(
        non_empty_text_df["cleaned_text"].isin(conflicting_texts).sum()
    )

    # Category counts across rows with non-empty category and word_count >= 3
    valid_df = clean_df[
        (~clean_df["is_short_or_empty"]) & (clean_df["normalized_category"].ne(""))
    ].copy()
    valid_cat_counts = valid_df["normalized_category"].value_counts()

    core_categories = set(
        valid_cat_counts[valid_cat_counts >= RARE_CATEGORY_THRESHOLD].index
    )
    core_df = valid_df[valid_df["normalized_category"].isin(core_categories)].copy()

    # Rare novelty pool: all rows belonging to categories with < 10 valid examples
    # (excluding empty category labels).
    all_non_empty_cat_df = clean_df[clean_df["normalized_category"].ne("")].copy()
    rare_df = all_non_empty_cat_df[
        ~all_non_empty_cat_df["normalized_category"].isin(core_categories)
    ].copy()

    # Grouped stratified splits: ~70% train, ~15% val, ~15% test
    train_val_df, test_df = _pick_best_fold(
        core_df,
        n_splits=7,
        label_col="normalized_category",
        group_col="cleaned_text",
        target_ratio=0.15,
    )
    train_df, val_df = _pick_best_fold(
        train_val_df,
        n_splits=6,
        label_col="normalized_category",
        group_col="cleaned_text",
        target_ratio=0.15 / 0.85,
    )

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    # Semi-supervised 50/50 split on train, grouped by cleaned_text
    semi_labeled_df, semi_unlabeled_df = _pick_best_fold(
        train_df,
        n_splits=2,
        label_col="normalized_category",
        group_col="cleaned_text",
        target_ratio=0.50,
    )
    semi_labeled_df["split"] = "train_semi_labeled"
    semi_unlabeled_out = semi_unlabeled_df[
        ["COMPLAINT_NO", "cleaned_text", "word_count", "is_short_or_empty"]
    ].copy()
    semi_unlabeled_out["split"] = "train_semi_unlabeled"
    semi_unlabeled_out["_eval_only_label"] = semi_unlabeled_df["normalized_category"].values

    # Leakage verification across train / val / test
    train_texts = set(train_df["cleaned_text"])
    val_texts = set(val_df["cleaned_text"])
    test_texts = set(test_df["cleaned_text"])
    overlap_train_val = len(train_texts & val_texts)
    overlap_train_test = len(train_texts & test_texts)
    overlap_val_test = len(val_texts & test_texts)

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise RuntimeError(
            "Data leakage detected between splits: "
            f"train-val={overlap_train_val}, train-test={overlap_train_test}, val-test={overlap_val_test}"
        )

    # Persist outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    modeling_cols = [
        "COMPLAINT_NO",
        "cleaned_text",
        "word_count",
        "normalized_category",
        "is_short_or_empty",
    ]
    split_cols = modeling_cols + ["split"]

    core_df[modeling_cols].to_csv(out_dir / "core_labeled.csv", index=False)
    rare_df[modeling_cols].to_csv(out_dir / "rare_novelty_pool.csv", index=False)
    train_df[split_cols].to_csv(out_dir / "train.csv", index=False)
    val_df[split_cols].to_csv(out_dir / "val.csv", index=False)
    test_df[split_cols].to_csv(out_dir / "test.csv", index=False)
    semi_labeled_df[split_cols].to_csv(out_dir / "train_semi_labeled.csv", index=False)
    semi_unlabeled_out.to_csv(out_dir / "train_semi_unlabeled.csv", index=False)

    splits_summary = {
        "raw_row_count": raw_row_count,
        "core_labeled_count": int(len(core_df)),
        "core_category_count": int(len(core_categories)),
        "rare_novelty_pool_count": int(len(rare_df)),
        "rare_category_count": int(rare_df["normalized_category"].nunique()),
        "train_count": int(len(train_df)),
        "val_count": int(len(val_df)),
        "test_count": int(len(test_df)),
        "train_semi_labeled_count": int(len(semi_labeled_df)),
        "train_semi_unlabeled_count": int(len(semi_unlabeled_out)),
        "leakage_check": {
            "train_val_overlap": overlap_train_val,
            "train_test_overlap": overlap_train_test,
            "val_test_overlap": overlap_val_test,
        },
        "category_coverage": {
            "train": int(train_df["normalized_category"].nunique()),
            "val": int(val_df["normalized_category"].nunique()),
            "test": int(test_df["normalized_category"].nunique()),
        },
    }
    (out_dir / "splits_summary.json").write_text(
        json.dumps(splits_summary, indent=2), encoding="utf-8"
    )

    metrics = AuditMetrics(
        input_path=str(input_path),
        sheet_names=sheet_names,
        inspected_sheet=selected_sheet,
        raw_row_count=raw_row_count,
        raw_column_count=raw_col_count,
        short_or_empty_count=short_or_empty_count,
        empty_category_count=empty_category_count,
        exact_norm_duplicate_rows=exact_norm_dup_rows,
        unique_norm_texts_with_duplicates=unique_norm_texts_with_dups,
        conflict_text_groups=conflict_text_groups,
        conflict_rows=conflict_rows,
        core_row_count=int(len(core_df)),
        core_category_count=int(len(core_categories)),
        rare_row_count=int(len(rare_df)),
        rare_category_count=int(rare_df["normalized_category"].nunique()),
        train_count=int(len(train_df)),
        val_count=int(len(val_df)),
        test_count=int(len(test_df)),
        train_semi_labeled_count=int(len(semi_labeled_df)),
        train_semi_unlabeled_count=int(len(semi_unlabeled_out)),
        overlap_train_val=overlap_train_val,
        overlap_train_test=overlap_train_test,
        overlap_val_test=overlap_val_test,
        train_core_categories=int(train_df["normalized_category"].nunique()),
        val_core_categories=int(val_df["normalized_category"].nunique()),
        test_core_categories=int(test_df["normalized_category"].nunique()),
        min_words_valid=int(valid_df["word_count"].min()) if not valid_df.empty else 0,
        median_words_valid=(
            float(valid_df["word_count"].median()) if not valid_df.empty else 0.0
        ),
        max_words_valid=int(valid_df["word_count"].max()) if not valid_df.empty else 0,
    )

    report_md = _build_audit_markdown(metrics, clean_df, core_categories)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")
    return metrics


def _build_audit_markdown(
    metrics: AuditMetrics,
    clean_df: pd.DataFrame,
    core_categories: set[str],
) -> str:
    """Format aggregated, confidential-safe Phase 1 audit markdown."""
    cat_counts = (
        clean_df[clean_df["normalized_category"].ne("")]
        .groupby("normalized_category")
        .agg(
            total_rows=("COMPLAINT_NO", "count"),
            valid_rows=("is_short_or_empty", lambda s: int((~s).sum())),
        )
        .sort_values("valid_rows", ascending=False)
    )

    total_rows = max(metrics.raw_row_count, 1)
    lines: list[str] = [
        "# Phase 1 Dataset Audit Report",
        "",
        "## Dataset Overview",
        f"- **Source File:** `{metrics.input_path}`",
        f"- **Sheet Names:** {', '.join(f'`{s}`' for s in metrics.sheet_names)}",
        f"- **Inspected Sheet:** `{metrics.inspected_sheet}`",
        f"- **Raw Rows:** {metrics.raw_row_count}",
        f"- **Raw Columns:** {metrics.raw_column_count} (PII & post-resolution columns excluded from modeling outputs)",
        f"- **Short/Empty Descriptions (`word_count < {SHORT_TEXT_WORD_THRESHOLD}`):** {metrics.short_or_empty_count}",
        f"- **Empty Category Rows:** {metrics.empty_category_count}",
        f"- **Valid Text Word Count (min / median / max):** {metrics.min_words_valid} / {metrics.median_words_valid:.1f} / {metrics.max_words_valid}",
        "",
        "## Duplicate & Label-Conflict Diagnostics",
        f"- **Exact Normalized-Text Duplicate Rows:** {metrics.exact_norm_duplicate_rows}",
        f"- **Unique Normalized Texts Appearing >1 Time:** {metrics.unique_norm_texts_with_duplicates}",
        f"- **Conflicting Normalized Texts (mapped to >1 category):** {metrics.conflict_text_groups}",
        f"- **Total Rows Involved in Label Conflicts:** {metrics.conflict_rows}",
        "",
        "## Core vs. Rare Novelty Pool",
        f"- **Core Labeled Rows (`>= {RARE_CATEGORY_THRESHOLD}` valid examples & `word_count >= {SHORT_TEXT_WORD_THRESHOLD}`):** {metrics.core_row_count} across {metrics.core_category_count} categories",
        f"- **Rare Novelty Pool Rows (`< {RARE_CATEGORY_THRESHOLD}` valid examples):** {metrics.rare_row_count} across {metrics.rare_category_count} categories",
        "",
        "## Grouped Stratified Split Summary & Leakage Verification",
        f"- **Train (`train.csv`):** {metrics.train_count} rows ({metrics.train_count / max(metrics.core_row_count, 1) * 100:.1f}%) — {metrics.train_core_categories}/{metrics.core_category_count} core categories",
        f"- **Validation (`val.csv`):** {metrics.val_count} rows ({metrics.val_count / max(metrics.core_row_count, 1) * 100:.1f}%) — {metrics.val_core_categories}/{metrics.core_category_count} core categories",
        f"- **Test (`test.csv`):** {metrics.test_count} rows ({metrics.test_count / max(metrics.core_row_count, 1) * 100:.1f}%) — {metrics.test_core_categories}/{metrics.core_category_count} core categories",
        f"- **Semi-Supervised Labeled (`train_semi_labeled.csv`):** {metrics.train_semi_labeled_count} rows",
        f"- **Semi-Supervised Unlabeled (`train_semi_unlabeled.csv`):** {metrics.train_semi_unlabeled_count} rows",
        f"- **Leakage Check (Overlapping Normalized Texts):** train∩val={metrics.overlap_train_val}, train∩test={metrics.overlap_train_test}, val∩test={metrics.overlap_val_test}",
        "",
        "## Category Distribution",
        "",
        "| Normalized Category | Total Rows | Valid Rows (`>=3` words) | Total % | Pool |",
        "| --- | ---: | ---: | ---: | --- |",
    ]

    for category, row in cat_counts.iterrows():
        pool = "Core" if category in core_categories else "Rare (<10)"
        pct = int(row["total_rows"]) / total_rows * 100.0
        lines.append(
            f"| `{category}` | {int(row['total_rows'])} | {int(row['valid_rows'])} | {pct:.2f}% | {pool} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Phase 1 data preparation."""
    parser = argparse.ArgumentParser(
        description="Prepare sanitized complaint datasets and generate Phase 1 audit."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to raw Excel workbook (e.g. data/raw/Consumer Complain.xlsx).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for processed datasets (default: data/processed).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/phase1_dataset_audit.md"),
        help="Path for aggregated markdown audit report.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    metrics = run_data_prep(
        input_path=args.input,
        out_dir=args.out_dir,
        report_path=args.report,
    )
    print(
        f"Phase 1 complete: core={metrics.core_row_count} ({metrics.core_category_count} categories), "
        f"rare={metrics.rare_row_count} ({metrics.rare_category_count} categories), "
        f"splits=({metrics.train_count}/{metrics.val_count}/{metrics.test_count}), "
        f"leakage_overlaps=({metrics.overlap_train_val}/{metrics.overlap_train_test}/{metrics.overlap_val_test})."
    )
    print(f"Audit report saved to: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
