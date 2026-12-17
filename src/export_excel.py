"""In-memory 3-sheet Excel report generator aligned with Sections 9.1-9.3."""

from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_FORMULA_PREFIXES = ("=", "+", "-", "@")

_HEADER_FILL = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_TOTAL_FILL = PatternFill(start_color="E9ECEF", end_color="E9ECEF", fill_type="solid")
_TOTAL_FONT = Font(name="Calibri", size=11, bold=True, color="111111")
_BODY_FONT = Font(name="Calibri", size=10, color="111111")
_THIN_BORDER = Border(
    left=Side(style="thin", color="D0D7DE"),
    right=Side(style="thin", color="D0D7DE"),
    top=Side(style="thin", color="D0D7DE"),
    bottom=Side(style="thin", color="D0D7DE"),
)

_STATUS_ROW_FILLS = {
    "Existing Category": PatternFill(start_color="EDF7ED", end_color="EDF7ED", fill_type="solid"),
    "Confirmed Category": PatternFill(start_color="EDF7ED", end_color="EDF7ED", fill_type="solid"),
    "Review Recommended": PatternFill(start_color="FFF8E1", end_color="FFF8E1", fill_type="solid"),
    "Uncertain / Review": PatternFill(start_color="FFF8E1", end_color="FFF8E1", fill_type="solid"),
    "Potential New Category": PatternFill(start_color="EEF2FF", end_color="EEF2FF", fill_type="solid"),
    "Candidate (Unconfirmed)": PatternFill(start_color="EEF2FF", end_color="EEF2FF", fill_type="solid"),
}


def _sanitize_cell(value: Any) -> Any:
    """Sanitize XML control characters and guard against Excel formula injection."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (int, float, bool)):
        return value
    text = _XML_ILLEGAL_RE.sub("", str(value))
    if text and text[0] in _FORMULA_PREFIXES:
        text = "'" + text
    return text


def _style_header_row(ws: Any, num_cols: int) -> None:
    """Apply navy header styling, freeze top row, and enable auto-filter."""
    ws.row_dimensions[1].height = 24
    for col_idx in range(1, num_cols + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _THIN_BORDER
    ws.freeze_panes = "A2"
    last_col = get_column_letter(max(num_cols, 1))
    ws.auto_filter.ref = f"A1:{last_col}{max(ws.max_row, 1)}"


def _set_column_widths(ws: Any, wide_cols: set[str]) -> None:
    """Set sensible capped column widths based on header and content length."""
    for col_idx in range(1, ws.max_column + 1):
        header_val = str(ws.cell(row=1, column=col_idx).value or "")
        max_len = len(header_val)
        for row_idx in range(2, min(ws.max_row + 1, 202)):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        cap = 55 if header_val in wide_cols else 34
        width = min(max(max_len + 4, 12), cap)
        ws.column_dimensions[get_column_letter(col_idx)].width = width


def _write_sheet1_categorized(wb: Workbook, categorized_df: pd.DataFrame, text_col: str) -> None:
    """Write Worksheet 1: Categorized Complaints preserving all original columns."""
    ws = wb.active
    ws.title = "Categorized Complaints"

    appended_cols = [
        "Predicted_Category",
        "Classification_Status",
        "Confidence_Score",
        "Top_Existing_Category_Prediction",
        "Review_Recommendation",
        "Candidate_Cluster_ID",
    ]
    original_cols = [c for c in categorized_df.columns if c not in appended_cols]
    ordered_cols = original_cols + [c for c in appended_cols if c in categorized_df.columns]

    ws.append([_sanitize_cell(c) for c in ordered_cols])
    status_idx = ordered_cols.index("Classification_Status") + 1 if "Classification_Status" in ordered_cols else None
    wide_cols = {text_col, "Predicted_Category", "Top_Existing_Category_Prediction", "Review_Recommendation"}

    for row_idx, (_, row) in enumerate(categorized_df[ordered_cols].iterrows(), start=2):
        values = [_sanitize_cell(row[col]) for col in ordered_cols]
        ws.append(values)
        status_val = str(row["Classification_Status"]) if status_idx else ""
        row_fill = _STATUS_ROW_FILLS.get(status_val)
        for col_idx, col_name in enumerate(ordered_cols, start=1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = _BODY_FONT
            cell.border = _THIN_BORDER
            if row_fill is not None:
                cell.fill = row_fill
            wrap = col_name in wide_cols
            align_h = "right" if col_name == "Confidence_Score" else "left"
            cell.alignment = Alignment(horizontal=align_h, vertical="top", wrap_text=wrap)
            if col_name == "Confidence_Score" and isinstance(cell.value, (int, float)):
                cell.number_format = "0.0000"

    _style_header_row(ws, len(ordered_cols))
    _set_column_widths(ws, wide_cols)


def _write_sheet2_summary(wb: Workbook, category_summary_df: pd.DataFrame) -> None:
    """Write Worksheet 2: Category Summary with Confirmed vs Review vs Candidate separation."""
    ws = wb.create_sheet(title="Category Summary")
    headers = ["Rank", "Category_Name", "Complaint_Count", "Percentage", "Category_Status"]
    ws.append(headers)

    # Order: Confirmed Category first, then Candidate (Unconfirmed), then Uncertain / Review
    status_order = {
        "Confirmed Category": 0,
        "Candidate (Unconfirmed)": 1,
        "Uncertain / Review": 2,
    }
    ordered = category_summary_df.copy()
    ordered["_order"] = ordered["Category Status"].map(status_order).fillna(3)
    ordered = ordered.sort_values(["_order", "Complaint Count"], ascending=[True, False]).reset_index(drop=True)

    total_count = int(ordered["Complaint Count"].sum()) if not ordered.empty else 0
    total_pct = round(float(ordered["Percentage"].sum()), 2) if not ordered.empty else 0.0

    for rank_num, (_, row) in enumerate(ordered.iterrows(), start=1):
        cat_status = str(row["Category Status"])
        values = [
            rank_num,
            _sanitize_cell(row["Category Name"]),
            int(row["Complaint Count"]),
            float(row["Percentage"]),
            _sanitize_cell(cat_status),
        ]
        ws.append(values)
        row_idx = rank_num + 1
        row_fill = _STATUS_ROW_FILLS.get(cat_status)
        for col_idx in range(1, 6):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = _BODY_FONT
            cell.border = _THIN_BORDER
            if row_fill is not None:
                cell.fill = row_fill
            if col_idx in (1, 3, 4):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            if col_idx == 4:
                cell.number_format = "0.00"

    # Total summary row
    total_row_idx = ws.max_row + 1
    ws.append(["", "Total", total_count, total_pct, "All Routed Complaints"])
    for col_idx in range(1, 6):
        cell = ws.cell(row=total_row_idx, column=col_idx)
        cell.fill = _TOTAL_FILL
        cell.font = _TOTAL_FONT
        cell.border = _THIN_BORDER
        cell.alignment = Alignment(
            horizontal="right" if col_idx in (3, 4) else "left",
            vertical="center",
        )
        if col_idx == 4:
            cell.number_format = "0.00"

    _style_header_row(ws, len(headers))
    _set_column_widths(ws, {"Category_Name"})


def _write_sheet3_candidates(wb: Workbook, candidates_df: pd.DataFrame) -> None:
    """Write Worksheet 3: New-Category Candidates (or informative empty row)."""
    ws = wb.create_sheet(title="New-Category Candidates")
    headers = [
        "Candidate_Cluster_ID",
        "Complaint_Count",
        "Top_Keywords",
        "Representative_Examples",
        "Existing_Category_Predictions",
        "Candidate_Status",
        "Flagging_Evidence",
        "Review_Notes",
    ]
    ws.append(headers)
    wide_cols = {
        "Top_Keywords",
        "Representative_Examples",
        "Existing_Category_Predictions",
        "Flagging_Evidence",
        "Review_Notes",
    }

    if candidates_df.empty:
        ws.append(
            [
                "NONE",
                0,
                "N/A",
                "No qualifying candidate clusters met the minimum size (>=4) and cohesion (>=0.25) criteria.",
                "N/A",
                "Candidate (Unconfirmed)",
                "All uncertain/unfamiliar complaints were routed to Review Recommended.",
                "No new category action required.",
            ]
        )
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=2, column=col_idx)
            cell.font = _BODY_FONT
            cell.border = _THIN_BORDER
            cell.fill = _STATUS_ROW_FILLS["Review Recommended"]
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    else:
        for row_idx, (_, row) in enumerate(candidates_df[headers].iterrows(), start=2):
            ws.append([_sanitize_cell(row[col]) for col in headers])
            for col_idx, col_name in enumerate(headers, start=1):
                cell = ws.cell(row=row_idx, column=col_idx)
                cell.font = _BODY_FONT
                cell.border = _THIN_BORDER
                cell.fill = _STATUS_ROW_FILLS["Candidate (Unconfirmed)"]
                cell.alignment = Alignment(
                    horizontal="right" if col_name == "Complaint_Count" else "left",
                    vertical="top",
                    wrap_text=col_name in wide_cols,
                )

    _style_header_row(ws, len(headers))
    _set_column_widths(ws, wide_cols)


def build_excel_report(analysis_result: dict[str, Any]) -> bytes:
    """Build the 3-sheet Excel report strictly in-memory and return bytes."""
    wb = Workbook()
    text_col = str(analysis_result["summary_stats"]["text_column"])
    _write_sheet1_categorized(wb, analysis_result["categorized_df"], text_col)
    _write_sheet2_summary(wb, analysis_result["category_summary_df"])
    _write_sheet3_candidates(wb, analysis_result["candidates_df"])

    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()
