"""Phase 6 functional test suite (fictional and synthetic data only)."""

from __future__ import annotations

import io
from pathlib import Path
import re
import sys
import zipfile

import openpyxl
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from export_excel import build_excel_report  # noqa: E402
from export_html_report import build_interactive_html_report  # noqa: E402
from export_pdf import (  # noqa: E402
    _format_evidence_multiline,
    _format_mixed_paragraph_text,
    build_pdf_report,
    register_devanagari_font,
)
from inference import analyze_complaints, detect_complaint_column  # noqa: E402
from text_utils import normalize_complaint_text, word_count  # noqa: E402


SAMPLE_XLSX = ROOT_DIR / "data" / "sample" / "fictional_sample.xlsx"


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Mirror app.py's UTF-8-sig / Latin-1 CSV fallback reader."""
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
        except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            last_err = exc
    assert last_err is not None
    raise last_err


# ---------------------------------------------------------------------------
# 1. File upload & format edge cases
# ---------------------------------------------------------------------------


def test_valid_xlsx_and_csv_encodings_load_in_memory() -> None:
    raw_xlsx = SAMPLE_XLSX.read_bytes()
    with pd.ExcelFile(io.BytesIO(raw_xlsx), engine="openpyxl") as xf:
        df_xlsx = pd.read_excel(xf, sheet_name="Complaint Details Report")
    assert len(df_xlsx) == 40
    assert "COMPLAINT_DETAILS" in df_xlsx.columns

    csv_df = pd.DataFrame(
        {
            "ID": [1, 2],
            "Description": ["Meter display blank café", "Recharge not updated résumé"],
        }
    )
    utf8_bytes = csv_df.to_csv(index=False).encode("utf-8-sig")
    latin1_bytes = csv_df.to_csv(index=False).encode("latin-1")

    loaded_utf8 = _read_csv_bytes(utf8_bytes)
    loaded_latin1 = _read_csv_bytes(latin1_bytes)
    assert len(loaded_utf8) == 2
    assert len(loaded_latin1) == 2


def test_corrupted_xlsx_and_empty_csv_raise_handled_errors() -> None:
    with pytest.raises((zipfile.BadZipFile, ValueError, OSError)):
        with pd.ExcelFile(io.BytesIO(b"not-a-valid-xlsx-file"), engine="openpyxl") as xf:
            pd.read_excel(xf)

    with pytest.raises(pd.errors.EmptyDataError):
        _read_csv_bytes(b"")

    header_only_df = _read_csv_bytes(b"COMPLAINT_NO,COMPLAINT_DETAILS\n")
    assert header_only_df.empty


@pytest.mark.parametrize(
    "columns,sample_row,expected_col",
    [
        (
            ["COMPLAINT_NO", "CONSUMER_NAME", "COMPLAINT_DETAILS", "STATUS"],
            ["C1", "Dummy", "Smart meter balance not updated after recharge", "OPEN"],
            "COMPLAINT_DETAILS",
        ),
        (
            ["ID", "Complaint Description", "Category"],
            ["1", "Power cut despite positive balance in meter", "Power"],
            "Complaint Description",
        ),
        (
            ["ID", "remarks", "Date"],
            ["1", "Meter burnt with sparking sound near terminal", "2026-12-01"],
            "remarks",
        ),
        (
            ["ID", "CustomFieldA", "UserNarrativeCol"],
            ["1", "AB", "Smart meter LCD screen is completely blank and unresponsive"],
            "UserNarrativeCol",
        ),
    ],
)
def test_detect_complaint_column_aliases_and_fallback(
    columns: list[str], sample_row: list[str], expected_col: str
) -> None:
    df = pd.DataFrame([sample_row], columns=columns)
    detected, candidates = detect_complaint_column(df)
    assert detected == expected_col
    assert expected_col in candidates


# ---------------------------------------------------------------------------
# 2. Missing, malformed, multilingual & adversarial text handling
# ---------------------------------------------------------------------------


def test_short_null_blank_and_punctuation_route_to_review() -> None:
    df = pd.DataFrame(
        {
            "COMPLAINT_NO": ["S1", "S2", "S3", "S4", "S5"],
            "COMPLAINT_DETAILS": [None, "   ", "...", "ok", "meter issue"],
        }
    )
    res = analyze_complaints(df, "COMPLAINT_DETAILS")
    out = res["categorized_df"]
    assert (out["Classification_Status"] == "Review Recommended").all()
    assert (out["Predicted_Category"] == "Review Recommended").all()
    assert res["candidates_df"].empty


def test_devanagari_hindi_text_survives_normalization_and_inference() -> None:
    hindi_text = "मीटर में लाइट नहीं आ रही है और डिस्प्ले बंद है"
    norm = normalize_complaint_text(hindi_text)
    assert "मीटर" in norm
    assert word_count(norm) >= 5

    df = pd.DataFrame(
        {
            "COMPLAINT_NO": ["H1"],
            "COMPLAINT_DETAILS": [hindi_text],
        }
    )
    res = analyze_complaints(df, "COMPLAINT_DETAILS")
    assert len(res["categorized_df"]) == 1
    assert res["categorized_df"].loc[0, "Classification_Status"] in {
        "Existing Category",
        "Review Recommended",
    }


def test_unseen_out_of_domain_text_not_forced_into_existing_category() -> None:
    df = pd.DataFrame(
        {
            "COMPLAINT_NO": ["OOD1", "OOD2"],
            "COMPLAINT_DETAILS": [
                "Satellite dish antenna alignment drifted during monsoon storm",
                "Hydraulic elevator brake pad noise on seventh floor",
            ],
        }
    )
    res = analyze_complaints(df, "COMPLAINT_DETAILS")
    out = res["categorized_df"]
    assert (out["Classification_Status"] != "Existing Category").all()


# ---------------------------------------------------------------------------
# 3. Three-way routing & candidate confirmation safeguards
# ---------------------------------------------------------------------------


def test_single_unfamiliar_complaint_never_creates_candidate_cluster() -> None:
    df = pd.DataFrame(
        {
            "COMPLAINT_NO": ["U1", "U2"],
            "COMPLAINT_DETAILS": [
                "Quantum blockchain firmware handshake timeout on smart toaster",
                "Recharged Rs 500 online but balance not updated in smart meter",
            ],
        }
    )
    res = analyze_complaints(df, "COMPLAINT_DETAILS")
    assert res["candidates_df"].empty
    assert (res["categorized_df"]["Classification_Status"] != "Potential New Category").all()


def test_fictional_sample_full_pipeline_structure_and_safeguards() -> None:
    df = pd.read_excel(SAMPLE_XLSX, sheet_name="Complaint Details Report", engine="openpyxl")
    original_cols = list(df.columns)
    assert len(original_cols) == 39

    res = analyze_complaints(df, "COMPLAINT_DETAILS")
    cat_df = res["categorized_df"]
    sum_df = res["category_summary_df"]
    cand_df = res["candidates_df"]

    # All 39 original columns preserved untouched + 6 appended ML columns
    appended_expected = {
        "Predicted_Category",
        "Top_Existing_Category_Prediction",
        "Confidence_Score",
        "Classification_Status",
        "Review_Recommendation",
        "Candidate_Cluster_ID",
    }
    assert list(cat_df.columns[:39]) == original_cols
    assert appended_expected.issubset(set(cat_df.columns))
    pd.testing.assert_frame_equal(cat_df[original_cols], df)

    # Category summary percentages sum to ~100.0% and statuses are cleanly separated
    assert pytest.approx(sum_df["Percentage"].sum(), abs=0.2) == 100.0
    assert set(sum_df["Category Status"]).issubset(
        {"Confirmed Category", "Uncertain / Review", "Candidate (Unconfirmed)"}
    )

    # Every candidate row must remain Candidate (Unconfirmed)
    assert not cand_df.empty
    assert (cand_df["Candidate_Status"] == "Candidate (Unconfirmed)").all()


# ---------------------------------------------------------------------------
# 4. Excel & PDF output verification
# ---------------------------------------------------------------------------


def test_excel_and_pdf_outputs_with_formula_injection_and_zero_candidates() -> None:
    # A) Fictional sample (with candidates) + formula injection rows
    df_sample = pd.read_excel(SAMPLE_XLSX, sheet_name="Complaint Details Report", engine="openpyxl")
    inj_rows = pd.DataFrame(
        {
            "COMPLAINT_NO": ["=HYPERLINK(\"http://evil.local\")", "+1+1", "-2+3", "@SUM(A1)"],
            "COMPLAINT_DETAILS": [
                "=HYPERLINK(\"http://evil.local\",\"click\") meter issue",
                "+1+1 smart meter balance not updated",
                "-2+3 power disconnected despite balance",
                "@SUM(A1) meter display blank",
            ],
        }
    )
    for col in df_sample.columns:
        if col not in inj_rows.columns:
            inj_rows[col] = ""
    inj_rows = inj_rows[df_sample.columns]
    combined = pd.concat([df_sample, inj_rows], ignore_index=True)

    res = analyze_complaints(combined, "COMPLAINT_DETAILS")
    excel_bytes = build_excel_report(res)
    wb = openpyxl.load_workbook(io.BytesIO(excel_bytes))

    assert wb.sheetnames == [
        "Categorized Complaints",
        "Category Summary",
        "New-Category Candidates",
    ]
    ws1 = wb["Categorized Complaints"]
    assert ws1.max_row == len(combined) + 1  # header + data rows

    # Verify formula injection cells in the last 4 rows are escaped with leading single quote
    for row_idx in range(len(df_sample) + 2, ws1.max_row + 1):
        cno = str(ws1.cell(row=row_idx, column=1).value)
        assert cno.startswith("'")

    pdf_bytes = build_pdf_report(res, source_filename="fictional_sample.xlsx")
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000
    assert len(re.findall(rb"/Type\s*/Page\b", pdf_bytes)) >= 1

    # B) Zero-candidate batch
    df_zero = pd.DataFrame(
        {
            "COMPLAINT_NO": ["Z1", "Z2"],
            "COMPLAINT_DETAILS": [
                "Recharged Rs 500 online but balance not updated in smart meter",
                "ok",
            ],
        }
    )
    res_zero = analyze_complaints(df_zero, "COMPLAINT_DETAILS")
    assert res_zero["candidates_df"].empty

    excel_zero = build_excel_report(res_zero)
    wb_zero = openpyxl.load_workbook(io.BytesIO(excel_zero))
    assert wb_zero.sheetnames == [
        "Categorized Complaints",
        "Category Summary",
        "New-Category Candidates",
    ]
    ws3_zero = wb_zero["New-Category Candidates"]
    assert ws3_zero.max_row == 2
    assert ws3_zero.cell(row=2, column=1).value == "NONE"

    pdf_zero = build_pdf_report(res_zero, source_filename="zero_cand.csv")
    assert pdf_zero.startswith(b"%PDF-")
    assert len(pdf_zero) > 1000


def test_interactive_html_report_generation_with_and_without_candidates() -> None:
    df_sample = pd.read_excel(SAMPLE_XLSX, sheet_name="Complaint Details Report", engine="openpyxl")
    res = analyze_complaints(df_sample, "COMPLAINT_DETAILS")
    html_bytes = build_interactive_html_report(res, source_filename="fictional_sample.xlsx")
    html_text = html_bytes.decode("utf-8")

    assert "<!DOCTYPE html>" in html_text
    assert "Plotly" in html_text
    assert "Top 12 categories by complaint count" in html_text
    assert "Routing status breakdown" in html_text
    assert "Category hierarchy treemap" in html_text
    assert "Confidence score distribution by status" in html_text
    assert "Total complaints" in html_text
    assert "CAND-01" in html_text

    df_zero = pd.DataFrame(
        {
            "COMPLAINT_NO": ["Z1", "Z2"],
            "COMPLAINT_DETAILS": [
                "Recharged Rs 500 online but balance not updated in smart meter",
                "ok",
            ],
        }
    )
    res_zero = analyze_complaints(df_zero, "COMPLAINT_DETAILS")
    html_zero = build_interactive_html_report(res_zero, source_filename="zero.csv").decode("utf-8")
    assert "No qualifying candidate clusters" in html_zero


def test_pdf_devanagari_candidate_cluster_and_evidence_formatting() -> None:
    has_font, font_path = register_devanagari_font()
    if sys.platform.startswith("win"):
        assert has_font is True
        assert font_path is not None

    wrapped = _format_mixed_paragraph_text("मीटर लाइट बिजली", has_deva_font=True)
    assert '<font name="DevaFont">' in wrapped
    # Short-i matra in बिजली (ब+ि) reorders before ब for ReportLab
    assert "\u093f\u092c" in wrapped

    fallback = _format_mixed_paragraph_text("मीटर बिजली", has_deva_font=False)
    assert not any("\u0900" <= ch <= "\u097F" for ch in fallback)

    ev_html = _format_evidence_multiline("Cohesion=0.695, MeanConf=0.335, MeanTrainSim=0.729")
    assert "Cohesion: 0.695<br/>Mean conf: 0.335<br/>Train sim: 0.729" == ev_html

    synthetic_res = {
        "categorized_df": pd.DataFrame(),
        "category_summary_df": pd.DataFrame(
            [
                {
                    "Category Name": "Potential New Category (CAND-01)",
                    "Complaint Count": 5,
                    "Percentage": 100.0,
                    "Rank": 1,
                    "Category Status": "Candidate (Unconfirmed)",
                }
            ]
        ),
        "candidates_df": pd.DataFrame(
            [
                {
                    "Candidate_Cluster_ID": "CAND-01",
                    "Complaint_Count": 5,
                    "Top_Keywords": "मीटर, लाइट, बिजली",
                    "Representative_Examples": "मीटर में बिजली नहीं है",
                    "Existing_Category_Predictions": "No Light In Meter",
                    "Candidate_Status": "Candidate (Unconfirmed)",
                    "Flagging_Evidence": "Cohesion=0.695, MeanConf=0.335, MeanTrainSim=0.729",
                    "Review_Notes": "Pending Analyst Confirmation",
                }
            ]
        ),
        "summary_stats": {
            "total_rows": 5,
            "text_column": "COMPLAINT_DETAILS",
            "status_counts": {
                "Existing Category": 0,
                "Review Recommended": 0,
                "Potential New Category": 5,
            },
            "status_pcts": {
                "Existing Category": 0.0,
                "Review Recommended": 0.0,
                "Potential New Category": 100.0,
            },
            "candidate_group_count": 1,
            "clustering_method": "dbscan",
        },
    }
    pdf_bytes = build_pdf_report(synthetic_res, source_filename="hindi_candidates.xlsx")
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000


# ---------------------------------------------------------------------------
# 5. Streamlit UI smoke test (AppTest)
# ---------------------------------------------------------------------------


def test_streamlit_app_startup_smoke() -> None:
    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
    at.run()
    assert len(at.exception) == 0
    assert any("Intelligent Customer Complaint Categorizer" in t.value for t in at.title)
    assert any(b.label == "Clear Session Data" for b in at.sidebar.button)
