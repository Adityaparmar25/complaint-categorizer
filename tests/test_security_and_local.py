"""Phase 6 security, privacy, offline, and local-only verification tests."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import socket
import sys
import tempfile
import tomllib

import pandas as pd
import pytest


ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from export_excel import build_excel_report  # noqa: E402
from export_html_report import build_interactive_html_report  # noqa: E402
from export_pdf import build_pdf_report  # noqa: E402
from inference import analyze_complaints  # noqa: E402


SAMPLE_XLSX = ROOT_DIR / "data" / "sample" / "fictional_sample.xlsx"

FORBIDDEN_MODULES = {
    "requests",
    "httpx",
    "aiohttp",
    "openai",
    "anthropic",
    "google.generativeai",
    "psycopg2",
    "pymongo",
    "boto3",
    "firebase",
    "urllib.request",
}


def test_zero_outbound_network_calls_during_full_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Block socket connections and prove inference + exports run 100% offline."""

    def _blocked_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Blocked outbound network call")

    monkeypatch.setattr(socket, "create_connection", _blocked_network)
    monkeypatch.setattr(socket.socket, "connect", _blocked_network)

    df = pd.read_excel(SAMPLE_XLSX, sheet_name="Complaint Details Report", engine="openpyxl")
    res = analyze_complaints(df, "COMPLAINT_DETAILS")
    excel_bytes = build_excel_report(res)
    pdf_bytes = build_pdf_report(res, source_filename="fictional_sample.xlsx")
    html_bytes = build_interactive_html_report(res, source_filename="fictional_sample.xlsx")

    assert len(excel_bytes) > 0
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"<!DOCTYPE html>" in html_bytes


def test_static_dependency_and_code_hygiene_audit() -> None:
    """Verify no forbidden external AI/cloud/DB/HTTP client imports exist."""
    py_files = [ROOT_DIR / "app.py"] + sorted(SRC_DIR.glob("*.py"))
    found_forbidden: list[tuple[str, str]] = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name in FORBIDDEN_MODULES or name.split(".")[0] in FORBIDDEN_MODULES:
                        found_forbidden.append((py_file.name, name))
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                if mod in FORBIDDEN_MODULES or mod.split(".")[0] in FORBIDDEN_MODULES:
                    found_forbidden.append((py_file.name, mod))

    assert found_forbidden == [], f"Forbidden imports detected: {found_forbidden}"

    req_lines = [
        line.strip().lower().split("==")[0]
        for line in (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for mod in FORBIDDEN_MODULES:
        assert mod not in req_lines, f"Forbidden dependency in requirements.txt: {mod}"


def test_streamlit_local_interface_restrictions() -> None:
    """Verify .streamlit/config.toml locks server to 127.0.0.1 and light theme."""
    cfg_path = ROOT_DIR / ".streamlit" / "config.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))

    assert cfg["server"]["address"] == "127.0.0.1"
    assert cfg["browser"]["gatherUsageStats"] is False
    assert cfg["global"]["developmentMode"] is False
    assert cfg["client"]["toolbarMode"] == "minimal"
    assert cfg["theme"]["base"] == "light"
    assert cfg["theme"]["textColor"] == "#111827"


def test_no_temp_or_output_files_created_on_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify inference + Excel/PDF/HTML exports leave zero new files in project or temp dir."""
    monkeypatch.setenv("TEMP", str(tmp_path))
    monkeypatch.setenv("TMP", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    proj_exts = {".xlsx", ".csv", ".pdf", ".html", ".tmp"}

    def _snapshot(base: Path) -> set[Path]:
        return {p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in proj_exts}

    proj_before = _snapshot(ROOT_DIR)

    df = pd.read_excel(SAMPLE_XLSX, sheet_name="Complaint Details Report", engine="openpyxl")
    res = analyze_complaints(df, "COMPLAINT_DETAILS")
    _ = build_excel_report(res)
    _ = build_pdf_report(res, source_filename="fictional_sample.xlsx")
    _ = build_interactive_html_report(res, source_filename="fictional_sample.xlsx")

    proj_after = _snapshot(ROOT_DIR)

    assert proj_after - proj_before == set()
    assert list(tmp_path.rglob("*")) == []


def test_gitignore_protects_confidential_data_and_models() -> None:
    """Verify .gitignore excludes raw/processed customer data and model binaries."""
    content = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in content.splitlines() if line.strip() and not line.strip().startswith("#")}
    assert "data/raw/*" in lines
    assert "data/processed/*" in lines
    assert "models/*.joblib" in lines


def test_offline_html_report_has_no_external_cdns() -> None:
    """Verify generated HTML dashboard report contains zero external script or CSS links."""
    df = pd.read_excel(SAMPLE_XLSX, sheet_name="Complaint Details Report", engine="openpyxl")
    res = analyze_complaints(df, "COMPLAINT_DETAILS")
    html_text = build_interactive_html_report(res, source_filename="fictional_sample.xlsx").decode("utf-8")

    external_tag_re = re.compile(
        r"<(?:script|link|img|iframe)\b[^>]*(?:src|href)\s*=\s*[\"']https?://",
        re.IGNORECASE,
    )
    assert external_tag_re.search(html_text) is None
    html_outside_scripts = re.sub(
        r"<script\b[^>]*>.*?</script>", "", html_text, flags=re.DOTALL | re.IGNORECASE
    ).lower()
    assert "cdn.plot.ly" not in html_outside_scripts
    assert "fonts.googleapis.com" not in html_outside_scripts


def test_human_style_and_punctuation_hygiene() -> None:
    """Verify docs, reports, app.py, export_pdf.py, and export_html_report.py follow style rules."""
    target_files = [
        ROOT_DIR / "docs" / "USER_GUIDE.md",
        ROOT_DIR / "docs" / "INSTALLATION_AND_TROUBLESHOOTING.md",
        ROOT_DIR / "reports" / "testing_and_evaluation_report.md",
        ROOT_DIR / "app.py",
        ROOT_DIR / "src" / "export_pdf.py",
        ROOT_DIR / "src" / "export_html_report.py",
    ]
    doc_and_report_files = [
        ROOT_DIR / "docs" / "USER_GUIDE.md",
        ROOT_DIR / "docs" / "INSTALLATION_AND_TROUBLESHOOTING.md",
        ROOT_DIR / "reports" / "testing_and_evaluation_report.md",
    ]

    forbidden_chars = {
        "\u2014": "em dash",
        "\u2013": "en dash",
        "\u2018": "left single curly quote",
        "\u2019": "right single curly quote",
        "\u201c": "left double curly quote",
        "\u201d": "right double curly quote",
        "\u200b": "zero width space",
        "\u00a0": "non breaking space",
        "\ufeff": "BOM",
    }
    banned_ai_words = (
        "delve",
        "tapestry",
        "underscores",
        "pivotal",
        "testament",
        "fostering",
        "showcasing",
        "seamlessly",
        "meticulously",
        "realm",
    )
    banned_word_re = re.compile(r"\b(" + "|".join(banned_ai_words) + r")\b", re.IGNORECASE)
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")

    for path in target_files:
        text = path.read_text(encoding="utf-8")
        for ch, desc in forbidden_chars.items():
            assert ch not in text, f"Found {desc} in {path.name}"
        match = banned_word_re.search(text)
        assert match is None, f"Found banned AI word '{match.group(0)}' in {path.name}"

    for path in doc_and_report_files:
        text = path.read_text(encoding="utf-8")
        emoji_match = emoji_re.search(text)
        assert emoji_match is None, f"Found decorative emoji in {path.name}"

    # Also check rendered HTML report body (excluding embedded plotly.js script blocks)
    df = pd.read_excel(SAMPLE_XLSX, sheet_name="Complaint Details Report", engine="openpyxl")
    res = analyze_complaints(df, "COMPLAINT_DETAILS")
    html_text = build_interactive_html_report(res, source_filename="fictional_sample.xlsx").decode("utf-8")
    html_without_scripts = re.sub(r"<script\b[^>]*>.*?</script>", "", html_text, flags=re.DOTALL | re.IGNORECASE)
    for ch, desc in forbidden_chars.items():
        assert ch not in html_without_scripts, f"Found {desc} in rendered HTML report"
    assert banned_word_re.search(html_without_scripts) is None

