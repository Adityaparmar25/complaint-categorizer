"""In-memory executive PDF report generator using ReportLab."""

from __future__ import annotations

from datetime import datetime
import io
import os
from pathlib import Path
import re
from typing import Any, Optional
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


_PRIMARY_TEXT = colors.HexColor("#111827")
_SECONDARY_TEXT = colors.HexColor("#334155")
_NAVY = colors.HexColor("#1F6F8B")
_TEAL = colors.HexColor("#0F766E")
_AMBER = colors.HexColor("#B45309")
_INDIGO = colors.HexColor("#4338CA")
_LIGHT_BG = colors.HexColor("#F1F5F9")
_BORDER = colors.HexColor("#CBD5E1")
_BADGE_BG = colors.HexColor("#ECFDF5")
_BADGE_FG = colors.HexColor("#065F46")

_DEVA_FONT_NAME = "DevaFont"
_DEVA_SPAN_RE = re.compile(r"([\u0900-\u097F]+)")
_SHORT_I_RE = re.compile(
    r"([\u0915-\u0939\u0958-\u095f](?:\u094d[\u0915-\u0939\u0958-\u095f])*)\u093f"
)

_DEVA_TO_LATIN: dict[str, str] = {
    "\u0901": "n", "\u0902": "n", "\u0903": "h",
    "\u0905": "a", "\u0906": "aa", "\u0907": "i", "\u0908": "ee",
    "\u0909": "u", "\u090a": "oo", "\u090b": "ri", "\u090f": "e",
    "\u0910": "ai", "\u0913": "o", "\u0914": "au",
    "\u0915": "k", "\u0916": "kh", "\u0917": "g", "\u0918": "gh", "\u0919": "ng",
    "\u091a": "ch", "\u091b": "chh", "\u091c": "j", "\u091d": "jh", "\u091e": "ny",
    "\u091f": "t", "\u0920": "th", "\u0921": "d", "\u0922": "dh", "\u0923": "n",
    "\u0924": "t", "\u0925": "th", "\u0926": "d", "\u0927": "dh", "\u0928": "n",
    "\u092a": "p", "\u092b": "ph", "\u092c": "b", "\u092d": "bh", "\u092e": "m",
    "\u092f": "y", "\u0930": "r", "\u0932": "l", "\u0935": "v", "\u0936": "sh",
    "\u0937": "sh", "\u0938": "s", "\u0939": "h",
    "\u093e": "a", "\u093f": "i", "\u0940": "ee", "\u0941": "u", "\u0942": "oo",
    "\u0947": "e", "\u0948": "ai", "\u094b": "o", "\u094c": "au", "\u094d": "",
    "\u0958": "q", "\u0959": "kh", "\u095a": "gh", "\u095b": "z", "\u095c": "r",
    "\u095d": "rh", "\u095e": "f", "\u0964": ".", "\u0965": ".",
    "\u0966": "0", "\u0967": "1", "\u0968": "2", "\u0969": "3", "\u096a": "4",
    "\u096b": "5", "\u096c": "6", "\u096d": "7", "\u096e": "8", "\u096f": "9",
}

_REGISTERED_DEVA_FONT_FILE: Optional[str] = None


def register_devanagari_font() -> tuple[bool, Optional[str]]:
    """Detect and register a Windows or Linux Devanagari TrueType font for ReportLab."""
    global _REGISTERED_DEVA_FONT_FILE
    if _DEVA_FONT_NAME in pdfmetrics.getRegisteredFontNames():
        return True, _REGISTERED_DEVA_FONT_FILE

    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidate_paths = [
        fonts_dir / "Nirmala.ttf",
        fonts_dir / "Nirmala.ttc",
        fonts_dir / "mangal.ttf",
        fonts_dir / "aparaj.ttf",
        Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf"),
    ]
    for fpath in candidate_paths:
        if not fpath.exists():
            continue
        try:
            if fpath.suffix.lower() == ".ttc":
                pdfmetrics.registerFont(TTFont(_DEVA_FONT_NAME, str(fpath), subfontIndex=0))
            else:
                pdfmetrics.registerFont(TTFont(_DEVA_FONT_NAME, str(fpath)))
            _REGISTERED_DEVA_FONT_FILE = str(fpath)
            return True, _REGISTERED_DEVA_FONT_FILE
        except Exception:
            continue
    return False, None


def _reorder_short_i_matra(text: str) -> str:
    """Move Devanagari short-i matra (U+093F) before its preceding consonant cluster."""
    return _SHORT_I_RE.sub("\u093f\\1", text)


def _transliterate_devanagari_to_latin(text: str) -> str:
    """Fallback transliteration when no Devanagari system font is available."""
    out: list[str] = []
    for ch in text:
        if ch in _DEVA_TO_LATIN:
            out.append(_DEVA_TO_LATIN[ch])
        elif "\u0900" <= ch <= "\u097F":
            continue
        else:
            out.append(ch)
    return "".join(out)


def _format_mixed_paragraph_text(text: object, has_deva_font: bool) -> str:
    """Format mixed Latin/Devanagari text for ReportLab Paragraph XML safely."""
    raw = str("" if text is None else text)
    if not _DEVA_SPAN_RE.search(raw):
        return escape(raw)

    parts = _DEVA_SPAN_RE.split(raw)
    rendered: list[str] = []
    for part in parts:
        if not part:
            continue
        if _DEVA_SPAN_RE.fullmatch(part):
            if has_deva_font:
                reordered = _reorder_short_i_matra(part)
                rendered.append(f'<font name="{_DEVA_FONT_NAME}">{escape(reordered)}</font>')
            else:
                rendered.append(escape(_transliterate_devanagari_to_latin(part)))
        else:
            rendered.append(escape(part))
    return "".join(rendered)


def _format_evidence_multiline(evidence_text: object) -> str:
    """Format candidate flagging evidence across clean lines without truncating numbers."""
    raw = " ".join(str("" if evidence_text is None else evidence_text).split())
    cohesion = re.search(r"Cohesion=([0-9.]+)", raw)
    mean_conf = re.search(r"MeanConf=([0-9.]+)", raw)
    train_sim = re.search(r"MeanTrainSim=([0-9.]+)", raw)
    if cohesion and mean_conf and train_sim:
        return (
            f"Cohesion: {cohesion.group(1)}<br/>"
            f"Mean conf: {mean_conf.group(1)}<br/>"
            f"Train sim: {train_sim.group(1)}"
        )
    return escape(raw)


def _truncate(text: object, max_len: int = 38) -> str:
    """Truncate text cleanly for table/chart labels."""
    s = " ".join(str("" if text is None else text).split())
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


def _build_horizontal_bar_chart(summary_df: pd.DataFrame, has_deva_font: bool) -> Drawing:
    """Create a native ReportLab vector HorizontalBarChart of the top 10 categories."""
    top10 = summary_df.sort_values("Complaint Count", ascending=False).head(10)
    ordered = top10.iloc[::-1].reset_index(drop=True)

    counts = [int(v) for v in ordered["Complaint Count"].tolist()]
    raw_labels = [_truncate(v, max_len=34) for v in ordered["Category Name"].tolist()]
    has_deva_label = any(_DEVA_SPAN_RE.search(lbl) for lbl in raw_labels)
    if has_deva_label and not has_deva_font:
        labels = [_transliterate_devanagari_to_latin(lbl) for lbl in raw_labels]
    elif has_deva_label and has_deva_font:
        labels = [_reorder_short_i_matra(lbl) for lbl in raw_labels]
    else:
        labels = raw_labels

    if not counts:
        counts = [0]
        labels = ["No Data"]

    drawing = Drawing(490, 200)
    chart = HorizontalBarChart()
    chart.x = 180
    chart.y = 20
    chart.height = 165
    chart.width = 275
    chart.data = [counts]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = (
        _DEVA_FONT_NAME if (has_deva_label and has_deva_font) else "Helvetica"
    )
    chart.categoryAxis.labels.fontSize = 7.5
    chart.categoryAxis.labels.fillColor = _PRIMARY_TEXT
    chart.categoryAxis.labels.dx = -4
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(counts) * 1.2 if max(counts) > 0 else 10
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 7.5
    chart.valueAxis.labels.fillColor = _PRIMARY_TEXT
    chart.bars[0].fillColor = _TEAL
    chart.bars[0].strokeColor = _TEAL
    chart.barLabelFormat = "%d"
    chart.barLabels.nudge = 8
    chart.barLabels.fontName = "Helvetica-Bold"
    chart.barLabels.fontSize = 7.5
    chart.barLabels.fillColor = _PRIMARY_TEXT
    drawing.add(chart)
    return drawing


def _build_routing_status_chart(status_counts: dict[str, int]) -> Drawing:
    """Create a compact native ReportLab VerticalBarChart for the 3 routing outcomes."""
    labels = ["Existing", "Review", "New Cand."]
    values = [
        int(status_counts.get("Existing Category", 0)),
        int(status_counts.get("Review Recommended", 0)),
        int(status_counts.get("Potential New Category", 0)),
    ]

    drawing = Drawing(490, 145)
    chart = VerticalBarChart()
    chart.x = 65
    chart.y = 22
    chart.height = 105
    chart.width = 360
    chart.data = [values]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = "Helvetica-Bold"
    chart.categoryAxis.labels.fontSize = 8.5
    chart.categoryAxis.labels.fillColor = _PRIMARY_TEXT
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(values) * 1.25 if max(values) > 0 else 10
    chart.valueAxis.labels.fontName = "Helvetica"
    chart.valueAxis.labels.fontSize = 7.5
    chart.valueAxis.labels.fillColor = _PRIMARY_TEXT
    chart.bars[0].fillColor = _NAVY
    chart.bars[0].strokeColor = _NAVY
    chart.bars[(0, 0)].fillColor = _TEAL
    chart.bars[(0, 1)].fillColor = _AMBER
    chart.bars[(0, 2)].fillColor = _INDIGO
    chart.barLabelFormat = "%d"
    chart.barLabels.nudge = 6
    chart.barLabels.fontName = "Helvetica-Bold"
    chart.barLabels.fontSize = 8
    chart.barLabels.fillColor = _PRIMARY_TEXT
    drawing.add(chart)
    return drawing


def build_pdf_report(
    analysis_result: dict[str, Any],
    source_filename: str = "Uploaded Dataset",
) -> bytes:
    """Build an executive PDF report strictly in-memory using ReportLab."""
    has_deva_font, _ = register_devanagari_font()

    stats = analysis_result["summary_stats"]
    summary_df: pd.DataFrame = analysis_result["category_summary_df"]
    candidates_df: pd.DataFrame = analysis_result["candidates_df"]

    safe_source = escape(Path(source_filename).name) if source_filename else "Uploaded Dataset"
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
        title="Intelligent Customer Complaint Categorization Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        textColor=_PRIMARY_TEXT,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=_SECONDARY_TEXT,
        spaceAfter=6,
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=_PRIMARY_TEXT,
        spaceBefore=10,
        spaceAfter=5,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10.5,
        textColor=_PRIMARY_TEXT,
    )
    note_style = ParagraphStyle(
        "NoteBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=_PRIMARY_TEXT,
    )

    story: list[Any] = []

    story.append(Paragraph("Intelligent Customer Complaint Categorization Report", title_style))
    story.append(
        Paragraph(
            f"<b>Source file:</b> {safe_source} | <b>Generated locally:</b> {timestamp_str}",
            subtitle_style,
        )
    )
    badge_table = Table(
        [[Paragraph("Local processing: 100% offline inference, no customer data transmitted externally.", cell_style)]],
        colWidths=[7.15 * inch],
    )
    badge_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _BADGE_BG),
                ("TEXTCOLOR", (0, 0), (-1, -1), _BADGE_FG),
                ("BOX", (0, 0), (-1, -1), 0.75, _TEAL),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(badge_table)
    story.append(Spacer(1, 8))

    # 1. Executive KPI summary
    story.append(Paragraph("1. Executive KPI summary", section_style))
    sc = stats["status_counts"]
    sp = stats["status_pcts"]
    kpi_rows = [
        ["Metric", "Count", "Share / Detail"],
        ["Total Complaints Analyzed", f"{stats['total_rows']}", f"Text Col: {escape(str(stats['text_column']))}"],
        ["Existing Category (Confirmed)", f"{sc.get('Existing Category', 0)}", f"{sp.get('Existing Category', 0.0):.2f}%"],
        ["Review Recommended (Uncertain)", f"{sc.get('Review Recommended', 0)}", f"{sp.get('Review Recommended', 0.0):.2f}%"],
        ["Potential New Category (Candidate)", f"{sc.get('Potential New Category', 0)}", f"{sp.get('Potential New Category', 0.0):.2f}%"],
        ["Candidate Groups Discovered", f"{stats['candidate_group_count']}", f"Method: {escape(str(stats['clustering_method']))}"],
    ]
    kpi_table = Table(kpi_rows, colWidths=[3.2 * inch, 1.4 * inch, 2.55 * inch])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("TEXTCOLOR", (0, 1), (-1, -1), _PRIMARY_TEXT),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 6))

    # 2. Routing status distribution chart
    story.append(Paragraph("2. Three way routing status distribution", section_style))
    story.append(_build_routing_status_chart(sc))
    story.append(Spacer(1, 4))

    # 3. Top 10 categories chart
    story.append(Paragraph("3. Top 10 complaint categories (vector chart)", section_style))
    story.append(_build_horizontal_bar_chart(summary_df, has_deva_font=has_deva_font))
    story.append(Spacer(1, 4))

    # 4. Top 15 table
    story.append(Paragraph("4. Top complaint categories and routing status (top 15)", section_style))
    top15 = summary_df.sort_values("Complaint Count", ascending=False).head(15)
    cat_rows: list[list[Any]] = [["Rank", "Category Name", "Count", "%", "Status"]]
    for idx, (_, row) in enumerate(top15.iterrows(), start=1):
        cat_text = _format_mixed_paragraph_text(_truncate(row["Category Name"], 70), has_deva_font)
        cat_rows.append(
            [
                str(idx),
                Paragraph(cat_text, cell_style),
                str(int(row["Complaint Count"])),
                f"{float(row['Percentage']):.2f}%",
                Paragraph(escape(str(row["Category Status"])), cell_style),
            ]
        )
    cat_table = Table(
        cat_rows,
        colWidths=[0.45 * inch, 3.65 * inch, 0.7 * inch, 0.7 * inch, 1.65 * inch],
    )
    cat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("TEXTCOLOR", (0, 1), (-1, -1), _PRIMARY_TEXT),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (0, 0), (0, -1), "RIGHT"),
                ("ALIGN", (2, 0), (3, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(cat_table)
    story.append(Spacer(1, 6))

    # 5. Potential new category candidates
    story.append(Paragraph("5. Potential new category candidates", section_style))
    if candidates_df.empty:
        story.append(
            Paragraph(
                "No qualifying candidate clusters met the minimum size (&gt;= 4 complaints) and "
                "cosine cohesion (&gt;= 0.25) criteria in this batch. Scattered unfamiliar or "
                "ambiguous complaints remain in <b>Review Recommended</b>.",
                note_style,
            )
        )
    else:
        cand_rows: list[list[Any]] = [
            ["ID", "Count", "Top Keywords", "Closest Existing Predictions", "Status", "Evidence"]
        ]
        for _, row in candidates_df.iterrows():
            kw_xml = _format_mixed_paragraph_text(_truncate(row["Top_Keywords"], 85), has_deva_font)
            pred_xml = _format_mixed_paragraph_text(
                _truncate(row["Existing_Category_Predictions"], 95), has_deva_font
            )
            ev_xml = _format_evidence_multiline(row["Flagging_Evidence"])
            cand_rows.append(
                [
                    escape(str(row["Candidate_Cluster_ID"])),
                    str(int(row["Complaint_Count"])),
                    Paragraph(kw_xml, cell_style),
                    Paragraph(pred_xml, cell_style),
                    Paragraph(escape(str(row["Candidate_Status"])), cell_style),
                    Paragraph(ev_xml, cell_style),
                ]
            )
        cand_table = Table(
            cand_rows,
            colWidths=[0.65 * inch, 0.50 * inch, 1.55 * inch, 1.75 * inch, 1.25 * inch, 1.45 * inch],
        )
        cand_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("TEXTCOLOR", (0, 1), (-1, -1), _PRIMARY_TEXT),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), 0.5, _BORDER),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT_BG]),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(cand_table)

    # 6. Limitations and review recommendations
    story.append(Paragraph("6. Important limitations and review recommendations", section_style))
    limitations = [
        "- This PDF provides aggregated insights only and does not replace the detailed 3 sheet Excel report (individual predictions, full category breakdown, and candidate examples).",
        "- Complaints routed to <i>Review Recommended</i> (short text &lt; 3 words, low confidence, narrow class margin, or unclustered unfamiliar text) require manual verification.",
        "- All <i>Potential New Category</i> clusters carry <i>Candidate (Unconfirmed)</i> status and require analyst authorization before promotion to the official category taxonomy.",
    ]
    for item in limitations:
        story.append(Paragraph(item, note_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
