"""Offline interactive HTML dashboard report generator using local Plotly."""

from __future__ import annotations

from datetime import datetime
import html
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.io as pio


PALETTE = {
    "Existing Category": "#0F766E",
    "Confirmed Category": "#0F766E",
    "Review Recommended": "#B45309",
    "Uncertain / Review": "#B45309",
    "Potential New Category": "#4338CA",
    "Candidate (Unconfirmed)": "#4338CA",
}

STATUS_TO_LABEL = {
    "Existing Category": "Confirmed Category",
    "Review Recommended": "Uncertain / Review",
    "Potential New Category": "Candidate (Unconfirmed)",
}

_FONT_FAMILY = "Segoe UI, Arial, sans-serif"


def _apply_light_plotly_style(fig: Any, title_text: str, height: int = 380) -> Any:
    """Apply consistent high-contrast light styling to a Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        font=dict(color="#111827", size=12, family=_FONT_FAMILY),
        title=dict(text=title_text, font=dict(color="#111827", size=15)),
        legend=dict(
            font=dict(color="#111827", size=11),
            bgcolor="rgba(255,255,255,0.9)",
            title_text="",
        ),
        margin=dict(l=16, r=20, t=48, b=16),
    )
    fig.update_xaxes(
        title_font=dict(color="#111827"),
        tickfont=dict(color="#1F2937"),
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
    )
    fig.update_yaxes(
        title_font=dict(color="#111827"),
        tickfont=dict(color="#1F2937"),
        gridcolor="#E2E8F0",
        zerolinecolor="#CBD5E1",
    )
    return fig


def _truncate(text: object, max_len: int = 110) -> str:
    """Truncate text cleanly for table cells."""
    s = " ".join(str("" if text is None else text).split())
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


def build_interactive_html_report(
    analysis_result: dict[str, Any],
    source_filename: str = "Uploaded Dataset",
    accept_threshold: float = 0.55,
) -> bytes:
    """Build a standalone 100% offline interactive HTML dashboard report."""
    stats = analysis_result["summary_stats"]
    categorized_df: pd.DataFrame = analysis_result["categorized_df"]
    candidates_df: pd.DataFrame = analysis_result["candidates_df"]

    safe_source = html.escape(Path(source_filename).name) if source_filename else "Uploaded Dataset"
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text_col = str(stats["text_column"])

    sc = stats["status_counts"]
    sp = stats["status_pcts"]
    total_rows = int(stats["total_rows"])
    ex_cnt = int(sc.get("Existing Category", 0))
    rev_cnt = int(sc.get("Review Recommended", 0))
    new_cnt = int(sc.get("Potential New Category", 0))
    cand_cnt = int(stats.get("candidate_group_count", 0))

    # Visual 1: Category Horizontal Bar Chart (Top 12)
    bar_agg = (
        categorized_df.groupby(["Predicted_Category", "Classification_Status"], dropna=False)
        .agg(
            Count=("Predicted_Category", "count"),
            Avg_Confidence=("Confidence_Score", "mean"),
        )
        .reset_index()
    )
    bar_agg["Share_Pct"] = (bar_agg["Count"] / max(total_rows, 1) * 100.0).round(2)
    bar_agg["Avg_Confidence"] = bar_agg["Avg_Confidence"].round(3)
    bar_agg["Category_Status"] = bar_agg["Classification_Status"].map(STATUS_TO_LABEL).fillna(
        "Uncertain / Review"
    )
    bar_agg = bar_agg.sort_values("Count", ascending=True).tail(12)

    fig_bar = px.bar(
        bar_agg,
        x="Count",
        y="Predicted_Category",
        color="Category_Status",
        orientation="h",
        color_discrete_map=PALETTE,
        custom_data=["Predicted_Category", "Share_Pct", "Avg_Confidence", "Category_Status"],
        text="Count",
    )
    fig_bar.update_traces(
        textposition="outside",
        textfont=dict(color="#111827", size=11),
        cliponaxis=False,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Count: %{x}<br>"
            "Share: %{customdata[1]:.2f}%<br>"
            "Avg confidence: %{customdata[2]:.3f}<br>"
            "Status: %{customdata[3]}<extra></extra>"
        ),
    )
    _apply_light_plotly_style(fig_bar, "Top 12 categories by complaint count", height=400)
    fig_bar.update_layout(yaxis_title="", xaxis_title="Complaints", margin=dict(l=16, r=36, t=48, b=16))

    # Visual 2: Routing Status Donut Chart
    donut_df = pd.DataFrame(
        {
            "Classification_Status": [
                "Existing Category",
                "Review Recommended",
                "Potential New Category",
            ],
            "Count": [ex_cnt, rev_cnt, new_cnt],
        }
    )
    fig_donut = px.pie(
        donut_df,
        names="Classification_Status",
        values="Count",
        hole=0.58,
        color="Classification_Status",
        color_discrete_map=PALETTE,
    )
    fig_donut.update_traces(
        textfont=dict(color="#FFFFFF", size=12),
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
    )
    _apply_light_plotly_style(fig_donut, "Routing status breakdown", height=400)
    fig_donut.update_layout(
        annotations=[
            dict(
                text=f"<b>{total_rows}</b><br>rows",
                x=0.5,
                y=0.5,
                font=dict(color="#111827", size=16),
                showarrow=False,
            )
        ]
    )

    # Visual 3: Category Hierarchy Treemap
    tree_agg = (
        categorized_df.groupby(["Classification_Status", "Predicted_Category"], dropna=False)
        .agg(
            Count=("Predicted_Category", "count"),
            Avg_Confidence=("Confidence_Score", "mean"),
        )
        .reset_index()
    )
    tree_agg["Avg_Confidence"] = tree_agg["Avg_Confidence"].round(3)
    fig_tree = px.treemap(
        tree_agg,
        path=["Classification_Status", "Predicted_Category"],
        values="Count",
        color="Avg_Confidence",
        color_continuous_scale=[[0.0, "#FDE68A"], [0.55, "#BFDBFE"], [1.0, "#5EEAD4"]],
        range_color=[0.0, 1.0],
    )
    fig_tree.update_traces(
        root_color="#F1F5F9",
        textfont=dict(color="#111827", size=12),
        marker=dict(line=dict(width=1.5, color="#FFFFFF")),
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Complaints: %{value}<br>"
            "Avg confidence: %{color:.3f}<extra></extra>"
        ),
    )
    _apply_light_plotly_style(fig_tree, "Category hierarchy treemap (click to zoom)", height=380)
    fig_tree.update_coloraxes(
        colorbar=dict(
            title=dict(text="Avg conf", font=dict(color="#111827")),
            tickfont=dict(color="#111827"),
        )
    )

    # Visual 4: Confidence Score Histogram
    fig_hist = px.histogram(
        categorized_df,
        x="Confidence_Score",
        color="Classification_Status",
        nbins=20,
        barmode="overlay",
        opacity=0.78,
        color_discrete_map=PALETTE,
    )
    fig_hist.add_vline(
        x=accept_threshold,
        line_dash="dash",
        line_color="#111827",
        annotation_text=f"Threshold {accept_threshold:.2f}",
        annotation_position="top right",
        annotation_font=dict(color="#111827", size=11),
        annotation_bgcolor="#F8FAFC",
        annotation_bordercolor="#64748B",
        annotation_borderwidth=1,
    )
    _apply_light_plotly_style(fig_hist, "Confidence score distribution by status", height=380)
    fig_hist.update_layout(
        xaxis_title="Calibrated confidence score",
        yaxis_title="Complaints",
        xaxis_range=[0.0, 1.0],
    )

    chart_cfg = {"displaylogo": False, "responsive": True}
    # Include plotly.js inline once so the HTML works 100% offline
    html_bar = pio.to_html(fig_bar, include_plotlyjs=True, full_html=False, config=chart_cfg)
    html_donut = pio.to_html(fig_donut, include_plotlyjs=False, full_html=False, config=chart_cfg)
    html_tree = pio.to_html(fig_tree, include_plotlyjs=False, full_html=False, config=chart_cfg)
    html_hist = pio.to_html(fig_hist, include_plotlyjs=False, full_html=False, config=chart_cfg)

    # Complaint preview table rows (up to 500 rows for responsive browser filtering)
    preview_limit = 500
    preview_df = categorized_df.head(preview_limit)
    id_col = next((c for c in ("COMPLAINT_NO", "COMPLAINT_ID", "ID") if c in preview_df.columns), None)

    table_rows_html: list[str] = []
    for idx, (_, row) in enumerate(preview_df.iterrows(), start=1):
        row_id = html.escape(str(row[id_col])) if id_col else str(idx)
        text_val = html.escape(_truncate(row[text_col], 120))
        pred_cat = html.escape(str(row["Predicted_Category"]))
        status_val = html.escape(str(row["Classification_Status"]))
        conf_val = f"{float(row['Confidence_Score']):.4f}"
        reason_val = html.escape(_truncate(row["Review_Recommendation"], 80))
        cand_val = html.escape(str(row["Candidate_Cluster_ID"] or ""))
        table_rows_html.append(
            f'<tr data-status="{status_val}">'
            f"<td>{row_id}</td>"
            f"<td>{text_val}</td>"
            f"<td>{pred_cat}</td>"
            f'<td><span class="pill pill-{status_val.split()[0].lower()}">{status_val}</span></td>'
            f'<td class="num">{conf_val}</td>'
            f"<td>{reason_val}</td>"
            f"<td>{cand_val}</td>"
            f"</tr>"
        )

    # Candidate groups table
    if candidates_df.empty:
        cand_section_html = (
            '<p class="muted-note">No qualifying candidate clusters met the minimum size '
            "(&gt;= 4 complaints) and cosine cohesion (&gt;= 0.25) criteria in this batch.</p>"
        )
    else:
        cand_rows_html: list[str] = []
        for _, crow in candidates_df.iterrows():
            cand_rows_html.append(
                "<tr>"
                f"<td>{html.escape(str(crow['Candidate_Cluster_ID']))}</td>"
                f'<td class="num">{int(crow["Complaint_Count"])}</td>'
                f"<td>{html.escape(str(crow['Top_Keywords']))}</td>"
                f"<td>{html.escape(str(crow['Existing_Category_Predictions']))}</td>"
                f"<td>{html.escape(str(crow['Candidate_Status']))}</td>"
                f"<td>{html.escape(str(crow['Flagging_Evidence']))}</td>"
                "</tr>"
            )
        cand_section_html = (
            '<table class="data-table">'
            "<thead><tr>"
            "<th>Candidate ID</th><th>Count</th><th>Top Keywords</th>"
            "<th>Closest Existing Predictions</th><th>Status</th><th>Evidence</th>"
            "</tr></thead>"
            f"<tbody>{''.join(cand_rows_html)}</tbody>"
            "</table>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Interactive Complaint Categorization Dashboard</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 20px;
    background-color: #F4F6F9;
    color: #111827;
    font-family: Segoe UI, Arial, sans-serif;
    line-height: 1.45;
  }}
  .container {{ max-width: 1360px; margin: 0 auto; }}
  .header-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 18px 22px;
    margin-bottom: 16px;
  }}
  .header-card h1 {{ margin: 0 0 6px 0; font-size: 22px; color: #111827; }}
  .meta-line {{ font-size: 13px; color: #334155; margin-bottom: 10px; }}
  .privacy-badge {{
    display: inline-block;
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #0F766E;
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 600;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(150px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }}
  .kpi-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 12px 14px;
  }}
  .kpi-label {{ font-size: 12px; color: #334155; margin-bottom: 4px; }}
  .kpi-value {{ font-size: 22px; font-weight: 700; color: #111827; }}
  .kpi-sub {{ font-size: 12px; color: #475569; margin-top: 2px; }}
  .chart-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(320px, 1fr));
    gap: 14px;
    margin-bottom: 18px;
  }}
  .card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 16px;
  }}
  .card h2 {{ margin: 0 0 10px 0; font-size: 16px; color: #111827; }}
  .filter-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    margin-bottom: 12px;
  }}
  .filter-bar select, .filter-bar input {{
    padding: 7px 10px;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    font-size: 13px;
    color: #111827;
    background: #FFFFFF;
  }}
  .filter-bar input {{ min-width: 260px; flex: 1; }}
  .count-label {{ font-size: 13px; color: #334155; font-weight: 600; }}
  .table-wrap {{ overflow-x: auto; max-height: 460px; overflow-y: auto; }}
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    color: #111827;
  }}
  .data-table th {{
    position: sticky;
    top: 0;
    background: #1B365D;
    color: #FFFFFF;
    text-align: left;
    padding: 8px 10px;
    border: 1px solid #CBD5E1;
  }}
  .data-table td {{
    padding: 7px 10px;
    border: 1px solid #E2E8F0;
    vertical-align: top;
  }}
  .data-table tbody tr:nth-child(even) {{ background: #F8FAFC; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
    color: #FFFFFF;
    white-space: nowrap;
  }}
  .pill-existing {{ background: #0F766E; }}
  .pill-review {{ background: #B45309; }}
  .pill-potential {{ background: #4338CA; }}
  .muted-note {{ font-size: 13px; color: #334155; margin: 4px 0; }}
  @media (max-width: 960px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .chart-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="header-card">
    <h1>Intelligent Customer Complaint Categorization Dashboard</h1>
    <div class="meta-line">Source file: <b>{safe_source}</b> | Generated locally: <b>{timestamp_str}</b></div>
    <span class="privacy-badge">100% offline HTML report: no external scripts, CDNs, or cloud transmission</span>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card" style="border-top: 3px solid #111827;">
      <div class="kpi-label">Total complaints</div>
      <div class="kpi-value">{total_rows}</div>
      <div class="kpi-sub">100.0% of uploaded rows</div>
    </div>
    <div class="kpi-card" style="border-top: 3px solid #0F766E;">
      <div class="kpi-label">Existing Category</div>
      <div class="kpi-value">{ex_cnt}</div>
      <div class="kpi-sub">{sp.get('Existing Category', 0.0):.1f}% of total</div>
    </div>
    <div class="kpi-card" style="border-top: 3px solid #B45309;">
      <div class="kpi-label">Review Recommended</div>
      <div class="kpi-value">{rev_cnt}</div>
      <div class="kpi-sub">{sp.get('Review Recommended', 0.0):.1f}% of total</div>
    </div>
    <div class="kpi-card" style="border-top: 3px solid #4338CA;">
      <div class="kpi-label">Potential New Category</div>
      <div class="kpi-value">{new_cnt}</div>
      <div class="kpi-sub">{sp.get('Potential New Category', 0.0):.1f}% of total</div>
    </div>
    <div class="kpi-card" style="border-top: 3px solid #4338CA;">
      <div class="kpi-label">Candidate groups</div>
      <div class="kpi-value">{cand_cnt}</div>
      <div class="kpi-sub">Unconfirmed clusters</div>
    </div>
  </div>

  <div class="chart-grid">
    <div class="card">{html_bar}</div>
    <div class="card">{html_donut}</div>
    <div class="card">{html_tree}</div>
    <div class="card">{html_hist}</div>
  </div>

  <div class="card">
    <h2>Interactive complaint preview (showing up to {min(total_rows, preview_limit)} rows)</h2>
    <div class="filter-bar">
      <select id="statusFilter" aria-label="Filter by status">
        <option value="ALL">All routing statuses</option>
        <option value="Existing Category">Existing Category</option>
        <option value="Review Recommended">Review Recommended</option>
        <option value="Potential New Category">Potential New Category</option>
      </select>
      <input id="textSearch" type="text" placeholder="Search complaint text, category, or cluster ID..." />
      <span id="visibleCount" class="count-label"></span>
    </div>
    <div class="table-wrap">
      <table id="complaintsTable" class="data-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>Complaint Text</th>
            <th>Predicted Category</th>
            <th>Routing Status</th>
            <th>Confidence</th>
            <th>Review Recommendation</th>
            <th>Cluster ID</th>
          </tr>
        </thead>
        <tbody>
          {''.join(table_rows_html)}
        </tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Potential new category candidates (Candidate (Unconfirmed))</h2>
    {cand_section_html}
  </div>

  <div class="card">
    <h2>Important limitations and review notes</h2>
    <p class="muted-note">1. This offline HTML dashboard is a portable interactive summary. Use the 3 sheet Excel workbook for complete row level records.</p>
    <p class="muted-note">2. Complaints marked Review Recommended (short text under 3 words, low confidence, narrow class margin, or unclustered unfamiliar text) require manual review.</p>
    <p class="muted-note">3. All Potential New Category clusters carry Candidate (Unconfirmed) status and require analyst authorization before taxonomy promotion.</p>
  </div>
</div>

<script>
(function() {{
  var statusSel = document.getElementById("statusFilter");
  var searchInput = document.getElementById("textSearch");
  var countEl = document.getElementById("visibleCount");
  var tbody = document.querySelector("#complaintsTable tbody");
  var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));

  function applyFilters() {{
    var statusVal = statusSel.value;
    var query = searchInput.value.trim().toLowerCase();
    var visible = 0;
    for (var i = 0; i < rows.length; i++) {{
      var row = rows[i];
      var rowStatus = row.getAttribute("data-status") || "";
      var rowText = row.textContent.toLowerCase();
      var matchStatus = (statusVal === "ALL" || rowStatus === statusVal);
      var matchQuery = (query === "" || rowText.indexOf(query) !== -1);
      if (matchStatus && matchQuery) {{
        row.style.display = "";
        visible++;
      }} else {{
        row.style.display = "none";
      }}
    }}
    countEl.textContent = "Showing " + visible + " of " + rows.length + " rows";
  }}

  statusSel.addEventListener("change", applyFilters);
  searchInput.addEventListener("input", applyFilters);
  applyFilters();
}})();
</script>
</body>
</html>
"""
    return html_doc.encode("utf-8")
