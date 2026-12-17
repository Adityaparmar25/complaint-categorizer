"""Local Streamlit application for Intelligent Customer Complaint Categorization."""

from __future__ import annotations

import gc
import io
import json
from pathlib import Path
import sys
from typing import Any, Optional
import zipfile

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


_APP_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _APP_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from export_excel import build_excel_report  # noqa: E402
from export_html_report import build_interactive_html_report  # noqa: E402
from export_pdf import build_pdf_report  # noqa: E402
from inference import analyze_complaints, detect_complaint_column  # noqa: E402
from paths import resource_path  # noqa: E402


st.set_page_config(page_title="Intelligent Complaint Categorizer", layout="wide")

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

PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

_FONT_FAMILY = "Segoe UI, Arial, sans-serif"


def _inject_dashboard_css() -> None:
    """Enforce a cohesive light Power BI palette across canvas, sidebar, and widgets."""
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #F4F6F9;
            color: #111827;
        }
        [data-testid="stSidebar"] {
            background-color: #EEF2F6;
            border-right: 1px solid #CBD5E1;
            color: #111827;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] li {
            color: #111827 !important;
        }
        h1, h2, h3, h4, p, span, label,
        [data-testid="stMarkdownContainer"],
        [data-testid="stCaptionContainer"] {
            color: #111827;
        }
        [data-testid="stCaptionContainer"] p {
            color: #374151 !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF;
            border: 1px dashed #94A3B8;
            color: #111827;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-color: #CBD5E1;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            padding: 12px 14px;
            margin-bottom: 8px;
        }
        .kpi-label {
            font-size: 12px;
            color: #334155;
            margin-bottom: 4px;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 22px;
            font-weight: 700;
            color: #111827;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 12px;
            color: #374151;
            margin-top: 3px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _apply_light_plotly_style(fig: Any, title_text: str, height: int) -> Any:
    """Apply explicit high-contrast light styling to a Plotly figure."""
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
        margin=dict(l=16, r=20, t=46, b=14),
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


@st.cache_resource(show_spinner=False)
def load_models_and_metadata() -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load Joblib models and JSON metadata once in memory (no user data cached)."""
    classifier = joblib.load(resource_path("models/final_classifier.joblib"))
    novelty_artifacts = joblib.load(resource_path("models/novelty_artifacts.joblib"))
    clf_meta = json.loads(
        resource_path("models/final_classifier_metadata.json").read_text(encoding="utf-8")
    )
    nov_meta = json.loads(
        resource_path("models/novelty_metadata.json").read_text(encoding="utf-8")
    )
    return classifier, novelty_artifacts, clf_meta, nov_meta


def _init_session_state() -> None:
    """Initialize required session_state keys."""
    defaults: dict[str, Any] = {
        "uploader_key": 0,
        "chart_key_ver": 0,
        "slicer_key_ver": 0,
        "analysis_signature": None,
        "analysis_result": None,
        "excel_bytes": None,
        "pdf_bytes": None,
        "html_bytes": None,
        "source_filename": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_session_data() -> None:
    """Wipe all uploaded data, analysis results, and export bytes from memory."""
    st.session_state["analysis_signature"] = None
    st.session_state["analysis_result"] = None
    st.session_state["excel_bytes"] = None
    st.session_state["pdf_bytes"] = None
    st.session_state["html_bytes"] = None
    st.session_state["source_filename"] = None
    st.session_state["uploader_key"] += 1
    st.session_state["chart_key_ver"] += 1
    st.session_state["slicer_key_ver"] += 1
    gc.collect()


def _read_csv_from_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Read CSV strictly from memory with utf-8-sig then latin-1 fallback."""
    last_err: Optional[Exception] = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            last_err = exc
    if last_err is not None:
        raise last_err
    raise ValueError("Unable to parse CSV file.")


def _load_uploaded_dataframe(
    raw_bytes: bytes,
    filename: str,
) -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """Load .xlsx or .csv strictly in memory with sheet selection for multi-sheet Excel."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        df = _read_csv_from_bytes(raw_bytes)
        return df, "CSV"

    if suffix == ".xlsx":
        with pd.ExcelFile(io.BytesIO(raw_bytes), engine="openpyxl") as xf:
            sheets = [str(s) for s in xf.sheet_names]
            if not sheets:
                raise ValueError("The uploaded Excel workbook contains no sheets.")
            default_idx = (
                sheets.index("Complaint Details Report")
                if "Complaint Details Report" in sheets
                else 0
            )
            if len(sheets) > 1:
                selected_sheet = st.selectbox(
                    "Select Excel worksheet",
                    options=sheets,
                    index=default_idx,
                    key="excel_sheet_select",
                )
            else:
                selected_sheet = sheets[0]
            df = pd.read_excel(xf, sheet_name=selected_sheet)
        return df, selected_sheet

    raise ValueError(f"Unsupported file format '{suffix}'. Please upload a .xlsx or .csv file.")


def _render_sidebar(clf_meta: dict[str, Any], nov_meta: dict[str, Any]) -> None:
    """Render workflow guide, local model status, and Clear Session Data button."""
    with st.sidebar:
        st.header("Workflow")
        st.markdown(
            "1. Upload `.xlsx` or `.csv` file\n"
            "2. Verify complaint text column\n"
            "3. Analyze with local model and novelty router\n"
            "4. Download Excel, PDF, and HTML reports"
        )
        st.divider()
        st.subheader("Local model status")
        st.markdown(
            f"- Classifier: `{clf_meta.get('retained_model', 'Loaded')}`\n"
            f"- Confirmed categories: `{len(clf_meta.get('classes', []))}`\n"
            f"- Novelty clustering: `{nov_meta.get('selected_method', 'dbscan').upper()}`\n"
            "- Mode: Offline (`127.0.0.1`)"
        )
        st.divider()
        if st.button("Clear Session Data", use_container_width=True):
            _clear_session_data()
            st.rerun()


def _extract_selected_point_value(chart_state: Any, keys: tuple[str, ...]) -> Optional[str]:
    """Safely extract a selected category or status string from a Plotly selection event."""
    if chart_state is None:
        return None
    try:
        selection = getattr(chart_state, "selection", None)
        if selection is None and isinstance(chart_state, dict):
            selection = chart_state.get("selection")
        if selection is None:
            return None
        points = getattr(selection, "points", None)
        if points is None and isinstance(selection, dict):
            points = selection.get("points")
        if not points:
            return None
        pt = points[0]
        if not isinstance(pt, dict):
            return None
        custom = pt.get("customdata")
        if isinstance(custom, (list, tuple)) and custom:
            return str(custom[0])
        if isinstance(custom, str) and custom:
            return custom
        for k in keys:
            val = pt.get(k)
            if val is not None and str(val) != "":
                return str(val)
    except Exception:
        return None
    return None


def _kpi_card_html(label: str, value: str, sub: str, accent: str = "#1F6F8B") -> str:
    """Render a clean bordered KPI card."""
    return (
        f'<div class="kpi-card" style="border-top: 3px solid {accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def _render_dashboard_tab(
    categorized_df: pd.DataFrame,
    text_col: str,
    accept_threshold: float,
) -> None:
    """Render Power BI style interactive dashboard with slicers, 2x2 charts, and drill down."""
    total_dataset_rows = max(len(categorized_df), 1)
    sver = st.session_state["slicer_key_ver"]
    cver = st.session_state["chart_key_ver"]

    # 1. Global Interactive Slicer Bar
    with st.container(border=True):
        s_col1, s_col2, s_col3, s_col4, s_col5 = st.columns([2.2, 2.5, 2.0, 1.8, 1.2])
        all_statuses = [
            s
            for s in ("Existing Category", "Review Recommended", "Potential New Category")
            if s in set(categorized_df["Classification_Status"].astype(str))
        ]
        with s_col1:
            sel_statuses = st.multiselect(
                "Routing status",
                options=all_statuses,
                default=all_statuses,
                key=f"slicer_status_{sver}",
            )

        status_scoped = (
            categorized_df[categorized_df["Classification_Status"].isin(sel_statuses)]
            if sel_statuses
            else categorized_df.iloc[0:0]
        )
        avail_cats = sorted(status_scoped["Predicted_Category"].dropna().astype(str).unique().tolist())

        with s_col2:
            sel_cats = st.multiselect(
                "Category filter (optional)",
                options=avail_cats,
                default=[],
                placeholder="All matching categories",
                key=f"slicer_cat_{sver}",
            )
        with s_col3:
            conf_range = st.slider(
                "Confidence score range",
                min_value=0.0,
                max_value=1.0,
                value=(0.0, 1.0),
                step=0.01,
                key=f"slicer_conf_{sver}",
            )
        with s_col4:
            top_n = st.slider(
                "Top N categories",
                min_value=5,
                max_value=25,
                value=12,
                step=1,
                key=f"slicer_topn_{sver}",
            )
        with s_col5:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("Reset all filters", use_container_width=True, key=f"reset_btn_{sver}"):
                st.session_state["slicer_key_ver"] += 1
                st.session_state["chart_key_ver"] += 1
                st.rerun()

    base_filtered = status_scoped[
        (status_scoped["Confidence_Score"] >= conf_range[0])
        & (status_scoped["Confidence_Score"] <= conf_range[1])
    ]
    if sel_cats:
        base_filtered = base_filtered[base_filtered["Predicted_Category"].isin(sel_cats)]

    bar_sel = _extract_selected_point_value(
        st.session_state.get(f"pbi_bar_{cver}"), ("y", "label")
    )
    donut_sel = _extract_selected_point_value(
        st.session_state.get(f"pbi_donut_{cver}"), ("label",)
    )

    active_df = base_filtered.copy()
    if bar_sel:
        active_df = active_df[active_df["Predicted_Category"].astype(str) == bar_sel]
    if donut_sel:
        active_df = active_df[active_df["Classification_Status"].astype(str) == donut_sel]

    if bar_sel or donut_sel:
        parts = []
        if bar_sel:
            parts.append(f"Category = {bar_sel}")
        if donut_sel:
            parts.append(f"Status = {donut_sel}")
        b_col1, b_col2 = st.columns([5, 1])
        with b_col1:
            st.info("Active chart filter: " + " | ".join(parts))
        with b_col2:
            if st.button("Clear chart selection", use_container_width=True):
                st.session_state["chart_key_ver"] += 1
                st.rerun()

    # 2. Dynamic KPI Cards Row
    active_total = len(active_df)
    ex_cnt = int((active_df["Classification_Status"] == "Existing Category").sum())
    rev_cnt = int((active_df["Classification_Status"] == "Review Recommended").sum())
    new_cnt = int((active_df["Classification_Status"] == "Potential New Category").sum())
    cand_groups_cnt = int(
        active_df["Candidate_Cluster_ID"].replace("", pd.NA).dropna().nunique()
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(
        _kpi_card_html(
            "Filtered complaints",
            f"{active_total}",
            f"{active_total / total_dataset_rows * 100:.1f}% of {total_dataset_rows} total",
            "#111827",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        _kpi_card_html(
            "Existing Category",
            f"{ex_cnt}",
            f"{ex_cnt / total_dataset_rows * 100:.1f}% of total",
            PALETTE["Existing Category"],
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        _kpi_card_html(
            "Review Recommended",
            f"{rev_cnt}",
            f"{rev_cnt / total_dataset_rows * 100:.1f}% of total",
            PALETTE["Review Recommended"],
        ),
        unsafe_allow_html=True,
    )
    k4.markdown(
        _kpi_card_html(
            "Potential New Category",
            f"{new_cnt}",
            f"{new_cnt / total_dataset_rows * 100:.1f}% of total",
            PALETTE["Potential New Category"],
        ),
        unsafe_allow_html=True,
    )
    k5.markdown(
        _kpi_card_html(
            "Candidate groups",
            f"{cand_groups_cnt}",
            "Unconfirmed clusters",
            "#4338CA",
        ),
        unsafe_allow_html=True,
    )

    if base_filtered.empty:
        st.warning("No complaints match the current slicer filters.")
        return

    # 3. Four Coordinated Interactive Plotly Visuals (2x2 Grid)
    row1_left, row1_right = st.columns(2)

    with row1_left:
        with st.container(border=True):
            sort_mode = st.radio(
                "Sort category chart by",
                options=["Count", "Average confidence"],
                horizontal=True,
                key=f"bar_sort_{sver}",
            )
            bar_source = base_filtered if not donut_sel else base_filtered[
                base_filtered["Classification_Status"].astype(str) == donut_sel
            ]
            bar_agg = (
                bar_source.groupby(["Predicted_Category", "Classification_Status"], dropna=False)
                .agg(
                    Count=("Predicted_Category", "count"),
                    Avg_Confidence=("Confidence_Score", "mean"),
                )
                .reset_index()
            )
            bar_agg["Share_Pct"] = (bar_agg["Count"] / max(len(bar_source), 1) * 100.0).round(2)
            bar_agg["Avg_Confidence"] = bar_agg["Avg_Confidence"].round(3)
            bar_agg["Category_Status"] = bar_agg["Classification_Status"].map(STATUS_TO_LABEL).fillna(
                "Uncertain / Review"
            )
            sort_col = "Count" if sort_mode == "Count" else "Avg_Confidence"
            bar_agg = bar_agg.sort_values(sort_col, ascending=True).tail(top_n)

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
            _apply_light_plotly_style(
                fig_bar,
                f"Top {min(top_n, len(bar_agg))} categories (click bar to cross filter)",
                height=390,
            )
            fig_bar.update_layout(
                yaxis_title="",
                xaxis_title="Complaints",
                margin=dict(l=16, r=36, t=46, b=14),
            )
            st.plotly_chart(
                fig_bar,
                use_container_width=True,
                theme=None,
                key=f"pbi_bar_{cver}",
                on_select="rerun",
                selection_mode="points",
                config=PLOTLY_CONFIG,
            )

    with row1_right:
        with st.container(border=True):
            donut_source = base_filtered if not bar_sel else base_filtered[
                base_filtered["Predicted_Category"].astype(str) == bar_sel
            ]
            donut_agg = (
                donut_source.groupby("Classification_Status", dropna=False)
                .size()
                .reset_index(name="Count")
            )
            donut_agg["Share_Pct"] = (
                donut_agg["Count"] / max(len(donut_source), 1) * 100.0
            ).round(2)

            fig_donut = px.pie(
                donut_agg,
                names="Classification_Status",
                values="Count",
                hole=0.58,
                color="Classification_Status",
                color_discrete_map=PALETTE,
                custom_data=["Classification_Status", "Share_Pct"],
            )
            fig_donut.update_traces(
                textfont=dict(color="#FFFFFF", size=12),
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Count: %{value}<br>"
                    "Share: %{percent}<extra></extra>"
                ),
            )
            _apply_light_plotly_style(
                fig_donut,
                "Routing status breakdown (click slice to cross filter)",
                height=438,
            )
            fig_donut.update_layout(
                annotations=[
                    dict(
                        text=f"<b>{len(donut_source)}</b><br>rows",
                        x=0.5,
                        y=0.5,
                        font=dict(color="#111827", size=16),
                        showarrow=False,
                    )
                ]
            )
            st.plotly_chart(
                fig_donut,
                use_container_width=True,
                theme=None,
                key=f"pbi_donut_{cver}",
                on_select="rerun",
                selection_mode="points",
                config=PLOTLY_CONFIG,
            )

    row2_left, row2_right = st.columns(2)

    with row2_left:
        with st.container(border=True):
            tree_agg = (
                active_df.groupby(["Classification_Status", "Predicted_Category"], dropna=False)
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
            _apply_light_plotly_style(
                fig_tree,
                "Category hierarchy treemap (click to zoom)",
                height=380,
            )
            fig_tree.update_coloraxes(
                colorbar=dict(
                    title=dict(text="Avg conf", font=dict(color="#111827")),
                    tickfont=dict(color="#111827"),
                )
            )
            st.plotly_chart(
                fig_tree,
                use_container_width=True,
                theme=None,
                key=f"pbi_tree_{cver}",
                config=PLOTLY_CONFIG,
            )

    with row2_right:
        with st.container(border=True):
            fig_hist = px.histogram(
                active_df,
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
            _apply_light_plotly_style(
                fig_hist,
                "Confidence score distribution by routing status",
                height=380,
            )
            fig_hist.update_layout(
                xaxis_title="Calibrated confidence score",
                yaxis_title="Complaints",
                xaxis_range=[0.0, 1.0],
            )
            st.plotly_chart(
                fig_hist,
                use_container_width=True,
                theme=None,
                key=f"pbi_hist_{cver}",
                config=PLOTLY_CONFIG,
            )

    # 4. Linked Drill-Down Complaint Table
    st.subheader("Filtered complaint drill down")
    st.caption(
        f"Showing {len(active_df)} of {len(categorized_df)} complaints matching current slicers and chart selections."
    )

    id_cols = [c for c in ("COMPLAINT_NO", "COMPLAINT_ID", "ID") if c in active_df.columns]
    ml_cols = [
        "Predicted_Category",
        "Classification_Status",
        "Confidence_Score",
        "Review_Recommendation",
        "Candidate_Cluster_ID",
    ]
    drill_cols = []
    for c in id_cols + [text_col] + ml_cols:
        if c in active_df.columns and c not in drill_cols:
            drill_cols.append(c)

    st.dataframe(active_df[drill_cols], use_container_width=True, hide_index=True)


def _render_results_dashboard(nov_meta: dict[str, Any]) -> None:
    """Render top download bar and the 4 organized application tabs."""
    result: dict[str, Any] = st.session_state["analysis_result"]
    excel_bytes: bytes = st.session_state["excel_bytes"]
    pdf_bytes: bytes = st.session_state["pdf_bytes"]
    html_bytes: bytes = st.session_state["html_bytes"]
    source_name: str = st.session_state["source_filename"] or "complaints"
    stem = Path(source_name).stem

    stats = result["summary_stats"]
    categorized_df: pd.DataFrame = result["categorized_df"]
    candidates_df: pd.DataFrame = result["candidates_df"]
    text_col = str(stats["text_column"])
    accept_threshold = float(nov_meta.get("thresholds", {}).get("accept_prob", 0.55))

    # Top Download Bar (Excel, PDF, Interactive HTML)
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            label="Download Categorized Excel (.xlsx)",
            data=excel_bytes,
            file_name=f"{stem}_categorized.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="Download PDF Summary Report (.pdf)",
            data=pdf_bytes,
            file_name=f"{stem}_summary_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            label="Download Interactive Dashboard (.html)",
            data=html_bytes,
            file_name=f"{stem}_interactive_dashboard.html",
            mime="text/html",
            use_container_width=True,
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Dashboard",
            "All categorized complaints",
            "Review and candidate groups",
            "User guide",
        ]
    )

    with tab1:
        _render_dashboard_tab(categorized_df, text_col, accept_threshold)

    with tab2:
        f1, f2 = st.columns(2)
        status_options = ["All"] + sorted(
            categorized_df["Classification_Status"].dropna().astype(str).unique().tolist()
        )
        cat_options = ["All"] + sorted(
            categorized_df["Predicted_Category"].dropna().astype(str).unique().tolist()
        )
        with f1:
            sel_status = st.selectbox("Filter by classification status", status_options)
        with f2:
            sel_cat = st.selectbox("Filter by predicted category", cat_options)

        filtered = categorized_df.copy()
        if sel_status != "All":
            filtered = filtered[filtered["Classification_Status"] == sel_status]
        if sel_cat != "All":
            filtered = filtered[filtered["Predicted_Category"] == sel_cat]

        preferred_id_cols = [
            c for c in ("COMPLAINT_NO", "COMPLAINT_ID", "ID") if c in filtered.columns
        ]
        ml_cols = [
            "Predicted_Category",
            "Classification_Status",
            "Confidence_Score",
            "Top_Existing_Category_Prediction",
            "Review_Recommendation",
            "Candidate_Cluster_ID",
        ]
        preview_cols = []
        for col in preferred_id_cols + [text_col] + ml_cols:
            if col in filtered.columns and col not in preview_cols:
                preview_cols.append(col)

        st.caption(f"Showing {len(filtered)} of {len(categorized_df)} complaints.")
        st.dataframe(filtered[preview_cols], use_container_width=True, hide_index=True)

    with tab3:
        st.info(
            "Candidate groups are exploratory patterns (Candidate (Unconfirmed)). "
            "They do not automatically become confirmed categories without analyst authorization."
        )
        st.subheader("Potential new category candidates")
        if candidates_df.empty:
            st.info(
                "No qualifying candidate clusters met the minimum size (>= 4 complaints) "
                "and cohesion (>= 0.25) criteria in this batch."
            )
        else:
            st.dataframe(candidates_df, use_container_width=True, hide_index=True)

        st.subheader("Uncertain and review recommended complaints")
        review_df = categorized_df[
            categorized_df["Classification_Status"] == "Review Recommended"
        ]
        if review_df.empty:
            st.success("No complaints were routed to Review Recommended in this batch.")
        else:
            id_cols = [c for c in ("COMPLAINT_NO", "COMPLAINT_ID", "ID") if c in review_df.columns]
            rev_cols = [
                c
                for c in id_cols
                + [
                    text_col,
                    "Review_Recommendation",
                    "Confidence_Score",
                    "Top_Existing_Category_Prediction",
                ]
                if c in review_df.columns
            ]
            st.dataframe(review_df[rev_cols], use_container_width=True, hide_index=True)

    with tab4:
        st.markdown(
            """
            ### Operational guide
            1. Upload a local `.xlsx` or `.csv` complaint export. Files are read into memory (`io.BytesIO`) and are never written to disk.
            2. Confirm the detected complaint description column or override it with the dropdown.
            3. Click Start Analysis to run the calibrated TF-IDF and Linear SVM classifier with cosine novelty routing and DBSCAN candidate discovery.
            4. Use the interactive Dashboard slicers and click bars or donut slices to cross filter complaints, then download the 3 sheet Excel workbook, PDF summary, or offline interactive HTML dashboard.

            ### Three routing outcomes
            - Existing Category: calibrated confidence >= 0.55, top 1 vs top 2 margin >= 0.20, and training similarity >= 0.39.
            - Review Recommended: text under 3 words, low confidence or narrow margin, or unclustered unfamiliar text requiring manual review.
            - Potential New Category: dense cluster (>= 4 complaints, cosine cohesion >= 0.25) labeled `Candidate (Unconfirmed)`.

            ### Privacy and limitations
            The app runs locally on `127.0.0.1` with zero external API or cloud calls. Use Clear Session Data in the sidebar to remove uploaded tables and generated reports from memory after downloading. Candidate clusters never alter the confirmed 22 category model automatically.
            """
        )


def main() -> None:
    """Streamlit application entrypoint."""
    _init_session_state()
    _inject_dashboard_css()

    try:
        classifier, novelty_artifacts, clf_meta, nov_meta = load_models_and_metadata()
    except Exception as exc:
        st.error(f"Failed to load local model artifacts: {exc}")
        return

    _render_sidebar(clf_meta, nov_meta)

    st.title("Intelligent Customer Complaint Categorizer")
    st.caption(
        "100% local processing on 127.0.0.1, no external API or cloud transmission"
    )

    uploaded_file = st.file_uploader(
        "Step 1: Upload complaint Excel (.xlsx) or CSV (.csv)",
        type=["xlsx", "csv"],
        key=f"complaint_uploader_{st.session_state['uploader_key']}",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        try:
            df, sheet_label = _load_uploaded_dataframe(raw_bytes, uploaded_file.name)
        except (
            zipfile.BadZipFile,
            ValueError,
            UnicodeDecodeError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            OSError,
        ) as exc:
            st.error(f"Could not read '{uploaded_file.name}': {exc}")
            return

        if df is None or df.empty or len(df.columns) == 0:
            st.error("The uploaded file or sheet is empty (0 rows or 0 columns). Please upload a valid dataset.")
            return

        st.success(f"Loaded {len(df)} rows and {len(df.columns)} columns from `{uploaded_file.name}` ({sheet_label}).")

        detected_col, _ = detect_complaint_column(df)
        all_cols = [str(c) for c in df.columns]
        default_col_idx = all_cols.index(detected_col) if detected_col in all_cols else 0
        text_col = st.selectbox(
            "Step 2: Verify complaint description column",
            options=all_cols,
            index=default_col_idx,
        )

        non_empty_count = int(df[text_col].dropna().astype(str).str.strip().ne("").sum())
        if non_empty_count == 0:
            st.error(
                f"Selected column '{text_col}' has no non-empty text values. "
                "Please choose the column containing customer complaint descriptions."
            )
            return

        current_sig = (uploaded_file.name, len(raw_bytes), sheet_label, text_col)
        if st.session_state["analysis_signature"] not in (None, current_sig):
            st.session_state["analysis_result"] = None
            st.session_state["excel_bytes"] = None
            st.session_state["pdf_bytes"] = None
            st.session_state["html_bytes"] = None
            st.session_state["analysis_signature"] = None
            st.session_state["chart_key_ver"] += 1

        if st.button("Start Analysis", type="primary"):
            with st.spinner("Analyzing complaints locally..."):
                result = analyze_complaints(
                    df=df,
                    text_col=text_col,
                    model=classifier,
                    novelty_artifacts=novelty_artifacts,
                )
                accept_threshold = float(nov_meta.get("thresholds", {}).get("accept_prob", 0.55))
                excel_bytes = build_excel_report(result)
                pdf_bytes = build_pdf_report(result, source_filename=uploaded_file.name)
                html_bytes = build_interactive_html_report(
                    result,
                    source_filename=uploaded_file.name,
                    accept_threshold=accept_threshold,
                )

                st.session_state["analysis_signature"] = current_sig
                st.session_state["analysis_result"] = result
                st.session_state["excel_bytes"] = excel_bytes
                st.session_state["pdf_bytes"] = pdf_bytes
                st.session_state["html_bytes"] = html_bytes
                st.session_state["source_filename"] = uploaded_file.name
                st.session_state["chart_key_ver"] += 1
                st.session_state["slicer_key_ver"] += 1

    if st.session_state["analysis_result"] is not None:
        st.divider()
        _render_results_dashboard(nov_meta)


if __name__ == "__main__":
    main()
