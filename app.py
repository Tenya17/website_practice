"""ClarityBio Studio｜生統視覺化工作站 — 7-Module Biostatistics & Publication-Ready Plotting App."""

from __future__ import annotations

import io
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

_APP_ROOT = str(Path(__file__).resolve().parent)
if _APP_ROOT not in sys.path:
    sys.path.insert(0, _APP_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from modules.data_handler import (
    COLUMN_TYPE_CATEGORICAL,
    COLUMN_TYPE_NUMERIC,
    apply_column_types,
    get_excel_sheet_names,
    handle_missing_values,
    infer_column_types,
    load_dataframe,
    summarize_dataframe,
)
from modules.data_validator import (
    audit_analysis_assumptions,
    audit_dataset,
    auto_clean_dataframe,
)
from modules.tombow_portal import render_tombow_portal
from modules.missing_cleaner import (
    ACTION_CUSTOM,
    ACTION_DROP_ROWS,
    ACTION_KEEP,
    ACTION_MEAN,
    ACTION_MEDIAN,
    ACTION_MODE,
    CUSTOM_ACTION_LABELS,
    apply_auto_missing_clean,
    apply_custom_missing_clean,
    build_missing_profile,
)
from modules.plot_advanced import format_chart_type_label
from modules.plot_engine import (
    FONT_OPTIONS,
    PALETTE_OPTIONS,
    PlotConfig,
    create_publication_figure,
    export_figure_bytes,
    get_available_chart_types,
)
from modules.report_builder import (
    REPORT_TEMPLATES,
    ReportConfig,
    build_report_docx,
    build_report_html,
    build_report_markdown,
    generate_auto_methods_text,
    generate_auto_results_text,
)
from modules.results_notebook import (
    create_notebook_entry,
    export_notebook_html,
)
from modules.stats_advanced import (
    run_bland_altman,
    run_cochran_armitage_trend,
    run_cohens_kappa,
    run_cox_regression,
    run_friedman_test,
    run_icc_analysis,
    run_kaplan_meier,
    run_kruskal_wallis_test,
    run_linear_regression,
    run_logistic_regression,
    run_mann_whitney_test,
    run_mcnemar_test,
    run_repeated_measures_anova,
    run_roc_analysis,
    run_study_design_power,
    run_two_way_anova,
    run_variable_discretization,
    run_wilcoxon_one_sample,
    run_wilcoxon_paired_test,
)
from modules.stats_engine import (
    format_p_value,
    run_chi_square_test,
    run_correlation,
    run_correlation_matrix,
    run_descriptive_stats,
    run_independent_ttest,
    run_one_sample_ttest,
    run_one_way_anova,
    run_paired_ttest,
)
from modules.ui_theme import (
    inject_fullbleed_intro_css,
    inject_glassmorphism_theme,
    render_audit_summary_banner,
    render_glass_stat_table,
    render_inline_brand,
    render_kpi_cards,
    render_module_masthead,
    render_paper_figure_frame,
    render_significance_badge,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = PROJECT_ROOT / "sample_data" / "sample_biostat_data.csv"

WORKFLOW_MODULES: List[Tuple[str, str]] = [
    ("upload", "1. 上傳資料"),
    ("health", "2. 資料健檢"),
    ("missing", "3. 缺失值清理"),
    ("stats", "4. 統計分析"),
    ("plot", "5. 圖表工作室"),
    ("viewer", "6. 資料檢視"),
    ("notebook", "7. 結果簿"),
    ("report", "8. 製作報告"),
]

MODULE_STATUS_TAGS: Dict[str, str] = {
    "upload": "支援 CSV 與多工作表 Excel！",
    "health": "自動抓出 14 種數據格式錯誤！",
    "missing": "自動＆自訂欄位去缺失值！",
    "stats": "9 大領域・25 種生統檢定與切點！",
    "plot": "支援森林圖／階梯圖／小提琴與雲雨圖！",
    "viewer": "即時篩選＆匯出乾淨資料！",
    "notebook": "收藏分析表與高解析圖表！",
    "report": "Word / HTML / MD 一鍵出報告！",
}

MODULE_ORDER = [m[0] for m in WORKFLOW_MODULES]


# =============================================================================
# Helpers: State, Dataset Lineage, and Statistical Summaries
# =============================================================================

def _parse_optional_float(raw: str) -> Tuple[Optional[float], Optional[str]]:
    text = raw.strip()
    if not text:
        return (None, None)
    try:
        return (float(text), None)
    except ValueError:
        return (None, f"「{text}」不是有效的數值")


def _reset_derived_state() -> None:
    """Clear working overrides, cleaning logs, and cached analysis when dataset changes."""
    for key in (
        "working_df",
        "working_df_key",
        "cleaning_history",
        "last_analysis",
        "last_plot_artifacts",
    ):
        st.session_state.pop(key, None)


def _activate_sample_dataset(preset_test: Optional[str] = None) -> None:
    """Load the built-in biomedical sample CSV into session_state."""
    if SAMPLE_CSV_PATH.exists():
        _reset_derived_state()
        st.session_state["data_bytes"] = SAMPLE_CSV_PATH.read_bytes()
        st.session_state["data_name"] = "sample_biostat_data.csv（範例）"
        st.session_state["data_sheet"] = None
        st.session_state["data_is_sample"] = True
        if preset_test == "anova":
            st.session_state["selected_test_group"] = "anova_one_way"
            st.session_state["anova_val"] = "SBP_Post"
            st.session_state["anova_grp"] = "Treatment"
        elif preset_test == "correlation":
            st.session_state["selected_test_group"] = "correlation"
            st.session_state["corr_x"] = "BMI"
            st.session_state["corr_y"] = "CRP_mgL"
        elif preset_test == "chisquare":
            st.session_state["selected_test_group"] = "chi_square"
            st.session_state["chi_row"] = "Arm_Binary"
            st.session_state["chi_col"] = "Response"


def _clear_dataset() -> None:
    """Remove all dataset state."""
    _reset_derived_state()
    for key in ("data_bytes", "data_name", "data_sheet", "data_is_sample", "active_dataset_key", "col_types"):
        st.session_state.pop(key, None)


def _load_datasets() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], str, str]:
    """
    Return (original_df, working_df, dataset_key, display_name).
    `original_df` is always the untouched uploaded file; `working_df` reflects
    format cleaning (Module 2) and missing-value cleaning (Module 3).
    """
    data_bytes = st.session_state.get("data_bytes")
    data_name = st.session_state.get("data_name", "")
    data_sheet = st.session_state.get("data_sheet")
    if not data_bytes or not data_name:
        return (None, None, "", "")

    real_name = "sample_biostat_data.csv" if st.session_state.get("data_is_sample") else data_name
    original_df = load_dataframe(data_bytes, real_name, sheet_name=data_sheet)
    dataset_key = f"{data_name}::{data_sheet or ''}"

    if st.session_state.get("active_dataset_key") != dataset_key:
        _reset_derived_state()
        st.session_state["active_dataset_key"] = dataset_key
        st.session_state["col_types"] = infer_column_types(original_df)

    if st.session_state.get("working_df_key") == dataset_key and isinstance(
        st.session_state.get("working_df"), pd.DataFrame
    ):
        working_df = st.session_state["working_df"]
    else:
        working_df = original_df.copy()

    # Keep col_types synchronized with current working columns
    cur_types: Dict[str, str] = st.session_state.get("col_types", {})
    inferred = infer_column_types(working_df)
    synced_types = {c: cur_types.get(c, inferred[c]) for c in working_df.columns}
    st.session_state["col_types"] = synced_types

    return (original_df, working_df, dataset_key, data_name)


def _set_working_df(new_df: pd.DataFrame, dataset_key: str, logs: List[str], re_infer_types: bool = False) -> None:
    """Update working_df and append to cleaning history."""
    st.session_state["working_df_key"] = dataset_key
    st.session_state["working_df"] = new_df.copy()
    if re_infer_types:
        st.session_state["col_types"] = infer_column_types(new_df)
    else:
        old_types = st.session_state.get("col_types", {})
        inferred = infer_column_types(new_df)
        st.session_state["col_types"] = {c: old_types.get(c, inferred[c]) for c in new_df.columns}

    history: List[str] = list(st.session_state.get("cleaning_history", []))
    history.extend(logs)
    st.session_state["cleaning_history"] = history
    st.session_state.pop("last_analysis", None)


def _extract_significance_banner(
    active_test_type: str,
    stats_result: Dict[str, Any],
) -> Tuple[Optional[bool], str, str]:
    if active_test_type == "descriptive":
        n_total = stats_result.get("n_total", 0)
        return (
            None,
            f"Descriptive Summary · N = {n_total}",
            "已依無偏估計 <code>ddof=1</code> 計算 Mean、SD、SEM、95% CI 與 IQR。",
        )

    if active_test_type == "ttest_one_sample":
        p_val = float(stats_result["p_value"])
        stars = stats_result["stars"]
        is_sig = p_val < 0.05
        headline = f"Significant · p = {format_p_value(p_val)} ({stars})" if is_sig else f"Not Significant · p = {format_p_value(p_val)} (ns)"
        detail = (
            f"<code>t({int(stats_result['df'])}) = {stats_result['t_stat']:.3f}</code> · "
            f"<code>Cohen's d = {stats_result['cohen_d']:.3f}</code>"
        )
        return (is_sig, headline, detail)

    if active_test_type == "ttest_independent":
        p_val = float(stats_result["recommended_p"])
        stars = stats_result["recommended_stars"]
        is_sig = p_val < 0.05
        method = "Student's t" if stats_result.get("equal_var_assumed") else "Welch's t"
        headline = f"Significant ({method}) · p = {format_p_value(p_val)} ({stars})" if is_sig else f"Not Significant ({method}) · p = {format_p_value(p_val)} (ns)"
        row_idx = 0 if stats_result.get("equal_var_assumed") else 1
        row = stats_result["result_table"].iloc[row_idx]
        cohen_d = float(row["Cohen's d"])
        detail = (
            f"Levene 建議 <code>{method}</code> · "
            f"<code>t({row['df']:.2f}) = {row['t']:.3f}</code> · "
            f"<code>Cohen's d = {cohen_d:.3f}</code>"
        )
        return (is_sig, headline, detail)

    if active_test_type == "ttest_paired":
        p_val = float(stats_result["p_value"])
        stars = stats_result["stars"]
        is_sig = p_val < 0.05
        headline = f"Significant · p = {format_p_value(p_val)} ({stars})" if is_sig else f"Not Significant · p = {format_p_value(p_val)} (ns)"
        row = stats_result["result_table"].iloc[0]
        cohen_dz = float(row["Cohen's dz"])
        detail = (
            f"<code>t({int(stats_result['df'])}) = {stats_result['t_stat']:.3f}</code> · "
            f"<code>Cohen's dz = {cohen_dz:.3f}</code>"
        )
        return (is_sig, headline, detail)

    if active_test_type == "anova_one_way":
        p_val = float(stats_result["p_value"])
        stars = stats_result["stars"]
        is_sig = p_val < 0.05
        tukey_sig = int((stats_result["tukey_table"]["是否顯著 (α=0.05)"] == "Yes").sum())
        headline = f"Significant ANOVA · p = {format_p_value(p_val)} ({stars})" if is_sig else f"Not Significant · p = {format_p_value(p_val)} (ns)"
        detail = (
            f"<code>F({stats_result['df_between']}, {stats_result['df_within']}) = {stats_result['f_stat']:.3f}</code> · "
            f"<code>η² = {stats_result['eta_sq']:.3f}</code> · Tukey 顯著配對 <code>{tukey_sig}</code> 組"
        )
        return (is_sig, headline, detail)

    if active_test_type == "chi_square":
        p_val = float(stats_result["p_pearson"])
        is_sig = p_val < 0.05
        res_tbl = stats_result["result_table"]
        chi_stat = float(res_tbl["統計量"].iloc[0])
        dof = int(res_tbl["df"].iloc[0])
        stars = res_tbl["顯著性"].iloc[0]
        headline = f"Significant Chi-square · p = {format_p_value(p_val)} ({stars})" if is_sig else f"Not Significant · p = {format_p_value(p_val)} (ns)"
        extra = ""
        if stats_result.get("is_2x2"):
            fisher_p = float(res_tbl["p-value"].iloc[2])
            extra = f" · Fisher's <code>p = {format_p_value(fisher_p)}</code>"
        detail = (
            f"<code>χ²({dof}) = {chi_stat:.3f}</code> · "
            f"<code>Cramér's V = {stats_result['cramers_v']:.3f}</code>{extra}"
        )
        return (is_sig, headline, detail)

    if "sig_headline" in stats_result and "sig_detail" in stats_result:
        return (stats_result.get("is_sig"), str(stats_result["sig_headline"]), str(stats_result["sig_detail"]))

    p_val = float(stats_result["p_value"])
    stars = stats_result["stars"]
    is_sig = p_val < 0.05
    sym = stats_result["coeff_symbol"]
    headline = f"Significant Correlation · p = {format_p_value(p_val)} ({stars})" if is_sig else f"Not Significant · p = {format_p_value(p_val)} (ns)"
    detail = (
        f"<code>{sym} = {stats_result['r']:.3f}</code> · "
        f"95% CI <code>[{stats_result['ci_low']:.3f}, {stats_result['ci_high']:.3f}]</code> · "
        f"<code>R² = {stats_result['r_squared']:.3f}</code>"
    )
    return (is_sig, headline, detail)


def _collect_result_tables(active_test_type: str, stats_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Collect structured (caption, df, show_index) list for display and saving to Results Notebook."""
    if active_test_type == "descriptive":
        return [{"caption": "描述性統計摘要表 (ddof=1)", "df": stats_result["table"], "show_index": False}]
    if active_test_type == "ttest_one_sample":
        return [
            {"caption": "樣本描述摘要", "df": stats_result["summary_table"], "show_index": False},
            {"caption": "單一樣本 t 檢定結果", "df": stats_result["result_table"], "show_index": False},
        ]
    if active_test_type == "ttest_independent":
        return [
            {"caption": "各組描述性統計（含 95% CI）", "df": stats_result["group_summary"], "show_index": False},
            {"caption": "Levene 變異數同質性檢定（SPSS 預設）", "df": stats_result["levene_table"], "show_index": False},
            {"caption": "獨立樣本 t 檢定並列比較（Student's vs Welch's）", "df": stats_result["result_table"], "show_index": False},
        ]
    if active_test_type == "ttest_paired":
        return [
            {"caption": "成對條件描述性統計", "df": stats_result["group_summary"], "show_index": False},
            {"caption": "成對樣本 t 檢定結果", "df": stats_result["result_table"], "show_index": False},
        ]
    if active_test_type == "anova_one_way":
        return [
            {"caption": "各組描述性統計（含 95% CI）", "df": stats_result["group_summary"], "show_index": False},
            {"caption": "單因子變異數分析表 (SS / df / MS / F / η²)", "df": stats_result["anova_table"], "show_index": False},
            {"caption": "Levene 變異數同質性檢定", "df": stats_result["levene_table"], "show_index": False},
            {"caption": "Tukey HSD 事後檢定兩兩比較表", "df": stats_result["tukey_table"], "show_index": False},
        ]
    if active_test_type == "chi_square":
        return [
            {"caption": "列聯表 — 觀察次數 (Observed)", "df": stats_result["observed_with_margins"], "show_index": True},
            {"caption": "列聯表 — 期望次數 (Expected)", "df": stats_result["expected_table"], "show_index": True},
            {"caption": "Pearson / Yates / Fisher 檢定彙總表", "df": stats_result["result_table"], "show_index": False},
        ]
    if "tables" in stats_result and isinstance(stats_result["tables"], list):
        return stats_result["tables"]
    return [{"caption": "相關分析結果表", "df": stats_result["result_table"], "show_index": False}]


def _render_sidebar(
    current_page: str,
    working_df: Optional[pd.DataFrame],
    display_name: str,
) -> None:
    """Render the clean 7-module navigation sidebar."""
    notebook_entries = st.session_state.get("results_notebook", [])
    with st.sidebar:
        render_inline_brand("生統視覺化工作站")
        st.divider()

        st.markdown(
            '<div class="cb-panel-title"><span>功能導覽</span><span class="cb-panel-kicker">8 MODULES</span></div>',
            unsafe_allow_html=True,
        )
        for mod_key, mod_label in WORKFLOW_MODULES:
            label = f"{mod_label} ({len(notebook_entries)})" if (mod_key == "notebook" and notebook_entries) else mod_label
            btn_type = "primary" if current_page == mod_key else "secondary"
            if st.button(label, key=f"nav_mod_{mod_key}", type=btn_type, width="stretch"):
                st.session_state["page"] = mod_key
                st.rerun()

        st.divider()
        if working_df is not None and not working_df.empty:
            cur_types = st.session_state.get("col_types", {})
            n_num = sum(1 for v in cur_types.values() if v == COLUMN_TYPE_NUMERIC)
            n_cat = sum(1 for v in cur_types.values() if v == COLUMN_TYPE_CATEGORICAL)
            total_na = int(working_df.isna().sum().sum())
            st.markdown(
                f"""
                <div class="cb-sidebar-meta">
                    <div><strong>資料集</strong> · <span class="cb-mono">{display_name}</span></div>
                    <div><strong>維度</strong> · <span class="cb-mono">{len(working_df):,} 列 × {working_df.shape[1]} 欄</span></div>
                    <div><strong>型態</strong> · <span class="cb-mono">{n_num} Numeric / {n_cat} Cat</span></div>
                    <div><strong>剩餘缺失</strong> · <span class="cb-mono">{total_na:,} 格</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")

        if st.button("← 返回首頁", key="sb_back_intro", width="stretch"):
            st.session_state["page"] = "intro"
            st.rerun()


def _render_module_nav_header(current_key: str, title: str, subtitle: str) -> None:
    """Render crisp Back button + sculptural editorial module masthead (zero overlap)."""
    idx = MODULE_ORDER.index(current_key)
    prev_page = "intro" if idx == 0 else MODULE_ORDER[idx - 1]
    prev_label = "← 返回首頁" if idx == 0 else f"← 上一步（{WORKFLOW_MODULES[idx - 1][1]}）"

    c1, _ = st.columns([0.28, 0.72], gap="medium", vertical_alignment="center")
    with c1:
        if st.button(prev_label, key=f"back_btn_{current_key}", width="stretch"):
            st.session_state["page"] = prev_page
            st.rerun()

    clean_title = title.split(". ", 1)[1] if ". " in title else title
    render_module_masthead(
        step_num=f"{idx + 1:02d}",
        title=clean_title,
        subtitle=subtitle,
        status_tag=MODULE_STATUS_TAGS.get(current_key, "CLARITYBIO STUDIO"),
    )


def _render_next_step_footer(current_key: str) -> None:
    """Render clean bottom Back / Next step navigation buttons."""
    idx = MODULE_ORDER.index(current_key)
    prev_page = "intro" if idx == 0 else MODULE_ORDER[idx - 1]
    prev_label = "← 返回首頁" if idx == 0 else f"← {WORKFLOW_MODULES[idx - 1][1]}"
    next_page = MODULE_ORDER[idx + 1] if idx + 1 < len(MODULE_ORDER) else None
    next_label = f"下一步：{WORKFLOW_MODULES[idx + 1][1]} →" if next_page else None

    st.write("")
    c_left, c_mid, c_right = st.columns([0.28, 0.40, 0.32], gap="medium")
    with c_left:
        if st.button(prev_label, key=f"footer_prev_{current_key}", width="stretch"):
            st.session_state["page"] = prev_page
            st.rerun()
    with c_right:
        if next_page and next_label:
            if st.button(next_label, type="primary", key=f"footer_next_{current_key}", width="stretch"):
                st.session_state["page"] = next_page
                st.rerun()


def _require_dataset_guard(working_df: Optional[pd.DataFrame], module_name: str) -> bool:
    """Return True if dataset is ready; otherwise show friendly prompt + jump button to Module 1."""
    if working_df is not None and not working_df.empty:
        return True
    with st.container(border=True):
        st.info(f"尚未載入資料，請先至「1. 上傳資料」上傳您的 CSV / Excel 檔案或載入範例資料，即可使用「{module_name}」。")
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            if st.button("前往 1. 上傳資料", type="primary", width="stretch", key=f"guard_go_upload_{module_name}"):
                st.session_state["page"] = "upload"
                st.rerun()
        with col2:
            if st.button("直接載入內建範例資料", width="stretch", key=f"guard_load_sample_{module_name}"):
                _activate_sample_dataset()
                st.rerun()
    return False


# =============================================================================
# HOME PORTAL: Authentic Tombow Kids Style (#66CCFF Sky Blue + 8 Illustrated Cards)
# =============================================================================
def _render_intro_page() -> None:
    inject_fullbleed_intro_css()
    render_tombow_portal()

    # Hidden off-screen triggers for all 8 module cards + Quick Sample Start
    for mod_key, _ in WORKFLOW_MODULES:
        if st.button(f"PORTAL_NAV_{mod_key.upper()}", key=f"portal_nav_{mod_key}"):
            st.session_state["page"] = mod_key
            st.rerun()

    if st.button("PORTAL_NAV_SAMPLE", key="portal_nav_sample"):
        _activate_sample_dataset(preset_test="anova")
        st.session_state["page"] = "stats"
        st.rerun()


# =============================================================================
# MODULE 1: 上傳資料
# =============================================================================
def _render_module_upload(
    working_df: Optional[pd.DataFrame],
    dataset_key: str,
    display_name: str,
) -> None:
    _render_module_nav_header(
        "upload",
        "1. 上傳資料",
        "支援上傳 .csv、.xlsx 與 .xls（多工作表自動提供下拉切換），並自動辨識數值／類別型態供您確認或修正。",
    )

    with st.container(border=True):
        up_col, opt_col = st.columns([0.66, 0.34], gap="large")
        with up_col:
            uploaded = st.file_uploader(
                "拖曳或選擇資料檔案（CSV / XLSX / XLS）",
                type=["csv", "xlsx", "xls"],
                key="main_file_uploader",
                help="支援 UTF-8 / Big5 編碼 CSV，以及單一或多工作表 Excel 活頁簿。",
            )
            if uploaded is not None:
                f_bytes = uploaded.getvalue()
                f_name = uploaded.name
                if f_bytes != st.session_state.get("data_bytes") or f_name != st.session_state.get("data_name"):
                    _reset_derived_state()
                    st.session_state["data_bytes"] = f_bytes
                    st.session_state["data_name"] = f_name
                    st.session_state["data_is_sample"] = False
                    if f_name.lower().endswith((".xlsx", ".xls")):
                        try:
                            sheets = get_excel_sheet_names(f_bytes, f_name)
                            st.session_state["data_sheet"] = sheets[0]
                        except Exception as exc:
                            st.error(f"讀取 Excel 工作表清單失敗：{exc}")
                            return
                    else:
                        st.session_state["data_sheet"] = None
                    st.rerun()

        with opt_col:
            st.markdown('<div class="cb-table-caption" style="margin-top:0;">快速體驗</div>', unsafe_allow_html=True)
            if st.button("載入內建範例資料", type="primary", width="stretch", key="upload_load_sample"):
                _activate_sample_dataset()
                st.rerun()
            st.write("")
            if st.session_state.get("data_bytes") is not None:
                if st.button("清除目前資料", width="stretch", key="upload_clear_data"):
                    _clear_dataset()
                    st.rerun()

        cur_name = st.session_state.get("data_name", "")
        cur_bytes = st.session_state.get("data_bytes")
        if cur_bytes and not st.session_state.get("data_is_sample") and cur_name.lower().endswith((".xlsx", ".xls")):
            try:
                sheets = get_excel_sheet_names(cur_bytes, cur_name)
                if len(sheets) > 1:
                    cur_sheet = st.session_state.get("data_sheet", sheets[0])
                    idx = sheets.index(cur_sheet) if cur_sheet in sheets else 0
                    chosen_sheet = st.selectbox(
                        f"選擇 Excel 工作表（共 {len(sheets)} 個）",
                        options=sheets,
                        index=idx,
                        key="upload_sheet_selector",
                    )
                    if chosen_sheet != st.session_state.get("data_sheet"):
                        st.session_state["data_sheet"] = chosen_sheet
                        _reset_derived_state()
                        st.rerun()
                else:
                    st.caption(f"目前工作表：`{sheets[0]}`")
            except Exception as exc:
                st.error(f"讀取 Excel 工作表失敗：{exc}")
                return

    if working_df is not None and not working_df.empty:
        col_types = st.session_state["col_types"]
        n_num = sum(1 for v in col_types.values() if v == COLUMN_TYPE_NUMERIC)
        n_cat = sum(1 for v in col_types.values() if v == COLUMN_TYPE_CATEGORICAL)
        total_na = int(working_df.isna().sum().sum())

        render_kpi_cards(
            total_rows=len(working_df),
            included_n=working_df.shape[1],
            excluded_na=total_na,
            test_label=f"{n_num} Numeric / {n_cat} Cat",
            na_strategy_note=display_name,
        )

        with st.container(border=True):
            st.markdown(
                '<div class="cb-panel-title"><span>欄位型態自動辨識與手動修正</span><span class="cb-panel-kicker">SCHEMA</span></div>',
                unsafe_allow_html=True,
            )
            st.caption("直接點擊「判定型態」下拉選單即可手動將欄位切換為 `Numeric`（連續數值）或 `Categorical`（類別變數）。")
            summary_df = summarize_dataframe(working_df, col_types)
            edited_summary = st.data_editor(
                summary_df,
                width="stretch",
                hide_index=True,
                disabled=["欄位名稱", "有效筆數 (Valid N)", "缺失值數量 (Missing)", "缺失比例 (%)", "不重複值數量"],
                column_config={
                    "判定型態": st.column_config.SelectboxColumn(
                        "判定型態（可手動修正）",
                        options=[COLUMN_TYPE_NUMERIC, COLUMN_TYPE_CATEGORICAL],
                        required=True,
                    ),
                },
                key=f"upload_schema_editor_{dataset_key}",
            )
            updated_types = dict(zip(edited_summary["欄位名稱"], edited_summary["判定型態"]))
            if updated_types != col_types:
                st.session_state["col_types"] = updated_types
                st.rerun()

        _render_next_step_footer("upload")


# =============================================================================
# MODULE 2: 資料健檢
# =============================================================================
def _render_module_health(
    original_df: Optional[pd.DataFrame],
    working_df: Optional[pd.DataFrame],
    dataset_key: str,
) -> None:
    _render_module_nav_header(
        "health",
        "2. 資料健檢",
        "自動抓出 14 類常見數據錯誤與格式異常（Excel 公式錯誤、文字型偽缺失、數值混單位、千分位/全形數字、空白/大小寫分裂、重複列、哨兵編碼與離群值）。",
    )
    if not _require_dataset_guard(working_df, "2. 資料健檢"):
        return

    assert working_df is not None and original_df is not None
    col_types = st.session_state["col_types"]
    audit = audit_dataset(working_df, col_types)

    render_kpi_cards(
        total_rows=len(working_df),
        included_n=audit["error_count"],
        excluded_na=audit["warning_count"],
        test_label=f"可自動修復 {audit['auto_fixable_count']} 項",
        na_strategy_note=f"另含 {audit['info_count']} 項提醒",
    )

    with st.container(border=True):
        render_audit_summary_banner(
            error_count=audit["error_count"],
            warning_count=audit["warning_count"],
            info_count=audit["info_count"],
        )

        if st.session_state.get("cleaning_history"):
            with st.expander("檢視目前已執行的資料清理歷程", expanded=False):
                for item in st.session_state["cleaning_history"]:
                    st.markdown(f"- {item}")

        if not audit["issues_df"].empty:
            render_glass_stat_table(audit["issues_df"], title="偵測到的數據錯誤與格式問題明細")

        act_c1, act_c2, _ = st.columns([0.38, 0.28, 0.34], gap="medium")
        with act_c1:
            if audit["auto_fixable_count"] > 0:
                if st.button(
                    f"一鍵自動修復格式問題（{audit['auto_fixable_count']} 項）",
                    type="primary",
                    width="stretch",
                    key="health_auto_fix",
                ):
                    cleaned, logs = auto_clean_dataframe(working_df, col_types)
                    _set_working_df(cleaned, dataset_key, logs or ["已完成格式標準化"], re_infer_types=True)
                    st.rerun()
        with act_c2:
            if st.session_state.get("working_df") is not None:
                if st.button("還原至原始上傳資料", width="stretch", key="health_reset_orig"):
                    _reset_derived_state()
                    st.session_state["col_types"] = infer_column_types(original_df)
                    st.rerun()

    _render_next_step_footer("health")


# =============================================================================
# MODULE 3: 缺失值清理（自動模式 + 自訂模式 + 選擇要去除缺失值的欄位）
# =============================================================================
def _render_module_missing(
    original_df: Optional[pd.DataFrame],
    working_df: Optional[pd.DataFrame],
    dataset_key: str,
) -> None:
    _render_module_nav_header(
        "missing",
        "3. 缺失值清理",
        "提供「自動模式」與「自訂模式」，並支援精準選擇特定欄位去除缺失值（Drop NA）或逐欄指定平均數／中位數／眾數／自訂值填補。",
    )
    if not _require_dataset_guard(working_df, "3. 缺失值清理"):
        return

    assert working_df is not None and original_df is not None
    col_types = st.session_state["col_types"]
    profile_df = build_missing_profile(working_df, col_types)
    cols_with_na = profile_df.loc[profile_df["缺失筆數"] > 0, "欄位名稱"].tolist()
    total_na_cells = int(working_df.isna().sum().sum())
    rows_with_na = int(working_df.isna().any(axis=1).sum())

    render_kpi_cards(
        total_rows=len(working_df),
        included_n=len(working_df) - rows_with_na,
        excluded_na=rows_with_na,
        test_label=f"含缺失欄位 {len(cols_with_na)} 個",
        na_strategy_note=f"總缺失儲存格 {total_na_cells:,} 格",
    )

    with st.container(border=True):
        st.markdown(
            '<div class="cb-panel-title"><span>各欄位缺失概況與建議策略</span><span class="cb-panel-kicker">PROFILE</span></div>',
            unsafe_allow_html=True,
        )
        display_profile = profile_df.drop(columns=["_rec_action"])
        render_glass_stat_table(display_profile)

    # Interactive Cleaning Panel: Auto Mode vs Custom Mode
    with st.container(border=True):
        st.markdown(
            '<div class="cb-panel-title"><span>缺失值清理模式設定</span><span class="cb-panel-kicker">AUTO / CUSTOM</span></div>',
            unsafe_allow_html=True,
        )

        clean_mode = st.radio(
            "選擇缺失值清理模式",
            options=["auto", "custom"],
            format_func=lambda m: (
                "自動模式（Auto — 系統依欄位分布智慧填補或自動完整案例清理）"
                if m == "auto"
                else "自訂模式（Custom — 自選要去除缺失值的欄位，並可逐欄設定填補方式）"
            ),
            horizontal=True,
            key="missing_clean_mode",
        )

        if clean_mode == "auto":
            st.write("")
            auto_policy = st.radio(
                "自動清理策略",
                options=["smart_impute", "drop_all_na"],
                format_func=lambda p: (
                    "智慧填補：近似常態數值→平均數、偏態數值→中位數、類別→眾數（保留全部樣本列）"
                    if p == "smart_impute"
                    else "完整案例移除：自動刪除所有含任一缺失值的資料列（Complete-Case Drop NA）"
                ),
                key="missing_auto_policy",
            )

            enable_col_drop = st.checkbox(
                "自動剔除極高缺失率欄位（可設定門檻）",
                value=False,
                key="missing_auto_drop_high_col",
            )
            drop_thresh: Optional[float] = None
            if enable_col_drop:
                drop_thresh = float(
                    st.slider("欄位缺失率門檻 (%) — 達此比例將自動移除整欄", 20, 95, 50, 5, key="missing_auto_thresh")
                )

            # Live preview of Auto Mode impact
            preview_df, preview_summary = apply_auto_missing_clean(
                working_df,
                col_types,
                auto_policy=auto_policy,
                drop_col_threshold_pct=drop_thresh,
            )
            st.info(
                f"預覽結果：清理後將保留 **{preview_summary['final_rows']:,} 列 × {preview_summary['final_cols']} 欄**"
                f"（移除 {preview_summary['removed_rows']:,} 列），剩餘缺失儲存格數：**{preview_summary['remaining_na_cells']:,}**。"
            )

            b1, b2, _ = st.columns([0.32, 0.28, 0.40], gap="medium")
            with b1:
                if st.button("套用自動清理", type="primary", width="stretch", key="btn_apply_auto_missing"):
                    _set_working_df(preview_df, dataset_key, preview_summary["logs"], re_infer_types=False)
                    st.rerun()
            with b2:
                if st.session_state.get("working_df") is not None:
                    if st.button("還原至原始資料", width="stretch", key="btn_reset_auto_missing"):
                        _reset_derived_state()
                        st.session_state["col_types"] = infer_column_types(original_df)
                        st.rerun()

        else:
            # CUSTOM MODE: Explicit Drop-NA column selection + per-column strategy
            st.write("")
            st.markdown("##### 1. 選擇要「去除缺失值列 (Drop NA)」的欄位")
            drop_na_cols = st.multiselect(
                "只要以下所選欄位任一格為缺失值，系統將刪除該筆資料列（可單選或多選）：",
                options=list(working_df.columns),
                default=cols_with_na,
                key=f"custom_drop_na_cols_{dataset_key}",
                help="預設已帶入目前含缺失值的欄位；您可自由增減，只針對分析關鍵欄位去除缺失列。",
            )

            if drop_na_cols:
                will_remove = int(working_df[drop_na_cols].isna().any(axis=1).sum())
                st.caption(
                    f"即時試算：針對 `{', '.join(drop_na_cols)}` 去除缺失列，將移除 **{will_remove} 列**，保留 **{len(working_df) - will_remove} 列**。"
                )

            # Optional per-column imputation for columns NOT in drop_na_cols that still have missing values
            remaining_na_cols = [c for c in cols_with_na if c not in drop_na_cols]
            per_col_actions: Dict[str, str] = {}
            custom_fill_values: Dict[str, str] = {}

            if remaining_na_cols:
                st.markdown("##### 2. 其餘含缺失值欄位之逐欄自訂處理")
                for col in remaining_na_cols:
                    ctype = col_types.get(col, COLUMN_TYPE_CATEGORICAL)
                    na_cnt = int(working_df[col].isna().sum())
                    opts = (
                        [ACTION_KEEP, ACTION_DROP_ROWS, ACTION_MEAN, ACTION_MEDIAN, ACTION_MODE, ACTION_CUSTOM]
                        if ctype == COLUMN_TYPE_NUMERIC
                        else [ACTION_KEEP, ACTION_DROP_ROWS, ACTION_MODE, ACTION_CUSTOM]
                    )
                    rc1, rc2 = st.columns([0.62, 0.38], gap="medium")
                    with rc1:
                        act = st.selectbox(
                            f"欄位「{col}」（{ctype}，缺失 {na_cnt} 筆）",
                            options=opts,
                            format_func=lambda a: CUSTOM_ACTION_LABELS[a],
                            key=f"custom_act_{dataset_key}_{col}",
                        )
                        per_col_actions[col] = act
                    with rc2:
                        if act == ACTION_CUSTOM:
                            custom_fill_values[col] = st.text_input(
                                f"「{col}」指定填補值",
                                value="0" if ctype == COLUMN_TYPE_NUMERIC else "Unknown",
                                key=f"custom_val_{dataset_key}_{col}",
                            )

            with st.expander("進階選項：剔除不需要或高缺失的整欄", expanded=False):
                drop_entire_cols = st.multiselect(
                    "選擇要完全移除的欄位（選填）",
                    options=list(working_df.columns),
                    default=[],
                    key=f"custom_drop_entire_cols_{dataset_key}",
                )

            try:
                custom_preview_df, custom_summary = apply_custom_missing_clean(
                    working_df,
                    col_types,
                    drop_na_cols=drop_na_cols,
                    drop_entire_cols=drop_entire_cols,
                    per_col_actions=per_col_actions,
                    custom_fill_values=custom_fill_values,
                )
                st.info(
                    f"預覽結果：清理後將保留 **{custom_summary['final_rows']:,} 列 × {custom_summary['final_cols']} 欄**"
                    f"（移除 {custom_summary['removed_rows']:,} 列），剩餘缺失儲存格數：**{custom_summary['remaining_na_cells']:,}**。"
                )

                cb1, cb2, _ = st.columns([0.34, 0.28, 0.38], gap="medium")
                with cb1:
                    if st.button("套用自訂缺失值清理", type="primary", width="stretch", key="btn_apply_custom_missing"):
                        _set_working_df(custom_preview_df, dataset_key, custom_summary["logs"], re_infer_types=False)
                        st.rerun()
                with cb2:
                    if st.session_state.get("working_df") is not None:
                        if st.button("還原至原始資料", width="stretch", key="btn_reset_custom_missing"):
                            _reset_derived_state()
                            st.session_state["col_types"] = infer_column_types(original_df)
                            st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    if st.session_state.get("cleaning_history"):
        with st.container(border=True):
            st.markdown(
                '<div class="cb-panel-title"><span>本次資料清理紀錄</span><span class="cb-panel-kicker">LOG</span></div>',
                unsafe_allow_html=True,
            )
            for item in st.session_state["cleaning_history"]:
                st.markdown(f"- {item}")

    _render_next_step_footer("missing")


# =============================================================================
# MODULE 4: 統計分析
# =============================================================================
def _render_module_stats(
    working_df: Optional[pd.DataFrame],
    display_name: str,
) -> None:
    _render_module_nav_header(
        "stats",
        "4. 統計分析",
        "涵蓋九大生統領域共 25 種方法：描述統計、有母數、無母數、類別資料、相關與迴歸、存活分析、診斷與一致性、研究設計與變數切分。",
    )
    if not _require_dataset_guard(working_df, "4. 統計分析"):
        return

    assert working_df is not None
    col_types = st.session_state["col_types"]
    typed_df = apply_column_types(working_df, col_types)
    numeric_cols = [c for c in typed_df.columns if col_types.get(c) == COLUMN_TYPE_NUMERIC]
    categorical_cols = [c for c in typed_df.columns if col_types.get(c) == COLUMN_TYPE_CATEGORICAL]
    all_cols = list(typed_df.columns)
    binary_cols = [c for c in all_cols if typed_df[c].dropna().nunique() == 2]

    kpi_slot = st.empty()
    left_col, right_col = st.columns([0.36, 0.64], gap="large")

    stats_result: Optional[Dict[str, Any]] = None
    processed_df: Optional[pd.DataFrame] = None
    na_info: Optional[Dict[str, Any]] = None
    active_test_type: str = ""
    active_test_short_name: str = ""
    plot_kwargs: Dict[str, Any] = {}
    default_title = ""
    default_xlabel = ""
    default_ylabel = ""
    default_legend_title = ""
    analysis_error: Optional[str] = None
    analysis_notice: Optional[str] = None

    na_strategy_short = {
        "drop": "成對刪除 (Drop NA)",
        "mean": "平均數填補 (Mean)",
        "median": "中位數填補 (Median)",
        "mode": "眾數填補 (Mode)",
    }

    domain_options = {
        "all": "全部檢定總覽（9 大領域・25 種方法）",
        "descriptive": "01. 描述性統計 (Descriptive)",
        "parametric": "02. 有母數檢定 (Parametric Tests)",
        "nonparametric": "03. 無母數檢定 (Non-parametric Tests)",
        "categorical": "04. 類別資料分析 (Categorical Data)",
        "regression": "05. 相關與迴歸 (Correlation & Regression)",
        "survival": "06. 存活分析 (Survival Analysis)",
        "diagnostic": "07. 診斷與一致性 (Diagnostic & Agreement)",
        "study_design": "08. 研究設計 (樣本數與檢定力 Power)",
        "discretization": "09. 變數切分 (Variable Cutpoint / Binning)",
    }

    test_catalog: List[Tuple[str, str, str]] = [
        ("descriptive", "descriptive", "【描述統計】連續變數描述性統計 (Descriptive)"),
        ("ttest", "parametric", "【有母數】t 檢定 (單一樣本 / 獨立樣本 / 成對樣本)"),
        ("anova_one_way", "parametric", "【有母數】單因子變異數分析 (One-way ANOVA + Tukey)"),
        ("anova_two_way", "parametric", "【有母數】二因子變異數分析 (Two-way ANOVA + 交互作用)"),
        ("anova_rm", "parametric", "【有母數】重複測量變異數分析 (RM-ANOVA + GG 校正)"),
        ("wilcoxon_one_sample", "nonparametric", "【無母數】單一樣本 Wilcoxon 符號等級檢定"),
        ("mann_whitney", "nonparametric", "【無母數】兩組獨立樣本 Mann-Whitney U 檢定"),
        ("wilcoxon_paired", "nonparametric", "【無母數】成對樣本 Wilcoxon 符號等級檢定"),
        ("kruskal_wallis", "nonparametric", "【無母數】多組獨立 Kruskal-Wallis H 檢定 (+ Dunn 事後)"),
        ("friedman_test", "nonparametric", "【無母數】重複測量 Friedman 檢定 (+ Kendall's W)"),
        ("chi_square", "categorical", "【類別資料】卡方檢定與 Fisher 精確檢定 (Chi-square / Fisher)"),
        ("mcnemar_test", "categorical", "【類別資料】McNemar 配對二元類別檢定"),
        ("cochran_armitage", "categorical", "【類別資料】Cochran-Armitage 有序線性趨勢檢定"),
        ("correlation", "regression", "【相關與迴歸】雙變數相關分析 (Pearson / Spearman / Kendall)"),
        ("correlation_matrix", "regression", "【相關與迴歸】多變數相關係數矩陣 (Correlation Matrix)"),
        ("linear_regression", "regression", "【相關與迴歸】簡單／多元線性迴歸 (OLS + VIF)"),
        ("logistic_regression", "regression", "【相關與迴歸】二元邏輯斯迴歸 (Logistic OR + 森林圖)"),
        ("kaplan_meier", "survival", "【存活分析】Kaplan-Meier 存活曲線與 Log-rank 檢定"),
        ("cox_ph", "survival", "【存活分析】Cox 比例風險迴歸 (Hazard Ratio + 森林圖)"),
        ("roc_analysis", "diagnostic", "【診斷與一致性】ROC 曲線、AUC 與最佳切點診斷分析"),
        ("bland_altman", "diagnostic", "【診斷與一致性】Bland-Altman 量測一致性分析"),
        ("cohens_kappa", "diagnostic", "【診斷與一致性】Cohen's Kappa 評分者類別一致性"),
        ("icc_analysis", "diagnostic", "【診斷與一致性】ICC 組內相關係數 (量測信度與絕對一致)"),
        ("power_analysis", "study_design", "【研究設計】樣本數與統計檢定力估算 (Sample Size & Power)"),
        ("variable_cutpoint", "discretization", "【變數切分】連續變數分組與最佳切點工具 (Cutpoint)"),
    ]
    test_options = {k: label for k, _, label in test_catalog}

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div class="cb-panel-title"><span>檢定與變數設定</span><span class="cb-panel-kicker">STATS</span></div>',
                unsafe_allow_html=True,
            )

            chosen_domain = st.selectbox(
                "統計領域快速篩選（大分類）",
                options=list(domain_options.keys()),
                format_func=lambda k: domain_options[k],
                key="stat_domain_filter",
            )
            filtered_test_keys = [
                k for k, dom, _ in test_catalog if (chosen_domain == "all" or dom == chosen_domain)
            ]
            if st.session_state.get("selected_test_group") not in filtered_test_keys:
                st.session_state["selected_test_group"] = filtered_test_keys[0]

            selected_test_group = st.selectbox(
                "選擇統計檢定方法",
                options=filtered_test_keys,
                format_func=lambda k: test_options[k],
                key="selected_test_group",
            )

            if selected_test_group not in ("power_analysis", "variable_cutpoint"):
                na_strategy = st.selectbox(
                    "分析時剩餘缺失值處理",
                    options=list(na_strategy_short.keys()),
                    format_func=lambda k: na_strategy_short[k],
                    key="na_strategy",
                )
            else:
                na_strategy = "drop"

            try:
                if selected_test_group == "descriptive":
                    active_test_type = "descriptive"
                    active_test_short_name = "Descriptive Statistics"
                    if not numeric_cols:
                        analysis_notice = "目前資料沒有連續型數值欄位（Numeric），請至「1. 上傳資料」修正型態。"
                    else:
                        val_col = st.selectbox("數值變數 (Numeric)", options=numeric_cols, key="desc_val")
                        grp_opt = ["（不分組 / Overall）"] + categorical_cols
                        grp_choice = st.selectbox("分組變數（選填，Categorical）", options=grp_opt, key="desc_grp")
                        grp_col = None if grp_choice == "（不分組 / Overall）" else grp_choice
                        selected_cols = [val_col] + ([grp_col] if grp_col else [])
                        processed_df, na_info = handle_missing_values(typed_df, selected_cols, col_types, na_strategy)
                        stats_result = run_descriptive_stats(processed_df, val_col, grp_col)
                        plot_kwargs = {"value_col": val_col, "group_col": grp_col}
                        default_title = f"{val_col} by {grp_col}" if grp_col else f"Distribution of {val_col}"
                        default_xlabel = grp_col if grp_col else val_col
                        default_ylabel = val_col if grp_col else "Count / Density"

                elif selected_test_group == "ttest":
                    ttest_sub = st.radio(
                        "t 檢定子類型",
                        options=["ttest_one_sample", "ttest_independent", "ttest_paired"],
                        format_func=lambda k: {
                            "ttest_one_sample": "單一樣本 (One-sample)",
                            "ttest_independent": "獨立樣本 (Independent)",
                            "ttest_paired": "成對樣本 (Paired)",
                        }[k],
                        key="ttest_subtype",
                    )
                    active_test_type = ttest_sub

                    if ttest_sub == "ttest_one_sample":
                        active_test_short_name = "One-sample t-test"
                        if not numeric_cols:
                            analysis_notice = "需要至少 1 個連續型數值欄位（Numeric）。"
                        else:
                            val_col = st.selectbox("檢定變數 (Numeric)", options=numeric_cols, key="t1_val")
                            popmean = st.number_input("檢定基準值 (Test Value, μ₀)", value=0.0, step=1.0, format="%.4f", key="t1_mu")
                            processed_df, na_info = handle_missing_values(typed_df, [val_col], col_types, na_strategy)
                            stats_result = run_one_sample_ttest(processed_df, val_col, popmean=float(popmean))
                            plot_kwargs = {"value_col": val_col}
                            default_title = f"One-sample t-test: {val_col} vs {popmean:g}"
                            default_xlabel = ""
                            default_ylabel = val_col

                    elif ttest_sub == "ttest_independent":
                        active_test_short_name = "Independent t-test"
                        if not numeric_cols or not categorical_cols:
                            analysis_notice = "獨立樣本 t 檢定需要至少 1 個數值欄位與 1 個類別欄位。"
                        else:
                            val_col = st.selectbox("依變數 / 數值變數 (Numeric)", options=numeric_cols, key="ti_val")
                            grp_col = st.selectbox("分組變數 (Categorical)", options=categorical_cols, key="ti_grp")
                            avail_groups = list(dict.fromkeys(typed_df[grp_col].dropna().astype(str).tolist()))
                            chosen_groups: Optional[List[str]] = None
                            if len(avail_groups) > 2:
                                chosen_groups = st.multiselect(
                                    f"「{grp_col}」共 {len(avail_groups)} 組，請任選 2 組比較：",
                                    options=avail_groups,
                                    default=avail_groups[:2],
                                    max_selections=2,
                                    key="ti_two_groups",
                                )
                                if len(chosen_groups) != 2:
                                    analysis_notice = "請於左側選擇剛好 2 個分組以執行獨立樣本 t 檢定。"
                            elif len(avail_groups) < 2:
                                analysis_notice = f"分組欄位「{grp_col}」有效類別少於 2 組。"
                            else:
                                chosen_groups = avail_groups

                            if analysis_notice is None and chosen_groups is not None:
                                scoped_df = typed_df[typed_df[grp_col].isna() | typed_df[grp_col].isin(chosen_groups)]
                                processed_df, na_info = handle_missing_values(scoped_df, [val_col, grp_col], col_types, na_strategy)
                                stats_result = run_independent_ttest(processed_df, val_col, grp_col, selected_groups=chosen_groups)
                                plot_kwargs = {"value_col": val_col, "group_col": grp_col}
                                default_title = f"{val_col} by {grp_col}"
                                default_xlabel = grp_col
                                default_ylabel = val_col

                    else:
                        active_test_short_name = "Paired t-test"
                        if len(numeric_cols) < 2:
                            analysis_notice = "成對樣本 t 檢定需要至少 2 個連續型數值欄位（Numeric）。"
                        else:
                            col1 = st.selectbox("配對變數 1（如前測 Pre）", options=numeric_cols, index=0, key="tp_c1")
                            col2_opts = [c for c in numeric_cols if c != col1]
                            col2 = st.selectbox("配對變數 2（如後測 Post）", options=col2_opts, index=0, key="tp_c2")
                            processed_df, na_info = handle_missing_values(typed_df, [col1, col2], col_types, na_strategy)
                            stats_result = run_paired_ttest(processed_df, col1, col2)
                            plot_kwargs = {"paired_cols": [col1, col2]}
                            default_title = f"Paired Comparison: {col1} vs {col2}"
                            default_xlabel = "Condition"
                            default_ylabel = "Value"

                elif selected_test_group == "anova_one_way":
                    active_test_type = "anova_one_way"
                    active_test_short_name = "One-way ANOVA + Tukey"
                    if not numeric_cols or not categorical_cols:
                        analysis_notice = "單因子變異數分析需要至少 1 個數值欄位與 1 個類別欄位。"
                    else:
                        val_col = st.selectbox("依變數 / 數值變數 (Numeric)", options=numeric_cols, key="anova_val")
                        grp_col = st.selectbox("因子 / 分組變數 (Categorical)", options=categorical_cols, key="anova_grp")
                        processed_df, na_info = handle_missing_values(typed_df, [val_col, grp_col], col_types, na_strategy)
                        stats_result = run_one_way_anova(processed_df, val_col, grp_col)
                        plot_kwargs = {"value_col": val_col, "group_col": grp_col}
                        default_title = f"One-way ANOVA: {val_col} across {grp_col}"
                        default_xlabel = grp_col
                        default_ylabel = val_col

                elif selected_test_group == "anova_two_way":
                    active_test_type = "anova_two_way"
                    active_test_short_name = "Two-way ANOVA"
                    if not numeric_cols or len(categorical_cols) < 2:
                        analysis_notice = "二因子變異數分析需要至少 1 個數值欄位與 2 個類別欄位。"
                    else:
                        val_col = st.selectbox("依變數 / 數值變數 (Numeric)", options=numeric_cols, key="aov2_val")
                        fa = st.selectbox("因子 A（X 軸主因子, Categorical）", options=categorical_cols, index=0, key="aov2_fa")
                        fb_opts = [c for c in categorical_cols if c != fa]
                        fb = st.selectbox("因子 B（分層／交互作用因子, Categorical）", options=fb_opts, index=0, key="aov2_fb")
                        processed_df, na_info = handle_missing_values(typed_df, [val_col, fa, fb], col_types, na_strategy)
                        stats_result = run_two_way_anova(processed_df, val_col, fa, fb)
                        plot_kwargs = {"value_col": val_col, "group_col": fa}
                        default_title = f"Two-way ANOVA: {val_col} by {fa} × {fb}"
                        default_xlabel = fa
                        default_ylabel = val_col
                        default_legend_title = fb

                elif selected_test_group == "anova_rm":
                    active_test_type = "anova_rm"
                    active_test_short_name = "Repeated-Measures ANOVA"
                    if len(numeric_cols) < 2:
                        analysis_notice = "重複測量變異數分析需要至少 2 個重複量測數值欄位。"
                    else:
                        sbp_defs = [c for c in numeric_cols if "SBP" in c]
                        def_rm = sbp_defs if len(sbp_defs) >= 2 else numeric_cols[: min(3, len(numeric_cols))]
                        rm_cols = st.multiselect("選擇重複量測時間點／條件欄位（至少 2 欄）", options=numeric_cols, default=def_rm, key="rm_cols")
                        if len(rm_cols) < 2:
                            analysis_notice = "請至少勾選 2 個重複量測數值欄位。"
                        else:
                            processed_df, na_info = handle_missing_values(typed_df, rm_cols, col_types, na_strategy)
                            stats_result = run_repeated_measures_anova(processed_df, rm_cols)
                            plot_kwargs = {"paired_cols": rm_cols}
                            default_title = f"Repeated-Measures ANOVA ({' → '.join(rm_cols)})"
                            default_xlabel = "Timepoint / Condition"
                            default_ylabel = "Measurement"

                elif selected_test_group == "wilcoxon_one_sample":
                    active_test_type = "wilcoxon_one_sample"
                    active_test_short_name = "One-sample Wilcoxon"
                    if not numeric_cols:
                        analysis_notice = "需要至少 1 個連續型數值欄位（Numeric）。"
                    else:
                        val_col = st.selectbox("檢定變數 (Numeric)", options=numeric_cols, key="w1_val")
                        hyp_med = st.number_input("檢定基準中位數 (M₀)", value=0.0, step=1.0, format="%.4f", key="w1_m0")
                        processed_df, na_info = handle_missing_values(typed_df, [val_col], col_types, na_strategy)
                        stats_result = run_wilcoxon_one_sample(processed_df, val_col, hyp_median=float(hyp_med))
                        plot_kwargs = {"value_col": val_col}
                        default_title = f"One-sample Wilcoxon: {val_col} vs Median {hyp_med:g}"
                        default_xlabel = ""
                        default_ylabel = val_col

                elif selected_test_group == "mann_whitney":
                    active_test_type = "mann_whitney"
                    active_test_short_name = "Mann-Whitney U Test"
                    if not numeric_cols or not categorical_cols:
                        analysis_notice = "Mann-Whitney U 檢定需要至少 1 個數值欄位與 1 個類別欄位。"
                    else:
                        val_col = st.selectbox("數值變數 (Numeric)", options=numeric_cols, key="mw_val")
                        grp_col = st.selectbox("分組變數 (Categorical)", options=categorical_cols, key="mw_grp")
                        avail_groups = list(dict.fromkeys(typed_df[grp_col].dropna().astype(str).tolist()))
                        chosen_groups = None
                        if len(avail_groups) > 2:
                            chosen_groups = st.multiselect(
                                f"「{grp_col}」共 {len(avail_groups)} 組，請任選 2 組比較：",
                                options=avail_groups,
                                default=avail_groups[:2],
                                max_selections=2,
                                key="mw_two_groups",
                            )
                            if len(chosen_groups) != 2:
                                analysis_notice = "請選擇剛好 2 個分組以執行 Mann-Whitney U 檢定。"
                        elif len(avail_groups) < 2:
                            analysis_notice = f"分組欄位「{grp_col}」有效類別少於 2 組。"
                        else:
                            chosen_groups = avail_groups

                        if analysis_notice is None and chosen_groups is not None:
                            scoped_df = typed_df[typed_df[grp_col].isna() | typed_df[grp_col].isin(chosen_groups)]
                            processed_df, na_info = handle_missing_values(scoped_df, [val_col, grp_col], col_types, na_strategy)
                            stats_result = run_mann_whitney_test(processed_df, val_col, grp_col, selected_groups=chosen_groups)
                            plot_kwargs = {"value_col": val_col, "group_col": grp_col}
                            default_title = f"Mann-Whitney U: {val_col} by {grp_col}"
                            default_xlabel = grp_col
                            default_ylabel = val_col

                elif selected_test_group == "wilcoxon_paired":
                    active_test_type = "wilcoxon_paired"
                    active_test_short_name = "Paired Wilcoxon Test"
                    if len(numeric_cols) < 2:
                        analysis_notice = "成對樣本 Wilcoxon 檢定需要至少 2 個數值欄位。"
                    else:
                        col1 = st.selectbox("配對變數 1（如前測 Pre）", options=numeric_cols, index=0, key="wp_c1")
                        col2_opts = [c for c in numeric_cols if c != col1]
                        col2 = st.selectbox("配對變數 2（如後測 Post）", options=col2_opts, index=0, key="wp_c2")
                        processed_df, na_info = handle_missing_values(typed_df, [col1, col2], col_types, na_strategy)
                        stats_result = run_wilcoxon_paired_test(processed_df, col1, col2)
                        plot_kwargs = {"paired_cols": [col1, col2]}
                        default_title = f"Paired Wilcoxon: {col1} vs {col2}"
                        default_xlabel = "Condition"
                        default_ylabel = "Value"

                elif selected_test_group == "kruskal_wallis":
                    active_test_type = "kruskal_wallis"
                    active_test_short_name = "Kruskal-Wallis + Dunn"
                    if not numeric_cols or not categorical_cols:
                        analysis_notice = "Kruskal-Wallis 檢定需要至少 1 個數值欄位與 1 個類別欄位。"
                    else:
                        val_col = st.selectbox("依變數 / 數值變數 (Numeric)", options=numeric_cols, key="kw_val")
                        grp_col = st.selectbox("分組變數 (Categorical)", options=categorical_cols, key="kw_grp")
                        processed_df, na_info = handle_missing_values(typed_df, [val_col, grp_col], col_types, na_strategy)
                        stats_result = run_kruskal_wallis_test(processed_df, val_col, grp_col)
                        plot_kwargs = {"value_col": val_col, "group_col": grp_col}
                        default_title = f"Kruskal-Wallis: {val_col} across {grp_col}"
                        default_xlabel = grp_col
                        default_ylabel = val_col

                elif selected_test_group == "friedman_test":
                    active_test_type = "friedman_test"
                    active_test_short_name = "Friedman Test"
                    if len(numeric_cols) < 3:
                        analysis_notice = "Friedman 重複測量檢定需要至少 3 個數值欄位。"
                    else:
                        sbp_defs = [c for c in numeric_cols if "SBP" in c]
                        def_fr = sbp_defs if len(sbp_defs) >= 3 else numeric_cols[:3]
                        fr_cols = st.multiselect("選擇重複量測欄位（至少 3 欄）", options=numeric_cols, default=def_fr, key="fr_cols")
                        if len(fr_cols) < 3:
                            analysis_notice = "請至少勾選 3 個重複量測數值欄位。"
                        else:
                            processed_df, na_info = handle_missing_values(typed_df, fr_cols, col_types, na_strategy)
                            stats_result = run_friedman_test(processed_df, fr_cols)
                            plot_kwargs = {"paired_cols": fr_cols}
                            default_title = f"Friedman Test ({' → '.join(fr_cols)})"
                            default_xlabel = "Condition"
                            default_ylabel = "Value"

                elif selected_test_group == "chi_square":
                    active_test_type = "chi_square"
                    active_test_short_name = "Chi-square / Fisher's Exact"
                    if len(categorical_cols) < 2:
                        analysis_notice = "卡方檢定需要至少 2 個類別型欄位（Categorical）。"
                    else:
                        row_col = st.selectbox("列變數 (Row, Categorical)", options=categorical_cols, index=0, key="chi_row")
                        col_opts = [c for c in categorical_cols if c != row_col]
                        col_col = st.selectbox("欄變數 (Column, Categorical)", options=col_opts, index=0, key="chi_col")
                        processed_df, na_info = handle_missing_values(typed_df, [row_col, col_col], col_types, na_strategy)
                        stats_result = run_chi_square_test(processed_df, row_col, col_col)
                        plot_kwargs = {}
                        default_title = f"{row_col} vs {col_col}"
                        default_xlabel = row_col
                        default_ylabel = "Count"
                        default_legend_title = col_col

                elif selected_test_group == "mcnemar_test":
                    active_test_type = "mcnemar_test"
                    active_test_short_name = "McNemar's Paired Test"
                    bin_cats = [c for c in categorical_cols if typed_df[c].dropna().nunique() == 2]
                    if len(bin_cats) < 2:
                        analysis_notice = "McNemar 檢定需要至少 2 個二元類別欄位（例如前後測陰陽性或兩位評分者診斷）。"
                    else:
                        rater_defs = [c for c in bin_cats if "Rater" in c]
                        idx1 = bin_cats.index(rater_defs[0]) if len(rater_defs) >= 2 else 0
                        c1 = st.selectbox("配對二元欄位 1（如前測 / Rater 1）", options=bin_cats, index=idx1, key="mcn_c1")
                        c2_opts = [c for c in bin_cats if c != c1]
                        idx2 = c2_opts.index(rater_defs[1]) if (len(rater_defs) >= 2 and rater_defs[1] in c2_opts) else 0
                        c2 = st.selectbox("配對二元欄位 2（如後測 / Rater 2）", options=c2_opts, index=idx2, key="mcn_c2")
                        processed_df, na_info = handle_missing_values(typed_df, [c1, c2], col_types, na_strategy)
                        stats_result = run_mcnemar_test(processed_df, c1, c2)
                        plot_kwargs = {}
                        default_title = f"McNemar Paired Agreement: {c1} vs {c2}"
                        default_xlabel = c2
                        default_ylabel = c1

                elif selected_test_group == "cochran_armitage":
                    active_test_type = "cochran_armitage"
                    active_test_short_name = "Cochran-Armitage Trend"
                    ord_candidates = [c for c in categorical_cols if typed_df[c].dropna().nunique() >= 3]
                    bin_cats = [c for c in categorical_cols if typed_df[c].dropna().nunique() == 2]
                    if not ord_candidates or not bin_cats:
                        analysis_notice = "Cochran-Armitage 趨勢檢定需要 1 個至少 3 組的有序組別欄位，以及 1 個二元結果欄位。"
                    else:
                        grp_col = st.selectbox("有序分組欄位（≥ 3 組，如劑量組）", options=ord_candidates, key="ca_grp")
                        out_idx = bin_cats.index("Response") if "Response" in bin_cats else 0
                        out_col = st.selectbox("二元結果欄位", options=bin_cats, index=out_idx, key="ca_out")
                        avail_ord = list(dict.fromkeys(typed_df[grp_col].dropna().astype(str).tolist()))
                        user_order = st.multiselect("組別由低到高排列順序", options=avail_ord, default=avail_ord, key="ca_order")
                        out_vals = list(dict.fromkeys(typed_df[out_col].dropna().astype(str).tolist()))
                        ev_val = st.selectbox("哪一個類別代表「事件／陽性」？", options=out_vals, key="ca_ev")
                        if len(user_order) < 3:
                            analysis_notice = "請在順序中保留至少 3 個組別。"
                        else:
                            processed_df, na_info = handle_missing_values(typed_df, [grp_col, out_col], col_types, na_strategy)
                            stats_result = run_cochran_armitage_trend(processed_df, grp_col, out_col, group_order=user_order, event_value=ev_val)
                            plot_kwargs = {"group_col": grp_col}
                            default_title = f"Trend of {out_col} ({ev_val}) across {grp_col}"
                            default_xlabel = grp_col
                            default_ylabel = f"{ev_val} Rate (%)"

                elif selected_test_group == "correlation":
                    active_test_type = "correlation"
                    if len(numeric_cols) < 2:
                        active_test_short_name = "Correlation"
                        analysis_notice = "相關分析需要至少 2 個連續型數值欄位（Numeric）。"
                    else:
                        x_col = st.selectbox("變數 X (Numeric)", options=numeric_cols, index=0, key="corr_x")
                        y_opts = [c for c in numeric_cols if c != x_col]
                        y_col = st.selectbox("變數 Y (Numeric)", options=y_opts, index=0, key="corr_y")
                        corr_labels = {
                            "pearson": "Pearson 積差相關 (r)",
                            "spearman": "Spearman 等級相關 (ρ)",
                            "kendall": "Kendall 等級相關 (τ_b)",
                        }
                        corr_method = st.selectbox(
                            "相關係數方法",
                            options=["pearson", "spearman", "kendall"],
                            format_func=lambda m: corr_labels[m],
                            key="corr_method",
                        )
                        short_map = {"pearson": "Pearson Correlation", "spearman": "Spearman Correlation", "kendall": "Kendall's Tau"}
                        active_test_short_name = short_map[corr_method]
                        processed_df, na_info = handle_missing_values(typed_df, [x_col, y_col], col_types, na_strategy)
                        stats_result = run_correlation(processed_df, x_col, y_col, method=corr_method)
                        plot_kwargs = {"x_col": x_col, "y_col": y_col}
                        default_title = f"{active_test_short_name}: {x_col} vs {y_col}"
                        default_xlabel = x_col
                        default_ylabel = y_col

                elif selected_test_group == "correlation_matrix":
                    active_test_type = "correlation_matrix"
                    active_test_short_name = "Correlation Matrix"
                    if len(numeric_cols) < 2:
                        analysis_notice = "相關係數矩陣需要至少 2 個數值欄位。"
                    else:
                        cm_cols = st.multiselect(
                            "選擇納入相關矩陣的數值變數（2 欄以上）",
                            options=numeric_cols,
                            default=numeric_cols[: min(5, len(numeric_cols))],
                            key="cmat_cols",
                        )
                        cm_method = st.selectbox(
                            "相關係數方法",
                            options=["pearson", "spearman", "kendall"],
                            format_func=lambda m: {"pearson": "Pearson (r)", "spearman": "Spearman (ρ)", "kendall": "Kendall (τ)"}[m],
                            key="cmat_method",
                        )
                        if len(cm_cols) < 2:
                            analysis_notice = "請至少選擇 2 個數值欄位。"
                        else:
                            processed_df, na_info = handle_missing_values(typed_df, cm_cols, col_types, na_strategy)
                            stats_result = run_correlation_matrix(processed_df, cm_cols, method=cm_method)
                            plot_kwargs = {}
                            default_title = f"Correlation Matrix ({cm_method.capitalize()})"

                elif selected_test_group == "linear_regression":
                    active_test_type = "linear_regression"
                    active_test_short_name = "OLS Linear Regression"
                    if not numeric_cols or len(all_cols) < 2:
                        analysis_notice = "線性迴歸需要至少 1 個連續數值依變數 Y 與 1 個預測變數 X。"
                    else:
                        y_idx = numeric_cols.index("SBP_Post") if "SBP_Post" in numeric_cols else 0
                        y_col = st.selectbox("依變數 Y (連續數值 Numeric)", options=numeric_cols, index=y_idx, key="ols_y")
                        x_pool = [c for c in all_cols if c != y_col and "ID" not in c.upper()]
                        def_xs = [c for c in ("Treatment", "BMI", "SBP_Pre") if c in x_pool] or x_pool[: min(2, len(x_pool))]
                        x_cols = st.multiselect("預測變數 X（可多選數值與類別變數）", options=x_pool, default=def_xs, key="ols_x")
                        if not x_cols:
                            analysis_notice = "請至少選擇 1 個預測變數 X。"
                        else:
                            processed_df, na_info = handle_missing_values(typed_df, [y_col] + x_cols, col_types, na_strategy)
                            stats_result = run_linear_regression(processed_df, y_col, x_cols, col_types)
                            plot_kwargs = {"value_col": y_col}
                            default_title = f"Linear Regression Forest Plot for {y_col}"
                            default_xlabel = "Regression Coefficient β (95% CI)"

                elif selected_test_group == "logistic_regression":
                    active_test_type = "logistic_regression"
                    active_test_short_name = "Logistic Regression (OR)"
                    if not binary_cols:
                        analysis_notice = "二元邏輯斯迴歸需要至少 1 個二元結果欄位（例如 Response 或陰性／陽性）。"
                    else:
                        y_idx = binary_cols.index("Response") if "Response" in binary_cols else 0
                        y_col = st.selectbox("二元結果變數 Y", options=binary_cols, index=y_idx, key="logit_y")
                        y_vals = list(dict.fromkeys(typed_df[y_col].dropna().astype(str).tolist()))
                        ev_idx = y_vals.index("Responder") if "Responder" in y_vals else 0
                        ev_val = st.selectbox("事件定義（Y = 1）", options=y_vals, index=ev_idx, key="logit_ev")
                        x_pool = [c for c in all_cols if c != y_col and "ID" not in c.upper()]
                        def_xs = [c for c in ("Treatment", "BMI", "CRP_mgL") if c in x_pool] or x_pool[: min(2, len(x_pool))]
                        x_cols = st.multiselect("預測變數 X（可多選數值與類別變數）", options=x_pool, default=def_xs, key="logit_x")
                        if not x_cols:
                            analysis_notice = "請至少選擇 1 個預測變數 X。"
                        else:
                            processed_df, na_info = handle_missing_values(typed_df, [y_col] + x_cols, col_types, na_strategy)
                            stats_result = run_logistic_regression(processed_df, y_col, x_cols, col_types, event_value=ev_val)
                            plot_kwargs = {}
                            default_title = f"Multivariable Logistic Regression Odds Ratios ({y_col} = {ev_val})"
                            default_xlabel = "Odds Ratio (95% CI, log scale)"

                elif selected_test_group == "kaplan_meier":
                    active_test_type = "kaplan_meier"
                    active_test_short_name = "Kaplan-Meier + Log-rank"
                    if not numeric_cols or not binary_cols:
                        analysis_notice = "存活分析需要 1 個數值時間欄位（Time ≥ 0）與 1 個二元事件狀態欄位（Event / Censored）。"
                    else:
                        t_idx = numeric_cols.index("FollowUp_Months") if "FollowUp_Months" in numeric_cols else 0
                        t_col = st.selectbox("追蹤／存活時間欄位 (Time ≥ 0)", options=numeric_cols, index=t_idx, key="km_time")
                        e_pool = [c for c in all_cols if c != t_col and 1 <= typed_df[c].dropna().nunique() <= 3]
                        e_idx = e_pool.index("Event_Relapse") if "Event_Relapse" in e_pool else 0
                        e_col = st.selectbox("事件狀態欄位 (Event / Status)", options=e_pool, index=e_idx, key="km_event")
                        e_vals = list(dict.fromkeys(typed_df[e_col].dropna().astype(str).tolist()))
                        pref_ev = next((v for v in e_vals if v.lower() in ("1", "1.0", "event", "dead", "yes", "true", "relapse", "positive")), e_vals[0])
                        ev_val = st.selectbox("哪一個值代表「事件發生 (Event = 1)」？", options=e_vals, index=e_vals.index(pref_ev), key="km_ev_val")
                        g_opts = ["（不分組 / Overall）"] + [c for c in categorical_cols if c != e_col]
                        g_def = g_opts.index("Treatment") if "Treatment" in g_opts else (1 if len(g_opts) > 1 else 0)
                        g_choice = st.selectbox("比較分組欄位（Log-rank 檢定，選填）", options=g_opts, index=g_def, key="km_grp")
                        grp_col = None if g_choice == "（不分組 / Overall）" else g_choice
                        use_cols = [t_col, e_col] + ([grp_col] if grp_col else [])
                        processed_df, na_info = handle_missing_values(typed_df, use_cols, col_types, na_strategy)
                        stats_result = run_kaplan_meier(processed_df, t_col, e_col, event_value=ev_val, group_col=grp_col)
                        plot_kwargs = {"group_col": grp_col}
                        default_title = f"Kaplan-Meier Survival Curve by {grp_col}" if grp_col else "Kaplan-Meier Survival Curve"
                        default_xlabel = t_col
                        default_ylabel = "Survival Probability S(t)"

                elif selected_test_group == "cox_ph":
                    active_test_type = "cox_ph"
                    active_test_short_name = "Cox PH Regression (HR)"
                    if not numeric_cols:
                        analysis_notice = "Cox 比例風險迴歸需要追蹤時間欄位、事件狀態欄位與至少 1 個預測變數。"
                    else:
                        t_idx = numeric_cols.index("FollowUp_Months") if "FollowUp_Months" in numeric_cols else 0
                        t_col = st.selectbox("追蹤／存活時間欄位 (Time ≥ 0)", options=numeric_cols, index=t_idx, key="cox_time")
                        e_pool = [c for c in all_cols if c != t_col and 2 <= typed_df[c].dropna().nunique() <= 3]
                        if not e_pool:
                            analysis_notice = "找不到適合的二元事件狀態欄位。"
                        else:
                            e_idx = e_pool.index("Event_Relapse") if "Event_Relapse" in e_pool else 0
                            e_col = st.selectbox("事件狀態欄位 (Status)", options=e_pool, index=e_idx, key="cox_event")
                            e_vals = list(dict.fromkeys(typed_df[e_col].dropna().astype(str).tolist()))
                            pref_ev = next((v for v in e_vals if v.lower() in ("1", "1.0", "event", "dead", "yes", "true", "relapse")), e_vals[0])
                            ev_val = st.selectbox("事件發生值 (Event = 1)", options=e_vals, index=e_vals.index(pref_ev), key="cox_ev_val")
                            x_pool = [c for c in all_cols if c not in (t_col, e_col) and "ID" not in c.upper()]
                            def_xs = [c for c in ("Treatment", "BMI", "CRP_mgL") if c in x_pool] or x_pool[: min(2, len(x_pool))]
                            x_cols = st.multiselect("共變數 / 風險因子 X（可多選）", options=x_pool, default=def_xs, key="cox_x")
                            if not x_cols:
                                analysis_notice = "請至少選擇 1 個共變數 X。"
                            else:
                                processed_df, na_info = handle_missing_values(typed_df, [t_col, e_col] + x_cols, col_types, na_strategy)
                                stats_result = run_cox_regression(processed_df, t_col, e_col, ev_val, x_cols, col_types)
                                plot_kwargs = {}
                                default_title = "Cox Proportional Hazards Forest Plot (HR & 95% CI)"
                                default_xlabel = "Hazard Ratio (HR, log scale)"

                elif selected_test_group == "roc_analysis":
                    active_test_type = "roc_analysis"
                    active_test_short_name = "ROC Curve & Optimal Cutoff"
                    if not numeric_cols or not binary_cols:
                        analysis_notice = "ROC 診斷分析需要 1 個二元黃金標準欄位與 1 個連續檢驗指標欄位。"
                    else:
                        out_idx = binary_cols.index("Response") if "Response" in binary_cols else 0
                        out_col = st.selectbox("黃金標準二元結果欄位", options=binary_cols, index=out_idx, key="roc_out")
                        out_vals = list(dict.fromkeys(typed_df[out_col].dropna().astype(str).tolist()))
                        pos_idx = out_vals.index("Responder") if "Responder" in out_vals else 0
                        pos_val = st.selectbox("陽性組別定義 (Positive)", options=out_vals, index=pos_idx, key="roc_pos")
                        mk_idx = numeric_cols.index("SBP_Post") if "SBP_Post" in numeric_cols else 0
                        mk_col = st.selectbox("連續檢驗／生物標記變數 (Numeric)", options=numeric_cols, index=mk_idx, key="roc_mk")
                        roc_dir = st.selectbox(
                            "判讀方向",
                            options=["auto", "higher", "lower"],
                            format_func=lambda d: {"auto": "自動偵測最佳方向 (AUC ≥ 0.5)", "higher": "數值越大越偏陽性 (≥)", "lower": "數值越小越偏陽性 (≤)"}[d],
                            key="roc_dir",
                        )
                        processed_df, na_info = handle_missing_values(typed_df, [out_col, mk_col], col_types, na_strategy)
                        stats_result = run_roc_analysis(processed_df, out_col, mk_col, positive_label=pos_val, direction=roc_dir)
                        plot_kwargs = {"value_col": mk_col, "group_col": out_col}
                        default_title = f"ROC Curve: {mk_col} predicting {out_col} ({pos_val})"
                        default_xlabel = "1 − Specificity (False Positive Rate)"
                        default_ylabel = "Sensitivity (True Positive Rate)"

                elif selected_test_group == "bland_altman":
                    active_test_type = "bland_altman"
                    active_test_short_name = "Bland-Altman Agreement"
                    if len(numeric_cols) < 2:
                        analysis_notice = "Bland-Altman 量測一致性分析需要至少 2 個連續數值量測欄位。"
                    else:
                        i1 = numeric_cols.index("SBP_Post") if "SBP_Post" in numeric_cols else 0
                        m1 = st.selectbox("量測方法 A (Numeric)", options=numeric_cols, index=i1, key="ba_m1")
                        m2_opts = [c for c in numeric_cols if c != m1]
                        i2 = m2_opts.index("SBP_FollowUp") if "SBP_FollowUp" in m2_opts else 0
                        m2 = st.selectbox("量測方法 B (Numeric)", options=m2_opts, index=i2, key="ba_m2")
                        processed_df, na_info = handle_missing_values(typed_df, [m1, m2], col_types, na_strategy)
                        stats_result = run_bland_altman(processed_df, m1, m2)
                        plot_kwargs = {"paired_cols": [m1, m2]}
                        default_title = f"Bland-Altman Plot: {m1} vs {m2}"
                        default_xlabel = f"Mean of {m1} and {m2}"
                        default_ylabel = f"Difference ({m1} − {m2})"

                elif selected_test_group == "cohens_kappa":
                    active_test_type = "cohens_kappa"
                    active_test_short_name = "Cohen's Kappa Agreement"
                    if len(categorical_cols) < 2:
                        analysis_notice = "Cohen's Kappa 需要至少 2 個類別評分欄位。"
                    else:
                        r_defs = [c for c in categorical_cols if "Rater" in c]
                        i1 = categorical_cols.index(r_defs[0]) if len(r_defs) >= 2 else 0
                        r1 = st.selectbox("評分者 1 (Rater 1, Categorical)", options=categorical_cols, index=i1, key="kap_r1")
                        r2_opts = [c for c in categorical_cols if c != r1]
                        i2 = r2_opts.index(r_defs[1]) if (len(r_defs) >= 2 and r_defs[1] in r2_opts) else 0
                        r2 = st.selectbox("評分者 2 (Rater 2, Categorical)", options=r2_opts, index=i2, key="kap_r2")
                        processed_df, na_info = handle_missing_values(typed_df, [r1, r2], col_types, na_strategy)
                        stats_result = run_cohens_kappa(processed_df, r1, r2)
                        plot_kwargs = {}
                        default_title = f"Inter-rater Agreement: {r1} vs {r2}"
                        default_xlabel = r2
                        default_ylabel = r1

                elif selected_test_group == "icc_analysis":
                    active_test_type = "icc_analysis"
                    active_test_short_name = "Intraclass Correlation (ICC)"
                    if len(numeric_cols) < 2:
                        analysis_notice = "ICC 分析需要至少 2 個數值量測／評分欄位。"
                    else:
                        sbp_defs = [c for c in ("SBP_Post", "SBP_FollowUp") if c in numeric_cols]
                        def_icc = sbp_defs if len(sbp_defs) >= 2 else numeric_cols[:2]
                        icc_cols = st.multiselect("選擇重複量測／評分者數值欄位（至少 2 欄）", options=numeric_cols, default=def_icc, key="icc_cols")
                        if len(icc_cols) < 2:
                            analysis_notice = "請至少勾選 2 個數值欄位。"
                        else:
                            processed_df, na_info = handle_missing_values(typed_df, icc_cols, col_types, na_strategy)
                            stats_result = run_icc_analysis(processed_df, icc_cols)
                            plot_kwargs = {"paired_cols": icc_cols}
                            default_title = f"ICC Reliability Forest Plot ({', '.join(icc_cols)})"
                            default_xlabel = "Intraclass Correlation Coefficient (95% CI)"

                elif selected_test_group == "power_analysis":
                    active_test_type = "power_analysis"
                    active_test_short_name = "Sample Size & Power"
                    design_labels = {
                        "two_sample_t": "雙組獨立平均值比較 (Two-sample t-test)",
                        "paired_t": "成對平均值比較 (Paired t-test)",
                        "one_way_anova": "多組單因子變異數分析 (One-way ANOVA)",
                        "two_proportions": "雙組比例／發生率比較 (Two Proportions)",
                        "survival_logrank": "存活分析 Log-rank 檢定 (Schoenfeld HR)",
                    }
                    pwr_design = st.selectbox("研究設計模型", options=list(design_labels.keys()), format_func=lambda k: design_labels[k], key="pwr_design")
                    pwr_alpha = st.select_slider("顯著水準 α", options=[0.001, 0.01, 0.025, 0.05, 0.10], value=0.05, key="pwr_alpha")
                    pwr_target = st.slider("目標檢定力 Power (1 − β)", 0.60, 0.99, 0.80, 0.01, key="pwr_target")
                    pwr_dropout = st.slider("預期受試者流失率 Dropout (%)", 0, 40, 10, 5, key="pwr_drop") / 100.0

                    es_val = 0.50
                    k_grps = 3
                    p1_v, p2_v = (0.25, 0.55)
                    hr_v, ev_rate_v = (0.60, 0.70)
                    alloc_ratio = 1.0

                    if pwr_design in ("two_sample_t", "paired_t"):
                        es_val = st.slider("預期標準化效果量 (Cohen's d)", 0.10, 2.00, 0.60, 0.05, key="pwr_d")
                        if pwr_design == "two_sample_t":
                            alloc_ratio = st.number_input("組別樣本數配置比 (n₂ / n₁)", min_value=0.25, max_value=5.0, value=1.0, step=0.25, key="pwr_ratio")
                    elif pwr_design == "one_way_anova":
                        k_grps = int(st.number_input("組別數 k", min_value=3, max_value=10, value=3, step=1, key="pwr_k"))
                        es_val = st.slider("預期效果量 Cohen's f (0.10 小 / 0.25 中 / 0.40 大)", 0.08, 1.20, 0.30, 0.02, key="pwr_f")
                    elif pwr_design == "two_proportions":
                        p1_v = st.slider("控制組預期事件比例 p₁", 0.02, 0.95, 0.25, 0.01, key="pwr_p1")
                        p2_v = st.slider("實驗組預期事件比例 p₂", 0.02, 0.98, 0.55, 0.01, key="pwr_p2")
                        alloc_ratio = st.number_input("組別配置比 (n₂ / n₁)", min_value=0.25, max_value=5.0, value=1.0, step=0.25, key="pwr_pratio")
                    else:
                        hr_v = st.slider("預期風險比 Hazard Ratio (HR)", 0.15, 2.50, 0.55, 0.05, key="pwr_hr")
                        ev_rate_v = st.slider("追蹤期間預期總事件發生率", 0.10, 1.00, 0.70, 0.05, key="pwr_evr")

                    processed_df = typed_df
                    na_info = {"included_n": len(typed_df), "dropped_n": 0, "rows_with_na": 0, "strategy": "drop"}
                    stats_result = run_study_design_power(
                        design=pwr_design,
                        effect_size=float(es_val),
                        alpha=float(pwr_alpha),
                        target_power=float(pwr_target),
                        two_sided=True,
                        ratio=float(alloc_ratio),
                        dropout_rate=float(pwr_dropout),
                        k_groups=k_grps,
                        p1=float(p1_v),
                        p2=float(p2_v),
                        hr=float(hr_v),
                        event_rate=float(ev_rate_v),
                    )
                    plot_kwargs = {}
                    default_title = f"Statistical Power Curve ({design_labels[pwr_design].split(' (')[0]})"
                    default_xlabel = "Sample Size per Group (n₁)"
                    default_ylabel = "Statistical Power (1 − β)"

                elif selected_test_group == "variable_cutpoint":
                    active_test_type = "variable_cutpoint"
                    active_test_short_name = "Variable Discretization"
                    if not numeric_cols:
                        analysis_notice = "變數切分工具需要至少 1 個連續數值欄位（Numeric）。"
                    else:
                        v_idx = numeric_cols.index("BMI") if "BMI" in numeric_cols else 0
                        val_col = st.selectbox("要切分的連續數值欄位", options=numeric_cols, index=v_idx, key="cut_val")
                        cut_methods = {
                            "quantile": "等分位數切分 (Median / Tertiles / Quartiles)",
                            "custom": "自訂臨床閾值切分 (Custom Cutoffs，如 BMI 18.5, 24, 27)",
                            "roc_youden": "ROC Youden's J 最佳結果導向切點 (Optimal Cutoff)",
                            "equal_width": "等寬數值區間切分 (Equal-Width Bins)",
                        }
                        cut_method = st.selectbox("切分方法", options=list(cut_methods.keys()), format_func=lambda k: cut_methods[k], key="cut_method")
                        n_bins = 4
                        custom_cuts: Optional[List[float]] = None
                        out_col_cut: Optional[str] = None
                        pos_lbl_cut: Optional[str] = None

                        if cut_method in ("quantile", "equal_width"):
                            n_bins = int(st.slider("切分組數", 2, 6, 3, 1, key="cut_nbins"))
                        elif cut_method == "custom":
                            med_guess = float(pd.to_numeric(typed_df[val_col], errors="coerce").median())
                            def_txt = "24, 27" if "BMI" in val_col.upper() else f"{med_guess:.2f}"
                            raw_cuts = st.text_input("輸入切點數值（以逗號分隔）", value=def_txt, key=f"cut_raw_{val_col}")
                            custom_cuts = [float(x.strip()) for x in raw_cuts.split(",") if x.strip()]

                        out_opts = ["（不搭配結果欄位）"] + binary_cols
                        if cut_method == "roc_youden":
                            if not binary_cols:
                                analysis_notice = "ROC 最佳切點切分需要資料中包含至少 1 個二元結果欄位。"
                            else:
                                o_idx = binary_cols.index("Response") if "Response" in binary_cols else 0
                                out_col_cut = st.selectbox("搭配二元結果欄位", options=binary_cols, index=o_idx, key="cut_out_req")
                                ovals = list(dict.fromkeys(typed_df[out_col_cut].dropna().astype(str).tolist()))
                                pos_lbl_cut = st.selectbox("陽性／事件定義", options=ovals, key="cut_pos_req")
                        else:
                            o_choice = st.selectbox("搭配檢驗關聯之二元結果（選填）", options=out_opts, key="cut_out_opt")
                            if o_choice != "（不搭配結果欄位）":
                                out_col_cut = o_choice
                                ovals = list(dict.fromkeys(typed_df[out_col_cut].dropna().astype(str).tolist()))
                                pos_lbl_cut = ovals[0]

                        if analysis_notice is None:
                            processed_df = typed_df
                            valid_cnt = int(pd.to_numeric(typed_df[val_col], errors="coerce").notna().sum())
                            na_info = {"included_n": valid_cnt, "dropped_n": len(typed_df) - valid_cnt, "rows_with_na": len(typed_df) - valid_cnt, "strategy": "drop"}
                            stats_result = run_variable_discretization(
                                typed_df,
                                value_col=val_col,
                                method=cut_method,
                                n_bins=n_bins,
                                custom_cutoffs=custom_cuts,
                                outcome_col=out_col_cut,
                                positive_label=pos_lbl_cut,
                            )
                            processed_df = stats_result["filtered_df"]
                            plot_kwargs = {"value_col": val_col, "group_col": stats_result["new_col_name"]}
                            default_title = f"Discretization of {val_col} ({stats_result['method_desc']})"
                            default_xlabel = val_col
                            default_ylabel = "Count"

            except Exception as exc:
                analysis_error = str(exc)

    excluded_val = int(na_info["dropped_n"]) if na_info else 0
    included_val = int(na_info["included_n"]) if na_info else len(working_df)
    na_note = (
        f"填補 {na_info['rows_with_na']} 列 ({na_strategy_short[na_strategy].split()[0]})"
        if (na_info and na_info["strategy"] != "drop")
        else "成對刪除 Drop NA"
    )
    with kpi_slot:
        render_kpi_cards(
            total_rows=len(working_df),
            included_n=included_val,
            excluded_na=excluded_val,
            test_label=active_test_short_name or "待選擇",
            na_strategy_note=na_note,
        )

    with right_col:
        with st.container(border=True):
            st.markdown(
                '<div class="cb-panel-title"><span>統計檢定結果表</span><span class="cb-panel-kicker">REPORT</span></div>',
                unsafe_allow_html=True,
            )

            if analysis_error:
                st.error(f"統計分析執行錯誤：{analysis_error}")
            elif analysis_notice:
                st.info(analysis_notice)
            elif stats_result is not None and processed_df is not None:
                is_sig, sig_headline, sig_detail = _extract_significance_banner(active_test_type, stats_result)
                render_significance_badge(is_sig, sig_headline, sig_detail)

                # Surface any data errors or statistical assumption notices
                audit = audit_dataset(working_df, col_types)
                sel_cols = [str(v) for k, v in plot_kwargs.items() if k != "paired_cols" and v]
                if plot_kwargs.get("paired_cols"):
                    sel_cols.extend([str(c) for c in plot_kwargs["paired_cols"]])
                rel_issues = [
                    iss for iss in audit["issues"]
                    if iss["等級"] in ("錯誤", "警告") and (iss["欄位"] in sel_cols or iss["欄位"] == "全表")
                ]
                if rel_issues:
                    lines = [f"- **[{i['等級']}] {i['欄位']}｜{i['問題類型']}**：{i['說明與位置']}" for i in rel_issues[:4]]
                    st.warning("偵測到所選欄位含數據或格式問題（建議先至「2. 資料健檢」處理）：\n" + "\n".join(lines))

                assumption_notes = audit_analysis_assumptions(
                    test_type=active_test_type,
                    processed_df=processed_df,
                    na_info=na_info or {},
                    stats_result=stats_result,
                    **plot_kwargs,
                )
                if assumption_notes:
                    st.info("統計前置假設檢核：\n" + "\n".join(f"- **[{n['level']}]** {n['message']}" for n in assumption_notes))

                tables = _collect_result_tables(active_test_type, stats_result)
                for t in tables:
                    render_glass_stat_table(t["df"], title=t["caption"], show_index=t["show_index"])

                if active_test_type == "chi_square":
                    st.info(stats_result["assumption_note"])

                if active_test_type == "variable_cutpoint":
                    c_in, c_btn = st.columns([0.58, 0.42], gap="medium")
                    with c_in:
                        new_cat_col = st.text_input("新切分類別欄位名稱", value=stats_result["new_col_name"], key="cut_save_colname")
                    with c_btn:
                        st.write("")
                        if st.button("➕ 將切分欄位寫入工作資料集", type="primary", width="stretch", key="btn_save_cutpoint_col"):
                            target_name = new_cat_col.strip() or stats_result["new_col_name"]
                            updated_df = working_df.copy()
                            updated_df[target_name] = stats_result["binned_series"]
                            dataset_key = st.session_state.get("active_dataset_key", "")
                            _set_working_df(
                                updated_df,
                                dataset_key,
                                [f"變數切分：新增欄位「{target_name}」（{stats_result['method_desc']}）"],
                            )
                            st.session_state["col_types"][target_name] = COLUMN_TYPE_CATEGORICAL
                            st.success(f"已將新類別欄位「{target_name}」寫入工作資料集！可立即用於卡方、ANOVA、存活或迴歸分析。")
                            st.rerun()

                st.markdown(
                    '<div class="cb-footnote">顯著性星號：<code>*</code> p &lt; 0.05，<code>**</code> p &lt; 0.01，<code>***</code> p &lt; 0.001，<code>ns</code> 未達顯著。SD / SEM 採用無偏估計 <code>ddof=1</code>。</div>',
                    unsafe_allow_html=True,
                )

                # Persist active analysis so Module 5 (圖表工作室) renders immediately
                st.session_state["last_analysis"] = {
                    "active_test_type": active_test_type,
                    "active_test_short_name": active_test_short_name,
                    "processed_df": processed_df,
                    "na_info": na_info,
                    "stats_result": stats_result,
                    "plot_kwargs": plot_kwargs,
                    "default_title": default_title,
                    "default_xlabel": default_xlabel,
                    "default_ylabel": default_ylabel,
                    "default_legend_title": default_legend_title,
                    "tables": tables,
                    "is_sig": is_sig,
                    "sig_headline": sig_headline,
                    "dataset_name": display_name,
                    "included_n": included_val,
                }

                st.write("")
                a1, a2, a3 = st.columns(3, gap="medium")
                with a1:
                    if st.button("儲存至 7. 結果簿", width="stretch", key="stats_save_notebook"):
                        entry = create_notebook_entry(
                            title=default_title or active_test_short_name,
                            test_type=active_test_short_name,
                            dataset_name=display_name,
                            included_n=included_val,
                            sig_headline=sig_headline,
                            is_significant=is_sig,
                            tables=tables,
                        )
                        nb = list(st.session_state.get("results_notebook", []))
                        nb.insert(0, entry)
                        st.session_state["results_notebook"] = nb
                        st.success("已將本次統計表收入「7. 結果簿」！")
                with a2:
                    export_df = tables[-1]["df"]
                    st.download_button(
                        "匯出統計表 (CSV)",
                        data=export_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"ClarityBio_{active_test_type}_stats.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                with a3:
                    if st.button("前往 5. 圖表工作室 →", type="primary", width="stretch", key="stats_go_plot"):
                        st.session_state["page"] = "plot"
                        st.rerun()

    _render_next_step_footer("stats")


# =============================================================================
# MODULE 5: 圖表工作室（Publication-Ready Seaborn Fine-Tuning Studio）
# =============================================================================
def _ensure_default_analysis(working_df: pd.DataFrame, display_name: str) -> Optional[Dict[str, Any]]:
    """If user opens Module 5 directly before visiting Module 4, initialize a clean default analysis."""
    existing = st.session_state.get("last_analysis")
    if existing is not None:
        return existing

    col_types = st.session_state["col_types"]
    typed_df = apply_column_types(working_df, col_types)
    num_cols = [c for c in typed_df.columns if col_types.get(c) == COLUMN_TYPE_NUMERIC]
    cat_cols = [c for c in typed_df.columns if col_types.get(c) == COLUMN_TYPE_CATEGORICAL]
    if not num_cols:
        return None

    val_col = num_cols[0]
    grp_col = cat_cols[0] if cat_cols else None
    cols = [val_col] + ([grp_col] if grp_col else [])
    proc_df, na_info = handle_missing_values(typed_df, cols, col_types, "drop")
    res = run_descriptive_stats(proc_df, val_col, grp_col)
    is_sig, sig_headline, _ = _extract_significance_banner("descriptive", res)
    tables = _collect_result_tables("descriptive", res)
    ctx = {
        "active_test_type": "descriptive",
        "active_test_short_name": "Descriptive Statistics",
        "processed_df": proc_df,
        "na_info": na_info,
        "stats_result": res,
        "plot_kwargs": {"value_col": val_col, "group_col": grp_col},
        "default_title": f"{val_col} by {grp_col}" if grp_col else f"Distribution of {val_col}",
        "default_xlabel": grp_col if grp_col else val_col,
        "default_ylabel": val_col if grp_col else "Count / Density",
        "default_legend_title": "",
        "tables": tables,
        "is_sig": is_sig,
        "sig_headline": sig_headline,
        "dataset_name": display_name,
        "included_n": int(na_info["included_n"]),
    }
    st.session_state["last_analysis"] = ctx
    return ctx


def _render_module_plot(
    working_df: Optional[pd.DataFrame],
    display_name: str,
) -> None:
    _render_module_nav_header(
        "plot",
        "5. 圖表工作室",
        "Seaborn 可投稿等級微調面板：獨立調整字型、字級、座標軸上下限、刻度間隔、調色盤與 300–600 DPI，於純白紙張畫框即時預覽並匯出 PNG / SVG。",
    )
    if not _require_dataset_guard(working_df, "5. 圖表工作室"):
        return

    assert working_df is not None
    ctx = _ensure_default_analysis(working_df, display_name)
    if ctx is None:
        st.info("請先至「4. 統計分析」選擇統計檢定與變數，再進入「5. 圖表工作室」進行繪圖微調。")
        return

    active_test_type: str = ctx["active_test_type"]
    processed_df: pd.DataFrame = ctx["processed_df"]
    stats_result: Dict[str, Any] = ctx["stats_result"]
    plot_kwargs: Dict[str, Any] = ctx["plot_kwargs"]
    default_title: str = ctx["default_title"]
    default_xlabel: str = ctx["default_xlabel"]
    default_ylabel: str = ctx["default_ylabel"]
    default_legend_title: str = ctx["default_legend_title"]

    has_group = bool(plot_kwargs.get("group_col"))
    avail_charts = get_available_chart_types(active_test_type, has_group=has_group)

    left_col, right_col = st.columns([0.38, 0.62], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="cb-panel-title"><span>03 圖表微調面板</span><span class="cb-panel-kicker">{ctx["active_test_short_name"]}</span></div>',
                unsafe_allow_html=True,
            )

            with st.expander("圖表類型與誤差線", expanded=True):
                chart_type = st.selectbox(
                    "圖表類型（依檢定自動對應，支援森林圖／階梯圖／小提琴圖等）",
                    options=avail_charts,
                    format_func=format_chart_type_label,
                    key=f"chart_type_{active_test_type}_{has_group}",
                )
                error_bar = "SD"
                if chart_type in (
                    "Bar + Error Bar",
                    "Paired Dot-Line Plot",
                    "Point + Error Bar Plot",
                    "Group Mean Step Plot",
                    "Interaction Plot",
                ):
                    error_bar = st.radio(
                        "誤差線類型 (Error Bar)",
                        options=["SD", "SEM", "95% CI"],
                        horizontal=True,
                        key="plot_error_bar",
                    )
                show_points = True
                if chart_type in (
                    "Bar + Error Bar",
                    "Boxplot + Stripplot",
                    "Violin + Stripplot",
                    "Violin Plot (Quartiles)",
                    "Raincloud Plot",
                    "Point + Error Bar Plot",
                    "Group Mean Step Plot",
                    "Paired Dot-Line Plot",
                    "Kaplan-Meier Step Plot",
                    "Cumulative Incidence Step Plot",
                    "ROC Curve",
                ):
                    pt_label = "標示刪失事件刻度 (+)" if "Step Plot" in chart_type and active_test_type in ("kaplan_meier", "cox_ph") else "疊加個別樣本點 / 關鍵標記點"
                    show_points = st.checkbox(pt_label, value=True, key="plot_show_points")
                show_sig = st.checkbox("於圖面標註顯著性 / 信賴區間數值", value=True, key="plot_show_sig")

                pc1, pc2 = st.columns(2)
                with pc1:
                    point_size = st.slider("資料點大小", 2.0, 12.0, 5.0, 0.5, key="plot_pt_size")
                    bar_width = st.slider("長條 / 箱體寬度", 0.25, 0.85, 0.56, 0.02, key="plot_bar_w")
                with pc2:
                    point_alpha = st.slider("資料點透明度", 0.20, 1.00, 0.75, 0.05, key="plot_pt_alpha")
                    capsize = st.slider("誤差線端帽寬度", 0.00, 0.35, 0.14, 0.02, key="plot_capsize")

            with st.expander("字型與字級控制", expanded=False):
                font_family = st.selectbox(
                    "圖表字型家族（內建中英文安全備援）",
                    options=FONT_OPTIONS,
                    index=0,
                    key="plot_font_family",
                )
                fc1, fc2 = st.columns(2)
                with fc1:
                    title_size = st.slider("標題字級 (pt)", 8.0, 26.0, 14.0, 0.5, key="plot_title_sz")
                    tick_size = st.slider("刻度字級 (pt)", 6.0, 20.0, 10.5, 0.5, key="plot_tick_sz")
                with fc2:
                    axis_label_size = st.slider("X/Y 軸標題字級 (pt)", 8.0, 24.0, 12.0, 0.5, key="plot_axis_sz")
                    legend_size = st.slider("圖例字級 (pt)", 6.0, 20.0, 10.0, 0.5, key="plot_legend_sz")

            with st.expander("座標軸範圍、刻度與標籤", expanded=False):
                dyn_xlabel = default_xlabel
                dyn_ylabel = default_ylabel
                if chart_type == "Forest Plot":
                    dyn_xlabel = str(stats_result.get("forest_meta", {}).get("x_label", default_xlabel or "Estimate (95% CI)"))
                    dyn_ylabel = ""
                elif chart_type == "ECDF Step Plot":
                    dyn_xlabel = str(plot_kwargs.get("value_col") or default_ylabel or default_xlabel)
                    dyn_ylabel = "Cumulative Probability (ECDF)"
                elif chart_type == "Cumulative Incidence Step Plot":
                    dyn_ylabel = "Cumulative Incidence (1 − S(t))"
                elif chart_type == "ROC Curve":
                    dyn_xlabel = "1 − Specificity (FPR)"
                    dyn_ylabel = "Sensitivity (TPR)"
                elif active_test_type in ("chi_square", "mcnemar_test", "cohens_kappa"):
                    if "Percentage" in chart_type or "100%" in chart_type:
                        dyn_ylabel = "Percentage (%)"
                    elif chart_type == "Contingency Heatmap":
                        dyn_ylabel = default_ylabel if active_test_type != "chi_square" else default_xlabel
                    else:
                        dyn_ylabel = "Count"

                label_sig = f"{active_test_type}_{chart_type}_{default_title}_{dyn_ylabel}"
                custom_title = st.text_input("圖表標題 (Title)", value=default_title, key=f"title_{label_sig}")
                lc1, lc2 = st.columns(2)
                with lc1:
                    custom_xlabel = st.text_input("X 軸標籤", value=dyn_xlabel, key=f"xlabel_{label_sig}")
                with lc2:
                    custom_ylabel = st.text_input("Y 軸標籤", value=dyn_ylabel, key=f"ylabel_{label_sig}")

                custom_legend_title = ""
                if active_test_type == "chi_square" and chart_type != "Contingency Heatmap":
                    custom_legend_title = st.text_input("圖例標題", value=default_legend_title, key=f"legend_{label_sig}")

                st.caption("座標軸上下限與主刻度間隔（留白代表自動）")
                ax1, ax2 = st.columns(2)
                with ax1:
                    xmin_raw = st.text_input("X 軸最小值", value="", placeholder="自動", key="plot_xmin")
                    ymin_raw = st.text_input("Y 軸最小值", value="", placeholder="自動", key="plot_ymin")
                    xstep_raw = st.text_input("X 軸刻度間隔", value="", placeholder="自動", key="plot_xstep")
                with ax2:
                    xmax_raw = st.text_input("X 軸最大值", value="", placeholder="自動", key="plot_xmax")
                    ymax_raw = st.text_input("Y 軸最大值", value="", placeholder="自動", key="plot_ymax")
                    ystep_raw = st.text_input("Y 軸刻度間隔", value="", placeholder="自動", key="plot_ystep")

                x_tick_rotation = st.select_slider("X 軸標籤旋轉角度 (°)", options=[0, 30, 45, 90], value=0, key="plot_xrot")

                parse_errors: List[str] = []
                x_min, err = _parse_optional_float(xmin_raw)
                if err:
                    parse_errors.append(f"X 軸最小值：{err}")
                x_max, err = _parse_optional_float(xmax_raw)
                if err:
                    parse_errors.append(f"X 軸最大值：{err}")
                y_min, err = _parse_optional_float(ymin_raw)
                if err:
                    parse_errors.append(f"Y 軸最小值：{err}")
                y_max, err = _parse_optional_float(ymax_raw)
                if err:
                    parse_errors.append(f"Y 軸最大值：{err}")
                x_tick_step, err = _parse_optional_float(xstep_raw)
                if err:
                    parse_errors.append(f"X 軸刻度間隔：{err}")
                y_tick_step, err = _parse_optional_float(ystep_raw)
                if err:
                    parse_errors.append(f"Y 軸刻度間隔：{err}")
                if parse_errors:
                    st.warning("；".join(parse_errors))

            with st.expander("配色、版面與解析度 (DPI)", expanded=False):
                palette = st.selectbox(
                    "學術發表調色盤",
                    options=list(PALETTE_OPTIONS.keys()),
                    format_func=lambda k: PALETTE_OPTIONS[k],
                    index=0,
                    key="plot_palette",
                )
                sc1, sc2 = st.columns(2)
                with sc1:
                    fig_width = st.slider("寬度 (inches)", 3.0, 14.0, 6.5, 0.25, key="plot_fig_w")
                with sc2:
                    fig_height = st.slider("高度 (inches)", 2.5, 12.0, 4.8, 0.25, key="plot_fig_h")

                despine = st.checkbox("移除上方與右側邊框 (sns.despine)", value=True, key="plot_despine")
                grid_mode = st.radio(
                    "輔助網格線",
                    options=["none", "y", "both"],
                    format_func=lambda g: {"none": "無網格", "y": "Y 軸虛線", "both": "X/Y 雙軸"}[g],
                    horizontal=True,
                    key="plot_grid_mode",
                )
                dpi = st.select_slider("匯出解析度 (DPI)", options=[150, 300, 450, 600], value=300, key="plot_dpi")

            plot_cfg = PlotConfig(
                chart_type=chart_type,
                error_bar=error_bar,
                show_points=show_points,
                show_sig=show_sig,
                point_size=point_size,
                point_alpha=point_alpha,
                bar_width=bar_width,
                capsize=capsize,
                font_family=font_family,
                title_size=title_size,
                axis_label_size=axis_label_size,
                tick_size=tick_size,
                legend_size=legend_size,
                title=custom_title,
                xlabel=custom_xlabel,
                ylabel=custom_ylabel,
                legend_title=custom_legend_title,
                x_tick_rotation=int(x_tick_rotation),
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
                x_tick_step=x_tick_step,
                y_tick_step=y_tick_step,
                palette=palette,
                fig_width=fig_width,
                fig_height=fig_height,
                despine=despine,
                grid_mode=grid_mode,
                dpi=int(dpi),
            )

    with right_col:
        with st.container(border=True):
            st.markdown(
                '<div class="cb-panel-title"><span>可投稿圖表即時預覽</span><span class="cb-panel-kicker">PUBLICATION</span></div>',
                unsafe_allow_html=True,
            )
            try:
                fig = create_publication_figure(
                    test_type=active_test_type,
                    df=processed_df,
                    stats_result=stats_result,
                    cfg=plot_cfg,
                    **plot_kwargs,
                )
                png_bytes = export_figure_bytes(fig, fmt="png", dpi=plot_cfg.dpi)
                svg_bytes = export_figure_bytes(fig, fmt="svg")
                plt.close(fig)

                render_paper_figure_frame(
                    png_bytes=png_bytes,
                    fig_width=plot_cfg.fig_width,
                    fig_height=plot_cfg.fig_height,
                    dpi=plot_cfg.dpi,
                    font_family=plot_cfg.font_family,
                    chart_type=plot_cfg.chart_type,
                )

                dl1, dl2, dl3 = st.columns(3, gap="medium")
                file_stem = f"ClarityBio_{active_test_type}_{plot_cfg.dpi}dpi"
                with dl1:
                    st.download_button(
                        label=f"下載 PNG ({plot_cfg.dpi} DPI)",
                        data=png_bytes,
                        file_name=f"{file_stem}.png",
                        mime="image/png",
                        width="stretch",
                        type="primary",
                    )
                with dl2:
                    st.download_button(
                        label="下載 SVG (向量圖)",
                        data=svg_bytes,
                        file_name=f"ClarityBio_{active_test_type}.svg",
                        mime="image/svg+xml",
                        width="stretch",
                    )
                with dl3:
                    if st.button("收入 7. 結果簿", width="stretch", key="plot_save_notebook"):
                        fig_meta = (
                            f"{plot_cfg.chart_type} · {plot_cfg.fig_width:.2f}×{plot_cfg.fig_height:.2f} in · "
                            f"{plot_cfg.dpi} DPI · {plot_cfg.font_family} · Palette: {plot_cfg.palette}"
                        )
                        entry = create_notebook_entry(
                            title=plot_cfg.title or ctx["active_test_short_name"],
                            test_type=ctx["active_test_short_name"],
                            dataset_name=ctx["dataset_name"],
                            included_n=ctx["included_n"],
                            sig_headline=ctx["sig_headline"],
                            is_significant=ctx["is_sig"],
                            tables=ctx["tables"],
                            png_bytes=png_bytes,
                            svg_bytes=svg_bytes,
                            figure_meta=fig_meta,
                        )
                        nb = list(st.session_state.get("results_notebook", []))
                        nb.insert(0, entry)
                        st.session_state["results_notebook"] = nb
                        st.success("已將圖表與統計報表收入「7. 結果簿」！")
            except Exception as exc:
                st.error(f"繪圖過程發生錯誤：{exc}")

    _render_next_step_footer("plot")


# =============================================================================
# MODULE 6: 資料檢視
# =============================================================================
def _render_module_viewer(
    original_df: Optional[pd.DataFrame],
    working_df: Optional[pd.DataFrame],
    display_name: str,
) -> None:
    _render_module_nav_header(
        "viewer",
        "6. 資料檢視",
        "檢視清理前後資料差異、快速篩選觀測列，並將清理完成後的乾淨資料匯出為 CSV 或 Excel 檔案。",
    )
    if not _require_dataset_guard(working_df, "6. 資料檢視"):
        return

    assert working_df is not None and original_df is not None
    col_types = st.session_state["col_types"]

    render_kpi_cards(
        total_rows=len(original_df),
        included_n=len(working_df),
        excluded_na=int(working_df.isna().sum().sum()),
        test_label=f"欄位數 {working_df.shape[1]}",
        na_strategy_note=f"原始缺失 {int(original_df.isna().sum().sum())} → 現餘 {int(working_df.isna().sum().sum())}",
    )

    with st.container(border=True):
        vtab1, vtab2, vtab3 = st.tabs(["目前工作資料（清理後）", "原始上傳資料", "欄位統計摘要"])

        with vtab1:
            fc1, fc2 = st.columns([0.45, 0.55], gap="medium")
            with fc1:
                filter_col = st.selectbox(
                    "依欄位快速篩選（選填）",
                    options=["（顯示全部資料）"] + list(working_df.columns),
                    key="viewer_filter_col",
                )
            filtered = working_df
            with fc2:
                if filter_col != "（顯示全部資料）":
                    if col_types.get(filter_col) == COLUMN_TYPE_CATEGORICAL:
                        uniq = list(dict.fromkeys(working_df[filter_col].dropna().astype(str).tolist()))
                        picked = st.multiselect("勾選類別值", options=uniq, default=uniq, key="viewer_filter_vals")
                        filtered = working_df[working_df[filter_col].astype(str).isin(picked)]
                    else:
                        kw = st.text_input("關鍵字搜尋", value="", placeholder="輸入數值或文字篩選", key="viewer_filter_kw")
                        if kw.strip():
                            filtered = working_df[working_df[filter_col].astype(str).str.contains(kw.strip(), case=False, na=False)]

            st.caption(f"目前顯示：{len(filtered):,} 列 / 共 {len(working_df):,} 列")
            st.dataframe(filtered, width="stretch", height=380)

            ex1, ex2, _ = st.columns([0.30, 0.30, 0.40], gap="medium")
            with ex1:
                st.download_button(
                    "下載清理後資料 (CSV)",
                    data=working_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="ClarityBio_cleaned_data.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )
            with ex2:
                xlsx_buf = io.BytesIO()
                with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
                    working_df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
                st.download_button(
                    "下載清理後資料 (Excel)",
                    data=xlsx_buf.getvalue(),
                    file_name="ClarityBio_cleaned_data.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                )

        with vtab2:
            st.caption(f"原始上傳檔案：{display_name}（{len(original_df):,} 列 × {original_df.shape[1]} 欄）")
            st.dataframe(original_df, width="stretch", height=380)

        with vtab3:
            summary_df = summarize_dataframe(working_df, col_types)
            render_glass_stat_table(summary_df, title="目前工作資料各欄位摘要")

    _render_next_step_footer("viewer")


# =============================================================================
# MODULE 7: 結果簿
# =============================================================================
def _render_module_notebook() -> None:
    _render_module_nav_header(
        "notebook",
        "7. 結果簿",
        "集中管理您收藏的所有統計檢定結果與高解析度可投稿圖表，可填寫研究解讀備註並一鍵匯出完整 HTML 研究報告（可列印為 PDF）。",
    )

    entries: List[Dict[str, Any]] = st.session_state.get("results_notebook", [])
    if not entries:
        with st.container(border=True):
            st.info("結果簿目前為空。請至「4. 統計分析」點擊「儲存至 7. 結果簿」，或至「5. 圖表工作室」點擊「收入 7. 結果簿」即可自動收錄分析表格與期刊級圖表。")
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                if st.button("前往 4. 統計分析", type="primary", width="stretch", key="nb_go_stats"):
                    st.session_state["page"] = "stats"
                    st.rerun()
            with c2:
                if st.button("前往 5. 圖表工作室", width="stretch", key="nb_go_plot"):
                    st.session_state["page"] = "plot"
                    st.rerun()
        _render_next_step_footer("notebook")
        return

    # Top batch actions
    top1, top2, _ = st.columns([0.36, 0.24, 0.40], gap="medium")
    with top1:
        report_html = export_notebook_html(entries)
        st.download_button(
            f"匯出完整結果簿報告 HTML（共 {len(entries)} 筆）",
            data=report_html,
            file_name="ClarityBio_Results_Notebook.html",
            mime="text/html",
            type="primary",
            width="stretch",
        )
    with top2:
        if st.button("清空結果簿", width="stretch", key="nb_clear_all"):
            st.session_state["results_notebook"] = []
            st.rerun()

    st.write("")
    for idx, entry in enumerate(entries):
        entry_id = entry["id"]
        with st.container(border=True):
            h1, h2 = st.columns([0.82, 0.18], vertical_alignment="center")
            with h1:
                st.markdown(
                    f'<div class="cb-panel-title" style="border-bottom:none; margin-bottom:0.2rem; padding-bottom:0;">'
                    f'<span>#{idx + 1:02d} · {entry["title"]}</span>'
                    f'<span class="cb-panel-kicker">{entry["test_type"]}</span></div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"紀錄時間：{entry['timestamp']} ｜ 資料集：{entry['dataset_name']} ｜ 納入樣本數 N = {entry['included_n']}"
                )
            with h2:
                if st.button("刪除此筆", key=f"nb_del_{entry_id}", width="stretch"):
                    st.session_state["results_notebook"] = [e for e in entries if e["id"] != entry_id]
                    st.rerun()

            render_significance_badge(entry.get("is_significant"), entry["sig_headline"], f"資料來源：<code>{entry['dataset_name']}</code>")

            note_val = st.text_area(
                "研究解讀備註（匯出報告時將一併收錄）",
                value=entry.get("note", ""),
                placeholder="例如：高劑量組顯著降低收縮壓（p < 0.001），可作為 Figure 2A。",
                key=f"nb_note_{entry_id}",
                height=72,
            )
            entry["note"] = note_val

            if entry.get("png_bytes"):
                render_paper_figure_frame(
                    png_bytes=entry["png_bytes"],
                    fig_width=6.5,
                    fig_height=4.8,
                    dpi=300,
                    font_family=entry.get("figure_meta", "Publication"),
                    chart_type=entry["test_type"],
                )
                d1, d2, _ = st.columns([0.28, 0.28, 0.44], gap="medium")
                with d1:
                    st.download_button(
                        "下載 PNG",
                        data=entry["png_bytes"],
                        file_name=f"Notebook_{idx + 1:02d}.png",
                        mime="image/png",
                        key=f"nb_png_{entry_id}",
                        width="stretch",
                    )
                with d2:
                    if entry.get("svg_bytes"):
                        st.download_button(
                            "下載 SVG",
                            data=entry["svg_bytes"],
                            file_name=f"Notebook_{idx + 1:02d}.svg",
                            mime="image/svg+xml",
                            key=f"nb_svg_{entry_id}",
                            width="stretch",
                        )

            for t in entry.get("tables", []):
                render_glass_stat_table(t["df"], title=t["caption"], show_index=t.get("show_index", False))

    _render_next_step_footer("notebook")


# =============================================================================
# MODULE 8: 製作報告 (Publication Report Builder: HTML / Word .docx / Markdown)
# =============================================================================
def _render_module_report(
    original_df: Optional[pd.DataFrame],
    working_df: Optional[pd.DataFrame],
    display_name: str,
) -> None:
    _render_module_nav_header(
        "report",
        "8. 製作報告",
        "一鍵組裝完整學術研究報告：自動草擬中英文統計方法與結果解讀、整合 APA 三線表與高解析度圖表，支援 Word (.docx)、HTML（可印 PDF）與 Markdown 匯出。",
    )

    entries: List[Dict[str, Any]] = st.session_state.get("results_notebook", [])
    last_analysis = st.session_state.get("last_analysis")

    # Quick import from active analysis if Results Notebook is empty
    if not entries and last_analysis is not None:
        with st.container(border=True):
            st.info("目前「7. 結果簿」尚未收錄紀錄，但偵測到您剛剛在「4. 統計分析」完成的分析結果。")
            if st.button("直接將最新分析結果匯入報告", type="primary", key="report_import_latest"):
                entry = create_notebook_entry(
                    title=last_analysis["default_title"] or last_analysis["active_test_short_name"],
                    test_type=last_analysis["active_test_short_name"],
                    dataset_name=last_analysis["dataset_name"],
                    included_n=last_analysis["included_n"],
                    sig_headline=last_analysis["sig_headline"],
                    is_significant=last_analysis["is_sig"],
                    tables=last_analysis["tables"],
                )
                st.session_state["results_notebook"] = [entry]
                st.rerun()

    left_col, right_col = st.columns([0.40, 0.60], gap="large")

    cleaning_history: List[str] = list(st.session_state.get("cleaning_history", []))
    ds_summary: Dict[str, Any] = {}
    if original_df is not None and working_df is not None:
        ds_summary = {
            "name": display_name,
            "orig_rows": len(original_df),
            "orig_cols": original_df.shape[1],
            "work_rows": len(working_df),
            "work_cols": working_df.shape[1],
            "remaining_na": int(working_df.isna().sum().sum()),
        }

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div class="cb-panel-title"><span>報告版型與封面設定</span><span class="cb-panel-kicker">BUILDER</span></div>',
                unsafe_allow_html=True,
            )

            with st.expander("封面資訊與報告模板", expanded=True):
                rep_title = st.text_input("報告主標題", value="生物統計分析與視覺化研究報告", key="rep_title")
                rep_subtitle = st.text_input(
                    "報告副標題",
                    value="Biostatistics Analysis & Publication-Ready Visual Report",
                    key="rep_subtitle",
                )
                mc1, mc2 = st.columns(2)
                with mc1:
                    rep_author = st.text_input("作者姓名", value="Tenya", key="rep_author")
                with mc2:
                    rep_affil = st.text_input("單位 / 實驗室", value="Tenya's BioLab", key="rep_affil")

                rep_template = st.selectbox(
                    "報告視覺模板",
                    options=list(REPORT_TEMPLATES.keys()),
                    format_func=lambda k: REPORT_TEMPLATES[k],
                    key="rep_template",
                )
                rep_lang = st.radio(
                    "自動撰寫統計敘述語言",
                    options=["zh", "en", "bilingual"],
                    format_func=lambda l: {"zh": "繁體中文", "en": "English (SCI)", "bilingual": "中英雙語"}[l],
                    horizontal=True,
                    key="rep_lang",
                )

            with st.expander("選擇納入報告的章節與結果", expanded=True):
                inc_prep = st.checkbox("納入 1. 資料來源與前處理摘要", value=True, key="rep_inc_prep")
                inc_methods = st.checkbox("納入 2. 自動撰寫統計方法學 (Methods)", value=True, key="rep_inc_methods")
                inc_results = st.checkbox("納入 3. 自動撰寫結果摘要 (Key Findings)", value=True, key="rep_inc_results")
                inc_tables = st.checkbox("納入統計報表 (APA 三線表)", value=True, key="rep_inc_tables")
                inc_figures = st.checkbox("納入期刊級高解析度圖表", value=True, key="rep_inc_figures")

                selected_entries: List[Dict[str, Any]] = []
                if entries:
                    entry_labels = [f"#{i + 1:02d} · {e['title']} ({e['test_type']})" for i, e in enumerate(entries)]
                    picked_labels = st.multiselect(
                        "勾選要收錄的結果簿紀錄",
                        options=entry_labels,
                        default=entry_labels,
                        key="rep_picked_entries",
                    )
                    label_to_entry = dict(zip(entry_labels, entries))
                    selected_entries = [label_to_entry[lbl] for lbl in picked_labels]
                else:
                    st.caption("目前結果簿尚無紀錄，仍可產生資料前處理與方法學草稿，或先至 4/5 模組收藏分析結果。")

            # Auto-generate draft prose whenever entries or language change
            draft_sig = f"{rep_lang}_{len(selected_entries)}_{'_'.join(e['id'] for e in selected_entries)}"
            if st.session_state.get("rep_draft_sig") != draft_sig:
                st.session_state["rep_draft_sig"] = draft_sig
                st.session_state["rep_methods_editor"] = generate_auto_methods_text(
                    selected_entries, cleaning_history, lang=rep_lang
                )
                st.session_state["rep_results_editor"] = generate_auto_results_text(
                    selected_entries, lang=rep_lang
                )

            with st.expander("編修統計方法學與結果段落", expanded=False):
                methods_text = st.text_area(
                    "Statistical Methods 段落（已自動草擬，可自由修改）",
                    key="rep_methods_editor",
                    height=150,
                )
                results_text = st.text_area(
                    "Key Findings 結果摘要（已自動草擬，可自由修改）",
                    key="rep_results_editor",
                    height=130,
                )
                discussion_text = st.text_area(
                    "討論與結論 (Discussion & Conclusion，選填)",
                    value="",
                    placeholder="可填寫本研究之臨床或生物學意義、研究限制與後續實驗規劃…",
                    key="rep_discussion",
                    height=100,
                )

    report_cfg = ReportConfig(
        title=rep_title,
        subtitle=rep_subtitle,
        author=rep_author,
        affiliation=rep_affil,
        template=rep_template,
        language=rep_lang,
        include_data_prep=inc_prep,
        include_methods=inc_methods,
        include_results_narrative=inc_results,
        include_tables=inc_tables,
        include_figures=inc_figures,
        methods_text=methods_text,
        results_text=results_text,
        discussion_text=discussion_text,
        dataset_summary=ds_summary,
        cleaning_history=cleaning_history,
    )

    html_bytes = build_report_html(report_cfg, selected_entries)
    docx_bytes = build_report_docx(report_cfg, selected_entries)
    md_bytes = build_report_markdown(report_cfg, selected_entries)

    with right_col:
        with st.container(border=True):
            st.markdown(
                '<div class="cb-panel-title"><span>報告即時預覽與三格式匯出</span><span class="cb-panel-kicker">EXPORT</span></div>',
                unsafe_allow_html=True,
            )
            e1, e2, e3 = st.columns(3, gap="medium")
            with e1:
                if docx_bytes is not None:
                    st.download_button(
                        "下載 Word (.docx)",
                        data=docx_bytes,
                        file_name="ClarityBio_Report.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        type="primary",
                        width="stretch",
                    )
                else:
                    st.button("Word 套件載入中", disabled=True, width="stretch")
            with e2:
                st.download_button(
                    "下載 HTML（可印 PDF）",
                    data=html_bytes,
                    file_name="ClarityBio_Report.html",
                    mime="text/html",
                    width="stretch",
                )
            with e3:
                st.download_button(
                    "下載 Markdown (.md)",
                    data=md_bytes,
                    file_name="ClarityBio_Report.md",
                    mime="text/markdown",
                    width="stretch",
                )

            st.caption("即時排版預覽（下載 HTML 後在瀏覽器按 Command+P 即可另存高解析度論文 PDF；下載 .docx 可直接於 Word 編輯）：")
            components.html(html_bytes.decode("utf-8"), height=720, scrolling=True)

    _render_next_step_footer("report")


# =============================================================================
# Main Router
# =============================================================================
def main() -> None:
    st.set_page_config(
        page_title="ClarityBio Studio｜生統視覺化工作站",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_glassmorphism_theme()

    if "page" not in st.session_state:
        st.session_state["page"] = "intro"

    page = st.session_state["page"]
    if page == "intro":
        _render_intro_page()
        return

    try:
        original_df, working_df, dataset_key, display_name = _load_datasets()
    except Exception as exc:
        st.error(f"讀取資料失敗：{exc}")
        original_df, working_df, dataset_key, display_name = (None, None, "", "")

    _render_sidebar(page, working_df, display_name)

    if page == "upload":
        _render_module_upload(working_df, dataset_key, display_name)
    elif page == "health":
        _render_module_health(original_df, working_df, dataset_key)
    elif page == "missing":
        _render_module_missing(original_df, working_df, dataset_key)
    elif page == "stats":
        _render_module_stats(working_df, display_name)
    elif page == "plot":
        _render_module_plot(working_df, display_name)
    elif page == "viewer":
        _render_module_viewer(original_df, working_df, display_name)
    elif page == "notebook":
        _render_module_notebook()
    elif page == "report":
        _render_module_report(original_df, working_df, display_name)
    else:
        st.session_state["page"] = "upload"
        st.rerun()


if __name__ == "__main__":
    main()
