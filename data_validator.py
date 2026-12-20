"""Data quality, format error detection, and statistical assumption diagnostics."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from modules.data_handler import COLUMN_TYPE_CATEGORICAL, COLUMN_TYPE_NUMERIC


EXCEL_ERROR_TOKENS = {
    "#n/a",
    "#div/0!",
    "#value!",
    "#ref!",
    "#name?",
    "#num!",
    "#null!",
    "#getting_data",
    "#spill!",
    "#calc!",
}

PSEUDO_NA_TOKENS = {
    "na",
    "n/a",
    "n.a.",
    "nan",
    "null",
    "none",
    "nil",
    "missing",
    "unknown",
    "-",
    "--",
    ".",
    "?",
    "無",
    "缺",
    "缺失",
    "無資料",
}

NON_NEGATIVE_BIOMED_KEYWORDS = (
    "age",
    "年齡",
    "bmi",
    "weight",
    "體重",
    "height",
    "身高",
    "sbp",
    "dbp",
    "bp",
    "血壓",
    "crp",
    "glucose",
    "血糖",
    "hba1c",
    "cholesterol",
    "膽固醇",
    "count",
    "dose",
    "劑量",
    "conc",
    "濃度",
    "expression",
    "hr",
    "心率",
)

SENTINEL_CODES = {-9999.0, -999.0, -99.0, 999.0, 9999.0, 99999.0}

FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９．－＋，",
    "0123456789.-+,",
)


def _format_row_preview(indices: List[int], limit: int = 6) -> str:
    """Format 0-based DataFrame row indices as human-friendly 1-based row numbers (Excel-like data rows)."""
    row_nums = [f"第 {i + 1} 列" for i in indices[:limit]]
    if len(indices) > limit:
        row_nums.append(f"…等共 {len(indices)} 列")
    return "、".join(row_nums)


def _try_parse_clean_number(val: object) -> Tuple[bool, Optional[float]]:
    """Check if a string can be parsed as a number after normalizing fullwidth chars and thousand commas."""
    if pd.isna(val):
        return (False, None)
    if isinstance(val, (int, float, np.integer, np.floating)):
        if np.isfinite(float(val)):
            return (True, float(val))
        return (False, None)
    s = str(val).strip().translate(FULLWIDTH_TRANS)
    if not s:
        return (False, None)
    # Handle thousand-separator commas like 1,234.56
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s_clean = s.replace(",", "")
        try:
            return (True, float(s_clean))
        except ValueError:
            return (False, None)
    try:
        num = float(s)
        if np.isfinite(num):
            return (True, num)
    except ValueError:
        pass
    return (False, None)


def audit_dataset(
    raw_df: pd.DataFrame,
    col_types: Dict[str, str],
) -> Dict[str, Any]:
    """
    Comprehensive audit of raw dataset for formatting errors, corrupted cells,
    mixed types, inconsistent categories, sentinel codes, and extreme outliers.

    Returns:
      {
        "issues": List[Dict[str, Any]],   # structured issue records
        "issues_df": pd.DataFrame,        # formatted table for UI display
        "error_count": int,
        "warning_count": int,
        "info_count": int,
        "auto_fixable_count": int,
      }
    """
    issues: List[Dict[str, Any]] = []

    def add_issue(
        severity: str,  # "錯誤" | "警告" | "提醒"
        category: str,
        column: str,
        count: int,
        detail: str,
        examples: str = "",
        suggestion: str = "",
        auto_fixable: bool = False,
    ) -> None:
        issues.append(
            {
                "等級": severity,
                "問題類型": category,
                "欄位": column,
                "影響筆數": count,
                "說明與位置": detail,
                "錯誤範例": examples,
                "處理建議": suggestion,
                "_auto_fixable": auto_fixable,
            }
        )

    # 1. Unnamed / auto-deduplicated column headers
    unnamed_cols = [c for c in raw_df.columns if re.match(r"^Unnamed:\s*\d+$", str(c))]
    if unnamed_cols:
        add_issue(
            severity="警告",
            category="空白表頭欄位",
            column=", ".join(unnamed_cols),
            count=len(unnamed_cols),
            detail=f"偵測到 {len(unnamed_cols)} 個未命名欄位（常見於 Excel 多餘空白欄或匯出索引欄）。",
            examples=", ".join(unnamed_cols[:4]),
            suggestion="請確認是否為多餘空白欄，或於原始檔案補上欄位名稱。",
            auto_fixable=False,
        )

    # 2. Completely empty rows
    empty_row_idx = raw_df.index[raw_df.isna().all(axis=1)].tolist()
    if empty_row_idx:
        add_issue(
            severity="警告",
            category="完全空白列",
            column="全表",
            count=len(empty_row_idx),
            detail=f"共有 {len(empty_row_idx)} 列所有欄位皆為空白（{_format_row_preview(empty_row_idx)}）。",
            examples="全列 NaN",
            suggestion="建議使用一鍵清理移除完全空白列。",
            auto_fixable=True,
        )

    # 3. Duplicate rows
    dup_mask = raw_df.duplicated(keep=False)
    if dup_mask.any():
        dup_indices = raw_df.index[raw_df.duplicated(keep="first")].tolist()
        add_issue(
            severity="警告",
            category="重複資料列",
            column="全表",
            count=len(dup_indices),
            detail=f"發現 {len(dup_indices)} 筆完全重複的觀測列（{_format_row_preview(dup_indices)}）。",
            examples=f"重複 {len(dup_indices)} 列",
            suggestion="請確認是否為重複貼上或重複登錄樣本，避免樣本數膨脹導致 p 值偏誤。",
            auto_fixable=False,
        )

    # 4. Column-by-column inspection
    for col in raw_df.columns:
        series = raw_df[col]
        non_null = series.dropna()
        if len(non_null) == 0:
            add_issue(
                severity="錯誤",
                category="全空欄位",
                column=col,
                count=len(raw_df),
                detail="此欄位 100% 為缺失值，沒有任何有效資料。",
                examples="全部為空",
                suggestion="請檢查原始檔案或於統計分析時排除此欄位。",
                auto_fixable=False,
            )
            continue

        ctype = col_types.get(col, COLUMN_TYPE_CATEGORICAL)

        # 4a. Check Excel formula errors & pseudo-NA text tokens in object/string columns
        if not pd.api.types.is_numeric_dtype(series):
            excel_err_idx: List[int] = []
            excel_err_vals: List[str] = []
            pseudo_na_idx: List[int] = []
            pseudo_na_vals: List[str] = []
            comma_or_fw_idx: List[int] = []
            comma_or_fw_vals: List[str] = []
            bad_num_idx: List[int] = []
            bad_num_vals: List[str] = []
            numeric_like_count = 0

            for idx, val in non_null.items():
                raw_s = str(val)
                stripped = raw_s.strip()
                lower_s = stripped.lower()

                if lower_s in EXCEL_ERROR_TOKENS or lower_s.startswith("err:"):
                    excel_err_idx.append(int(idx))
                    if len(excel_err_vals) < 4:
                        excel_err_vals.append(repr(stripped))
                    continue

                if lower_s in PSEUDO_NA_TOKENS or stripped == "":
                    pseudo_na_idx.append(int(idx))
                    if len(pseudo_na_vals) < 4:
                        pseudo_na_vals.append(repr(raw_s))
                    continue

                # Check if convertible cleanly vs contains formatting quirks
                ok_direct = False
                try:
                    num_direct = float(stripped)
                    if np.isfinite(num_direct):
                        ok_direct = True
                except ValueError:
                    pass

                if ok_direct:
                    numeric_like_count += 1
                else:
                    ok_norm, _ = _try_parse_clean_number(stripped)
                    if ok_norm:
                        numeric_like_count += 1
                        comma_or_fw_idx.append(int(idx))
                        if len(comma_or_fw_vals) < 4:
                            comma_or_fw_vals.append(repr(stripped))
                    else:
                        bad_num_idx.append(int(idx))
                        if len(bad_num_vals) < 4:
                            bad_num_vals.append(repr(stripped))

            if excel_err_idx:
                add_issue(
                    severity="錯誤",
                    category="Excel 公式錯誤碼",
                    column=col,
                    count=len(excel_err_idx),
                    detail=f"偵測到 Excel 公式錯誤（{_format_row_preview(excel_err_idx)}）。",
                    examples=", ".join(excel_err_vals),
                    suggestion="請回原始表格修正公式，或使用一鍵清理轉為標準缺失值 NA。",
                    auto_fixable=True,
                )

            if pseudo_na_idx:
                add_issue(
                    severity="警告",
                    category="文字型偽缺失值",
                    column=col,
                    count=len(pseudo_na_idx),
                    detail=f"含有文字型缺失標記（{_format_row_preview(pseudo_na_idx)}），可能導致數值欄被誤判為類別文字。",
                    examples=", ".join(pseudo_na_vals),
                    suggestion="建議使用一鍵清理將文字型缺失標記轉為標準 NA。",
                    auto_fixable=True,
                )

            if comma_or_fw_idx:
                add_issue(
                    severity="警告",
                    category="千分位逗號 / 全形數字格式",
                    column=col,
                    count=len(comma_or_fw_idx),
                    detail=f"含有千分位逗號或全形數字/符號（{_format_row_preview(comma_or_fw_idx)}），無法直接參與數值運算。",
                    examples=", ".join(comma_or_fw_vals),
                    suggestion="建議使用一鍵清理自動轉為標準半形數值。",
                    auto_fixable=True,
                )

            # Flag non-numeric strings inside a column intended/mostly Numeric!
            non_err_total = numeric_like_count + len(bad_num_idx)
            looks_numeric = (ctype == COLUMN_TYPE_NUMERIC) or (
                non_err_total > 0 and (numeric_like_count / non_err_total) >= 0.5
            )
            if looks_numeric and bad_num_idx:
                add_issue(
                    severity="錯誤",
                    category="數值欄位混入非數值文字",
                    column=col,
                    count=len(bad_num_idx),
                    detail=f"數值資料中混入無法解析的文字或單位（{_format_row_preview(bad_num_idx)}），轉換時將變成缺失值。",
                    examples=", ".join(bad_num_vals),
                    suggestion="請檢查是否誤輸入單位（如 mg/dL）、符號（如 <0.5）或錯字，修正原始數據後再分析。",
                    auto_fixable=False,
                )

        # 4b. Numeric-specific checks (Inf, zero variance, sentinel codes, impossible negative values, outliers)
        if ctype == COLUMN_TYPE_NUMERIC:
            num_series = pd.to_numeric(series, errors="coerce")
            valid_nums = num_series.dropna()

            # Check Inf / -Inf
            inf_mask = np.isinf(valid_nums)
            if inf_mask.any():
                inf_idx = valid_nums.index[inf_mask].tolist()
                add_issue(
                    severity="錯誤",
                    category="無限大數值 (Inf)",
                    column=col,
                    count=len(inf_idx),
                    detail=f"包含 Inf 或 -Inf（{_format_row_preview(inf_idx)}），會導致統計運算失敗。",
                    examples="Inf / -Inf",
                    suggestion="請檢查原始分母為 0 的計算公式，或使用一鍵清理轉為 NA。",
                    auto_fixable=True,
                )
                valid_nums = valid_nums[~inf_mask]

            if len(valid_nums) >= 2:
                vals = valid_nums.to_numpy(dtype=float)

                # Constant / zero-variance check
                if float(np.std(vals, ddof=1)) == 0.0:
                    add_issue(
                        severity="警告",
                        category="零變異常數欄位",
                        column=col,
                        count=len(valid_nums),
                        detail=f"此欄位所有有效數值皆相同（均為 {vals[0]:g}，SD = 0），無法用於 t 檢定、ANOVA 或相關分析。",
                        examples=f"全為 {vals[0]:g}",
                        suggestion="請確認是否貼錯欄位或選用具變異性的變數。",
                        auto_fixable=False,
                    )
                else:
                    # Sentinel missing-value codes (e.g. -999, 9999) that sit far outside IQR
                    q1, med, q3 = np.percentile(vals, [25, 50, 75])
                    iqr = q3 - q1
                    sentinel_idx = [
                        int(i)
                        for i, v in valid_nums.items()
                        if float(v) in SENTINEL_CODES
                        and (iqr > 0 and (float(v) < q1 - 3.0 * iqr or float(v) > q3 + 3.0 * iqr))
                    ]
                    if sentinel_idx:
                        s_vals = [f"{valid_nums.loc[i]:g}" for i in sentinel_idx[:4]]
                        add_issue(
                            severity="錯誤",
                            category="疑似缺失編碼值 (Sentinel Code)",
                            column=col,
                            count=len(sentinel_idx),
                            detail=f"偵測到疑似代表遺漏值的編碼（{_format_row_preview(sentinel_idx)}），若納入計算將嚴重扭曲平均數與 SD！",
                            examples=", ".join(s_vals),
                            suggestion="若 -99 / -999 / 9999 代表缺失值，請改為空白 NA 後重新分析。",
                            auto_fixable=False,
                        )

                    # Negative value check on known non-negative biomedical metrics
                    col_lower = col.lower()
                    if any(k in col_lower for k in NON_NEGATIVE_BIOMED_KEYWORDS):
                        neg_idx = valid_nums.index[valid_nums < 0].tolist()
                        neg_idx = [int(i) for i in neg_idx if int(i) not in sentinel_idx]
                        if neg_idx:
                            n_vals = [f"{valid_nums.loc[i]:g}" for i in neg_idx[:4]]
                            add_issue(
                                severity="錯誤",
                                category="生理指標出現負值",
                                column=col,
                                count=len(neg_idx),
                                detail=f"欄位「{col}」通常為非負生理數值，卻出現負值（{_format_row_preview(neg_idx)}）。",
                                examples=", ".join(n_vals),
                                suggestion="請核對是否誤輸入負號或為差值（Change score）。",
                                auto_fixable=False,
                            )

                    # Extreme outlier detection (3 × IQR fence — SPSS "Extreme Outliers")
                    if iqr > 0 and len(valid_nums) >= 5:
                        lo_ext = q1 - 3.0 * iqr
                        hi_ext = q3 + 3.0 * iqr
                        ext_mask = (valid_nums < lo_ext) | (valid_nums > hi_ext)
                        ext_idx = [int(i) for i in valid_nums.index[ext_mask].tolist() if int(i) not in sentinel_idx]
                        if ext_idx:
                            e_vals = [f"{valid_nums.loc[i]:g}" for i in ext_idx[:4]]
                            add_issue(
                                severity="提醒",
                                category="極端離群值 (3×IQR)",
                                column=col,
                                count=len(ext_idx),
                                detail=f"發現 {len(ext_idx)} 筆超出 3 倍四分位距（[{lo_ext:.2f}, {hi_ext:.2f}]）之極端值（{_format_row_preview(ext_idx)}）。",
                                examples=", ".join(e_vals),
                                suggestion="請檢查是否為小數點誤植（如 1450 誤打成 145），或於繪圖時以箱型圖檢視分布。",
                                auto_fixable=False,
                            )

        # 4c. Categorical-specific format consistency checks (leading/trailing spaces, mixed casing)
        if ctype == COLUMN_TYPE_CATEGORICAL:
            str_vals = non_null.astype(str)
            ws_idx = [int(i) for i, s in str_vals.items() if s != s.strip() or "  " in s]
            if ws_idx:
                ws_examples = [repr(str_vals.loc[i]) for i in ws_idx[:4]]
                add_issue(
                    severity="警告",
                    category="類別含多餘空白",
                    column=col,
                    count=len(ws_idx),
                    detail=f"類別標籤含前後空白或連續空格（{_format_row_preview(ws_idx)}），可能導致同一組被拆分成兩組！",
                    examples=", ".join(ws_examples),
                    suggestion="建議使用一鍵清理自動去除多餘空白。",
                    auto_fixable=True,
                )

            # Case inconsistency check (e.g. "Control" vs "control")
            stripped_unique = list(dict.fromkeys(s.strip() for s in str_vals if s.strip() != ""))
            lower_groups: Dict[str, List[str]] = {}
            for u in stripped_unique:
                lower_groups.setdefault(u.lower(), []).append(u)
            case_conflicts = [variants for variants in lower_groups.values() if len(variants) > 1]
            if case_conflicts:
                conflict_examples = [" / ".join(v) for v in case_conflicts[:3]]
                affected_count = sum(
                    int((str_vals.str.strip().str.lower() == v[0].lower()).sum())
                    for v in case_conflicts
                )
                add_issue(
                    severity="警告",
                    category="類別大小寫不一致",
                    column=col,
                    count=affected_count,
                    detail=f"同一類別出現多種大小寫拼法，會被統計軟體視為不同分組。",
                    examples="；".join(conflict_examples),
                    suggestion="建議回原始表格統一大小寫（或使用一鍵清理統一為最常見寫法）。",
                    auto_fixable=True,
                )

    issues_df = (
        pd.DataFrame(issues).drop(columns=["_auto_fixable"])
        if issues
        else pd.DataFrame(columns=["等級", "問題類型", "欄位", "影響筆數", "說明與位置", "錯誤範例", "處理建議"])
    )

    return {
        "issues": issues,
        "issues_df": issues_df,
        "error_count": sum(1 for x in issues if x["等級"] == "錯誤"),
        "warning_count": sum(1 for x in issues if x["等級"] == "警告"),
        "info_count": sum(1 for x in issues if x["等級"] == "提醒"),
        "auto_fixable_count": sum(1 for x in issues if x["_auto_fixable"]),
    }


def auto_clean_dataframe(
    raw_df: pd.DataFrame,
    col_types: Dict[str, str],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Safely auto-clean common formatting issues without fabricating data:
      1. Drop 100% empty rows
      2. Convert Excel error tokens (#N/A, #DIV/0!, etc.) & pseudo-NA tokens to np.nan
      3. Normalize fullwidth digits/minus & thousand-separator commas in numeric-like columns
      4. Replace Inf/-Inf with np.nan
      5. Strip leading/trailing & repeated spaces in categorical labels and unify case variants
         to the most frequent spelling
    """
    df = raw_df.copy()
    changelog: List[str] = []

    # 1. Drop completely empty rows
    empty_rows = int(df.isna().all(axis=1).sum())
    if empty_rows > 0:
        df = df.dropna(how="all").reset_index(drop=True)
        changelog.append(f"移除 {empty_rows} 列完全空白列")

    for col in df.columns:
        series = df[col]
        ctype = col_types.get(col, COLUMN_TYPE_CATEGORICAL)

        if not pd.api.types.is_numeric_dtype(series):
            na_fixed = 0
            num_fmt_fixed = 0
            ws_fixed = 0

            new_vals: List[object] = []
            for val in series:
                if pd.isna(val):
                    new_vals.append(np.nan)
                    continue
                raw_s = str(val)
                stripped = raw_s.strip()
                lower_s = stripped.lower()

                if lower_s in EXCEL_ERROR_TOKENS or lower_s.startswith("err:") or lower_s in PSEUDO_NA_TOKENS or stripped == "":
                    new_vals.append(np.nan)
                    na_fixed += 1
                    continue

                # Check thousand comma / fullwidth number normalization
                ok_direct = False
                try:
                    float(stripped)
                    ok_direct = True
                except ValueError:
                    pass

                if not ok_direct:
                    ok_norm, parsed_num = _try_parse_clean_number(stripped)
                    if ok_norm and parsed_num is not None:
                        new_vals.append(parsed_num)
                        num_fmt_fixed += 1
                        continue

                # Clean extra whitespace for strings
                collapsed = re.sub(r"\s+", " ", stripped)
                if collapsed != raw_s:
                    ws_fixed += 1
                new_vals.append(collapsed)

            df[col] = new_vals

            # If column becomes numeric cleanly after cleaning, convert dtype
            non_null_after = df[col].dropna()
            if len(non_null_after) > 0:
                converted = pd.to_numeric(non_null_after, errors="coerce")
                if converted.notna().mean() == 1.0:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            if na_fixed:
                changelog.append(f"欄位 `{col}`：將 {na_fixed} 筆 Excel 錯誤碼／偽缺失標記轉為標準 NA")
            if num_fmt_fixed:
                changelog.append(f"欄位 `{col}`：修正 {num_fmt_fixed} 筆千分位逗號／全形數字格式")
            if ws_fixed:
                changelog.append(f"欄位 `{col}`：清除 {ws_fixed} 筆多餘空白")

            # Unify case conflicts in categorical columns to the most frequent spelling
            if ctype == COLUMN_TYPE_CATEGORICAL and not pd.api.types.is_numeric_dtype(df[col]):
                valid_str = df[col].dropna().astype(str)
                counts = valid_str.value_counts()
                canonical_map: Dict[str, str] = {}
                for label in counts.index:
                    key = label.lower()
                    if key not in canonical_map:
                        canonical_map[key] = label
                case_fixed = 0
                unified_vals: List[object] = []
                for v in df[col]:
                    if pd.isna(v):
                        unified_vals.append(np.nan)
                    else:
                        sv = str(v)
                        target = canonical_map.get(sv.lower(), sv)
                        if target != sv:
                            case_fixed += 1
                        unified_vals.append(target)
                if case_fixed:
                    df[col] = unified_vals
                    changelog.append(f"欄位 `{col}`：統一 {case_fixed} 筆大小寫不一致的類別標籤")
        else:
            # Replace +/-Inf with NaN in numeric columns
            inf_count = int(np.isinf(series.to_numpy(dtype=float, na_value=0.0)).sum())
            if inf_count > 0:
                df[col] = series.replace([np.inf, -np.inf], np.nan)
                changelog.append(f"欄位 `{col}`：將 {inf_count} 筆 Inf 轉為標準 NA")

    return (df, changelog)


def audit_analysis_assumptions(
    test_type: str,
    processed_df: pd.DataFrame,
    na_info: Dict[str, Any],
    stats_result: Dict[str, Any],
    value_col: Optional[str] = None,
    group_col: Optional[str] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    paired_cols: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """
    Run analysis-specific data & statistical assumption checks (missing rate,
    Shapiro-Wilk normality, Levene homogeneity, small sample sizes).
    """
    notes: List[Dict[str, str]] = []

    orig_n = int(na_info.get("original_n", 0))
    rows_na = int(na_info.get("rows_with_na", 0))
    if orig_n > 0 and (rows_na / orig_n) >= 0.15:
        pct = rows_na / orig_n * 100.0
        notes.append(
            {
                "level": "警告",
                "message": f"本次分析選用欄位缺失比例偏高（{rows_na}/{orig_n} 列，{pct:.1f}%），請留意缺失機制是否造成偏誤。",
            }
        )

    def _check_shapiro(arr: np.ndarray, label: str) -> None:
        if 3 <= len(arr) <= 5000 and float(np.std(arr, ddof=1)) > 0:
            _, p_sw = stats.shapiro(arr)
            if float(p_sw) < 0.05:
                notes.append(
                    {
                        "level": "提醒",
                        "message": f"常態性檢定（Shapiro-Wilk）：「{label}」偏離常態分布（p = {p_sw:.4f} < 0.05），若樣本數較小建議留意離群值或搭配無母數檢定判讀。",
                    }
                )

    if test_type == "ttest_one_sample" and value_col:
        arr = processed_df[value_col].dropna().to_numpy(dtype=float)
        _check_shapiro(arr, value_col)

    elif test_type == "ttest_independent" and value_col and group_col:
        sub = stats_result.get("filtered_df", processed_df)
        for grp in stats_result.get("groups", []):
            arr = sub.loc[sub[group_col].astype(str) == str(grp), value_col].to_numpy(dtype=float)
            if len(arr) < 5:
                notes.append(
                    {
                        "level": "警告",
                        "message": f"分組「{grp}」有效樣本數僅 n = {len(arr)}，統計檢定力偏低。",
                    }
                )
            _check_shapiro(arr, str(grp))
        if not stats_result.get("equal_var_assumed", True):
            notes.append(
                {
                    "level": "提醒",
                    "message": "Levene 檢定達顯著（變異數不齊一），報告結果時建議採用 Welch's t-test 數值。",
                }
            )

    elif test_type == "ttest_paired" and paired_cols and len(paired_cols) == 2:
        sub = stats_result.get("filtered_df", processed_df)
        diff = sub[paired_cols[0]].to_numpy(dtype=float) - sub[paired_cols[1]].to_numpy(dtype=float)
        _check_shapiro(diff, f"差值 ({paired_cols[0]} − {paired_cols[1]})")

    elif test_type == "anova_one_way" and value_col and group_col:
        sub = stats_result.get("filtered_df", processed_df)
        for grp in stats_result.get("groups", []):
            arr = sub.loc[sub[group_col].astype(str) == str(grp), value_col].to_numpy(dtype=float)
            if len(arr) < 5:
                notes.append(
                    {
                        "level": "警告",
                        "message": f"ANOVA 分組「{grp}」有效樣本數僅 n = {len(arr)}，請謹慎解讀結果。",
                    }
                )
            _check_shapiro(arr, str(grp))
        lev_tbl = stats_result.get("levene_table")
        if lev_tbl is not None and not lev_tbl.empty and float(lev_tbl["p-value"].iloc[0]) < 0.05:
            notes.append(
                {
                    "level": "警告",
                    "message": f"Levene 變異數同質性檢定達顯著（p = {float(lev_tbl['p-value'].iloc[0]):.4f} < 0.05），各組變異數不齊一，建議留意 ANOVA 假設。",
                }
            )

    elif test_type == "correlation" and x_col and y_col:
        sub = stats_result.get("filtered_df", processed_df)
        if stats_result.get("method") == "pearson":
            _check_shapiro(sub[x_col].to_numpy(dtype=float), x_col)
            _check_shapiro(sub[y_col].to_numpy(dtype=float), y_col)

    return notes
