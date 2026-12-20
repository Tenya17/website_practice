"""Module 03: Missing-value cleaning engine (Auto Mode & Custom Mode with per-column Drop NA selection)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from modules.data_handler import COLUMN_TYPE_CATEGORICAL, COLUMN_TYPE_NUMERIC


ACTION_KEEP = "keep"
ACTION_DROP_ROWS = "drop_rows"
ACTION_MEAN = "mean"
ACTION_MEDIAN = "median"
ACTION_MODE = "mode"
ACTION_CUSTOM = "custom"

CUSTOM_ACTION_LABELS: Dict[str, str] = {
    ACTION_KEEP: "保留不處理（分析時再處理）",
    ACTION_DROP_ROWS: "去除此欄缺失列 (Drop NA)",
    ACTION_MEAN: "平均數填補 (Mean)",
    ACTION_MEDIAN: "中位數填補 (Median)",
    ACTION_MODE: "眾數填補 (Mode)",
    ACTION_CUSTOM: "指定常數填補 (Custom)",
}


def build_missing_profile(
    df: pd.DataFrame,
    col_types: Dict[str, str],
) -> pd.DataFrame:
    """Build a per-column missing-value profile with automatic recommended strategy."""
    total_rows = len(df)
    rows: List[Dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        na_count = int(series.isna().sum())
        valid_count = total_rows - na_count
        na_pct = (na_count / total_rows * 100.0) if total_rows > 0 else 0.0
        ctype = col_types.get(col, COLUMN_TYPE_CATEGORICAL)

        rec_action, rec_reason = recommend_column_strategy(series, ctype)
        rows.append(
            {
                "欄位名稱": col,
                "型態": ctype,
                "有效筆數": valid_count,
                "缺失筆數": na_count,
                "缺失比例 (%)": round(na_pct, 2),
                "自動建議策略": rec_reason if na_count > 0 else "無缺失（無需處理）",
                "_rec_action": rec_action if na_count > 0 else ACTION_KEEP,
            }
        )

    return pd.DataFrame(rows)


def recommend_column_strategy(
    series: pd.Series,
    col_type: str,
) -> Tuple[str, str]:
    """
    Recommend an appropriate biostatistics cleaning strategy for a single column:
      - Numeric: Shapiro-Wilk / skewness check -> Median if skewed/non-normal, else Mean
      - Categorical: Mode imputation
    """
    na_count = int(series.isna().sum())
    if na_count == 0:
        return (ACTION_KEEP, "無缺失")

    if col_type == COLUMN_TYPE_NUMERIC:
        nums = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
        if len(nums) == 0:
            return (ACTION_KEEP, "全為空值，建議移除此欄")
        is_skewed = False
        if len(nums) >= 3 and float(np.std(nums, ddof=1)) > 0:
            skew_val = float(stats.skew(nums))
            if abs(skew_val) >= 1.0:
                is_skewed = True
            elif len(nums) <= 5000:
                _, p_sw = stats.shapiro(nums)
                if float(p_sw) < 0.05:
                    is_skewed = True
        if is_skewed:
            med = float(np.median(nums))
            return (ACTION_MEDIAN, f"中位數填補 (偏態分布, Median={med:.4g})")
        mean = float(np.mean(nums))
        return (ACTION_MEAN, f"平均數填補 (近似常態, Mean={mean:.4g})")

    non_null = series.dropna()
    if len(non_null) == 0:
        return (ACTION_KEEP, "全為空值，建議移除此欄")
    mode_val = non_null.mode().iloc[0]
    return (ACTION_MODE, f"眾數填補 (Mode={mode_val})")


def apply_auto_missing_clean(
    df: pd.DataFrame,
    col_types: Dict[str, str],
    auto_policy: str = "smart_impute",
    drop_col_threshold_pct: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Automatic Missing-Value Cleaning Mode.

    auto_policy:
      - 'smart_impute': Drop columns exceeding drop_col_threshold_pct (if set),
                        then impute numeric columns via Mean (normal) or Median (skewed),
                        and categorical columns via Mode.
      - 'drop_all_na': Drop columns exceeding drop_col_threshold_pct (if set),
                       then remove any rows containing missing values (Complete-case analysis).
    """
    out = df.copy()
    orig_rows = len(out)
    orig_cols = out.shape[1]
    orig_na_cells = int(out.isna().sum().sum())
    logs: List[str] = []
    dropped_cols: List[str] = []

    # Step 1: Optionally drop columns with excessive missingness
    if drop_col_threshold_pct is not None and orig_rows > 0:
        for col in list(out.columns):
            pct = float(out[col].isna().mean() * 100.0)
            if pct >= drop_col_threshold_pct:
                dropped_cols.append(col)
        if dropped_cols:
            out = out.drop(columns=dropped_cols)
            logs.append(f"剔除缺失率 ≥ {drop_col_threshold_pct:.0f}% 之欄位：{', '.join(dropped_cols)}")

    # Step 2: Apply chosen auto policy
    if auto_policy == "drop_all_na":
        before = len(out)
        out = out.dropna().reset_index(drop=True)
        removed = before - len(out)
        logs.append(f"自動完整案例清理（Drop NA）：移除 {removed} 列含缺失值資料，保留 {len(out)} 列")
    else:
        for col in out.columns:
            na_cnt = int(out[col].isna().sum())
            if na_cnt == 0:
                continue
            ctype = col_types.get(col, COLUMN_TYPE_CATEGORICAL)
            rec_action, _ = recommend_column_strategy(out[col], ctype)

            if rec_action == ACTION_MEAN:
                vals = pd.to_numeric(out[col], errors="coerce")
                fill_val = float(vals.mean())
                out[col] = vals.fillna(fill_val)
                logs.append(f"欄位 `{col}`：自動以平均數 ({fill_val:.4g}) 填補 {na_cnt} 筆")
            elif rec_action == ACTION_MEDIAN:
                vals = pd.to_numeric(out[col], errors="coerce")
                fill_val = float(vals.median())
                out[col] = vals.fillna(fill_val)
                logs.append(f"欄位 `{col}`：自動以中位數 ({fill_val:.4g}) 填補 {na_cnt} 筆")
            elif rec_action == ACTION_MODE:
                modes = out[col].dropna().mode()
                if len(modes) > 0:
                    fill_val = modes.iloc[0]
                    out[col] = out[col].fillna(fill_val)
                    logs.append(f"欄位 `{col}`：自動以眾數 ({fill_val}) 填補 {na_cnt} 筆")

    summary: Dict[str, Any] = {
        "mode": "自動模式",
        "original_rows": orig_rows,
        "final_rows": len(out),
        "removed_rows": orig_rows - len(out),
        "original_cols": orig_cols,
        "final_cols": out.shape[1],
        "dropped_cols": dropped_cols,
        "original_na_cells": orig_na_cells,
        "remaining_na_cells": int(out.isna().sum().sum()),
        "logs": logs or ["資料中無缺失值，未進行更動。"],
    }
    return (out, summary)


def apply_custom_missing_clean(
    df: pd.DataFrame,
    col_types: Dict[str, str],
    drop_na_cols: List[str],
    drop_entire_cols: Optional[List[str]] = None,
    per_col_actions: Optional[Dict[str, str]] = None,
    custom_fill_values: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Custom Missing-Value Cleaning Mode:
      1. Drop any user-selected entire columns (drop_entire_cols)
      2. Drop rows where ANY column in `drop_na_cols` is missing (plus any column set to ACTION_DROP_ROWS)
      3. Apply per-column imputation strategies (`mean`, `median`, `mode`, `custom`, or `keep`)
    """
    out = df.copy()
    orig_rows = len(out)
    orig_cols = out.shape[1]
    orig_na_cells = int(out.isna().sum().sum())
    logs: List[str] = []

    drop_entire_cols = [c for c in (drop_entire_cols or []) if c in out.columns]
    if drop_entire_cols:
        out = out.drop(columns=drop_entire_cols)
        logs.append(f"移除整欄：{', '.join(drop_entire_cols)}")

    # Combine primary selected Drop-NA columns + any column explicitly set to ACTION_DROP_ROWS
    per_col_actions = per_col_actions or {}
    custom_fill_values = custom_fill_values or {}

    effective_drop_cols = list(
        dict.fromkeys(
            [c for c in drop_na_cols if c in out.columns]
            + [c for c, act in per_col_actions.items() if act == ACTION_DROP_ROWS and c in out.columns]
        )
    )
    if effective_drop_cols:
        before = len(out)
        out = out.dropna(subset=effective_drop_cols).reset_index(drop=True)
        removed = before - len(out)
        logs.append(
            f"依指定欄位去除缺失列（{', '.join(effective_drop_cols)}）：移除 {removed} 列，保留 {len(out)} 列"
        )

    # Apply per-column fill strategies on remaining missing cells
    for col, act in per_col_actions.items():
        if col not in out.columns or act in (ACTION_KEEP, ACTION_DROP_ROWS):
            continue
        na_cnt = int(out[col].isna().sum())
        if na_cnt == 0:
            continue
        ctype = col_types.get(col, COLUMN_TYPE_CATEGORICAL)

        if act == ACTION_MEAN and ctype == COLUMN_TYPE_NUMERIC:
            vals = pd.to_numeric(out[col], errors="coerce")
            if vals.notna().any():
                fv = float(vals.mean())
                out[col] = vals.fillna(fv)
                logs.append(f"欄位 `{col}`：以平均數 ({fv:.4g}) 填補 {na_cnt} 筆")
        elif act == ACTION_MEDIAN and ctype == COLUMN_TYPE_NUMERIC:
            vals = pd.to_numeric(out[col], errors="coerce")
            if vals.notna().any():
                fv = float(vals.median())
                out[col] = vals.fillna(fv)
                logs.append(f"欄位 `{col}`：以中位數 ({fv:.4g}) 填補 {na_cnt} 筆")
        elif act == ACTION_MODE:
            modes = out[col].dropna().mode()
            if len(modes) > 0:
                fv = modes.iloc[0]
                out[col] = out[col].fillna(fv)
                logs.append(f"欄位 `{col}`：以眾數 ({fv}) 填補 {na_cnt} 筆")
        elif act == ACTION_CUSTOM:
            raw_fill = str(custom_fill_values.get(col, "")).strip()
            if raw_fill != "":
                if ctype == COLUMN_TYPE_NUMERIC:
                    try:
                        fv_num = float(raw_fill)
                        vals = pd.to_numeric(out[col], errors="coerce")
                        out[col] = vals.fillna(fv_num)
                        logs.append(f"欄位 `{col}`：以自訂數值 ({fv_num:g}) 填補 {na_cnt} 筆")
                    except ValueError:
                        raise ValueError(f"欄位「{col}」為數值型態，自訂填補值「{raw_fill}」不是有效數字。")
                else:
                    out[col] = out[col].fillna(raw_fill)
                    logs.append(f"欄位 `{col}`：以自訂文字 ({raw_fill}) 填補 {na_cnt} 筆")

    summary: Dict[str, Any] = {
        "mode": "自訂模式",
        "original_rows": orig_rows,
        "final_rows": len(out),
        "removed_rows": orig_rows - len(out),
        "original_cols": orig_cols,
        "final_cols": out.shape[1],
        "dropped_cols": drop_entire_cols,
        "drop_na_cols": effective_drop_cols,
        "original_na_cells": orig_na_cells,
        "remaining_na_cells": int(out.isna().sum().sum()),
        "logs": logs or ["未套用任何更動。"],
    }
    return (out, summary)
