"""Module 01: Data loading, column type inference, manual override, and missing value handling."""

from __future__ import annotations

import datetime
import io
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


COLUMN_TYPE_NUMERIC = "Numeric"
COLUMN_TYPE_CATEGORICAL = "Categorical"


def get_excel_sheet_names(file_bytes: bytes, file_name: str) -> List[str]:
    """Return sheet names for an uploaded Excel (.xlsx or .xls) file."""
    lower_name = file_name.lower()
    engine = "xlrd" if lower_name.endswith(".xls") else "openpyxl"
    excel_file = pd.ExcelFile(io.BytesIO(file_bytes), engine=engine)
    return list(excel_file.sheet_names)


def load_dataframe(
    file_bytes: bytes,
    file_name: str,
    sheet_name: Optional[str] = None,
) -> pd.DataFrame:
    """Load CSV, XLSX, or XLS bytes into a pandas DataFrame."""
    lower_name = file_name.lower()
    if lower_name.endswith(".csv"):
        # Try common encodings for English and Traditional Chinese CSV files
        last_err: Optional[Exception] = None
        for encoding in ("utf-8-sig", "utf-8", "cp950", "big5", "latin1"):
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
                return _clean_column_names(df)
            except UnicodeDecodeError as exc:
                last_err = exc
                continue
        raise ValueError(f"無法解析 CSV 編碼，請確認檔案編碼為 UTF-8 或 Big5。錯誤訊息：{last_err}")

    if lower_name.endswith(".xlsx") or lower_name.endswith(".xls"):
        engine = "xlrd" if lower_name.endswith(".xls") else "openpyxl"
        target_sheet = 0 if sheet_name is None else sheet_name
        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=target_sheet, engine=engine)
        return _clean_column_names(df)

    raise ValueError("不支援的檔案格式，請上傳 .csv、.xlsx 或 .xls 檔案。")


def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure column names are clean strings without leading/trailing whitespace."""
    df = df.copy()
    cleaned = [str(c).strip() for c in df.columns]
    # Deduplicate column names if needed
    seen: Dict[str, int] = {}
    unique_cols: List[str] = []
    for name in cleaned:
        if name in seen:
            seen[name] += 1
            unique_cols.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            unique_cols.append(name)
    df.columns = unique_cols
    # Normalize mixed object columns containing raw Python datetime/date/time objects (prevents PyArrow st.dataframe errors on Excel uploads)
    for col in df.columns:
        s = df[col]
        if s.dtype == "object":
            non_na = s.dropna()
            if not non_na.empty and non_na.map(lambda v: isinstance(v, (datetime.datetime, datetime.date, datetime.time))).any():
                df[col] = s.map(
                    lambda v: (
                        v.strftime("%Y-%m-%d")
                        if isinstance(v, datetime.datetime) and v.hour == 0 and v.minute == 0 and v.second == 0
                        else (v.isoformat(sep=" ") if isinstance(v, datetime.datetime) else (v.isoformat() if isinstance(v, (datetime.date, datetime.time)) else (v if pd.isna(v) else str(v))))
                    )
                )
    return df


def infer_column_types(df: pd.DataFrame) -> Dict[str, str]:
    """Automatically infer whether each column is Numeric or Categorical."""
    col_types: Dict[str, str] = {}
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            col_types[col] = COLUMN_TYPE_CATEGORICAL
        elif pd.api.types.is_numeric_dtype(series):
            col_types[col] = COLUMN_TYPE_NUMERIC
        else:
            # Check if string column is actually numeric values with whitespace
            non_null = series.dropna()
            if len(non_null) > 0:
                converted = pd.to_numeric(non_null, errors="coerce")
                if converted.notna().mean() >= 0.95:
                    col_types[col] = COLUMN_TYPE_NUMERIC
                else:
                    col_types[col] = COLUMN_TYPE_CATEGORICAL
            else:
                col_types[col] = COLUMN_TYPE_CATEGORICAL
    return col_types


def apply_column_types(df: pd.DataFrame, col_types: Dict[str, str]) -> pd.DataFrame:
    """Apply user-confirmed column types (Numeric vs Categorical) to a DataFrame."""
    typed_df = df.copy()
    for col, ctype in col_types.items():
        if col not in typed_df.columns:
            continue
        if ctype == COLUMN_TYPE_NUMERIC:
            typed_df[col] = pd.to_numeric(typed_df[col], errors="coerce")
        else:
            typed_df[col] = _to_clean_categorical_series(typed_df[col])
    return typed_df


def _to_clean_categorical_series(series: pd.Series) -> pd.Series:
    """Convert a series to clean string labels while preserving NaN as missing."""
    def _fmt(val: object) -> object:
        if pd.isna(val):
            return np.nan
        if isinstance(val, (float, np.floating)) and float(val).is_integer():
            return str(int(val))
        return str(val).strip()

    return series.map(_fmt)


def summarize_dataframe(df: pd.DataFrame, col_types: Dict[str, str]) -> pd.DataFrame:
    """Build a summary table of column types, valid N, missing count/%, and unique count."""
    total_rows = len(df)
    records = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        valid_count = total_rows - missing_count
        missing_pct = (missing_count / total_rows * 100.0) if total_rows > 0 else 0.0
        n_unique = int(series.dropna().nunique())
        records.append(
            {
                "欄位名稱": col,
                "判定型態": col_types.get(col, COLUMN_TYPE_CATEGORICAL),
                "有效筆數 (Valid N)": valid_count,
                "缺失值數量 (Missing)": missing_count,
                "缺失比例 (%)": round(missing_pct, 2),
                "不重複值數量": n_unique,
            }
        )
    return pd.DataFrame(records)


def handle_missing_values(
    df: pd.DataFrame,
    selected_cols: List[str],
    col_types: Dict[str, str],
    strategy: str = "drop",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Handle missing values on the selected analysis columns.

    Strategies:
      - 'drop': Drop rows with any NA in selected_cols (pairwise/analysis-subset deletion)
      - 'mean': Impute numeric columns with mean (categorical fallback to mode)
      - 'median': Impute numeric columns with median (categorical fallback to mode)
      - 'mode': Impute all columns with mode

    Returns:
      (processed_subset_df, info_dict)
    """
    unique_cols = list(dict.fromkeys([c for c in selected_cols if c in df.columns]))
    subset = df[unique_cols].copy()
    original_n = len(subset)
    missing_before = int(subset.isna().sum().sum())
    rows_with_na = int(subset.isna().any(axis=1).sum())

    imputed_details: Dict[str, str] = {}

    if strategy == "drop":
        cleaned = subset.dropna(subset=unique_cols).reset_index(drop=True)
    elif strategy in ("mean", "median", "mode"):
        cleaned = subset.copy()
        for col in unique_cols:
            na_count = int(cleaned[col].isna().sum())
            if na_count == 0:
                continue
            ctype = col_types.get(col, COLUMN_TYPE_CATEGORICAL)
            if ctype == COLUMN_TYPE_NUMERIC and strategy == "mean":
                fill_val = cleaned[col].mean()
                if pd.notna(fill_val):
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    imputed_details[col] = f"平均數 ({fill_val:.4g}) 填補 {na_count} 筆"
            elif ctype == COLUMN_TYPE_NUMERIC and strategy == "median":
                fill_val = cleaned[col].median()
                if pd.notna(fill_val):
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    imputed_details[col] = f"中位數 ({fill_val:.4g}) 填補 {na_count} 筆"
            else:
                modes = cleaned[col].dropna().mode()
                if len(modes) > 0:
                    fill_val = modes.iloc[0]
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    method_note = "眾數" if strategy == "mode" else "眾數（類別欄位備援）"
                    imputed_details[col] = f"{method_note} ({fill_val}) 填補 {na_count} 筆"
        # Drop any remaining rows if an entire column was NaN and could not be imputed
        cleaned = cleaned.dropna(subset=unique_cols).reset_index(drop=True)
    else:
        raise ValueError(f"不支援的缺失值處理方式：{strategy}")

    info: Dict[str, object] = {
        "original_n": original_n,
        "included_n": len(cleaned),
        "dropped_n": original_n - len(cleaned),
        "rows_with_na": rows_with_na,
        "missing_cells_before": missing_before,
        "strategy": strategy,
        "imputed_details": imputed_details,
    }
    return cleaned, info
