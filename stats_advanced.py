"""Advanced Biostatistics, Survival, Diagnostic, Study Design & Discretization Engine.

100% pure Python / NumPy / SciPy / Statsmodels implementation (SPSS, GraphPad Prism,
MedCalc & R consistent) — runs natively both in local CPython and browser Pyodide/stlite.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.formula.api import ols

from modules.stats_engine import _mean_ci95, format_p_value, p_to_stars


def _holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down p-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=float)
    order = np.argsort(arr)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(arr[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def _wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (np.nan, np.nan)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


# ===========================================================================
# 1. PARAMETRIC EXPANSIONS: Two-way ANOVA & Repeated-Measures ANOVA
# ===========================================================================

def run_two_way_anova(
    df: pd.DataFrame,
    value_col: str,
    factor_a: str,
    factor_b: str,
) -> Dict[str, Any]:
    """Run Two-way Factorial ANOVA (Type II SS + Partial Eta-Squared + Cell Summary)."""
    if factor_a == factor_b:
        raise ValueError("因子 A 與因子 B 必須選擇兩個不同的類別變數。")

    sub = df[[value_col, factor_a, factor_b]].dropna().copy()
    sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.dropna()
    sub[factor_a] = sub[factor_a].astype(str)
    sub[factor_b] = sub[factor_b].astype(str)

    if len(sub) < 6:
        raise ValueError("二因子變異數分析有效樣本數過少（至少需 6 筆）。")

    levels_a = list(dict.fromkeys(sub[factor_a].tolist()))
    levels_b = list(dict.fromkeys(sub[factor_b].tolist()))
    if len(levels_a) < 2 or len(levels_b) < 2:
        raise ValueError("因子 A 與因子 B 都必須至少包含 2 個有效組別。")

    work = pd.DataFrame(
        {
            "Y": sub[value_col].to_numpy(dtype=float),
            "A": pd.Categorical(sub[factor_a], categories=levels_a),
            "B": pd.Categorical(sub[factor_b], categories=levels_b),
        }
    )
    model = ols("Y ~ C(A) * C(B)", data=work).fit()
    try:
        aov = sm.stats.anova_lm(model, typ=2)
    except Exception:
        aov = sm.stats.anova_lm(model, typ=1)

    ss_err = float(aov.loc["Residual", "sum_sq"])
    df_err = float(aov.loc["Residual", "df"])
    ms_err = ss_err / df_err if df_err > 0 else np.nan

    label_map = {
        "C(A)": f"主效應 A：{factor_a}",
        "C(B)": f"主效應 B：{factor_b}",
        "C(A):C(B)": f"交互作用：{factor_a} × {factor_b}",
    }
    rows: List[Dict[str, Any]] = []
    min_p = 1.0
    for term_key, disp_name in label_map.items():
        if term_key not in aov.index:
            continue
        ss_val = float(aov.loc[term_key, "sum_sq"])
        df_val = int(round(float(aov.loc[term_key, "df"])))
        ms_val = ss_val / df_val if df_val > 0 else np.nan
        f_val = float(aov.loc[term_key, "F"])
        p_val = float(aov.loc[term_key, "PR(>F)"])
        part_eta = ss_val / (ss_val + ss_err) if (ss_val + ss_err) > 0 else np.nan
        min_p = min(min_p, p_val) if not pd.isna(p_val) else min_p
        rows.append(
            {
                "變異來源 (Source)": disp_name,
                "SS (Type II)": ss_val,
                "df": df_val,
                "MS": ms_val,
                "F": f_val,
                "p-value": p_val,
                "p (格式化)": format_p_value(p_val),
                "顯著性": p_to_stars(p_val),
                "Partial η²": part_eta,
            }
        )

    rows.append(
        {
            "變異來源 (Source)": "誤差 (Residual / Error)",
            "SS (Type II)": ss_err,
            "df": int(round(df_err)),
            "MS": ms_err,
            "F": np.nan,
            "p-value": np.nan,
            "p (格式化)": "",
            "顯著性": "",
            "Partial η²": np.nan,
        }
    )
    anova_table = pd.DataFrame(rows)

    # Cell summary table
    cell_rows: List[Dict[str, Any]] = []
    forest_rows: List[Dict[str, Any]] = []
    for la in levels_a:
        for lb in levels_b:
            vals = sub.loc[(sub[factor_a] == la) & (sub[factor_b] == lb), value_col].to_numpy(dtype=float)
            n_c = len(vals)
            mean_c = float(np.mean(vals)) if n_c > 0 else np.nan
            sd_c = float(np.std(vals, ddof=1)) if n_c >= 2 else np.nan
            sem_c = float(stats.sem(vals, ddof=1)) if n_c >= 2 else np.nan
            ci_l, ci_u = _mean_ci95(vals)
            cell_rows.append(
                {
                    factor_a: la,
                    factor_b: lb,
                    "N": n_c,
                    "Mean": mean_c,
                    "SD": sd_c,
                    "SEM": sem_c,
                    "95% CI Lower": ci_l,
                    "95% CI Upper": ci_u,
                }
            )
            if n_c >= 2 and np.isfinite(ci_l) and np.isfinite(ci_u):
                forest_rows.append(
                    {
                        "Label": f"{la} | {lb} (n={n_c})",
                        "Estimate": mean_c,
                        "CI_Low": ci_l,
                        "CI_High": ci_u,
                        "P_Value": np.nan,
                        "Display_Text": f"{mean_c:.2f} [{ci_l:.2f}, {ci_u:.2f}]",
                    }
                )

    cell_table = pd.DataFrame(cell_rows)
    p_inter = float(anova_table.iloc[2]["p-value"]) if len(anova_table) >= 4 else min_p
    is_sig = min_p < 0.05
    stars = p_to_stars(min_p)
    headline = (
        f"Significant Two-way ANOVA · min p = {format_p_value(min_p)} ({stars})"
        if is_sig
        else f"Not Significant · min p = {format_p_value(min_p)} (ns)"
    )
    detail = (
        f"<code>{factor_a}</code> p = {format_p_value(float(anova_table.iloc[0]['p-value']))} · "
        f"<code>{factor_b}</code> p = {format_p_value(float(anova_table.iloc[1]['p-value']))} · "
        f"交互作用 p = <code>{format_p_value(p_inter)}</code>"
    )

    return {
        "test_type": "anova_two_way",
        "anova_table": anova_table,
        "cell_table": cell_table,
        "factor_a": factor_a,
        "factor_b": factor_b,
        "value_col": value_col,
        "levels_a": levels_a,
        "levels_b": levels_b,
        "p_value": min_p,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": headline,
        "sig_detail": detail,
        "filtered_df": sub,
        "forest_df": pd.DataFrame(forest_rows),
        "forest_meta": {"null_value": float(sub[value_col].mean()), "log_scale": False, "x_label": f"{value_col} (Mean & 95% CI)"},
        "tables": [
            {"caption": "各組細格描述性統計 (Cell Means & 95% CI)", "df": cell_table, "show_index": False},
            {"caption": "二因子變異數分析表 (Type II SS & Partial η²)", "df": anova_table, "show_index": False},
        ],
    }


def run_repeated_measures_anova(
    df: pd.DataFrame,
    measure_cols: List[str],
) -> Dict[str, Any]:
    """Run One-way Repeated-Measures ANOVA with Greenhouse-Geisser sphericity correction & Holm post-hoc."""
    if len(measure_cols) < 2:
        raise ValueError("重複測量變異數分析至少需要選擇 2 個重複量測數值欄位。")

    sub = df[measure_cols].apply(pd.to_numeric, errors="coerce").dropna()
    n, k = sub.shape
    if n < 3:
        raise ValueError("重複測量變異數分析至少需要 3 位完整配對受試者（N ≥ 3）。")

    mat = sub.to_numpy(dtype=float)
    grand_mean = float(np.mean(mat))
    subj_means = np.mean(mat, axis=1)
    cond_means = np.mean(mat, axis=0)

    ss_total = float(np.sum((mat - grand_mean) ** 2))
    ss_subjects = float(k * np.sum((subj_means - grand_mean) ** 2))
    ss_cond = float(n * np.sum((cond_means - grand_mean) ** 2))
    ss_error = max(0.0, ss_total - ss_subjects - ss_cond)

    df_cond = k - 1
    df_error = (n - 1) * (k - 1)
    ms_cond = ss_cond / df_cond
    ms_error = ss_error / df_error if df_error > 0 else np.nan
    f_stat = (ms_cond / ms_error) if (ms_error and ms_error > 0) else np.nan
    p_uncorr = float(stats.f.sf(f_stat, df_cond, df_error)) if np.isfinite(f_stat) else np.nan
    partial_eta = ss_cond / (ss_cond + ss_error) if (ss_cond + ss_error) > 0 else np.nan

    # Exact Greenhouse-Geisser epsilon from double-centered covariance matrix
    cov_mat = np.cov(mat, rowvar=False, ddof=1)
    row_m = np.mean(cov_mat, axis=1, keepdims=True)
    col_m = np.mean(cov_mat, axis=0, keepdims=True)
    tot_m = float(np.mean(cov_mat))
    s_centered = cov_mat - row_m - col_m + tot_m
    tr_s = float(np.trace(s_centered))
    tr_s2 = float(np.sum(s_centered ** 2))
    if k > 2 and tr_s2 > 0:
        gg_eps = float(np.clip((tr_s ** 2) / ((k - 1) * tr_s2), 1.0 / (k - 1), 1.0))
    else:
        gg_eps = 1.0

    df_cond_gg = gg_eps * df_cond
    df_error_gg = gg_eps * df_error
    p_gg = float(stats.f.sf(f_stat, df_cond_gg, df_error_gg)) if np.isfinite(f_stat) else np.nan

    cond_rows: List[Dict[str, Any]] = []
    forest_rows: List[Dict[str, Any]] = []
    for idx, col in enumerate(measure_cols):
        vals = mat[:, idx]
        ci_l, ci_u = _mean_ci95(vals)
        mean_v = float(np.mean(vals))
        cond_rows.append(
            {
                "時間點 / 條件": col,
                "N": n,
                "Mean": mean_v,
                "SD": float(np.std(vals, ddof=1)),
                "SEM": float(stats.sem(vals, ddof=1)),
                "95% CI Lower": ci_l,
                "95% CI Upper": ci_u,
                "Median": float(np.median(vals)),
            }
        )
        forest_rows.append(
            {
                "Label": col,
                "Estimate": mean_v,
                "CI_Low": ci_l,
                "CI_High": ci_u,
                "P_Value": np.nan,
                "Display_Text": f"{mean_v:.2f} [{ci_l:.2f}, {ci_u:.2f}]",
            }
        )

    anova_table = pd.DataFrame(
        [
            {
                "變異來源": "條件 / 時間點 (Sphericity Assumed)",
                "SS": ss_cond,
                "df": float(df_cond),
                "MS": ms_cond,
                "F": f_stat,
                "p-value": p_uncorr,
                "p (格式化)": format_p_value(p_uncorr),
                "顯著性": p_to_stars(p_uncorr),
                "Partial η²": partial_eta,
                "GG ε": gg_eps,
            },
            {
                "變異來源": "條件 / 時間點 (Greenhouse-Geisser 校正)",
                "SS": ss_cond,
                "df": round(df_cond_gg, 3),
                "MS": ss_cond / df_cond_gg if df_cond_gg > 0 else np.nan,
                "F": f_stat,
                "p-value": p_gg,
                "p (格式化)": format_p_value(p_gg),
                "顯著性": p_to_stars(p_gg),
                "Partial η²": partial_eta,
                "GG ε": gg_eps,
            },
            {
                "變異來源": "受試者內誤差 (Error)",
                "SS": ss_error,
                "df": float(df_error),
                "MS": ms_error,
                "F": np.nan,
                "p-value": np.nan,
                "p (格式化)": "",
                "顯著性": "",
                "Partial η²": np.nan,
                "GG ε": np.nan,
            },
        ]
    )

    # Pairwise paired t-tests with Holm-Bonferroni adjustment
    pair_raw: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = mat[:, i] - mat[:, j]
            sd_d = float(np.std(diff, ddof=1))
            if sd_d == 0.0:
                t_val, p_pair = (0.0, 1.0)
            else:
                t_res = stats.ttest_rel(mat[:, i], mat[:, j])
                t_val, p_pair = float(t_res.statistic), float(t_res.pvalue)
            ci_l, ci_u = _mean_ci95(diff)
            raw_ps.append(p_pair)
            pair_raw.append(
                {
                    "條件 1": measure_cols[i],
                    "條件 2": measure_cols[j],
                    "Mean Diff (1-2)": float(np.mean(diff)),
                    "95% CI Lower": ci_l,
                    "95% CI Upper": ci_u,
                    "t": t_val,
                    "df": n - 1,
                    "原始 p": p_pair,
                }
            )
    adj_ps = _holm_adjust(raw_ps)
    for row, p_adj in zip(pair_raw, adj_ps):
        row["Holm 校正 p"] = format_p_value(p_adj)
        row["顯著性"] = p_to_stars(p_adj)
    posthoc_table = pd.DataFrame(pair_raw)

    is_sig = p_gg < 0.05
    stars = p_to_stars(p_gg)
    headline = (
        f"Significant RM-ANOVA (GG) · p = {format_p_value(p_gg)} ({stars})"
        if is_sig
        else f"Not Significant (GG) · p = {format_p_value(p_gg)} (ns)"
    )
    detail = (
        f"<code>F({df_cond_gg:.2f}, {df_error_gg:.2f}) = {f_stat:.3f}</code> · "
        f"<code>Partial η² = {partial_eta:.3f}</code> · <code>GG ε = {gg_eps:.3f}</code>"
    )

    return {
        "test_type": "anova_rm",
        "cols": measure_cols,
        "p_value": p_gg,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": headline,
        "sig_detail": detail,
        "filtered_df": sub,
        "forest_df": pd.DataFrame(forest_rows),
        "forest_meta": {"null_value": grand_mean, "log_scale": False, "x_label": "Mean & 95% CI across Conditions"},
        "tables": [
            {"caption": "各重複量測條件描述性統計", "df": pd.DataFrame(cond_rows), "show_index": False},
            {"caption": "重複測量變異數分析表（含 Greenhouse-Geisser 球形校正）", "df": anova_table, "show_index": False},
            {"caption": "成對事後比較表 (Holm-Bonferroni 校正)", "df": posthoc_table, "show_index": False},
        ],
    }


# ===========================================================================
# 2. NON-PARAMETRIC TESTS
# ===========================================================================

def run_wilcoxon_one_sample(
    df: pd.DataFrame,
    value_col: str,
    hyp_median: float = 0.0,
) -> Dict[str, Any]:
    """One-sample Wilcoxon Signed-Rank Test against a hypothetical median."""
    vals = pd.to_numeric(df[value_col], errors="coerce").dropna().to_numpy(dtype=float)
    n = len(vals)
    if n < 3:
        raise ValueError("單一樣本 Wilcoxon 符號等級檢定至少需要 3 筆有效數值。")

    diffs = vals - hyp_median
    non_zero = diffs[diffs != 0]
    if len(non_zero) == 0:
        raise ValueError("所有觀測值均等於檢定中位數，無法執行 Wilcoxon 符號等級檢定。")

    res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
    w_stat = float(res.statistic)
    p_val = float(res.pvalue)
    n_eff = len(non_zero)
    total_ranks = n_eff * (n_eff + 1) / 2.0
    pos_sum = float(np.sum(stats.rankdata(np.abs(non_zero))[non_zero > 0]))
    neg_sum = total_ranks - pos_sum
    r_rb = (pos_sum - neg_sum) / total_ranks if total_ranks > 0 else np.nan

    q1, med, q3 = [float(x) for x in np.percentile(vals, [25, 50, 75])]
    summary_df = pd.DataFrame(
        [
            {
                "變數": value_col,
                "N": n,
                "Median": med,
                "Q1": q1,
                "Q3": q3,
                "IQR": q3 - q1,
                "檢定中位數 (M₀)": hyp_median,
                "中位數差 (Median - M₀)": med - hyp_median,
            }
        ]
    )
    res_df = pd.DataFrame(
        [
            {
                "檢定方法": "One-sample Wilcoxon Signed-Rank",
                "W 統計量": w_stat,
                "有效非零樣本數": n_eff,
                "正等級和 (W+)": pos_sum,
                "負等級和 (W-)": neg_sum,
                "p-value": p_val,
                "p (格式化)": format_p_value(p_val),
                "顯著性": p_to_stars(p_val),
                "Rank-Biserial r": r_rb,
            }
        ]
    )
    is_sig = p_val < 0.05
    stars = p_to_stars(p_val)
    return {
        "test_type": "wilcoxon_one_sample",
        "popmean": hyp_median,
        "p_value": p_val,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant Wilcoxon · p = {format_p_value(p_val)} ({stars})"
            if is_sig
            else f"Not Significant · p = {format_p_value(p_val)} (ns)"
        ),
        "sig_detail": f"<code>Median = {med:.3f}</code> (IQR {q3 - q1:.3f}) vs M₀ = {hyp_median:g} · <code>W = {w_stat:.1f}</code> · <code>r_rb = {r_rb:.3f}</code>",
        "tables": [
            {"caption": "樣本中位數與四分位距摘要", "df": summary_df, "show_index": False},
            {"caption": "單一樣本 Wilcoxon 符號等級檢定結果", "df": res_df, "show_index": False},
        ],
    }


def run_mann_whitney_test(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    selected_groups: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Two-sample Mann-Whitney U Test with Hodges-Lehmann median difference & 95% CI."""
    sub = df[[value_col, group_col]].dropna().copy()
    sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.dropna()
    sub[group_col] = sub[group_col].astype(str)

    unique_groups = list(dict.fromkeys(sub[group_col].tolist()))
    groups = [str(g) for g in selected_groups] if selected_groups else unique_groups
    if len(groups) != 2:
        raise ValueError(f"Mann-Whitney U 檢定需要剛好 2 組比較（目前選取 {len(groups)} 組）。")

    sub = sub[sub[group_col].isin(groups)].copy()
    g1_name, g2_name = groups[0], groups[1]
    x = sub.loc[sub[group_col] == g1_name, value_col].to_numpy(dtype=float)
    y = sub.loc[sub[group_col] == g2_name, value_col].to_numpy(dtype=float)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        raise ValueError("Mann-Whitney U 檢定每組至少需要 2 筆有效觀測值。")

    u_res = stats.mannwhitneyu(x, y, alternative="two-sided")
    u1 = float(u_res.statistic)
    u2 = float(n1 * n2 - u1)
    p_val = float(u_res.pvalue)

    # Tie-corrected Z statistic
    combined = np.concatenate([x, y])
    ranks = stats.rankdata(combined)
    r1_sum = float(np.sum(ranks[:n1]))
    r2_sum = float(np.sum(ranks[n1:]))
    n_tot = n1 + n2
    _, tie_counts = np.unique(combined, return_counts=True)
    tie_term = float(np.sum(tie_counts ** 3 - tie_counts))
    var_u = (n1 * n2 / 12.0) * ((n_tot + 1.0) - tie_term / (n_tot * (n_tot - 1.0)))
    z_stat = (u1 - (n1 * n2 / 2.0)) / np.sqrt(var_u) if var_u > 0 else 0.0

    # Rank-biserial correlation & Hodges-Lehmann median difference (g1 - g2)
    r_rb = (2.0 * u1) / (n1 * n2) - 1.0
    if n1 * n2 <= 250000:
        diffs = np.subtract.outer(x, y).ravel()
        diffs.sort()
        hl_est = float(np.median(diffs))
        k_offset = int(np.floor(n1 * n2 / 2.0 - 1.959964 * np.sqrt(max(var_u, 1.0)) - 0.5))
        k_low = max(0, k_offset)
        k_high = min(len(diffs) - 1, len(diffs) - 1 - k_low)
        hl_low, hl_high = float(diffs[k_low]), float(diffs[k_high])
    else:
        hl_est = float(np.median(x) - np.median(y))
        hl_low, hl_high = (np.nan, np.nan)

    grp_rows = []
    for g_name, arr, r_sum in ((g1_name, x, r1_sum), (g2_name, y, r2_sum)):
        q1, med, q3 = [float(v) for v in np.percentile(arr, [25, 50, 75])]
        grp_rows.append(
            {
                "分組": g_name,
                "N": len(arr),
                "Median": med,
                "Q1": q1,
                "Q3": q3,
                "IQR": q3 - q1,
                "Mean Rank (平均等級)": r_sum / len(arr),
                "Sum of Ranks (等級和)": r_sum,
            }
        )

    res_table = pd.DataFrame(
        [
            {
                "檢定方法": "Mann-Whitney U Test",
                "Mann-Whitney U": min(u1, u2),
                f"U ({g1_name})": u1,
                "Z (含同分校正)": z_stat,
                "p-value": p_val,
                "p (格式化)": format_p_value(p_val),
                "顯著性": p_to_stars(p_val),
                "Hodges-Lehmann 中位數差": hl_est,
                "95% CI Lower (HL)": hl_low,
                "95% CI Upper (HL)": hl_high,
                "Rank-Biserial r": r_rb,
            }
        ]
    )

    forest_df = pd.DataFrame(
        [
            {
                "Label": f"{g1_name} vs {g2_name} (HL Median Diff)",
                "Estimate": hl_est,
                "CI_Low": hl_low,
                "CI_High": hl_high,
                "P_Value": p_val,
                "Display_Text": f"{hl_est:.3f} [{hl_low:.3f}, {hl_high:.3f}]",
            }
        ]
    )

    is_sig = p_val < 0.05
    stars = p_to_stars(p_val)
    return {
        "test_type": "mann_whitney",
        "groups": groups,
        "recommended_p": p_val,
        "recommended_stars": stars,
        "p_value": p_val,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant Mann-Whitney U · p = {format_p_value(p_val)} ({stars})"
            if is_sig
            else f"Not Significant · p = {format_p_value(p_val)} (ns)"
        ),
        "sig_detail": (
            f"<code>U = {min(u1, u2):.1f}</code> · <code>Z = {z_stat:.3f}</code> · "
            f"HL ΔMedian = <code>{hl_est:.3f}</code> [{hl_low:.3f}, {hl_high:.3f}] · <code>r_rb = {r_rb:.3f}</code>"
        ),
        "filtered_df": sub,
        "forest_df": forest_df,
        "forest_meta": {"null_value": 0.0, "log_scale": False, "x_label": f"Hodges-Lehmann Median Difference ({value_col})"},
        "tables": [
            {"caption": "各組中位數、四分位距與平均等級表", "df": pd.DataFrame(grp_rows), "show_index": False},
            {"caption": "Mann-Whitney U 無母數檢定結果", "df": res_table, "show_index": False},
        ],
    }


def run_wilcoxon_paired_test(
    df: pd.DataFrame,
    col1: str,
    col2: str,
) -> Dict[str, Any]:
    """Paired Wilcoxon Signed-Rank Test."""
    sub = df[[col1, col2]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(sub)
    if n < 3:
        raise ValueError("成對樣本 Wilcoxon 檢定至少需要 3 筆有效成對資料。")

    v1 = sub[col1].to_numpy(dtype=float)
    v2 = sub[col2].to_numpy(dtype=float)
    diffs = v1 - v2
    non_zero = diffs[diffs != 0]
    if len(non_zero) == 0:
        raise ValueError(f"「{col1}」與「{col2}」所有配對差值皆為 0，無法執行檢定。")

    res = stats.wilcoxon(v1, v2, zero_method="wilcox", alternative="two-sided")
    w_stat = float(res.statistic)
    p_val = float(res.pvalue)

    n_eff = len(non_zero)
    total_ranks = n_eff * (n_eff + 1) / 2.0
    pos_sum = float(np.sum(stats.rankdata(np.abs(non_zero))[non_zero > 0]))
    neg_sum = total_ranks - pos_sum
    r_rb = (pos_sum - neg_sum) / total_ranks if total_ranks > 0 else np.nan

    grp_rows = []
    for name, arr in ((col1, v1), (col2, v2), (f"差值 ({col1} - {col2})", diffs)):
        q1, med, q3 = [float(x) for x in np.percentile(arr, [25, 50, 75])]
        grp_rows.append(
            {"條件": name, "N": n, "Median": med, "Q1": q1, "Q3": q3, "IQR": q3 - q1, "Mean": float(np.mean(arr))}
        )

    res_table = pd.DataFrame(
        [
            {
                "檢定方法": "Paired Wilcoxon Signed-Rank",
                "配對比較": f"{col1} vs {col2}",
                "N (總配對)": n,
                "非零差值對數": n_eff,
                "W 統計量": w_stat,
                "W+ (正等級和)": pos_sum,
                "W- (負等級和)": neg_sum,
                "p-value": p_val,
                "p (格式化)": format_p_value(p_val),
                "顯著性": p_to_stars(p_val),
                "Rank-Biserial r": r_rb,
            }
        ]
    )

    is_sig = p_val < 0.05
    stars = p_to_stars(p_val)
    return {
        "test_type": "wilcoxon_paired",
        "cols": [col1, col2],
        "p_value": p_val,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant Paired Wilcoxon · p = {format_p_value(p_val)} ({stars})"
            if is_sig
            else f"Not Significant · p = {format_p_value(p_val)} (ns)"
        ),
        "sig_detail": f"<code>W = {w_stat:.1f}</code> · Median Diff = <code>{float(np.median(diffs)):.3f}</code> · <code>r_rb = {r_rb:.3f}</code>",
        "filtered_df": sub,
        "tables": [
            {"caption": "成對條件中位數與四分位距摘要", "df": pd.DataFrame(grp_rows), "show_index": False},
            {"caption": "成對樣本 Wilcoxon 符號等級檢定結果", "df": res_table, "show_index": False},
        ],
    }


def run_kruskal_wallis_test(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
) -> Dict[str, Any]:
    """Kruskal-Wallis H Test with Epsilon-squared & Tie-corrected Dunn's Post-hoc Test."""
    sub = df[[value_col, group_col]].dropna().copy()
    sub[value_col] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.dropna()
    sub[group_col] = sub[group_col].astype(str)

    groups = list(dict.fromkeys(sub[group_col].tolist()))
    if len(groups) < 2:
        raise ValueError("Kruskal-Wallis 檢定至少需要 2 個分組。")

    arrays = [sub.loc[sub[group_col] == g, value_col].to_numpy(dtype=float) for g in groups]
    if any(len(a) < 2 for a in arrays):
        raise ValueError("Kruskal-Wallis 檢定每個分組至少需要 2 筆有效資料。")

    h_stat, p_val = stats.kruskal(*arrays)
    h_stat, p_val = float(h_stat), float(p_val)
    n_tot = len(sub)
    k = len(groups)
    df_kw = k - 1
    eps_sq = h_stat / ((n_tot ** 2 - 1.0) / (n_tot + 1.0)) if n_tot > 1 else np.nan
    eta_sq_h = max(0.0, (h_stat - k + 1.0) / (n_tot - k)) if n_tot > k else np.nan

    all_vals = sub[value_col].to_numpy(dtype=float)
    all_ranks = stats.rankdata(all_vals)
    sub = sub.copy()
    sub["_rank"] = all_ranks

    grp_rows = []
    mean_ranks: Dict[str, float] = {}
    group_ns: Dict[str, int] = {}
    forest_rows = []
    for g in groups:
        g_sub = sub[sub[group_col] == g]
        arr = g_sub[value_col].to_numpy(dtype=float)
        q1, med, q3 = [float(x) for x in np.percentile(arr, [25, 50, 75])]
        mr = float(g_sub["_rank"].mean())
        mean_ranks[g] = mr
        group_ns[g] = len(arr)
        grp_rows.append(
            {
                "分組": g,
                "N": len(arr),
                "Median": med,
                "Q1": q1,
                "Q3": q3,
                "IQR": q3 - q1,
                "Mean Rank (平均等級)": mr,
            }
        )
        forest_rows.append(
            {
                "Label": f"{g} (Median & IQR)",
                "Estimate": med,
                "CI_Low": q1,
                "CI_High": q3,
                "P_Value": np.nan,
                "Display_Text": f"{med:.2f} [Q1 {q1:.2f}, Q3 {q3:.2f}]",
            }
        )

    kw_table = pd.DataFrame(
        [
            {
                "檢定方法": "Kruskal-Wallis H Test",
                "H (χ²)": h_stat,
                "df": df_kw,
                "p-value": p_val,
                "p (格式化)": format_p_value(p_val),
                "顯著性": p_to_stars(p_val),
                "Epsilon² (ε²)": eps_sq,
                "Eta²_H (η²_H)": eta_sq_h,
            }
        ]
    )

    # Dunn's Multiple Comparison Post-hoc with tie correction & Holm adjustment
    _, tie_counts = np.unique(all_vals, return_counts=True)
    tie_sum = float(np.sum(tie_counts ** 3 - tie_counts))
    sigma2 = (n_tot * (n_tot + 1.0) / 12.0) - (tie_sum / (12.0 * (n_tot - 1.0)))

    dunn_rows: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            g1, g2 = groups[i], groups[j]
            diff_r = mean_ranks[g1] - mean_ranks[g2]
            se_ij = np.sqrt(max(sigma2 * (1.0 / group_ns[g1] + 1.0 / group_ns[g2]), 1e-12))
            z_ij = diff_r / se_ij
            p_ij = float(2.0 * stats.norm.sf(abs(z_ij)))
            raw_ps.append(p_ij)
            dunn_rows.append(
                {
                    "Group 1": g1,
                    "Group 2": g2,
                    "Mean Rank Diff": diff_r,
                    "Dunn Z": float(z_ij),
                    "未校正 p": p_ij,
                }
            )
    adj_ps = _holm_adjust(raw_ps)
    for row, p_adj in zip(dunn_rows, adj_ps):
        row["p-adj (Holm)"] = p_adj
        row["p-adj (格式化)"] = format_p_value(p_adj)
        row["顯著性"] = p_to_stars(p_adj)
        row["是否顯著 (α=0.05)"] = "Yes" if p_adj < 0.05 else "No"
    dunn_table = pd.DataFrame(dunn_rows)

    is_sig = p_val < 0.05
    stars = p_to_stars(p_val)
    n_sig_pairs = int((dunn_table["是否顯著 (α=0.05)"] == "Yes").sum()) if not dunn_table.empty else 0
    return {
        "test_type": "kruskal_wallis",
        "groups": groups,
        "tukey_table": dunn_table,  # compatible with stacked bracket annotator!
        "p_value": p_val,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant Kruskal-Wallis · p = {format_p_value(p_val)} ({stars})"
            if is_sig
            else f"Not Significant · p = {format_p_value(p_val)} (ns)"
        ),
        "sig_detail": (
            f"<code>H({df_kw}) = {h_stat:.3f}</code> · <code>ε² = {eps_sq:.3f}</code> · "
            f"Dunn 事後顯著配對 <code>{n_sig_pairs}</code> 組"
        ),
        "filtered_df": sub.drop(columns=["_rank"]),
        "forest_df": pd.DataFrame(forest_rows),
        "forest_meta": {"null_value": float(np.median(all_vals)), "log_scale": False, "x_label": f"{value_col} (Median & IQR)"},
        "tables": [
            {"caption": "各組中位數、IQR 與平均等級表", "df": pd.DataFrame(grp_rows), "show_index": False},
            {"caption": "Kruskal-Wallis H 檢定結果", "df": kw_table, "show_index": False},
            {"caption": "Dunn 事後兩兩比較表 (Holm-Bonferroni 校正)", "df": dunn_table, "show_index": False},
        ],
    }


def run_friedman_test(
    df: pd.DataFrame,
    measure_cols: List[str],
) -> Dict[str, Any]:
    """Friedman Repeated-Measures Non-parametric Test + Kendall's W + Holm Wilcoxon post-hoc."""
    if len(measure_cols) < 3:
        raise ValueError("Friedman 檢定需要至少 3 個重複量測數值欄位（若為 2 個請用成對 Wilcoxon）。")

    sub = df[measure_cols].apply(pd.to_numeric, errors="coerce").dropna()
    n, k = sub.shape
    if n < 3:
        raise ValueError("Friedman 檢定至少需要 3 位完整配對受試者（N ≥ 3）。")

    arrays = [sub[c].to_numpy(dtype=float) for c in measure_cols]
    chi2_f, p_val = stats.friedmanchisquare(*arrays)
    chi2_f, p_val = float(chi2_f), float(p_val)
    kendall_w = chi2_f / (n * (k - 1.0))

    mat = sub.to_numpy(dtype=float)
    row_ranks = np.vstack([stats.rankdata(mat[i, :]) for i in range(n)])
    mean_ranks = np.mean(row_ranks, axis=0)

    cond_rows = []
    for idx, col in enumerate(measure_cols):
        vals = mat[:, idx]
        q1, med, q3 = [float(x) for x in np.percentile(vals, [25, 50, 75])]
        cond_rows.append(
            {
                "時間點 / 條件": col,
                "N": n,
                "Median": med,
                "Q1": q1,
                "Q3": q3,
                "IQR": q3 - q1,
                "Mean Rank (平均等級)": float(mean_ranks[idx]),
            }
        )

    res_table = pd.DataFrame(
        [
            {
                "檢定方法": "Friedman Test",
                "Friedman χ²": chi2_f,
                "df": k - 1,
                "p-value": p_val,
                "p (格式化)": format_p_value(p_val),
                "顯著性": p_to_stars(p_val),
                "Kendall's W (一致性效果量)": kendall_w,
            }
        ]
    )

    pair_rows: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = mat[:, i] - mat[:, j]
            if np.all(diff == 0):
                w_val, p_ij = (0.0, 1.0)
            else:
                w_res = stats.wilcoxon(diff)
                w_val, p_ij = float(w_res.statistic), float(w_res.pvalue)
            raw_ps.append(p_ij)
            pair_rows.append(
                {
                    "條件 1": measure_cols[i],
                    "條件 2": measure_cols[j],
                    "Median Diff": float(np.median(diff)),
                    "Wilcoxon W": w_val,
                    "原始 p": p_ij,
                }
            )
    for row, p_adj in zip(pair_rows, _holm_adjust(raw_ps)):
        row["Holm 校正 p"] = format_p_value(p_adj)
        row["顯著性"] = p_to_stars(p_adj)

    is_sig = p_val < 0.05
    stars = p_to_stars(p_val)
    return {
        "test_type": "friedman_test",
        "cols": measure_cols,
        "p_value": p_val,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant Friedman Test · p = {format_p_value(p_val)} ({stars})"
            if is_sig
            else f"Not Significant · p = {format_p_value(p_val)} (ns)"
        ),
        "sig_detail": f"<code>χ²({k - 1}) = {chi2_f:.3f}</code> · <code>Kendall's W = {kendall_w:.3f}</code>",
        "filtered_df": sub,
        "tables": [
            {"caption": "各重複量測條件中位數與平均等級", "df": pd.DataFrame(cond_rows), "show_index": False},
            {"caption": "Friedman 無母數重複測量檢定結果", "df": res_table, "show_index": False},
            {"caption": "成對 Wilcoxon 事後比較表 (Holm 校正)", "df": pd.DataFrame(pair_rows), "show_index": False},
        ],
    }


# ===========================================================================
# 3. CATEGORICAL EXPANSIONS: McNemar's Test & Cochran-Armitage Trend Test
# ===========================================================================

def run_mcnemar_test(
    df: pd.DataFrame,
    col1: str,
    col2: str,
) -> Dict[str, Any]:
    """McNemar's Paired 2x2 Categorical Test (Exact Binomial + Continuity-Corrected Chi2 + Paired OR)."""
    sub = df[[col1, col2]].dropna().copy()
    sub[col1] = sub[col1].astype(str)
    sub[col2] = sub[col2].astype(str)

    levels = list(dict.fromkeys(sub[col1].tolist() + sub[col2].tolist()))
    if len(levels) != 2:
        raise ValueError(f"McNemar 配對檢定需要兩個二元類別欄位且共同擁有剛好 2 種狀態（目前偵測到：{levels}）。")

    lv0, lv1 = levels[0], levels[1]
    a = int(((sub[col1] == lv0) & (sub[col2] == lv0)).sum())
    b = int(((sub[col1] == lv0) & (sub[col2] == lv1)).sum())
    c = int(((sub[col1] == lv1) & (sub[col2] == lv0)).sum())
    d = int(((sub[col1] == lv1) & (sub[col2] == lv1)).sum())

    obs_df = pd.DataFrame(
        [[a, b, a + b], [c, d, c + d], [a + c, b + d, a + b + c + d]],
        index=[f"{col1}: {lv0}", f"{col1}: {lv1}", "Total"],
        columns=[f"{col2}: {lv0}", f"{col2}: {lv1}", "Total"],
    )
    raw_obs = pd.DataFrame([[a, b], [c, d]], index=[lv0, lv1], columns=[lv0, lv1])
    raw_obs.index.name = col1
    raw_obs.columns.name = col2

    disc = b + c
    if disc == 0:
        chi2_std, p_std = (0.0, 1.0)
        chi2_cc, p_cc = (0.0, 1.0)
        p_exact = 1.0
    else:
        chi2_std = ((b - c) ** 2) / disc
        p_std = float(stats.chi2.sf(chi2_std, df=1))
        chi2_cc = (max(0.0, abs(b - c) - 1.0) ** 2) / disc
        p_cc = float(stats.chi2.sf(chi2_cc, df=1))
        p_exact = float(stats.binomtest(min(b, c), n=disc, p=0.5, alternative="two-sided").pvalue)

    b_adj = b + 0.5 if (b == 0 or c == 0) else float(b)
    c_adj = c + 0.5 if (b == 0 or c == 0) else float(c)
    paired_or = b_adj / c_adj
    se_ln = np.sqrt(1.0 / b_adj + 1.0 / c_adj)
    or_low = float(np.exp(np.log(paired_or) - 1.959964 * se_ln))
    or_high = float(np.exp(np.log(paired_or) + 1.959964 * se_ln))

    res_table = pd.DataFrame(
        [
            {
                "檢定方法": "McNemar Exact Binomial Test (建議首選)",
                "不一致配對數 (b+c)": disc,
                "χ² 統計量": np.nan,
                "df": np.nan,
                "p-value": p_exact,
                "p (格式化)": format_p_value(p_exact),
                "顯著性": p_to_stars(p_exact),
                "配對勝算比 OR = b/c (95% CI)": f"{paired_or:.3f} [{or_low:.3f}, {or_high:.3f}]",
            },
            {
                "檢定方法": "McNemar χ² (Edwards 連續性校正)",
                "不一致配對數 (b+c)": disc,
                "χ² 統計量": chi2_cc,
                "df": 1,
                "p-value": p_cc,
                "p (格式化)": format_p_value(p_cc),
                "顯著性": p_to_stars(p_cc),
                "配對勝算比 OR = b/c (95% CI)": f"{paired_or:.3f} [{or_low:.3f}, {or_high:.3f}]",
            },
            {
                "檢定方法": "McNemar χ² (未校正)",
                "不一致配對數 (b+c)": disc,
                "χ² 統計量": chi2_std,
                "df": 1,
                "p-value": p_std,
                "p (格式化)": format_p_value(p_std),
                "顯著性": p_to_stars(p_std),
                "配對勝算比 OR = b/c (95% CI)": "—",
            },
        ]
    )

    is_sig = p_exact < 0.05
    stars = p_to_stars(p_exact)
    return {
        "test_type": "mcnemar_test",
        "observed_table": raw_obs,
        "p_value": p_exact,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant McNemar Test · Exact p = {format_p_value(p_exact)} ({stars})"
            if is_sig
            else f"Not Significant · Exact p = {format_p_value(p_exact)} (ns)"
        ),
        "sig_detail": (
            f"Discordant pairs <code>b = {b}, c = {c}</code> · "
            f"Matched <code>OR = {paired_or:.3f}</code> [{or_low:.3f}, {or_high:.3f}]"
        ),
        "filtered_df": sub,
        "forest_df": pd.DataFrame(
            [
                {
                    "Label": f"Matched OR ({col1}→{col2})",
                    "Estimate": paired_or,
                    "CI_Low": or_low,
                    "CI_High": or_high,
                    "P_Value": p_exact,
                    "Display_Text": f"{paired_or:.2f} [{or_low:.2f}, {or_high:.2f}]",
                }
            ]
        ),
        "forest_meta": {"null_value": 1.0, "log_scale": True, "x_label": "Matched-Pairs Odds Ratio (95% CI)"},
        "tables": [
            {"caption": "配對 2×2 列聯表", "df": obs_df, "show_index": True},
            {"caption": "McNemar 配對比例檢定結果", "df": res_table, "show_index": False},
        ],
    }


def run_cochran_armitage_trend(
    df: pd.DataFrame,
    group_col: str,
    outcome_col: str,
    group_order: Optional[List[str]] = None,
    event_value: Optional[str] = None,
) -> Dict[str, Any]:
    """Cochran-Armitage Test for Linear Trend in Proportions across Ordered Groups."""
    sub = df[[group_col, outcome_col]].dropna().copy()
    sub[group_col] = sub[group_col].astype(str)
    sub[outcome_col] = sub[outcome_col].astype(str)

    avail_groups = list(dict.fromkeys(sub[group_col].tolist()))
    order = [g for g in (group_order or avail_groups) if g in avail_groups]
    if len(order) < 3:
        raise ValueError("Cochran-Armitage 趨勢檢定建議至少有 3 個有序組別（例如低／中／高劑量）。")

    outcomes = list(dict.fromkeys(sub[outcome_col].tolist()))
    if len(outcomes) != 2:
        raise ValueError(f"結果欄位「{outcome_col}」必須為二元類別變數（目前有 {len(outcomes)} 類）。")

    pos_label = event_value if (event_value in outcomes) else outcomes[0]
    neg_label = [o for o in outcomes if o != pos_label][0]

    sub = sub[sub[group_col].isin(order)].copy()
    scores = np.arange(len(order), dtype=float)
    r_counts = np.array([int(((sub[group_col] == g) & (sub[outcome_col] == pos_label)).sum()) for g in order], dtype=float)
    n_counts = np.array([int((sub[group_col] == g).sum()) for g in order], dtype=float)
    if np.any(n_counts == 0):
        raise ValueError("有序組別中不可包含樣本數為 0 的空組。")

    n_tot = float(np.sum(n_counts))
    r_tot = float(np.sum(r_counts))
    p_bar = r_tot / n_tot
    t_bar = float(np.sum(n_counts * scores) / n_tot)

    numerator = float(np.sum(scores * (r_counts - n_counts * p_bar)))
    var_num = p_bar * (1.0 - p_bar) * float(np.sum(n_counts * ((scores - t_bar) ** 2)))
    z_trend = numerator / np.sqrt(var_num) if var_num > 0 else 0.0
    chi2_trend = z_trend ** 2
    p_trend = float(2.0 * stats.norm.sf(abs(z_trend)))

    obs_mat = np.column_stack([r_counts.astype(int), (n_counts - r_counts).astype(int)])
    chi2_pearson, p_pearson, dof_pearson, _ = stats.chi2_contingency(obs_mat, correction=False)
    chi2_dep = max(0.0, float(chi2_pearson) - chi2_trend)
    df_dep = max(1, len(order) - 2)
    p_dep = float(stats.chi2.sf(chi2_dep, df=df_dep)) if len(order) > 2 else np.nan

    grp_rows = []
    forest_rows = []
    ref_r = r_counts[0] + 0.5
    ref_nr = (n_counts[0] - r_counts[0]) + 0.5
    for idx, g in enumerate(order):
        ri = int(r_counts[idx])
        ni = int(n_counts[idx])
        prop = ri / ni
        ci_l, ci_u = _wilson_ci95(ri, ni)
        if idx == 0:
            or_txt = "1.000 (Reference)"
        else:
            gi_r = ri + 0.5
            gi_nr = (ni - ri) + 0.5
            or_val = (gi_r * ref_nr) / (gi_nr * ref_r)
            se_ln = np.sqrt(1.0 / gi_r + 1.0 / gi_nr + 1.0 / ref_r + 1.0 / ref_nr)
            ol = float(np.exp(np.log(or_val) - 1.959964 * se_ln))
            oh = float(np.exp(np.log(or_val) + 1.959964 * se_ln))
            or_txt = f"{or_val:.3f} [{ol:.3f}, {oh:.3f}]"
            forest_rows.append(
                {
                    "Label": f"{g} vs {order[0]}",
                    "Estimate": float(or_val),
                    "CI_Low": ol,
                    "CI_High": oh,
                    "P_Value": np.nan,
                    "Display_Text": f"OR {or_val:.2f} [{ol:.2f}, {oh:.2f}]",
                }
            )
        grp_rows.append(
            {
                "有序分組": g,
                "趨勢分數": int(scores[idx]),
                f"事件數 ({pos_label})": ri,
                "組樣本數 (n)": ni,
                "事件比例 (%)": prop * 100.0,
                "Wilson 95% CI (%)": f"[{ci_l * 100:.1f}%, {ci_u * 100:.1f}%]",
                f"勝算比 OR vs {order[0]}": or_txt,
            }
        )

    res_table = pd.DataFrame(
        [
            {
                "檢定項目": "Cochran-Armitage 線性趨勢檢定",
                "Z": z_trend,
                "χ²": chi2_trend,
                "df": 1,
                "p-value": p_trend,
                "p (格式化)": format_p_value(p_trend),
                "顯著性": p_to_stars(p_trend),
            },
            {
                "檢定項目": "偏離線性檢定 (Departure from Linearity)",
                "Z": np.nan,
                "χ²": chi2_dep,
                "df": df_dep,
                "p-value": p_dep,
                "p (格式化)": format_p_value(p_dep),
                "顯著性": p_to_stars(p_dep),
            },
            {
                "檢定項目": "整體 Pearson 卡方檢定",
                "Z": np.nan,
                "χ²": float(chi2_pearson),
                "df": int(dof_pearson),
                "p-value": float(p_pearson),
                "p (格式化)": format_p_value(float(p_pearson)),
                "顯著性": p_to_stars(float(p_pearson)),
            },
        ]
    )

    obs_df = pd.DataFrame(obs_mat, index=order, columns=[pos_label, neg_label])
    obs_df.index.name = group_col
    obs_df.columns.name = outcome_col

    is_sig = p_trend < 0.05
    stars = p_to_stars(p_trend)
    direction = "上升趨勢" if z_trend > 0 else "下降趨勢"
    return {
        "test_type": "cochran_armitage",
        "observed_table": obs_df,
        "group_summary": pd.DataFrame(grp_rows),
        "order": order,
        "pos_label": pos_label,
        "p_value": p_trend,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant Linear Trend ({direction}) · p = {format_p_value(p_trend)} ({stars})"
            if is_sig
            else f"No Significant Trend · p = {format_p_value(p_trend)} (ns)"
        ),
        "sig_detail": f"<code>Z_trend = {z_trend:.3f}</code> · <code>χ²_trend(1) = {chi2_trend:.3f}</code> · 事件：{pos_label}",
        "filtered_df": sub,
        "forest_df": pd.DataFrame(forest_rows),
        "forest_meta": {"null_value": 1.0, "log_scale": True, "x_label": f"Odds Ratio vs {order[0]} (95% CI)"},
        "tables": [
            {"caption": f"各有序分組事件率與勝算比摘要（事件 = {pos_label}）", "df": pd.DataFrame(grp_rows), "show_index": False},
            {"caption": "Cochran-Armitage 線性趨勢檢定結果", "df": res_table, "show_index": False},
        ],
    }


# ===========================================================================
# 4. CORRELATION MATRIX, LINEAR REGRESSION & LOGISTIC REGRESSION
# ===========================================================================

def _build_design_matrix(
    df: pd.DataFrame,
    predictors: List[str],
    col_types: Dict[str, str],
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Convert numeric + categorical predictors into a clean numeric design matrix (drop_first=True)."""
    parts: List[pd.Series] = []
    sd_map: Dict[str, float] = {}
    for col in predictors:
        if col_types.get(col) == "Numeric":
            s = pd.to_numeric(df[col], errors="coerce").rename(col)
            parts.append(s)
            sd_map[col] = float(np.std(s.dropna().to_numpy(dtype=float), ddof=1))
        else:
            cat_s = df[col].astype(str)
            levels = list(dict.fromkeys(cat_s.tolist()))
            ref = levels[0]
            for lv in levels[1:]:
                term_name = f"{col} [{lv} vs {ref}]"
                dummy = (cat_s == lv).astype(float).rename(term_name)
                parts.append(dummy)
                sd_map[term_name] = float(np.std(dummy.to_numpy(dtype=float), ddof=1))
    if not parts:
        raise ValueError("請至少選擇 1 個預測變數（自變數 X）。")
    return (pd.concat(parts, axis=1), sd_map)


def run_linear_regression(
    df: pd.DataFrame,
    y_col: str,
    predictors: List[str],
    col_types: Dict[str, str],
) -> Dict[str, Any]:
    """Simple & Multiple OLS Linear Regression with Standardized Beta, 95% CI & VIF."""
    if not predictors:
        raise ValueError("請至少選擇 1 個自變數（預測變數 X）。")
    if y_col in predictors:
        raise ValueError("依變數 Y 不可同時列在自變數 X 中。")

    sub = df[[y_col] + predictors].dropna().copy()
    sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
    for c in predictors:
        if col_types.get(c) == "Numeric":
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna()

    X_raw, sd_map = _build_design_matrix(sub, predictors, col_types)
    n, p = X_raw.shape
    if n <= p + 2:
        raise ValueError(f"有效樣本數（N = {n}）不足以估計 {p} 個迴歸參數。")

    y_arr = sub[y_col].to_numpy(dtype=float)
    sd_y = float(np.std(y_arr, ddof=1))
    if sd_y == 0.0:
        raise ValueError(f"依變數「{y_col}」無變異（SD = 0），無法配適線性迴歸模型。")

    X_const = sm.add_constant(X_raw, has_constant="add")
    model = sm.OLS(y_arr, X_const).fit()

    # Compute VIF for each non-constant column
    X_np = X_raw.to_numpy(dtype=float)
    vifs: Dict[str, float] = {}
    if p == 1:
        vifs[X_raw.columns[0]] = 1.0
    else:
        for idx, cname in enumerate(X_raw.columns):
            others = np.delete(X_np, idx, axis=1)
            others_c = sm.add_constant(others, has_constant="add")
            r2_j = sm.OLS(X_np[:, idx], others_c).fit().rsquared
            vifs[cname] = float(1.0 / max(1.0 - r2_j, 1e-8))

    ci_df = model.conf_int(alpha=0.05)
    coef_rows: List[Dict[str, Any]] = []
    forest_rows: List[Dict[str, Any]] = []
    for term in X_const.columns:
        beta = float(model.params[term])
        se = float(model.bse[term])
        t_val = float(model.tvalues[term])
        pv = float(model.pvalues[term])
        cl = float(ci_df.loc[term, 0])
        cu = float(ci_df.loc[term, 1])
        is_const = term == "const"
        std_beta = np.nan if is_const else (beta * sd_map.get(term, np.nan) / sd_y)
        disp_term = "截距 (Intercept)" if is_const else term
        coef_rows.append(
            {
                "預測變數 (Term)": disp_term,
                "β (未標準化係數)": beta,
                "SE": se,
                "95% CI Lower": cl,
                "95% CI Upper": cu,
                "Standardized Beta": std_beta,
                "t": t_val,
                "p-value": pv,
                "p (格式化)": format_p_value(pv),
                "顯著性": p_to_stars(pv),
                "VIF (共線性)": np.nan if is_const else vifs.get(term, np.nan),
            }
        )
        if not is_const:
            forest_rows.append(
                {
                    "Label": term,
                    "Estimate": beta,
                    "CI_Low": cl,
                    "CI_High": cu,
                    "P_Value": pv,
                    "Display_Text": f"β={beta:.3f} [{cl:.3f}, {cu:.3f}], p={format_p_value(pv)}",
                }
            )

    f_val = float(model.fvalue) if model.fvalue is not None else np.nan
    f_pval = float(model.f_pvalue) if model.f_pvalue is not None else np.nan
    rmse = float(np.sqrt(model.mse_resid))
    fit_table = pd.DataFrame(
        [
            {
                "樣本數 N": n,
                "自變數數 p": p,
                "R²": float(model.rsquared),
                "Adjusted R²": float(model.rsquared_adj),
                "F 統計量": f_val,
                "df (Model, Resid)": f"({int(model.df_model)}, {int(model.df_resid)})",
                "Model p": format_p_value(f_pval),
                "RMSE": rmse,
                "AIC": float(model.aic),
                "BIC": float(model.bic),
            }
        ]
    )

    is_sig = f_pval < 0.05
    stars = p_to_stars(f_pval)
    return {
        "test_type": "linear_regression",
        "y_col": y_col,
        "predictors": predictors,
        "fitted": model.fittedvalues,
        "residuals": model.resid,
        "y_actual": y_arr,
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "p_value": f_pval,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant OLS Regression · F p = {format_p_value(f_pval)} ({stars})"
            if is_sig
            else f"Not Significant · F p = {format_p_value(f_pval)} (ns)"
        ),
        "sig_detail": (
            f"<code>R² = {model.rsquared:.3f}</code> (Adj. <code>{model.rsquared_adj:.3f}</code>) · "
            f"<code>F({int(model.df_model)}, {int(model.df_resid)}) = {f_val:.3f}</code> · RMSE = <code>{rmse:.3f}</code>"
        ),
        "filtered_df": sub,
        "forest_df": pd.DataFrame(forest_rows),
        "forest_meta": {"null_value": 0.0, "log_scale": False, "x_label": f"Regression Coefficient β for {y_col} (95% CI)"},
        "tables": [
            {"caption": "線性迴歸整體模型配適度摘要", "df": fit_table, "show_index": False},
            {"caption": "線性迴歸係數、信賴區間與共線性 (VIF) 表", "df": pd.DataFrame(coef_rows), "show_index": False},
        ],
    }


def _compute_binary_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact empirical ROC AUC via rank-sum equivalence (Mann-Whitney U / (n1*n0))."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    u_stat = float(stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic)
    return u_stat / (len(pos) * len(neg))


def run_logistic_regression(
    df: pd.DataFrame,
    y_col: str,
    predictors: List[str],
    col_types: Dict[str, str],
    event_value: Optional[str] = None,
) -> Dict[str, Any]:
    """Binary Logistic Regression outputting Odds Ratios (OR), 95% CIs, Wald Z, Pseudo-R² & AUC."""
    if not predictors:
        raise ValueError("請至少選擇 1 個預測變數（自變數 X）。")
    if y_col in predictors:
        raise ValueError("結果變數 Y 不可同時列在預測變數 X 中。")

    sub = df[[y_col] + predictors].dropna().copy()
    sub[y_col] = sub[y_col].astype(str)
    for c in predictors:
        if col_types.get(c) == "Numeric":
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna()

    outcomes = list(dict.fromkeys(sub[y_col].tolist()))
    if len(outcomes) != 2:
        raise ValueError(f"邏輯斯迴歸的依變數「{y_col}」必須剛好有 2 個類別（目前偵測到 {len(outcomes)} 類）。")

    pos_label = event_value if (event_value in outcomes) else outcomes[0]
    y_bin = (sub[y_col] == pos_label).astype(int).to_numpy()
    n_events = int(np.sum(y_bin))
    if n_events < 3 or (len(y_bin) - n_events) < 3:
        raise ValueError("邏輯斯迴歸中，事件組與非事件組各自至少需要 3 筆觀測值。")

    X_raw, _ = _build_design_matrix(sub, predictors, col_types)
    X_const = sm.add_constant(X_raw, has_constant="add")

    try:
        logit_res = sm.Logit(y_bin, X_const).fit(disp=False, maxiter=100)
        params = logit_res.params
        bse = logit_res.bse
        pvals = logit_res.pvalues
        zvals = logit_res.tvalues
        ci_df = logit_res.conf_int(alpha=0.05)
        llr_chi2 = float(logit_res.llr)
        llr_p = float(logit_res.llr_pvalue)
        pseudo_r2 = float(logit_res.prsquared)
        aic_val = float(logit_res.aic)
        pred_probs = logit_res.predict(X_const).to_numpy(dtype=float)
    except Exception as exc:
        raise ValueError(f"邏輯斯迴歸無法收斂（可能存在完全分離 Complete Separation 或完全共線性）：{exc}") from exc

    auc_val = _compute_binary_auc(y_bin, pred_probs)

    or_rows: List[Dict[str, Any]] = []
    forest_rows: List[Dict[str, Any]] = []
    for term in X_const.columns:
        beta = float(params[term])
        se = float(bse[term])
        zv = float(zvals[term])
        pv = float(pvals[term])
        cl_b = float(ci_df.loc[term, 0])
        cu_b = float(ci_df.loc[term, 1])
        or_val = float(np.exp(np.clip(beta, -50, 50)))
        or_l = float(np.exp(np.clip(cl_b, -50, 50)))
        or_u = float(np.exp(np.clip(cu_b, -50, 50)))
        is_const = term == "const"
        or_rows.append(
            {
                "預測變數 (Term)": "截距 (Intercept)" if is_const else term,
                "β (Log-Odds)": beta,
                "SE": se,
                "Odds Ratio (OR)": np.nan if is_const else or_val,
                "95% CI Lower (OR)": np.nan if is_const else or_l,
                "95% CI Upper (OR)": np.nan if is_const else or_u,
                "Wald z": zv,
                "p-value": pv,
                "p (格式化)": format_p_value(pv),
                "顯著性": p_to_stars(pv),
            }
        )
        if not is_const:
            forest_rows.append(
                {
                    "Label": term,
                    "Estimate": or_val,
                    "CI_Low": or_l,
                    "CI_High": or_u,
                    "P_Value": pv,
                    "Display_Text": f"OR {or_val:.2f} [{or_l:.2f}, {or_u:.2f}], p={format_p_value(pv)}",
                }
            )

    fit_table = pd.DataFrame(
        [
            {
                "總樣本數 N": len(y_bin),
                f"事件數 ({pos_label})": f"{n_events} ({n_events / len(y_bin) * 100:.1f}%)",
                "LR χ²": llr_chi2,
                "df": int(X_raw.shape[1]),
                "Model p": format_p_value(llr_p),
                "McFadden Pseudo-R²": pseudo_r2,
                "AIC": aic_val,
                "模型判別力 AUC (C-statistic)": auc_val,
            }
        ]
    )

    # Also build ROC curve coordinates for the logistic model predicted probabilities
    roc_bundle = _compute_roc_coordinates(y_bin, pred_probs)

    is_sig = llr_p < 0.05
    stars = p_to_stars(llr_p)
    return {
        "test_type": "logistic_regression",
        "y_col": y_col,
        "pos_label": pos_label,
        "p_value": llr_p,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant Logistic Model · LR p = {format_p_value(llr_p)} ({stars})"
            if is_sig
            else f"Not Significant · LR p = {format_p_value(llr_p)} (ns)"
        ),
        "sig_detail": (
            f"<code>LR χ²({X_raw.shape[1]}) = {llr_chi2:.3f}</code> · "
            f"<code>AUC = {auc_val:.3f}</code> · Pseudo-R² = <code>{pseudo_r2:.3f}</code>"
        ),
        "filtered_df": sub,
        "roc_curve": roc_bundle,
        "forest_df": pd.DataFrame(forest_rows),
        "forest_meta": {"null_value": 1.0, "log_scale": True, "x_label": f"Odds Ratio (OR & 95% CI) for {y_col} = {pos_label}"},
        "tables": [
            {"caption": "邏輯斯迴歸模型配適度摘要", "df": fit_table, "show_index": False},
            {"caption": "勝算比 (Odds Ratio, OR) 與 95% 信賴區間表", "df": pd.DataFrame(or_rows), "show_index": False},
        ],
    }


# ===========================================================================
# 5. SURVIVAL ANALYSIS: Kaplan-Meier + Log-rank & Cox PH Regression
# ===========================================================================

def _km_curve_single(times: np.ndarray, events: np.ndarray) -> Dict[str, Any]:
    """Compute exact product-limit Kaplan-Meier survival curve, Greenwood SE, log-log 95% CI & median."""
    order = np.argsort(times)
    t_sorted = times[order]
    e_sorted = events[order]

    uniq_t = np.unique(t_sorted)
    t_pts = [0.0]
    s_pts = [1.0]
    ci_low_pts = [1.0]
    ci_high_pts = [1.0]
    n_risk_pts = [len(t_sorted)]
    d_pts = [0]
    c_pts = [0]

    surv = 1.0
    greenwood_sum = 0.0
    censor_times: List[float] = []
    censor_survs: List[float] = []

    for ut in uniq_t:
        at_risk = int(np.sum(t_sorted >= ut))
        mask_t = t_sorted == ut
        d_i = int(np.sum(e_sorted[mask_t] == 1))
        c_i = int(np.sum(e_sorted[mask_t] == 0))

        if d_i > 0 and at_risk > 0:
            surv *= (1.0 - d_i / at_risk)
            if at_risk > d_i:
                greenwood_sum += d_i / (at_risk * (at_risk - d_i))

            if 0.0 < surv < 1.0 and greenwood_sum > 0:
                se_loglog = np.sqrt(greenwood_sum) / abs(np.log(surv))
                theta = np.exp(1.959964 * se_loglog)
                cl = float(surv ** theta)
                cu = float(surv ** (1.0 / theta))
            else:
                cl, cu = (surv, surv)

            t_pts.append(float(ut))
            s_pts.append(float(surv))
            ci_low_pts.append(cl)
            ci_high_pts.append(cu)
            n_risk_pts.append(at_risk)
            d_pts.append(d_i)
            c_pts.append(c_i)
        elif c_i > 0 and ut > 0:
            t_pts.append(float(ut))
            s_pts.append(float(surv))
            ci_low_pts.append(ci_low_pts[-1])
            ci_high_pts.append(ci_high_pts[-1])
            n_risk_pts.append(at_risk)
            d_pts.append(0)
            c_pts.append(c_i)

        if c_i > 0:
            censor_times.append(float(ut))
            censor_survs.append(float(surv))

    s_arr = np.asarray(s_pts, dtype=float)
    t_arr = np.asarray(t_pts, dtype=float)
    below_half = np.where(s_arr <= 0.5)[0]
    median_surv = float(t_arr[below_half[0]]) if len(below_half) > 0 else np.nan

    # Restricted Mean Survival Time (area under KM step curve up to max observed time)
    rmst = float(np.sum(s_arr[:-1] * np.diff(t_arr))) if len(t_arr) > 1 else 0.0

    return {
        "times": t_arr,
        "surv": s_arr,
        "ci_low": np.asarray(ci_low_pts, dtype=float),
        "ci_high": np.asarray(ci_high_pts, dtype=float),
        "n_risk": n_risk_pts,
        "events": d_pts,
        "censored": c_pts,
        "censor_times": np.asarray(censor_times, dtype=float),
        "censor_survs": np.asarray(censor_survs, dtype=float),
        "median_survival": median_surv,
        "rmst": rmst,
        "n_total": len(t_sorted),
        "n_events": int(np.sum(e_sorted == 1)),
    }


def _multigroup_logrank_test(
    times: np.ndarray,
    events: np.ndarray,
    groups: np.ndarray,
    group_order: List[str],
) -> Dict[str, Any]:
    """Exact Mantel-Cox Log-rank & Breslow (Generalized Wilcoxon) k-group survival tests."""
    k = len(group_order)
    event_times = np.unique(times[events == 1])
    obs_minus_exp = np.zeros(k, dtype=float)
    cov_lr = np.zeros((k, k), dtype=float)

    w_obs_minus_exp = np.zeros(k, dtype=float)
    cov_breslow = np.zeros((k, k), dtype=float)

    exp_per_group = np.zeros(k, dtype=float)
    obs_per_group = np.zeros(k, dtype=float)

    for tj in event_times:
        at_risk_mask = times >= tj
        at_t_mask = (times == tj) & (events == 1)
        nj = float(np.sum(at_risk_mask))
        dj = float(np.sum(at_t_mask))
        if nj <= 1 or dj == 0:
            continue

        n_vec = np.array([float(np.sum(at_risk_mask & (groups == g))) for g in group_order])
        d_vec = np.array([float(np.sum(at_t_mask & (groups == g))) for g in group_order])
        e_vec = n_vec * (dj / nj)

        obs_per_group += d_vec
        exp_per_group += e_vec
        diff = d_vec - e_vec
        obs_minus_exp += diff
        w_obs_minus_exp += nj * diff

        factor = (dj * (nj - dj)) / ((nj ** 2) * (nj - 1.0))
        v_mat = factor * (np.diag(n_vec * nj) - np.outer(n_vec, n_vec))
        cov_lr += v_mat
        cov_breslow += (nj ** 2) * v_mat

    if k >= 2:
        u_lr = obs_minus_exp[:-1]
        v_lr = cov_lr[:-1, :-1]
        chi2_lr = float(u_lr.T @ np.linalg.pinv(v_lr) @ u_lr)
        p_lr = float(stats.chi2.sf(max(0.0, chi2_lr), df=k - 1))

        u_br = w_obs_minus_exp[:-1]
        v_br = cov_breslow[:-1, :-1]
        chi2_br = float(u_br.T @ np.linalg.pinv(v_br) @ u_br)
        p_br = float(stats.chi2.sf(max(0.0, chi2_br), df=k - 1))
    else:
        chi2_lr, p_lr, chi2_br, p_br = (np.nan, np.nan, np.nan, np.nan)

    # Log-rank Mantel-Haenszel HR for 2-group comparison (Group 1 vs Group 0)
    hr_mh, hr_low, hr_high = (np.nan, np.nan, np.nan)
    if k == 2 and cov_lr[1, 1] > 0 and exp_per_group[0] > 0 and exp_per_group[1] > 0:
        ln_hr = (obs_per_group[1] - exp_per_group[1]) / cov_lr[1, 1]
        se_ln_hr = 1.0 / np.sqrt(cov_lr[1, 1])
        hr_mh = float(np.exp(np.clip(ln_hr, -20, 20)))
        hr_low = float(np.exp(np.clip(ln_hr - 1.959964 * se_ln_hr, -20, 20)))
        hr_high = float(np.exp(np.clip(ln_hr + 1.959964 * se_ln_hr, -20, 20)))

    return {
        "chi2_logrank": chi2_lr,
        "p_logrank": p_lr,
        "chi2_breslow": chi2_br,
        "p_breslow": p_br,
        "df": k - 1,
        "obs_per_group": obs_per_group,
        "exp_per_group": exp_per_group,
        "hr_mh": hr_mh,
        "hr_low": hr_low,
        "hr_high": hr_high,
    }


def run_kaplan_meier(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    event_value: Any,
    group_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Kaplan-Meier Survival Analysis with Greenwood log-log 95% CI & Mantel-Cox Log-rank Test."""
    cols = [time_col, event_col] + ([group_col] if group_col else [])
    sub = df[cols].dropna().copy()
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    sub = sub.dropna()
    if (sub[time_col] < 0).any():
        raise ValueError(f"存活時間欄位「{time_col}」不可包含負數。")
    if len(sub) < 4:
        raise ValueError("存活分析至少需要 4 筆有效觀測值。")

    ev_str = str(event_value)
    e_arr = (sub[event_col].astype(str) == ev_str).astype(int).to_numpy()
    if int(np.sum(e_arr)) == 0:
        raise ValueError(f"在「{event_col}」中找不到任何事件發生紀錄（事件值 = {ev_str}）。")

    t_arr = sub[time_col].to_numpy(dtype=float)

    curves: Dict[str, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []
    forest_rows: List[Dict[str, Any]] = []

    if group_col and group_col in sub.columns:
        g_arr = sub[group_col].astype(str).to_numpy()
        group_order = list(dict.fromkeys(g_arr.tolist()))
        lr_res = _multigroup_logrank_test(t_arr, e_arr, g_arr, group_order) if len(group_order) >= 2 else None

        for idx, g_name in enumerate(group_order):
            mask = g_arr == g_name
            km = _km_curve_single(t_arr[mask], e_arr[mask])
            curves[g_name] = km
            med_txt = f"{km['median_survival']:.2f}" if np.isfinite(km["median_survival"]) else "Not Reached (未達 50%)"
            summary_rows.append(
                {
                    "分組": g_name,
                    "總人數 N": km["n_total"],
                    "事件數 (Events)": km["n_events"],
                    "刪失數 (Censored)": km["n_total"] - km["n_events"],
                    "期望事件數 (Expected)": float(lr_res["exp_per_group"][idx]) if lr_res else np.nan,
                    "中位存活時間 (Median)": med_txt,
                    "限制平均存活時間 (RMST)": km["rmst"],
                }
            )
        tables.append({"caption": "Kaplan-Meier 各組存活摘要表", "df": pd.DataFrame(summary_rows), "show_index": False})

        if lr_res and len(group_order) >= 2:
            hr_note = (
                f"{lr_res['hr_mh']:.3f} [{lr_res['hr_low']:.3f}, {lr_res['hr_high']:.3f}]"
                if np.isfinite(lr_res["hr_mh"])
                else "—"
            )
            if np.isfinite(lr_res["hr_mh"]):
                forest_rows.append(
                    {
                        "Label": f"{group_order[1]} vs {group_order[0]} (Log-rank HR)",
                        "Estimate": lr_res["hr_mh"],
                        "CI_Low": lr_res["hr_low"],
                        "CI_High": lr_res["hr_high"],
                        "P_Value": lr_res["p_logrank"],
                        "Display_Text": f"HR {lr_res['hr_mh']:.2f} [{lr_res['hr_low']:.2f}, {lr_res['hr_high']:.2f}]",
                    }
                )
            test_df = pd.DataFrame(
                [
                    {
                        "檢定方法": "Log-rank (Mantel-Cox) Test",
                        "χ²": lr_res["chi2_logrank"],
                        "df": lr_res["df"],
                        "p-value": lr_res["p_logrank"],
                        "p (格式化)": format_p_value(lr_res["p_logrank"]),
                        "顯著性": p_to_stars(lr_res["p_logrank"]),
                        "Log-rank HR (95% CI)": hr_note,
                    },
                    {
                        "檢定方法": "Breslow (Generalized Wilcoxon) Test",
                        "χ²": lr_res["chi2_breslow"],
                        "df": lr_res["df"],
                        "p-value": lr_res["p_breslow"],
                        "p (格式化)": format_p_value(lr_res["p_breslow"]),
                        "顯著性": p_to_stars(lr_res["p_breslow"]),
                        "Log-rank HR (95% CI)": "—",
                    },
                ]
            )
            tables.append({"caption": "組間存活曲線比較檢定 (Log-rank & Breslow)", "df": test_df, "show_index": False})
            p_val = lr_res["p_logrank"]
            is_sig = p_val < 0.05
            stars = p_to_stars(p_val)
            headline = (
                f"Significant Log-rank Test · p = {format_p_value(p_val)} ({stars})"
                if is_sig
                else f"Not Significant · Log-rank p = {format_p_value(p_val)} (ns)"
            )
            detail = f"<code>Log-rank χ²({lr_res['df']}) = {lr_res['chi2_logrank']:.3f}</code> · 總事件數 = <code>{int(np.sum(e_arr))}</code>"
        else:
            p_val, is_sig, stars = (np.nan, None, "ns")
            headline = f"Kaplan-Meier Survival · N = {len(sub)}"
            detail = f"總事件數 = <code>{int(np.sum(e_arr))}</code>"
    else:
        km = _km_curve_single(t_arr, e_arr)
        curves["Overall"] = km
        med_txt = f"{km['median_survival']:.2f}" if np.isfinite(km["median_survival"]) else "Not Reached (未達 50%)"
        summary_rows.append(
            {
                "分組": "Overall (全體)",
                "總人數 N": km["n_total"],
                "事件數": km["n_events"],
                "刪失數": km["n_total"] - km["n_events"],
                "中位存活時間": med_txt,
                "限制平均存活時間 (RMST)": km["rmst"],
            }
        )
        tables.append({"caption": "Kaplan-Meier 整體存活摘要", "df": pd.DataFrame(summary_rows), "show_index": False})
        lr_res = None
        p_val, is_sig, stars = (np.nan, None, "ns")
        headline = f"Kaplan-Meier Survival · Median = {med_txt}"
        detail = f"總樣本 N = <code>{km['n_total']}</code> · 事件數 = <code>{km['n_events']}</code>"

    return {
        "test_type": "kaplan_meier",
        "curves": curves,
        "logrank": lr_res,
        "time_col": time_col,
        "event_col": event_col,
        "group_col": group_col,
        "p_value": p_val,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": headline,
        "sig_detail": detail,
        "filtered_df": sub,
        "forest_df": pd.DataFrame(forest_rows),
        "forest_meta": {"null_value": 1.0, "log_scale": True, "x_label": "Hazard Ratio (95% CI)"},
        "tables": tables,
    }


def _harrell_c_index(times: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> float:
    """Compute Harrell's Concordance Index (C-index) for Cox PH predictions."""
    concordant = 0.0
    permissible = 0.0
    n = len(times)
    for i in range(n):
        if events[i] != 1:
            continue
        mask = times > times[i]
        if not np.any(mask):
            continue
        permissible += float(np.sum(mask))
        concordant += float(np.sum(risk_scores[i] > risk_scores[mask])) + 0.5 * float(np.sum(risk_scores[i] == risk_scores[mask]))
    return (concordant / permissible) if permissible > 0 else np.nan


def run_cox_regression(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    event_value: Any,
    predictors: List[str],
    col_types: Dict[str, str],
) -> Dict[str, Any]:
    """Cox Proportional Hazards Regression (Hazard Ratios, 95% CIs, Wald Z, Harrell's C-index)."""
    if not predictors:
        raise ValueError("請至少選擇 1 個共變數（預測變數 X）。")
    if time_col in predictors or event_col in predictors:
        raise ValueError("存活時間或事件狀態欄位不可同時列在預測變數 X 中。")

    sub = df[[time_col, event_col] + predictors].dropna().copy()
    sub[time_col] = pd.to_numeric(sub[time_col], errors="coerce")
    for c in predictors:
        if col_types.get(c) == "Numeric":
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna()

    t_arr = sub[time_col].to_numpy(dtype=float)
    if np.any(t_arr < 0):
        raise ValueError(f"存活時間「{time_col}」不可包含負數。")
    e_arr = (sub[event_col].astype(str) == str(event_value)).astype(int).to_numpy()
    n_events = int(np.sum(e_arr))
    if n_events < 3:
        raise ValueError(f"Cox 比例風險迴歸至少需要 3 筆事件發生（目前僅 {n_events} 筆）。")

    X_raw, _ = _build_design_matrix(sub, predictors, col_types)
    try:
        ph_model = PHReg(t_arr, X_raw.to_numpy(dtype=float), status=e_arr, ties="efron")
        ph_res = ph_model.fit()
    except Exception as exc:
        raise ValueError(f"Cox 比例風險迴歸配適失敗（請確認共變數無完全共線性或完全分離）：{exc}") from exc

    params = np.asarray(ph_res.params, dtype=float)
    bse = np.asarray(ph_res.bse, dtype=float)
    zvals = np.asarray(ph_res.tvalues, dtype=float)
    pvals = np.asarray(ph_res.pvalues, dtype=float)

    risk_scores = X_raw.to_numpy(dtype=float) @ params
    c_idx = _harrell_c_index(t_arr, e_arr, risk_scores)

    # Global Wald Chi-square test
    cov_p = np.asarray(ph_res.cov_params(), dtype=float)
    wald_chi2 = float(params.T @ np.linalg.pinv(cov_p) @ params)
    df_model = len(params)
    wald_p = float(stats.chi2.sf(max(0.0, wald_chi2), df=df_model))

    hr_rows: List[Dict[str, Any]] = []
    forest_rows: List[Dict[str, Any]] = []
    for idx, term in enumerate(X_raw.columns):
        beta = float(params[idx])
        se = float(bse[idx])
        zv = float(zvals[idx])
        pv = float(pvals[idx])
        hr = float(np.exp(np.clip(beta, -30, 30)))
        hr_l = float(np.exp(np.clip(beta - 1.959964 * se, -30, 30)))
        hr_u = float(np.exp(np.clip(beta + 1.959964 * se, -30, 30)))
        hr_rows.append(
            {
                "共變數 (Covariate)": term,
                "β (Log-HR)": beta,
                "SE": se,
                "Hazard Ratio (HR)": hr,
                "95% CI Lower (HR)": hr_l,
                "95% CI Upper (HR)": hr_u,
                "Wald z": zv,
                "p-value": pv,
                "p (格式化)": format_p_value(pv),
                "顯著性": p_to_stars(pv),
            }
        )
        forest_rows.append(
            {
                "Label": term,
                "Estimate": hr,
                "CI_Low": hr_l,
                "CI_High": hr_u,
                "P_Value": pv,
                "Display_Text": f"HR {hr:.2f} [{hr_l:.2f}, {hr_u:.2f}], p={format_p_value(pv)}",
            }
        )

    fit_table = pd.DataFrame(
        [
            {
                "總樣本數 N": len(t_arr),
                "事件數 (Events)": f"{n_events} ({n_events / len(t_arr) * 100:.1f}%)",
                "Global Wald χ²": wald_chi2,
                "df": df_model,
                "Model p": format_p_value(wald_p),
                "Harrell's C-index": c_idx,
                "Ties 處理法": "Efron",
            }
        ]
    )

    # Overall KM baseline curve for step plot option
    base_km = _km_curve_single(t_arr, e_arr)

    is_sig = wald_p < 0.05
    stars = p_to_stars(wald_p)
    return {
        "test_type": "cox_ph",
        "curves": {"Overall Cohort": base_km},
        "time_col": time_col,
        "p_value": wald_p,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Significant Cox PH Model · Wald p = {format_p_value(wald_p)} ({stars})"
            if is_sig
            else f"Not Significant · Wald p = {format_p_value(wald_p)} (ns)"
        ),
        "sig_detail": f"<code>Wald χ²({df_model}) = {wald_chi2:.3f}</code> · <code>C-index = {c_idx:.3f}</code> · Events = <code>{n_events}</code>",
        "filtered_df": sub,
        "forest_df": pd.DataFrame(forest_rows),
        "forest_meta": {"null_value": 1.0, "log_scale": True, "x_label": "Hazard Ratio (HR & 95% CI)"},
        "tables": [
            {"caption": "Cox 比例風險模型整體配適度摘要", "df": fit_table, "show_index": False},
            {"caption": "風險比 (Hazard Ratio, HR) 與 95% 信賴區間表", "df": pd.DataFrame(hr_rows), "show_index": False},
        ],
    }


# ===========================================================================
# 6. DIAGNOSTIC & AGREEMENT: ROC Curve, Bland-Altman, Cohen's Kappa & ICC
# ===========================================================================

def _compute_roc_coordinates(y_bin: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    """Compute exact ROC curve points, Hanley-McNeil AUC 95% CI, and Youden's J optimal threshold."""
    n1 = int(np.sum(y_bin == 1))
    n0 = int(np.sum(y_bin == 0))
    thresholds = np.r_[np.inf, np.sort(np.unique(scores))[::-1], -np.inf]

    tpr_list: List[float] = []
    fpr_list: List[float] = []
    for thr in thresholds:
        pred = scores >= thr
        tp = int(np.sum(pred & (y_bin == 1)))
        fp = int(np.sum(pred & (y_bin == 0)))
        tpr_list.append(tp / n1 if n1 > 0 else 0.0)
        fpr_list.append(fp / n0 if n0 > 0 else 0.0)

    fpr = np.asarray(fpr_list, dtype=float)
    tpr = np.asarray(tpr_list, dtype=float)
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    # Hanley-McNeil standard error of AUC
    q1 = auc / (2.0 - auc) if auc < 2.0 else 0.0
    q2 = (2.0 * (auc ** 2)) / (1.0 + auc)
    var_auc = (auc * (1.0 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / max(n1 * n0, 1)
    se_auc = float(np.sqrt(max(var_auc, 1e-12)))
    ci_low = float(np.clip(auc - 1.959964 * se_auc, 0.0, 1.0))
    ci_high = float(np.clip(auc + 1.959964 * se_auc, 0.0, 1.0))
    z_auc = (auc - 0.5) / se_auc if se_auc > 0 else 0.0
    p_auc = float(2.0 * stats.norm.sf(abs(z_auc)))

    # Optimal Youden's J = Sensitivity + Specificity - 1 = TPR - FPR (over finite thresholds)
    finite_mask = np.isfinite(thresholds)
    if np.any(finite_mask):
        j_vals = tpr[finite_mask] - fpr[finite_mask]
        best_idx = int(np.argmax(j_vals))
        opt_thr = float(thresholds[finite_mask][best_idx])
        opt_tpr = float(tpr[finite_mask][best_idx])
        opt_fpr = float(fpr[finite_mask][best_idx])
        opt_j = float(j_vals[best_idx])
    else:
        opt_thr, opt_tpr, opt_fpr, opt_j = (0.0, 0.0, 0.0, 0.0)

    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "auc": auc,
        "se_auc": se_auc,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "z_auc": z_auc,
        "p_value": p_auc,
        "opt_threshold": opt_thr,
        "opt_tpr": opt_tpr,
        "opt_fpr": opt_fpr,
        "opt_youden_j": opt_j,
    }


def run_roc_analysis(
    df: pd.DataFrame,
    outcome_col: str,
    marker_col: str,
    positive_label: Optional[str] = None,
    direction: str = "auto",  # "auto", "higher", "lower"
) -> Dict[str, Any]:
    """Diagnostic ROC Curve, AUC (95% CI), Youden's J Optimal Cutoff, Sens/Spec/PPV/NPV/LR."""
    sub = df[[outcome_col, marker_col]].dropna().copy()
    sub[outcome_col] = sub[outcome_col].astype(str)
    sub[marker_col] = pd.to_numeric(sub[marker_col], errors="coerce")
    sub = sub.dropna()

    outcomes = list(dict.fromkeys(sub[outcome_col].tolist()))
    if len(outcomes) != 2:
        raise ValueError(f"黃金標準結果欄位「{outcome_col}」必須剛好有 2 個類別。")

    pos_val = positive_label if (positive_label in outcomes) else outcomes[0]
    y_bin = (sub[outcome_col] == pos_val).astype(int).to_numpy()
    x_raw = sub[marker_col].to_numpy(dtype=float)

    if int(np.sum(y_bin == 1)) < 2 or int(np.sum(y_bin == 0)) < 2:
        raise ValueError("陽性組與陰性組各自至少需要 2 筆有效樣本。")

    if direction == "lower":
        use_lower = True
    elif direction == "higher":
        use_lower = False
    else:
        auc_hi = _compute_binary_auc(y_bin, x_raw)
        use_lower = bool(auc_hi < 0.5)

    scores = -x_raw if use_lower else x_raw
    roc = _compute_roc_coordinates(y_bin, scores)
    real_cutoff = -roc["opt_threshold"] if use_lower else roc["opt_threshold"]
    rule_str = f"{marker_col} ≤ {real_cutoff:.4f}" if use_lower else f"{marker_col} ≥ {real_cutoff:.4f}"
    pred_pos = (x_raw <= real_cutoff) if use_lower else (x_raw >= real_cutoff)

    tp = int(np.sum(pred_pos & (y_bin == 1)))
    fp = int(np.sum(pred_pos & (y_bin == 0)))
    fn = int(np.sum((~pred_pos) & (y_bin == 1)))
    tn = int(np.sum((~pred_pos) & (y_bin == 0)))

    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    acc = (tp + tn) / len(y_bin)
    lr_pos = (sens / (1.0 - spec)) if (spec < 1.0) else np.inf
    lr_neg = ((1.0 - sens) / spec) if (spec > 0.0) else np.nan

    roc["real_cutoff"] = real_cutoff
    roc["rule_str"] = rule_str

    auc_table = pd.DataFrame(
        [
            {
                "檢驗指標": marker_col,
                f"陽性定義 ({outcome_col})": pos_val,
                "判讀方向": "數值越小越偏陽性 (≤)" if use_lower else "數值越大越偏陽性 (≥)",
                "AUC": roc["auc"],
                "SE (Hanley-McNeil)": roc["se_auc"],
                "95% CI Lower": roc["ci_low"],
                "95% CI Upper": roc["ci_high"],
                "z (vs 0.5)": roc["z_auc"],
                "p-value": roc["p_value"],
                "p (格式化)": format_p_value(roc["p_value"]),
                "顯著性": p_to_stars(roc["p_value"]),
            }
        ]
    )

    diag_table = pd.DataFrame(
        [
            {
                "Youden's J 最佳切點規則": rule_str,
                "Youden's J": roc["opt_youden_j"],
                "敏感度 Sensitivity (%)": sens * 100.0,
                "特異度 Specificity (%)": spec * 100.0,
                "陽性預測值 PPV (%)": ppv * 100.0,
                "陰性預測值 NPV (%)": npv * 100.0,
                "整體準確率 Accuracy (%)": acc * 100.0,
                "陽性概似比 LR+": lr_pos,
                "陰性概似比 LR-": lr_neg,
                "TP / FP / FN / TN": f"{tp} / {fp} / {fn} / {tn}",
            }
        ]
    )

    p_val = roc["p_value"]
    is_sig = p_val < 0.05
    stars = p_to_stars(p_val)
    return {
        "test_type": "roc_analysis",
        "roc_curve": roc,
        "outcome_col": outcome_col,
        "marker_col": marker_col,
        "pos_val": pos_val,
        "real_cutoff": real_cutoff,
        "p_value": p_val,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": (
            f"Diagnostic AUC = {roc['auc']:.3f} · p = {format_p_value(p_val)} ({stars})"
            if is_sig
            else f"AUC = {roc['auc']:.3f} · p = {format_p_value(p_val)} (ns)"
        ),
        "sig_detail": (
            f"95% CI <code>[{roc['ci_low']:.3f}, {roc['ci_high']:.3f}]</code> · "
            f"最佳切點 <code>{rule_str}</code> (Sens <code>{sens * 100:.1f}%</code>, Spec <code>{spec * 100:.1f}%</code>)"
        ),
        "filtered_df": sub,
        "tables": [
            {"caption": "ROC 曲線下面積 (AUC) 檢定表", "df": auc_table, "show_index": False},
            {"caption": "Youden's Index 最佳切點與診斷效能指標表", "df": diag_table, "show_index": False},
        ],
    }


def run_bland_altman(
    df: pd.DataFrame,
    method1_col: str,
    method2_col: str,
) -> Dict[str, Any]:
    """Bland-Altman Agreement Analysis (Bias, ±1.96 SD LoA + exact 95% CIs, Lin's CCC & Proportional Bias)."""
    if method1_col == method2_col:
        raise ValueError("請選擇兩個不同的量測方法／儀器欄位進行比較。")

    sub = df[[method1_col, method2_col]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(sub)
    if n < 4:
        raise ValueError("Bland-Altman 一致性分析至少需要 4 筆有效成對量測值。")

    m1 = sub[method1_col].to_numpy(dtype=float)
    m2 = sub[method2_col].to_numpy(dtype=float)
    means = 0.5 * (m1 + m2)
    diffs = m1 - m2

    bias = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1))
    se_bias = sd_diff / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    bias_low = bias - t_crit * se_bias
    bias_high = bias + t_crit * se_bias

    loa_low = bias - 1.96 * sd_diff
    loa_high = bias + 1.96 * sd_diff
    se_loa = sd_diff * np.sqrt(3.0 / n)
    loa_low_ci = (loa_low - t_crit * se_loa, loa_low + t_crit * se_loa)
    loa_high_ci = (loa_high - t_crit * se_loa, loa_high + t_crit * se_loa)

    # Lin's Concordance Correlation Coefficient (CCC)
    v1 = float(np.var(m1, ddof=1))
    v2 = float(np.var(m2, ddof=1))
    cov12 = float(np.cov(m1, m2, ddof=1)[0, 1])
    denom_ccc = v1 + v2 + ((float(np.mean(m1)) - float(np.mean(m2))) ** 2)
    lins_ccc = (2.0 * cov12 / denom_ccc) if denom_ccc > 0 else np.nan

    # Proportional bias test (regress difference on mean)
    if float(np.std(means, ddof=1)) > 0 and sd_diff > 0:
        reg = stats.linregress(means, diffs)
        prop_slope, prop_p = float(reg.slope), float(reg.pvalue)
    else:
        prop_slope, prop_p = (0.0, 1.0)

    # Paired t-test p-value for systematic bias != 0
    p_bias = float(stats.ttest_1samp(diffs, popmean=0.0).pvalue) if sd_diff > 0 else 1.0

    ba_table = pd.DataFrame(
        [
            {
                "指標": f"平均偏差 Mean Bias ({method1_col} - {method2_col})",
                "估計值": bias,
                "SE": se_bias,
                "95% CI Lower": bias_low,
                "95% CI Upper": bias_high,
                "備註": f"系統性偏差檢定 p = {format_p_value(p_bias)}",
            },
            {
                "指標": "95% 一致性下限 Lower LoA (Bias - 1.96 SD)",
                "估計值": loa_low,
                "SE": se_loa,
                "95% CI Lower": loa_low_ci[0],
                "95% CI Upper": loa_low_ci[1],
                "備註": f"SD of Diff = {sd_diff:.4f}",
            },
            {
                "指標": "95% 一致性上限 Upper LoA (Bias + 1.96 SD)",
                "估計值": loa_high,
                "SE": se_loa,
                "95% CI Lower": loa_high_ci[0],
                "95% CI Upper": loa_high_ci[1],
                "備註": f"Lin's CCC = {lins_ccc:.4f}",
            },
            {
                "指標": "比例偏差迴歸斜率 (Proportional Bias Slope)",
                "估計值": prop_slope,
                "SE": np.nan,
                "95% CI Lower": np.nan,
                "95% CI Upper": np.nan,
                "備註": f"p = {format_p_value(prop_p)} ({'有比例偏差' if prop_p < 0.05 else '無顯著比例偏差'})",
            },
        ]
    )

    return {
        "test_type": "bland_altman",
        "method1_col": method1_col,
        "method2_col": method2_col,
        "means": means,
        "diffs": diffs,
        "bias": bias,
        "bias_ci": (bias_low, bias_high),
        "sd_diff": sd_diff,
        "loa_low": loa_low,
        "loa_high": loa_high,
        "loa_low_ci": loa_low_ci,
        "loa_high_ci": loa_high_ci,
        "lins_ccc": lins_ccc,
        "p_value": p_bias,
        "stars": p_to_stars(p_bias),
        "is_sig": None,
        "sig_headline": f"Bland-Altman Agreement · Lin's CCC = {lins_ccc:.3f}",
        "sig_detail": (
            f"Mean Bias = <code>{bias:.3f}</code> · 95% LoA <code>[{loa_low:.3f}, {loa_high:.3f}]</code> · "
            f"Bias p = <code>{format_p_value(p_bias)}</code>"
        ),
        "filtered_df": sub,
        "tables": [
            {"caption": "Bland-Altman 量測一致性與 95% 一致性界限 (LoA) 表", "df": ba_table, "show_index": False},
        ],
    }


def run_cohens_kappa(
    df: pd.DataFrame,
    rater1_col: str,
    rater2_col: str,
) -> Dict[str, Any]:
    """Cohen's Kappa (Unweighted, Linear Weighted & Quadratic Weighted) for Inter-rater Agreement."""
    if rater1_col == rater2_col:
        raise ValueError("請選擇兩個不同的評分者／診斷欄位。")

    sub = df[[rater1_col, rater2_col]].dropna().copy()
    sub[rater1_col] = sub[rater1_col].astype(str)
    sub[rater2_col] = sub[rater2_col].astype(str)
    n = len(sub)
    if n < 3:
        raise ValueError("Cohen's Kappa 檢定至少需要 3 筆成對評分資料。")

    cats = list(dict.fromkeys(sub[rater1_col].tolist() + sub[rater2_col].tolist()))
    k = len(cats)
    if k < 2:
        raise ValueError("至少需要 2 個評分類別才能計算 Cohen's Kappa。")

    mat = np.zeros((k, k), dtype=float)
    idx_map = {c: i for i, c in enumerate(cats)}
    for r1, r2 in zip(sub[rater1_col], sub[rater2_col]):
        mat[idx_map[r1], idx_map[r2]] += 1.0

    obs_df = pd.DataFrame(mat.astype(int), index=cats, columns=cats)
    obs_df.index.name = rater1_col
    obs_df.columns.name = rater2_col

    p_mat = mat / n
    p_row = np.sum(p_mat, axis=1)
    p_col = np.sum(p_mat, axis=0)
    e_mat = np.outer(p_row, p_col)

    po = float(np.trace(p_mat))
    pe = float(np.trace(e_mat))
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0

    # Fleiss / Cohen asymptotic SE under null (for p-value) and non-null (for 95% CI)
    se_null = np.sqrt(pe / max(n * ((1.0 - pe) ** 2), 1e-12))
    z_val = kappa / se_null if se_null > 0 else 0.0
    p_val = float(2.0 * stats.norm.sf(abs(z_val)))

    # Non-null variance (Cohen 1960)
    diag_p = np.diag(p_mat)
    marg_sum = p_row + p_col
    term1 = float(np.sum(diag_p * ((1.0 - pe) - marg_sum * (1.0 - po)) ** 2))
    off_mask = ~np.eye(k, dtype=bool)
    row_plus_col = p_row[:, None] + p_col[None, :]
    term2 = ((1.0 - po) ** 2) * float(np.sum(p_mat[off_mask] * (row_plus_col[off_mask] ** 2)))
    term3 = (po * pe - 2.0 * pe + po) ** 2
    var_k = max(0.0, (term1 + term2 - term3) / (n * ((1.0 - pe) ** 4))) if pe < 1.0 else 0.0
    se_k = float(np.sqrt(var_k))
    ci_l = float(max(-1.0, kappa - 1.959964 * se_k))
    ci_u = float(min(1.0, kappa + 1.959964 * se_k))

    def _weighted_kappa(power: int) -> float:
        i_grid, j_grid = np.indices((k, k))
        w = 1.0 - (np.abs(i_grid - j_grid) ** power) / ((k - 1) ** power)
        po_w = float(np.sum(w * p_mat))
        pe_w = float(np.sum(w * e_mat))
        return (po_w - pe_w) / (1.0 - pe_w) if pe_w < 1.0 else 1.0

    def _benchmark(kv: float) -> str:
        if kv >= 0.81:
            return "Almost Perfect (極高度一致)"
        if kv >= 0.61:
            return "Substantial (高度一致)"
        if kv >= 0.41:
            return "Moderate (中度一致)"
        if kv >= 0.21:
            return "Fair (尚可)"
        return "Slight / Poor (低度一致)"

    rows = [
        {
            "指標類型": "Cohen's Kappa (Unweighted κ)",
            "Kappa (κ)": kappa,
            "SE": se_k,
            "95% CI Lower": ci_l,
            "95% CI Upper": ci_u,
            "觀察一致率 Po (%)": po * 100.0,
            "z": z_val,
            "p (格式化)": format_p_value(p_val),
            "Landis-Koch 等級": _benchmark(kappa),
        }
    ]
    if k >= 3:
        kw_lin = _weighted_kappa(1)
        kw_quad = _weighted_kappa(2)
        rows.append(
            {
                "指標類型": "Linear Weighted Kappa (線性加權)",
                "Kappa (κ)": kw_lin,
                "SE": np.nan,
                "95% CI Lower": np.nan,
                "95% CI Upper": np.nan,
                "觀察一致率 Po (%)": po * 100.0,
                "z": np.nan,
                "p (格式化)": "—",
                "Landis-Koch 等級": _benchmark(kw_lin),
            }
        )
        rows.append(
            {
                "指標類型": "Quadratic Weighted Kappa (二次加權)",
                "Kappa (κ)": kw_quad,
                "SE": np.nan,
                "95% CI Lower": np.nan,
                "95% CI Upper": np.nan,
                "觀察一致率 Po (%)": po * 100.0,
                "z": np.nan,
                "p (格式化)": "—",
                "Landis-Koch 等級": _benchmark(kw_quad),
            }
        )

    is_sig = p_val < 0.05
    stars = p_to_stars(p_val)
    return {
        "test_type": "cohens_kappa",
        "observed_table": obs_df,
        "p_value": p_val,
        "stars": stars,
        "is_sig": is_sig,
        "sig_headline": f"Cohen's κ = {kappa:.3f} ({_benchmark(kappa).split()[0]}) · p = {format_p_value(p_val)}",
        "sig_detail": f"95% CI <code>[{ci_l:.3f}, {ci_u:.3f}]</code> · 觀察一致率 <code>{po * 100:.1f}%</code> (N = {n})",
        "filtered_df": sub,
        "tables": [
            {"caption": "評分者交叉一致性矩陣", "df": obs_df, "show_index": True},
            {"caption": "Cohen's Kappa 一致性檢定結果表", "df": pd.DataFrame(rows), "show_index": False},
        ],
    }


def run_icc_analysis(
    df: pd.DataFrame,
    rater_cols: List[str],
) -> Dict[str, Any]:
    """Shrout & Fleiss (1979) / McGraw & Wong (1996) Intraclass Correlation Coefficients ICC(2,1), ICC(2,k), ICC(3,1), ICC(3,k)."""
    if len(rater_cols) < 2:
        raise ValueError("ICC 組內相關係數分析至少需要選擇 2 個重複量測／評分者數值欄位。")

    sub = df[rater_cols].apply(pd.to_numeric, errors="coerce").dropna()
    n, k = sub.shape
    if n < 4:
        raise ValueError("ICC 分析至少需要 4 位有效受試者（N ≥ 4）。")

    mat = sub.to_numpy(dtype=float)
    grand = float(np.mean(mat))
    row_m = np.mean(mat, axis=1)
    col_m = np.mean(mat, axis=0)

    ss_total = float(np.sum((mat - grand) ** 2))
    ss_rows = float(k * np.sum((row_m - grand) ** 2))
    ss_cols = float(n * np.sum((col_m - grand) ** 2))
    ss_err = max(1e-12, ss_total - ss_rows - ss_cols)

    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))

    f_val = ms_r / ms_e
    p_val = float(stats.f.sf(f_val, n - 1, (n - 1) * (k - 1)))
    f_low = f_val / float(stats.f.ppf(0.975, n - 1, (n - 1) * (k - 1)))
    f_high = f_val * float(stats.f.ppf(0.975, (n - 1) * (k - 1), n - 1))

    # ICC(3,1) and ICC(3,k): Two-way Mixed Consistency
    icc_3_1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e)
    ci31_l = (f_low - 1.0) / (f_low + k - 1.0)
    ci31_u = (f_high - 1.0) / (f_high + k - 1.0)

    icc_3_k = (ms_r - ms_e) / ms_r if ms_r > 0 else np.nan
    ci3k_l = 1.0 - 1.0 / f_low
    ci3k_u = 1.0 - 1.0 / f_high

    # ICC(2,1) and ICC(2,k): Two-way Random Absolute Agreement (McGraw & Wong exact Satterthwaite CI)
    icc_2_1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e))
    icc_2_k = (ms_r - ms_e) / (ms_r + (ms_c - ms_e) / n)

    fj = ms_c / ms_e
    vn_num = (k - 1) * (n - 1) * ((k * icc_2_1 * fj + n * (1.0 + (k - 1) * icc_2_1) - k * icc_2_1) ** 2)
    vn_den = ((n - 1) * (k ** 2) * (icc_2_1 ** 2) * (fj ** 2)) + ((n * (1.0 + (k - 1) * icc_2_1) - k * icc_2_1) ** 2)
    v_df = max(1.0, vn_num / max(vn_den, 1e-12))
    f_u = float(stats.f.ppf(0.975, n - 1, v_df))
    f_l = float(stats.f.ppf(0.975, v_df, n - 1))
    ci21_l = (n * (ms_r - f_u * ms_e)) / (f_u * (k * ms_c + (k * n - k - n) * ms_e) + n * ms_r)
    ci21_u = (n * (f_l * ms_r - ms_e)) / (k * ms_c + (k * n - k - n) * ms_e + n * f_l * ms_r)
    ci2k_l = (ci21_l * k) / (1.0 + (k - 1) * ci21_l) if (1.0 + (k - 1) * ci21_l) != 0 else np.nan
    ci2k_u = (ci21_u * k) / (1.0 + (k - 1) * ci21_u) if (1.0 + (k - 1) * ci21_u) != 0 else np.nan

    rows = [
        {"ICC 模型": "ICC(2,1) — 雙向隨機・絕對一致（單一量測）", "ICC": icc_2_1, "95% CI Lower": ci21_l, "95% CI Upper": ci21_u, "F": f_val, "p (格式化)": format_p_value(p_val)},
        {"ICC 模型": f"ICC(2,{k}) — 雙向隨機・絕對一致（平均量測）", "ICC": icc_2_k, "95% CI Lower": ci2k_l, "95% CI Upper": ci2k_u, "F": f_val, "p (格式化)": format_p_value(p_val)},
        {"ICC 模型": "ICC(3,1) — 雙向混合・相對一致性（單一量測）", "ICC": icc_3_1, "95% CI Lower": ci31_l, "95% CI Upper": ci31_u, "F": f_val, "p (格式化)": format_p_value(p_val)},
        {"ICC 模型": f"ICC(3,{k}) — 雙向混合・相對一致性（平均量測）", "ICC": icc_3_k, "95% CI Lower": ci3k_l, "95% CI Upper": ci3k_u, "F": f_val, "p (格式化)": format_p_value(p_val)},
    ]
    icc_df = pd.DataFrame(rows)
    forest_df = pd.DataFrame(
        [
            {
                "Label": r["ICC 模型"].split(" — ")[0],
                "Estimate": float(r["ICC"]),
                "CI_Low": float(r["95% CI Lower"]),
                "CI_High": float(r["95% CI Upper"]),
                "P_Value": p_val,
                "Display_Text": f"{r['ICC']:.3f} [{r['95% CI Lower']:.3f}, {r['95% CI Upper']:.3f}]",
            }
            for r in rows
        ]
    )

    is_sig = p_val < 0.05
    return {
        "test_type": "icc_analysis",
        "cols": rater_cols,
        "p_value": p_val,
        "stars": p_to_stars(p_val),
        "is_sig": is_sig,
        "sig_headline": f"ICC(2,1) = {icc_2_1:.3f} · ICC(3,1) = {icc_3_1:.3f} ({p_to_stars(p_val)})",
        "sig_detail": f"ICC(2,1) 95% CI <code>[{ci21_l:.3f}, {ci21_u:.3f}]</code> · N = <code>{n}</code>, Raters = <code>{k}</code>",
        "filtered_df": sub,
        "forest_df": forest_df,
        "forest_meta": {"null_value": 0.5, "log_scale": False, "x_label": "Intraclass Correlation Coefficient (ICC & 95% CI)"},
        "tables": [
            {"caption": "組內相關係數 (ICC) 雙向隨機與雙向混合模型彙總表", "df": icc_df, "show_index": False},
        ],
    }


# ===========================================================================
# 7. STUDY DESIGN: Sample Size & Statistical Power Analysis
# ===========================================================================

def _power_for_design(
    design: str,
    n_per_group: float,
    effect_size: float,
    alpha: float = 0.05,
    two_sided: bool = True,
    ratio: float = 1.0,
    k_groups: int = 3,
    p1: float = 0.30,
    p2: float = 0.50,
    hr: float = 0.60,
    event_rate: float = 0.70,
) -> float:
    """Exact non-central t / F / normal statistical power calculation."""
    alpha_tail = alpha / 2.0 if two_sided else alpha
    if design == "two_sample_t":
        n1 = max(2.0, float(n_per_group))
        n2 = max(2.0, float(n_per_group) * ratio)
        df_v = n1 + n2 - 2.0
        ncp = abs(effect_size) * np.sqrt((n1 * n2) / (n1 + n2))
        if ncp > 15.0:
            return 1.0
        t_crit = float(stats.t.ppf(1.0 - alpha_tail, df=df_v))
        pwr = float(stats.nct.sf(t_crit, df=df_v, nc=ncp))
        if two_sided:
            pwr += float(stats.nct.cdf(-t_crit, df=df_v, nc=ncp))
        return float(np.clip(pwr, 0.0, 1.0))

    if design == "paired_t":
        n = max(3.0, float(n_per_group))
        df_v = n - 1.0
        ncp = abs(effect_size) * np.sqrt(n)
        if ncp > 15.0:
            return 1.0
        t_crit = float(stats.t.ppf(1.0 - alpha_tail, df=df_v))
        pwr = float(stats.nct.sf(t_crit, df=df_v, nc=ncp))
        if two_sided:
            pwr += float(stats.nct.cdf(-t_crit, df=df_v, nc=ncp))
        return float(np.clip(pwr, 0.0, 1.0))

    if design == "one_way_anova":
        n_g = max(2.0, float(n_per_group))
        n_tot = n_g * k_groups
        df1 = k_groups - 1.0
        df2 = max(1.0, n_tot - k_groups)
        ncp = (effect_size ** 2) * n_tot
        if ncp > 120.0:
            return 1.0
        f_crit = float(stats.f.ppf(1.0 - alpha, df1, df2))
        return float(np.clip(stats.ncf.sf(f_crit, df1, df2, nc=ncp), 0.0, 1.0))

    if design == "two_proportions":
        n1 = max(2.0, float(n_per_group))
        n2 = max(2.0, float(n_per_group) * ratio)
        p_bar = (n1 * p1 + n2 * p2) / (n1 + n2)
        se0 = np.sqrt(max(p_bar * (1.0 - p_bar) * (1.0 / n1 + 1.0 / n2), 1e-12))
        se1 = np.sqrt(max(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2, 1e-12))
        z_crit = float(stats.norm.ppf(1.0 - alpha_tail))
        diff = abs(p2 - p1)
        pwr = float(stats.norm.sf((z_crit * se0 - diff) / se1))
        if two_sided:
            pwr += float(stats.norm.cdf((-z_crit * se0 - diff) / se1))
        return float(np.clip(pwr, 0.0, 1.0))

    # Survival Log-rank (Schoenfeld formula)
    n1 = max(2.0, float(n_per_group))
    n2 = max(2.0, float(n_per_group) * ratio)
    n_tot = n1 + n2
    d_events = n_tot * event_rate
    pi1 = 1.0 / (1.0 + ratio)
    pi2 = ratio / (1.0 + ratio)
    z_crit = float(stats.norm.ppf(1.0 - alpha_tail))
    ncp = abs(np.log(max(hr, 1e-6))) * np.sqrt(max(d_events * pi1 * pi2, 1e-12))
    pwr = float(stats.norm.sf(z_crit - ncp))
    if two_sided:
        pwr += float(stats.norm.cdf(-z_crit - ncp))
    return float(np.clip(pwr, 0.0, 1.0))


def run_study_design_power(
    design: str = "two_sample_t",
    effect_size: float = 0.5,
    alpha: float = 0.05,
    target_power: float = 0.80,
    two_sided: bool = True,
    ratio: float = 1.0,
    dropout_rate: float = 0.10,
    k_groups: int = 3,
    p1: float = 0.30,
    p2: float = 0.55,
    hr: float = 0.60,
    event_rate: float = 0.70,
) -> Dict[str, Any]:
    """Solve required sample size for target power + generate power curves & sensitivity tables."""
    if design == "two_proportions" and abs(p2 - p1) < 1e-6:
        raise ValueError("雙組比例檢定中，兩組預期比例 p₁ 與 p₂ 不可完全相同。")
    if design == "survival_logrank" and abs(hr - 1.0) < 1e-6:
        raise ValueError("存活分析樣本數計算中，預期風險比 HR 不可等於 1.0。")
    if design in ("two_sample_t", "paired_t", "one_way_anova") and abs(effect_size) < 1e-6:
        raise ValueError("預期效果量不可為 0。")

    # Integer search + binary refinement up to 50,000 per group
    lo, hi = (3, 50000)
    while lo < hi:
        mid = (lo + hi) // 2
        pwr = _power_for_design(
            design, mid, effect_size, alpha=alpha, two_sided=two_sided, ratio=ratio,
            k_groups=k_groups, p1=p1, p2=p2, hr=hr, event_rate=event_rate,
        )
        if pwr >= target_power:
            hi = mid
        else:
            lo = mid + 1

    n1_req = int(lo)
    achieved = _power_for_design(
        design, n1_req, effect_size, alpha=alpha, two_sided=two_sided, ratio=ratio,
        k_groups=k_groups, p1=p1, p2=p2, hr=hr, event_rate=event_rate,
    )
    if design == "paired_t":
        n_total_raw = n1_req
        grp_desc = f"{n1_req} 對受試者"
    elif design == "one_way_anova":
        n_total_raw = n1_req * k_groups
        grp_desc = f"每組 {n1_req} 人 × {k_groups} 組"
    else:
        n2_req = int(np.ceil(n1_req * ratio))
        n_total_raw = n1_req + n2_req
        grp_desc = f"組 1 = {n1_req} 人, 組 2 = {n2_req} 人"

    adj_factor = 1.0 / max(1.0 - dropout_rate, 0.05)
    n_total_dropout = int(np.ceil(n_total_raw * adj_factor))

    design_names = {
        "two_sample_t": "雙組獨立樣本 t 檢定 (Two-sample t-test)",
        "paired_t": "成對樣本 t 檢定 (Paired t-test)",
        "one_way_anova": f"單因子變異數分析 (One-way ANOVA, {k_groups} 組)",
        "two_proportions": "雙組比例比較檢定 (Two-proportion Z / χ² test)",
        "survival_logrank": "存活分析 Log-rank 檢定 (Schoenfeld 法)",
    }

    if design == "two_proportions":
        eff_label = f"p₁ = {p1:.2%}, p₂ = {p2:.2%} (Δ = {p2 - p1:+.2%})"
    elif design == "survival_logrank":
        eff_label = f"HR = {hr:.2f}, 預期事件率 = {event_rate:.0%}"
    elif design == "one_way_anova":
        eff_label = f"Cohen's f = {effect_size:.3f}"
    else:
        eff_label = f"Cohen's d = {effect_size:.3f}"

    summary_table = pd.DataFrame(
        [
            {
                "研究設計": design_names.get(design, design),
                "假設效果量": eff_label,
                "顯著水準 α": f"{alpha} ({'雙尾' if two_sided else '單尾'})",
                "目標檢定力 (1-β)": f"{target_power:.0%}",
                "實際達成檢定力": f"{achieved:.2%}",
                "各組所需樣本數": grp_desc,
                "最低總樣本數 N": n_total_raw,
                f"含流失率 ({dropout_rate:.0%}) 建議收案 N": n_total_dropout,
            }
        ]
    )

    # Sensitivity table across power targets (0.70, 0.80, 0.85, 0.90, 0.95)
    sens_rows = []
    for tp in (0.70, 0.80, 0.85, 0.90, 0.95):
        l2, h2 = (3, 50000)
        while l2 < h2:
            m2 = (l2 + h2) // 2
            if _power_for_design(
                design, m2, effect_size, alpha=alpha, two_sided=two_sided, ratio=ratio,
                k_groups=k_groups, p1=p1, p2=p2, hr=hr, event_rate=event_rate,
            ) >= tp:
                h2 = m2
            else:
                l2 = m2 + 1
        nt = l2 if design == "paired_t" else (l2 * k_groups if design == "one_way_anova" else l2 + int(np.ceil(l2 * ratio)))
        sens_rows.append(
            {
                "目標檢定力 Power": f"{tp:.0%}",
                "每組樣本數 (n₁)": l2,
                "最低總樣本數 N": nt,
                f"含 {dropout_rate:.0%} 流失建議收案數": int(np.ceil(nt * adj_factor)),
            }
        )

    # Power curves across N grid for 3 effect sizes (0.75x, 1.0x, 1.25x)
    max_n_plot = max(20, min(int(n1_req * 1.8), 2000))
    n_grid = np.unique(np.linspace(4, max_n_plot, 60).astype(int))
    curves: List[Dict[str, Any]] = []
    for scale, tag in ((0.75, "保守效果量 (0.75×)"), (1.0, "設定效果量 (1.0×)"), (1.25, "樂觀效果量 (1.25×)")):
        if design == "two_proportions":
            p2_s = float(np.clip(p1 + (p2 - p1) * scale, 0.01, 0.99))
            lbl = f"{tag}: Δp={abs(p2_s - p1):.2f}"
            ys = [_power_for_design(design, float(nv), effect_size, alpha, two_sided, ratio, k_groups, p1, p2_s, hr, event_rate) for nv in n_grid]
        elif design == "survival_logrank":
            hr_s = float(np.exp(np.log(hr) * scale))
            lbl = f"{tag}: HR={hr_s:.2f}"
            ys = [_power_for_design(design, float(nv), effect_size, alpha, two_sided, ratio, k_groups, p1, p2, hr_s, event_rate) for nv in n_grid]
        else:
            es_s = effect_size * scale
            lbl = f"{tag}: ES={es_s:.2f}"
            ys = [_power_for_design(design, float(nv), es_s, alpha, two_sided, ratio, k_groups, p1, p2, hr, event_rate) for nv in n_grid]
        curves.append({"label": lbl, "n_grid": n_grid, "power": np.asarray(ys, dtype=float), "is_primary": scale == 1.0})

    return {
        "test_type": "power_analysis",
        "design": design,
        "n1_required": n1_req,
        "n_total_raw": n_total_raw,
        "n_total_dropout": n_total_dropout,
        "target_power": target_power,
        "achieved_power": achieved,
        "power_curves": curves,
        "p_value": np.nan,
        "stars": "",
        "is_sig": True,
        "sig_headline": f"Required Sample Size N = {n_total_raw} (含流失建議 N = {n_total_dropout})",
        "sig_detail": f"{grp_desc} · Power = <code>{achieved:.1%}</code> (α = {alpha}, {eff_label})",
        "tables": [
            {"caption": "研究設計樣本數與檢定力估算結果", "df": summary_table, "show_index": False},
            {"caption": "不同檢定力目標下之樣本數敏感度對照表", "df": pd.DataFrame(sens_rows), "show_index": False},
        ],
    }


# ===========================================================================
# 8. VARIABLE DISCRETIZATION & OPTIMAL CUTPOINT ENGINE
# ===========================================================================

def run_variable_discretization(
    df: pd.DataFrame,
    value_col: str,
    method: str = "quantile",  # "quantile", "equal_width", "custom", "roc_youden"
    n_bins: int = 4,
    custom_cutoffs: Optional[List[float]] = None,
    custom_labels: Optional[List[str]] = None,
    outcome_col: Optional[str] = None,
    positive_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Discretize a continuous variable into clinical/quantile/ROC-optimal groups + summary & outcome association."""
    s_num = pd.to_numeric(df[value_col], errors="coerce")
    valid = s_num.dropna()
    if len(valid) < 4:
        raise ValueError(f"欄位「{value_col}」有效數值少於 4 筆，無法進行變數切分。")

    cutpoints: List[float] = []
    method_desc = ""

    if method == "quantile":
        q_probs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(valid.to_numpy(dtype=float), q_probs))
        if len(edges) < 3:
            raise ValueError(f"欄位「{value_col}」重複數值過多，無法等分為 {n_bins} 個分位數組別。")
        cutpoints = [float(x) for x in edges[1:-1]]
        actual_k = len(edges) - 1
        q_names = {2: ["Low (≤Median)", "High (>Median)"], 3: ["T1 (Low)", "T2 (Mid)", "T3 (High)"], 4: ["Q1", "Q2", "Q3", "Q4"]}
        labels = custom_labels if (custom_labels and len(custom_labels) == actual_k) else q_names.get(actual_k, [f"G{i+1}" for i in range(actual_k)])
        edges_ext = [-np.inf] + cutpoints + [np.inf]
        binned = pd.cut(s_num, bins=edges_ext, labels=labels, include_lowest=True)
        method_desc = f"{actual_k} 等分位數切分 (切點：{', '.join(f'{c:.3f}' for c in cutpoints)})"

    elif method == "equal_width":
        vmin, vmax = float(valid.min()), float(valid.max())
        if vmin == vmax:
            raise ValueError(f"欄位「{value_col}」所有數值相同，無法切分。")
        edges = np.linspace(vmin, vmax, n_bins + 1)
        cutpoints = [float(x) for x in edges[1:-1]]
        labels = custom_labels if (custom_labels and len(custom_labels) == n_bins) else [f"Bin {i+1} ({edges[i]:.2f}–{edges[i+1]:.2f})" for i in range(n_bins)]
        edges_ext = [-np.inf] + cutpoints + [np.inf]
        binned = pd.cut(s_num, bins=edges_ext, labels=labels, include_lowest=True)
        method_desc = f"{n_bins} 等寬區間切分 (切點：{', '.join(f'{c:.3f}' for c in cutpoints)})"

    elif method == "custom":
        if not custom_cutoffs:
            raise ValueError("請輸入至少 1 個自訂切點數值（例如：18.5, 24, 27）。")
        cutpoints = sorted(set(float(c) for c in custom_cutoffs))
        n_grp = len(cutpoints) + 1
        if custom_labels and len(custom_labels) == n_grp:
            labels = custom_labels
        else:
            labels = [f"≤ {cutpoints[0]:g}"]
            for i in range(len(cutpoints) - 1):
                labels.append(f"({cutpoints[i]:g}, {cutpoints[i+1]:g}]")
            labels.append(f"> {cutpoints[-1]:g}")
        edges_ext = [-np.inf] + cutpoints + [np.inf]
        binned = pd.cut(s_num, bins=edges_ext, labels=labels, include_lowest=True)
        method_desc = f"自訂臨床切點 ({', '.join(f'{c:g}' for c in cutpoints)})"

    elif method == "roc_youden":
        if not outcome_col or outcome_col not in df.columns:
            raise ValueError("ROC 最佳切點切分需要指定一個二元結果欄位。")
        roc_res = run_roc_analysis(df, outcome_col=outcome_col, marker_col=value_col, positive_label=positive_label)
        opt_c = float(roc_res["real_cutoff"])
        cutpoints = [opt_c]
        labels = custom_labels if (custom_labels and len(custom_labels) == 2) else [f"Low (< {opt_c:.3f})", f"High (≥ {opt_c:.3f})"]
        raw_vals = [None if pd.isna(v) else (labels[1] if float(v) >= opt_c else labels[0]) for v in s_num]
        binned = pd.Series(pd.Categorical(raw_vals, categories=labels), index=df.index)
        method_desc = f"ROC Youden's J 最佳切點 ({opt_c:.4f}, AUC = {roc_res['roc_curve']['auc']:.3f})"
    else:
        raise ValueError(f"不支援的切分方式：{method}")

    cat_series = binned.astype("object")
    cat_series[s_num.isna()] = np.nan

    work_df = df.copy()
    new_col_name = f"{value_col}_Cat"
    work_df[new_col_name] = cat_series
    sub_plot = work_df[[value_col, new_col_name]].dropna().copy()
    sub_plot[value_col] = pd.to_numeric(sub_plot[value_col], errors="coerce")
    sub_plot[new_col_name] = sub_plot[new_col_name].astype(str)

    has_outcome = bool(outcome_col and outcome_col in df.columns and df[outcome_col].dropna().nunique() == 2)
    pos_out = ""
    if has_outcome and outcome_col:
        outs = list(dict.fromkeys(df[outcome_col].dropna().astype(str).tolist()))
        pos_out = positive_label if (positive_label in outs) else outs[0]

    rows: List[Dict[str, Any]] = []
    n_valid = int(cat_series.notna().sum())
    for lbl in labels:
        mask = cat_series == lbl
        vals = s_num[mask].dropna().to_numpy(dtype=float)
        cnt = len(vals)
        row_dict: Dict[str, Any] = {
            "切分組別": str(lbl),
            "人數 N": cnt,
            "佔比 (%)": (cnt / n_valid * 100.0) if n_valid > 0 else 0.0,
            "實際範圍 [Min, Max]": f"[{float(np.min(vals)):.3f}, {float(np.max(vals)):.3f}]" if cnt > 0 else "—",
            "Mean": float(np.mean(vals)) if cnt > 0 else np.nan,
            "SD": float(np.std(vals, ddof=1)) if cnt >= 2 else np.nan,
            "Median": float(np.median(vals)) if cnt > 0 else np.nan,
        }
        if has_outcome and outcome_col:
            out_sub = df.loc[mask, outcome_col].dropna().astype(str)
            ev_cnt = int((out_sub == pos_out).sum())
            row_dict[f"事件數 ({pos_out})"] = f"{ev_cnt} / {len(out_sub)} ({(ev_cnt / len(out_sub) * 100.0) if len(out_sub) else 0.0:.1f}%)"
        rows.append(row_dict)

    p_assoc = np.nan
    assoc_note = ""
    if has_outcome and outcome_col:
        ct = pd.crosstab(cat_series, df[outcome_col].astype(str))
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi2_v, p_assoc, dof_v, _ = stats.chi2_contingency(ct)
            assoc_note = f" · 與 {outcome_col} 關聯 χ²({dof_v}) = {chi2_v:.2f}, p = {format_p_value(float(p_assoc))}"

    return {
        "test_type": "variable_cutpoint",
        "value_col": value_col,
        "new_col_name": new_col_name,
        "binned_series": cat_series,
        "cutpoints": cutpoints,
        "group_labels": [str(l) for l in labels],
        "method_desc": method_desc,
        "p_value": float(p_assoc) if np.isfinite(p_assoc) else np.nan,
        "stars": p_to_stars(float(p_assoc)) if np.isfinite(p_assoc) else "",
        "is_sig": (float(p_assoc) < 0.05) if np.isfinite(p_assoc) else None,
        "sig_headline": f"變數切分完成：共分為 {len(labels)} 組 (有效 N = {n_valid})",
        "sig_detail": f"<code>{method_desc}</code>{assoc_note}",
        "filtered_df": sub_plot,
        "tables": [
            {"caption": f"「{value_col}」變數切分各組分佈摘要表", "df": pd.DataFrame(rows), "show_index": False},
        ],
    }
