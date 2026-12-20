"""Advanced Publication-Ready Matplotlib & Seaborn Chart Renderers.

Includes:
- Forest Plot (森林圖: OR / HR / Beta / Mean Diff & 95% CI)
- Kaplan-Meier & Cumulative Incidence Step Plots (存活與累積發生率階梯圖)
- ECDF Step Plot & Group Mean/Proportion Step Plots (經驗累積分佈階梯圖 & 組別階梯趨勢圖)
- Violin Plot (Quartiles) & Half-Violin Raincloud Plot (四分位小提琴圖 & 半小提琴雲雨圖)
- Point + Error Bar Plot (點估計誤差線圖)
- Two-way Interaction Plot & Repeated-Measures Trajectory Plot (雙因子交互作用圖 & 重複測量軌跡圖)
- ROC Curve, Bland-Altman Agreement Plot, Power vs Sample Size Curve, Residual Diagnostics & Cutpoint Histogram
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns

from modules.stats_engine import format_p_value


CHART_TYPE_LABELS: Dict[str, str] = {
    "Bar + Error Bar": "長條圖＋誤差線 (Bar + Error Bar)",
    "Boxplot + Stripplot": "箱型圖＋散佈點 (Boxplot + Stripplot)",
    "Violin + Stripplot": "小提琴圖＋散佈點 (Violin + Stripplot)",
    "Violin Plot (Quartiles)": "小提琴分佈圖＋四分位線 (Violin + Quartiles)",
    "Raincloud Plot": "半小提琴雲雨圖 (Raincloud Plot)",
    "Point + Error Bar Plot": "點估計＋誤差線圖 (Point + Error Bar)",
    "Forest Plot": "森林圖 (Forest Plot — 效果量 / OR / HR 95% CI)",
    "ECDF Step Plot": "累積分佈階梯圖 (ECDF Step Plot)",
    "Group Mean Step Plot": "組別趨勢階梯圖 (Mean / Proportion Step Plot)",
    "Kaplan-Meier Step Plot": "Kaplan-Meier 存活階梯圖 (KM Step Curve)",
    "Cumulative Incidence Step Plot": "累積事件發生率階梯圖 (1 − KM Step Plot)",
    "Paired Dot-Line Plot": "成對前後連線圖 (Paired Dot-Line Plot)",
    "Interaction Plot": "雙因子交互作用剖面圖 (Two-way Interaction Plot)",
    "Histogram + KDE": "分佈直方圖＋核密度曲線 (Histogram + KDE)",
    "Cutpoint Histogram + KDE": "變數切分直方圖＋切點分界線 (Cutpoint Histogram)",
    "Scatter + Regression Line": "散佈圖＋迴歸擬合線 (Scatter + 95% CI)",
    "Residual vs Fitted Plot": "殘差診斷散佈圖 (Residuals vs Fitted)",
    "Correlation Heatmap": "相關係數矩陣熱圖 (Correlation Heatmap)",
    "ROC Curve": "ROC 診斷曲線圖 (ROC Curve + AUC & 最佳切點)",
    "Bland-Altman Plot": "Bland-Altman 量測一致性散佈圖 (Bias & 95% LoA)",
    "Power Curve": "檢定力與樣本數曲線圖 (Power vs Sample Size Curve)",
    "Grouped Bar (Count)": "分組長條圖 — 次數 (Grouped Bar Count)",
    "Grouped Bar (Percentage)": "分組長條圖 — 百分比 (Grouped Bar %)",
    "Stacked Bar (100%)": "100% 堆疊百分比長條圖 (100% Stacked Bar)",
    "Contingency Heatmap": "列聯表／一致性熱圖 (Contingency Heatmap)",
}


def format_chart_type_label(chart_key: str) -> str:
    """Return human-friendly Traditional Chinese + English chart label."""
    return CHART_TYPE_LABELS.get(chart_key, chart_key)


# ---------------------------------------------------------------------------
# 1. Forest Plot (森林圖)
# ---------------------------------------------------------------------------

def plot_forest(
    ax: plt.Axes,
    stats_result: Dict[str, Any],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
) -> Tuple[bool, bool]:
    """Render a NEJM / Lancet style Forest Plot from stats_result['forest_df']."""
    forest_df: Optional[pd.DataFrame] = stats_result.get("forest_df")
    meta: Dict[str, Any] = stats_result.get("forest_meta", {})

    if forest_df is None or forest_df.empty:
        ax.text(
            0.5,
            0.5,
            "此檢定結果無可繪製森林圖之信賴區間項目",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=cfg.axis_label_size,
        )
        return (False, False)

    work = forest_df.dropna(subset=["Estimate", "CI_Low", "CI_High"]).copy().reset_index(drop=True)
    if work.empty:
        ax.text(0.5, 0.5, "信賴區間包含無限值或缺漏，請切換其他圖表", ha="center", va="center", transform=ax.transAxes)
        return (False, False)

    n_rows = len(work)
    null_val = float(meta.get("null_value", 0.0))
    use_log = bool(meta.get("log_scale", False)) and bool((work["CI_Low"] > 0).all()) and bool((work["Estimate"] > 0).all())

    colors = palette_fn(cfg.palette, max(2, n_rows))
    y_positions = np.arange(n_rows)[::-1]

    if use_log:
        ax.set_xscale("log")

    # Subtle alternating row bands
    for idx, y_pos in enumerate(y_positions):
        if idx % 2 == 1:
            ax.axhspan(y_pos - 0.42, y_pos + 0.42, color="#F4F7FB", zorder=0)

    ax.axvline(null_val, color="#DC2626", linestyle="--", linewidth=1.35, alpha=0.85, zorder=2)

    for idx, row in work.iterrows():
        yp = float(y_positions[idx])
        est = float(row["Estimate"])
        cl = float(row["CI_Low"])
        cu = float(row["CI_High"])
        pv = row.get("P_Value", np.nan)
        is_sig_row = (not pd.isna(pv)) and (float(pv) < 0.05)
        c = colors[idx % len(colors)]
        err_left = max(0.0, est - cl)
        err_right = max(0.0, cu - est)
        ax.errorbar(
            est,
            yp,
            xerr=[[err_left], [err_right]],
            fmt="s" if is_sig_row else "o",
            color=c,
            ecolor="#1E293B",
             elinewidth=1.6,
            capsize=4.5,
            markersize=max(cfg.point_size * 1.45, 6.5),
            markeredgecolor="#111111",
            markeredgewidth=1.0,
            zorder=4,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([str(x) for x in work["Label"]])
    ax.set_ylim(-0.65, n_rows - 0.35)

    # Expand right margin slightly to display crisp aligned text values [Estimate (95% CI)]
    if cfg.show_sig and "Display_Text" in work.columns:
        x_min_cur, x_max_cur = ax.get_xlim()
        if use_log:
            log_span = max(np.log10(max(x_max_cur, 1e-6)) - np.log10(max(x_min_cur, 1e-6)), 0.3)
            new_max = 10 ** (np.log10(max(x_max_cur, 1e-6)) + log_span * 0.58)
            text_x = 10 ** (np.log10(max(x_max_cur, 1e-6)) + log_span * 0.05)
        else:
            span = max(x_max_cur - x_min_cur, 1e-6)
            new_max = x_max_cur + span * 0.58
            text_x = x_max_cur + span * 0.04
        ax.set_xlim(x_min_cur, new_max)
        for idx, row in work.iterrows():
            yp = float(y_positions[idx])
            pv = row.get("P_Value", np.nan)
            weight = "bold" if ((not pd.isna(pv)) and float(pv) < 0.05) else "normal"
            ax.text(
                text_x,
                yp,
                str(row["Display_Text"]),
                va="center",
                ha="left",
                fontsize=max(cfg.tick_size - 0.8, 8.5),
                fontweight=weight,
                color="#1E293B",
            )

    if not cfg.xlabel and meta.get("x_label"):
        ax.set_xlabel(str(meta["x_label"]), fontsize=cfg.axis_label_size, labelpad=8)

    return (not use_log, False)


# ---------------------------------------------------------------------------
# 2. Step Plots: Kaplan-Meier, Cumulative Incidence, ECDF & Group Mean Step
# ---------------------------------------------------------------------------

def plot_kaplan_meier_step(
    ax: plt.Axes,
    stats_result: Dict[str, Any],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
    cumulative_incidence: bool = False,
) -> Tuple[bool, bool, bool]:
    """Render Kaplan-Meier survival step curves (or 1 - S(t) cumulative incidence) with 95% CI & censor ticks."""
    curves: Dict[str, Dict[str, Any]] = stats_result.get("curves", {})
    names = list(curves.keys())
    colors = palette_fn(cfg.palette, max(1, len(names)))

    for idx, g_name in enumerate(names):
        km = curves[g_name]
        t = km["times"]
        s = km["surv"]
        cl = km["ci_low"]
        cu = km["ci_high"]
        y_main = (1.0 - s) if cumulative_incidence else s
        y_lo = (1.0 - cu) if cumulative_incidence else cl
        y_hi = (1.0 - cl) if cumulative_incidence else cu
        c = colors[idx % len(colors)]

        lbl = f"{g_name} (n={km['n_total']}, events={km['n_events']})"
        ax.step(t, y_main, where="post", color=c, linewidth=2.2, label=lbl, zorder=3)
        ax.fill_between(t, y_lo, y_hi, step="post", color=c, alpha=0.15, zorder=1)

        if cfg.show_points and len(km["censor_times"]) > 0:
            c_y = (1.0 - km["censor_survs"]) if cumulative_incidence else km["censor_survs"]
            ax.plot(
                km["censor_times"],
                c_y,
                linestyle="None",
                marker="+",
                color=c,
                markersize=max(cfg.point_size * 1.6, 7.5),
                markeredgewidth=1.5,
                zorder=4,
            )

    ax.axhline(0.5, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)
    ax.set_ylim(-0.03, 1.05)

    lr = stats_result.get("logrank")
    if cfg.show_sig and lr and np.isfinite(lr.get("p_logrank", np.nan)):
        p_txt = format_p_value(float(lr["p_logrank"]))
        loc_y = 0.96 if cumulative_incidence else 0.16
        va_align = "top" if cumulative_incidence else "bottom"
        ax.text(
            0.04 if cumulative_incidence else 0.04,
            loc_y,
            f"Log-rank χ²({lr['df']}) = {lr['chi2_logrank']:.2f}\np = {p_txt}",
            transform=ax.transAxes,
            ha="left",
            va=va_align,
            fontsize=max(cfg.tick_size - 0.5, 9.0),
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )

    ax.legend(loc="best", frameon=True)
    return (True, True, True)


def plot_ecdf_step(
    ax: plt.Axes,
    df: pd.DataFrame,
    value_col: str,
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
    group_col: Optional[str] = None,
    order: Optional[List[str]] = None,
    cutpoints: Optional[List[float]] = None,
) -> Tuple[bool, bool, bool]:
    """Render Empirical Cumulative Distribution Function (ECDF) Step Plot."""
    if group_col and group_col in df.columns:
        sub = df[[group_col, value_col]].dropna().copy()
        sub[group_col] = sub[group_col].astype(str)
        groups = order if order else list(dict.fromkeys(sub[group_col].tolist()))
        colors = palette_fn(cfg.palette, len(groups))
        for idx, g in enumerate(groups):
            vals = np.sort(sub.loc[sub[group_col] == g, value_col].to_numpy(dtype=float))
            if len(vals) == 0:
                continue
            xs = np.r_[vals[0], vals]
            ys = np.r_[0.0, np.arange(1, len(vals) + 1) / len(vals)]
            ax.step(xs, ys, where="post", linewidth=2.1, color=colors[idx], label=f"{g} (n={len(vals)})")
        has_leg = True
        ax.legend(loc="lower right", frameon=True)
    else:
        vals = np.sort(pd.to_numeric(df[value_col], errors="coerce").dropna().to_numpy(dtype=float))
        color = palette_fn(cfg.palette, 2)[0]
        if len(vals) > 0:
            xs = np.r_[vals[0], vals]
            ys = np.r_[0.0, np.arange(1, len(vals) + 1) / len(vals)]
            ax.step(xs, ys, where="post", linewidth=2.2, color=color, label=value_col)
        has_leg = False

    ax.axhline(0.5, color="#94A3B8", linestyle=":", linewidth=1.0)
    if cutpoints:
        for cp in cutpoints:
            ax.axvline(cp, color="#DC2626", linestyle="--", linewidth=1.35, alpha=0.85)
    ax.set_ylim(-0.02, 1.04)
    return (True, True, has_leg)


def plot_group_mean_step(
    ax: plt.Axes,
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
    err_callable_fn: Callable[[str], Callable[[Any], Tuple[float, float]]],
    order: Optional[List[str]] = None,
) -> None:
    """Render a Group Mean / Timepoint Step Profile Plot with exact error bars."""
    sub = df[[group_col, value_col]].dropna().copy()
    sub[group_col] = sub[group_col].astype(str)
    groups = order if order else list(dict.fromkeys(sub[group_col].tolist()))
    colors = palette_fn(cfg.palette, max(2, len(groups)))
    err_fn = err_callable_fn(cfg.error_bar)

    xs = np.arange(len(groups), dtype=float)
    means: List[float] = []
    lows: List[float] = []
    highs: List[float] = []
    for g in groups:
        arr = sub.loc[sub[group_col] == g, value_col].to_numpy(dtype=float)
        m = float(np.mean(arr)) if len(arr) > 0 else np.nan
        lo, hi = err_fn(arr)
        means.append(m)
        lows.append(m - lo if np.isfinite(lo) else 0.0)
        highs.append(hi - m if np.isfinite(hi) else 0.0)

    ax.step(xs, means, where="mid", color=colors[0], linewidth=2.3, zorder=3)
    ax.errorbar(
        xs,
        means,
        yerr=[lows, highs],
        fmt="o",
        color="#111111",
        markerfacecolor=colors[0],
        markeredgecolor="#111111",
        markersize=max(cfg.point_size * 1.4, 6.5),
        elinewidth=1.5,
        capsize=5.0,
        zorder=4,
    )
    if cfg.show_points:
        sns.stripplot(
            data=sub,
            x=group_col,
            y=value_col,
            order=groups,
            color="#334155",
            size=max(cfg.point_size - 0.5, 3.5),
            alpha=max(cfg.point_alpha - 0.2, 0.35),
            jitter=0.11,
            ax=ax,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.45, len(groups) - 0.55)


def plot_trend_proportion_step(
    ax: plt.Axes,
    stats_result: Dict[str, Any],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
) -> None:
    """Step plot of event proportions (%) across ordered Cochran-Armitage groups."""
    grp_df: pd.DataFrame = stats_result["group_summary"]
    order: List[str] = stats_result["order"]
    props = grp_df["事件比例 (%)"].to_numpy(dtype=float)
    xs = np.arange(len(order), dtype=float)
    color = palette_fn(cfg.palette, 2)[0]

    ax.step(xs, props, where="mid", color=color, linewidth=2.4, zorder=3)
    ax.scatter(xs, props, s=cfg.point_size * 14, color=color, edgecolor="#111111", linewidth=1.1, zorder=4)
    for x_i, p_i in zip(xs, props):
        ax.text(x_i, p_i + 2.5, f"{p_i:.1f}%", ha="center", va="bottom", fontsize=max(cfg.tick_size - 0.5, 9.0), fontweight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels(order)
    ax.set_ylim(0, min(115.0, max(props.max() + 18.0, 40.0)))
    ax.set_xlim(-0.45, len(order) - 0.55)
    if cfg.show_sig:
        p_txt = format_p_value(float(stats_result.get("p_value", np.nan)))
        ax.text(
            0.04,
            0.95,
            f"Cochran-Armitage Trend\np = {p_txt} ({stats_result.get('stars', 'ns')})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=max(cfg.tick_size - 0.5, 9.0),
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )


# ---------------------------------------------------------------------------
# 3. Advanced Violin, Raincloud & Point + Error Bar Plots
# ---------------------------------------------------------------------------

def plot_violin_quartiles(
    ax: plt.Axes,
    sub: pd.DataFrame,
    group_col: str,
    value_col: str,
    order: List[str],
    palette: List[Any],
    cfg: Any,
) -> None:
    """Publication Violin Plot with dashed Q1 / Median / Q3 quartile lines inside."""
    sns.violinplot(
        data=sub,
        x=group_col,
        y=value_col,
        hue=group_col,
        order=order,
        hue_order=order,
        palette=palette,
        inner="quart",
        linewidth=1.3,
        cut=0,
        legend=False,
        ax=ax,
    )
    if cfg.show_points:
        sns.stripplot(
            data=sub,
            x=group_col,
            y=value_col,
            order=order,
            color="#1E1E1E",
            size=max(cfg.point_size - 0.5, 3.5),
            alpha=cfg.point_alpha,
            jitter=0.10,
            edgecolor="white",
            linewidth=0.4,
            ax=ax,
        )


def plot_raincloud(
    ax: plt.Axes,
    sub: pd.DataFrame,
    group_col: str,
    value_col: str,
    order: List[str],
    palette: List[Any],
    cfg: Any,
) -> None:
    """Render a Half-Violin + Mini-Boxplot + Jittered Scatter Raincloud Plot."""
    rng = np.random.default_rng(42)
    for idx, g in enumerate(order):
        vals = sub.loc[sub[group_col] == g, value_col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        c = palette[idx % len(palette)]

        # 1. Right-side half KDE cloud
        if len(vals) >= 3 and float(np.std(vals, ddof=1)) > 0:
            kde = stats.gaussian_kde(vals)
            y_grid = np.linspace(float(np.min(vals)), float(np.max(vals)), 120)
            dens = kde(y_grid)
            max_d = float(np.max(dens))
            if max_d > 0:
                scaled = (dens / max_d) * 0.34
                ax.fill_betweenx(y_grid, idx + 0.04, idx + 0.04 + scaled, facecolor=c, alpha=0.68, edgecolor="#1E293B", linewidth=1.1, zorder=2)

        # 2. Center mini boxplot
        bp = ax.boxplot(
            [vals],
            positions=[idx],
            widths=0.11,
            patch_artist=True,
            showfliers=False,
            zorder=4,
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("white")
            patch.set_edgecolor("#111111")
            patch.set_linewidth(1.2)
        for elem in ("whiskers", "caps", "medians"):
            for line in bp[elem]:
                line.set_color("#111111")
                line.set_linewidth(1.3)

        # 3. Left-side rain (jittered points)
        if cfg.show_points:
            jit = rng.uniform(-0.26, -0.10, size=len(vals))
            ax.scatter(
                np.full(len(vals), float(idx)) + jit,
                vals,
                s=cfg.point_size * 8.5,
                color=c,
                edgecolor="#1E293B",
                linewidth=0.55,
                alpha=cfg.point_alpha,
                zorder=3,
            )

    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlim(-0.5, len(order) - 0.42)


def plot_point_errorbar(
    ax: plt.Axes,
    sub: pd.DataFrame,
    group_col: str,
    value_col: str,
    order: List[str],
    palette: List[Any],
    cfg: Any,
    err_callable_fn: Callable[[str], Callable[[Any], Tuple[float, float]]],
) -> None:
    """Mean ± SD/SEM/95% CI Point & Whisker Plot with optional background jitter."""
    if cfg.show_points:
        sns.stripplot(
            data=sub,
            x=group_col,
            y=value_col,
            order=order,
            hue=group_col,
            hue_order=order,
            palette=palette,
            size=cfg.point_size,
            alpha=max(cfg.point_alpha - 0.22, 0.30),
            jitter=0.14,
            legend=False,
            ax=ax,
        )
    err_fn = err_callable_fn(cfg.error_bar)
    for idx, g in enumerate(order):
        vals = sub.loc[sub[group_col] == g, value_col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        m = float(np.mean(vals))
        lo, hi = err_fn(vals)
        ax.errorbar(
            idx,
            m,
            yerr=[[max(0.0, m - lo)], [max(0.0, hi - m)]],
            fmt="D",
            color="#111111",
            markerfacecolor=palette[idx % len(palette)],
            markeredgecolor="#111111",
            markersize=max(cfg.point_size * 1.45, 7.0),
            elinewidth=1.8,
            capsize=5.5,
            zorder=5,
        )
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlim(-0.5, len(order) - 0.5)


# ---------------------------------------------------------------------------
# 4. Two-way ANOVA Interaction & Multi-Timepoint Repeated Measures
# ---------------------------------------------------------------------------

def plot_two_way_interaction(
    ax: plt.Axes,
    df: pd.DataFrame,
    stats_result: Dict[str, Any],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
    err_callable_fn: Callable[[str], Callable[[Any], Tuple[float, float]]],
) -> bool:
    """Two-way ANOVA Interaction Plot / Grouped Bar / Grouped Violin."""
    fa = stats_result["factor_a"]
    fb = stats_result["factor_b"]
    val = stats_result["value_col"]
    la_list = stats_result["levels_a"]
    lb_list = stats_result["levels_b"]
    palette = palette_fn(cfg.palette, len(lb_list))

    if cfg.chart_type == "Bar + Error Bar":
        sns.barplot(
            data=df,
            x=fa,
            y=val,
            hue=fb,
            order=la_list,
            hue_order=lb_list,
            palette=palette,
            errorbar=err_callable_fn(cfg.error_bar),
            capsize=cfg.capsize,
            err_kws={"linewidth": 1.3, "color": "#222222"},
            edgecolor="#222222",
            linewidth=1.0,
            ax=ax,
        )
        ax.legend(title=cfg.legend_title or fb, frameon=True, loc="best")
        return True

    if cfg.chart_type in ("Boxplot + Stripplot", "Violin + Stripplot"):
        if cfg.chart_type == "Violin + Stripplot":
            sns.violinplot(data=df, x=fa, y=val, hue=fb, order=la_list, hue_order=lb_list, palette=palette, cut=0, inner="box", ax=ax)
        else:
            sns.boxplot(data=df, x=fa, y=val, hue=fb, order=la_list, hue_order=lb_list, palette=palette, ax=ax)
        ax.legend(title=cfg.legend_title or fb, frameon=True, loc="best")
        return True

    # Default: Interaction Plot (Mean ± Error across Factor A stratified by Factor B)
    err_fn = err_callable_fn(cfg.error_bar)
    xs = np.arange(len(la_list), dtype=float)
    markers = ["o", "s", "^", "D", "v", "P"]
    for b_idx, lb in enumerate(lb_list):
        offset = (b_idx - (len(lb_list) - 1) / 2.0) * 0.05
        means, lows, highs = ([], [], [])
        for la in la_list:
            arr = df.loc[(df[fa] == la) & (df[fb] == lb), val].dropna().to_numpy(dtype=float)
            m = float(np.mean(arr)) if len(arr) > 0 else np.nan
            lo, hi = err_fn(arr) if len(arr) >= 2 else (m, m)
            means.append(m)
            lows.append(max(0.0, m - lo) if np.isfinite(lo) else 0.0)
            highs.append(max(0.0, hi - m) if np.isfinite(hi) else 0.0)
        c = palette[b_idx % len(palette)]
        ax.errorbar(
            xs + offset,
            means,
            yerr=[lows, highs],
            marker=markers[b_idx % len(markers)],
            linewidth=2.1,
            elinewidth=1.4,
            capsize=4.5,
            markersize=max(cfg.point_size * 1.35, 6.5),
            color=c,
            markeredgecolor="#111111",
            label=str(lb),
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(la_list)
    ax.set_xlim(-0.4, len(la_list) - 0.6)
    ax.legend(title=cfg.legend_title or fb, frameon=True, loc="best")
    return True


def plot_multi_repeated(
    ax: plt.Axes,
    sub: pd.DataFrame,
    cols: List[str],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
    err_callable_fn: Callable[[str], Callable[[Any], Tuple[float, float]]],
    grouped_renderer_fn: Callable[..., None],
) -> None:
    """Plot 2+ repeated-measures columns (Paired Dot-Line, Step Profile, Violin, Raincloud, Box, Bar)."""
    long_df = sub[cols].melt(var_name="Condition", value_name="Value").dropna()
    if cfg.chart_type == "Group Mean Step Plot":
        plot_group_mean_step(ax, long_df, "Condition", "Value", cfg, palette_fn, err_callable_fn, order=cols)
        return
    if cfg.chart_type == "Paired Dot-Line Plot":
        xs = np.arange(len(cols), dtype=float)
        mat = sub[cols].dropna().to_numpy(dtype=float)
        if cfg.show_points:
            for row in mat[:120]:
                ax.plot(xs, row, color="#94A3B8", alpha=0.35, linewidth=0.95, zorder=1)
        palette = palette_fn(cfg.palette, len(cols))
        err_fn = err_callable_fn(cfg.error_bar)
        means = [float(np.mean(mat[:, i])) for i in range(len(cols))]
        lows = [means[i] - err_fn(mat[:, i])[0] for i in range(len(cols))]
        highs = [err_fn(mat[:, i])[1] - means[i] for i in range(len(cols))]
        ax.plot(xs, means, color="#111111", linewidth=2.2, zorder=4)
        for i in range(len(cols)):
            ax.errorbar(
                xs[i],
                means[i],
                yerr=[[max(0.0, lows[i])], [max(0.0, highs[i])]],
                fmt="o",
                color="#111111",
                markerfacecolor=palette[i % len(palette)],
                markersize=max(cfg.point_size * 1.4, 7.0),
                elinewidth=1.6,
                capsize=5.0,
                zorder=5,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(cols)
        ax.set_xlim(-0.4, len(cols) - 0.6)
        return

    grouped_renderer_fn(ax, long_df, "Condition", "Value", cfg, order=cols)


# ---------------------------------------------------------------------------
# 5. ROC Curve, Bland-Altman, Power Curve, Regression Diagnostics & Cutpoints
# ---------------------------------------------------------------------------

def plot_roc_curve(
    ax: plt.Axes,
    stats_result: Dict[str, Any],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
) -> Tuple[bool, bool]:
    """Render publication ROC Curve with shaded AUC, diagonal chance line & Youden optimal point."""
    roc = stats_result["roc_curve"]
    color = palette_fn(cfg.palette, 2)[0]
    fpr = roc["fpr"]
    tpr = roc["tpr"]

    ax.step(fpr, tpr, where="post", color=color, linewidth=2.4, label=f"AUC = {roc['auc']:.3f}", zorder=3)
    ax.fill_between(fpr, 0, tpr, step="post", color=color, alpha=0.14, zorder=1)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.2, zorder=2)

    if cfg.show_points and "opt_fpr" in roc:
        ax.scatter(
            [roc["opt_fpr"]],
            [roc["opt_tpr"]],
            color="#DC2626",
            edgecolor="white",
            linewidth=1.2,
            s=cfg.point_size * 18,
            zorder=5,
        )
        if cfg.show_sig:
            spec_pct = (1.0 - roc["opt_fpr"]) * 100.0
            sens_pct = roc["opt_tpr"] * 100.0
            cutoff_note = roc.get("rule_str", f"J = {roc['opt_youden_j']:.3f}")
            ax.annotate(
                f"Optimal ({cutoff_note})\nSens {sens_pct:.1f}%, Spec {spec_pct:.1f}%",
                xy=(roc["opt_fpr"], roc["opt_tpr"]),
                xytext=(min(0.52, roc["opt_fpr"] + 0.10), max(0.18, roc["opt_tpr"] - 0.18)),
                arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.2},
                fontsize=max(cfg.tick_size - 0.8, 8.8),
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#FCA5A5", "alpha": 0.94},
            )

    if cfg.show_sig:
        ax.text(
            0.96,
            0.06,
            f"AUC = {roc['auc']:.3f} (95% CI: {roc['ci_low']:.3f}–{roc['ci_high']:.3f})\np = {format_p_value(roc['p_value'])}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=max(cfg.tick_size - 0.5, 9.0),
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.94},
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    return (True, True)


def plot_bland_altman(
    ax: plt.Axes,
    stats_result: Dict[str, Any],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
) -> Tuple[bool, bool]:
    """Render Bland-Altman Agreement Plot (Mean vs Difference + Bias & ±1.96 SD LoA)."""
    means = stats_result["means"]
    diffs = stats_result["diffs"]
    bias = stats_result["bias"]
    loa_low = stats_result["loa_low"]
    loa_high = stats_result["loa_high"]
    bias_ci = stats_result["bias_ci"]
    color = palette_fn(cfg.palette, 2)[0]

    ax.scatter(
        means,
        diffs,
        s=cfg.point_size * 10.5,
        color=color,
        edgecolor="#1E293B",
        linewidth=0.7,
        alpha=cfg.point_alpha,
        zorder=3,
    )
    ax.axhline(bias, color="#0F172A", linestyle="-", linewidth=1.8, zorder=4)
    ax.axhspan(bias_ci[0], bias_ci[1], color="#94A3B8", alpha=0.18, zorder=1)
    ax.axhline(loa_high, color="#DC2626", linestyle="--", linewidth=1.5, zorder=4)
    ax.axhline(loa_low, color="#DC2626", linestyle="--", linewidth=1.5, zorder=4)
    ax.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0, zorder=2)

    x_min, x_max = ax.get_xlim()
    span_x = max(x_max - x_min, 1e-6)
    ax.set_xlim(x_min, x_max + span_x * 0.22)
    x_txt = x_max + span_x * 0.02
    fs = max(cfg.tick_size - 0.8, 8.8)
    ax.text(x_txt, loa_high, f"+1.96 SD\n{loa_high:.2f}", va="center", ha="left", fontsize=fs, color="#B91C1C", fontweight="bold")
    ax.text(x_txt, bias, f"Mean\n{bias:.2f}", va="center", ha="left", fontsize=fs, color="#0F172A", fontweight="bold")
    ax.text(x_txt, loa_low, f"-1.96 SD\n{loa_low:.2f}", va="center", ha="left", fontsize=fs, color="#B91C1C", fontweight="bold")

    y_span = max(loa_high - loa_low, float(np.ptp(diffs)) if len(diffs) else 1.0, 1e-6)
    ax.set_ylim(min(loa_low, float(np.min(diffs))) - y_span * 0.22, max(loa_high, float(np.max(diffs))) + y_span * 0.22)
    return (True, True)


def plot_power_curve(
    ax: plt.Axes,
    stats_result: Dict[str, Any],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
) -> Tuple[bool, bool, bool]:
    """Render Power (1 - Beta) vs Sample Size per Group curve across effect-size scenarios."""
    curves = stats_result["power_curves"]
    colors = palette_fn(cfg.palette, len(curves))
    styles = ["--", "-", "-."]

    for idx, c_item in enumerate(curves):
        lw = 2.5 if c_item["is_primary"] else 1.7
        ax.plot(
            c_item["n_grid"],
            c_item["power"],
            linestyle=styles[idx % len(styles)],
            linewidth=lw,
            color=colors[idx % len(colors)],
            label=c_item["label"],
        )

    tp = float(stats_result["target_power"])
    n1_req = int(stats_result["n1_required"])
    ach = float(stats_result["achieved_power"])
    ax.axhline(tp, color="#DC2626", linestyle=":", linewidth=1.4, label=f"Target Power = {tp:.0%}")
    ax.axvline(n1_req, color="#0F172A", linestyle=":", linewidth=1.3)
    ax.scatter([n1_req], [ach], color="#DC2626", edgecolor="white", linewidth=1.2, s=cfg.point_size * 18, zorder=5)

    if cfg.show_sig:
        ax.annotate(
            f"n₁ = {n1_req} (Total N = {stats_result['n_total_raw']})\nPower = {ach:.1%}",
            xy=(n1_req, ach),
            xytext=(n1_req * 1.06, max(0.15, ach - 0.18)),
            arrowprops={"arrowstyle": "->", "color": "#0F172A", "lw": 1.2},
            fontsize=max(cfg.tick_size - 0.5, 9.0),
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.94},
        )

    ax.set_ylim(0.0, 1.04)
    ax.legend(loc="lower right", frameon=True)
    return (True, True, True)


def plot_regression_diagnostics(
    ax: plt.Axes,
    stats_result: Dict[str, Any],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
) -> Tuple[bool, bool]:
    """Render Residuals vs Fitted or Observed vs Predicted for Multiple Linear Regression."""
    fitted = np.asarray(stats_result["fitted"], dtype=float)
    resid = np.asarray(stats_result["residuals"], dtype=float)
    y_act = np.asarray(stats_result["y_actual"], dtype=float)
    color = palette_fn(cfg.palette, 2)[0]

    if cfg.chart_type == "Residual vs Fitted Plot":
        ax.scatter(fitted, resid, s=cfg.point_size * 10, color=color, edgecolor="#1E293B", linewidth=0.65, alpha=cfg.point_alpha)
        ax.axhline(0.0, color="#DC2626", linestyle="--", linewidth=1.5)
        if not cfg.xlabel:
            ax.set_xlabel("Fitted Values (預測值)", fontsize=cfg.axis_label_size)
        if not cfg.ylabel:
            ax.set_ylabel("Residuals (殘差)", fontsize=cfg.axis_label_size)
    else:
        ax.scatter(fitted, y_act, s=cfg.point_size * 10, color=color, edgecolor="#1E293B", linewidth=0.65, alpha=cfg.point_alpha)
        lo = float(min(np.min(fitted), np.min(y_act)))
        hi = float(max(np.max(fitted), np.max(y_act)))
        ax.plot([lo, hi], [lo, hi], color="#DC2626", linestyle="--", linewidth=1.7)
        if cfg.show_sig:
            ax.text(
                0.04,
                0.95,
                f"R² = {stats_result['r_squared']:.3f} (Adj. {stats_result['adj_r_squared']:.3f})\np = {format_p_value(stats_result['p_value'])}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=max(cfg.tick_size - 0.5, 9.0),
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
            )
    return (True, True)


def plot_correlation_heatmap(
    ax: plt.Axes,
    stats_result: Dict[str, Any],
    cfg: Any,
) -> Tuple[bool, bool]:
    """Render pairwise correlation matrix heatmap (-1 to +1)."""
    corr_mat: pd.DataFrame = stats_result["corr_matrix"]
    cmap = "Greys" if cfg.palette == "Greys" else ("viridis" if cfg.palette == "viridis" else "RdBu_r")
    vmin = 0.0 if cfg.palette == "Greys" else -1.0
    sns.heatmap(
        corr_mat if cfg.palette != "Greys" else corr_mat.abs(),
        vmin=vmin,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        linewidths=0.9,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Correlation"},
        annot_kws={"size": max(cfg.tick_size - 0.5, 9.0), "weight": "bold"},
        ax=ax,
    )
    return (False, False)


def plot_cutpoint_histogram(
    ax: plt.Axes,
    df: pd.DataFrame,
    stats_result: Dict[str, Any],
    cfg: Any,
    palette_fn: Callable[[str, int], List[Any]],
) -> bool:
    """Histogram + KDE with bold vertical dashed cutpoint threshold lines."""
    val_col = stats_result["value_col"]
    cutpoints: List[float] = stats_result.get("cutpoints", [])
    vals = pd.to_numeric(df[val_col], errors="coerce").dropna()
    color = palette_fn(cfg.palette, 2)[0]

    sns.histplot(vals, kde=True, color=color, edgecolor="#1E293B", linewidth=0.9, alpha=0.68, ax=ax)
    ymax = ax.get_ylim()[1]
    for cp in cutpoints:
        ax.axvline(cp, color="#DC2626", linestyle="--", linewidth=1.8, zorder=5)
        ax.text(
            cp,
            ymax * 0.94,
            f" {cp:.3g} ",
            rotation=90,
            va="top",
            ha="right",
            color="#B91C1C",
            fontweight="bold",
            fontsize=max(cfg.tick_size - 0.5, 9.0),
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#FCA5A5", "alpha": 0.9},
        )
    return True
