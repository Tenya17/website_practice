"""Module 03: Publication-ready Seaborn & Matplotlib plotting engine."""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns

from modules.plot_advanced import (
    CHART_TYPE_LABELS,
    format_chart_type_label,
    plot_bland_altman,
    plot_correlation_heatmap,
    plot_cutpoint_histogram,
    plot_ecdf_step,
    plot_forest,
    plot_group_mean_step,
    plot_kaplan_meier_step,
    plot_multi_repeated,
    plot_point_errorbar,
    plot_power_curve,
    plot_raincloud,
    plot_regression_diagnostics,
    plot_roc_curve,
    plot_trend_proportion_step,
    plot_two_way_interaction,
    plot_violin_quartiles,
)
from modules.stats_engine import format_p_value, p_to_stars


PALETTE_OPTIONS: Dict[str, str] = {
    "colorblind": "Colorblind (色盲友善 / 期刊首選)",
    "Set2": "Set2 (柔和對比)",
    "deep": "Deep (Seaborn 經典)",
    "muted": "Muted (低飽和學術風)",
    "Paired": "Paired (成對配色)",
    "viridis": "Viridis (科學連續漸層)",
    "Greys": "Grayscale (灰階 / 黑白印刷)",
}

FONT_OPTIONS: List[str] = [
    "Arial",
    "Helvetica",
    "Times New Roman",
    "sans-serif",
    "serif",
]


@dataclass
class PlotConfig:
    """Configuration for publication-ready figure customization."""

    chart_type: str = "Bar + Error Bar"
    error_bar: str = "SD"  # "SD", "SEM", "95% CI"
    show_points: bool = True
    show_sig: bool = True
    point_size: float = 5.0
    point_alpha: float = 0.72
    bar_width: float = 0.58
    capsize: float = 0.14

    # Typography
    font_family: str = "Arial"
    title_size: float = 14.0
    axis_label_size: float = 12.0
    tick_size: float = 10.5
    legend_size: float = 10.0

    # Labels
    title: str = ""
    xlabel: str = ""
    ylabel: str = ""
    legend_title: str = ""
    x_tick_rotation: int = 0

    # Axis limits & ticks
    x_min: Optional[float] = None
    x_max: Optional[float] = None
    y_min: Optional[float] = None
    y_max: Optional[float] = None
    x_tick_step: Optional[float] = None
    y_tick_step: Optional[float] = None

    # Aesthetics & export
    palette: str = "colorblind"
    fig_width: float = 6.5
    fig_height: float = 4.8
    despine: bool = True
    grid_mode: str = "none"  # "none", "y", "both"
    dpi: int = 300


def get_available_chart_types(test_type: str, has_group: bool = True) -> List[str]:
    """Return appropriate chart types for the selected statistical test."""
    grouped_rich = [
        "Bar + Error Bar",
        "Boxplot + Stripplot",
        "Violin + Stripplot",
        "Violin Plot (Quartiles)",
        "Raincloud Plot",
        "Point + Error Bar Plot",
        "Group Mean Step Plot",
        "ECDF Step Plot",
        "Forest Plot",
    ]
    if test_type == "descriptive":
        if has_group:
            return grouped_rich
        return [
            "Histogram + KDE",
            "Boxplot + Stripplot",
            "Violin + Stripplot",
            "Violin Plot (Quartiles)",
            "Raincloud Plot",
            "ECDF Step Plot",
        ]
    if test_type in ("ttest_one_sample", "wilcoxon_one_sample"):
        return [
            "Boxplot + Stripplot",
            "Bar + Error Bar",
            "Violin + Stripplot",
            "Violin Plot (Quartiles)",
            "Raincloud Plot",
            "ECDF Step Plot",
        ]
    if test_type == "ttest_independent":
        return grouped_rich
    if test_type in ("mann_whitney", "kruskal_wallis"):
        return [
            "Violin + Stripplot",
            "Raincloud Plot",
            "Boxplot + Stripplot",
            "Violin Plot (Quartiles)",
            "Bar + Error Bar",
            "Point + Error Bar Plot",
            "Group Mean Step Plot",
            "ECDF Step Plot",
            "Forest Plot",
        ]
    if test_type in ("ttest_paired", "wilcoxon_paired"):
        return [
            "Paired Dot-Line Plot",
            "Group Mean Step Plot",
            "Violin + Stripplot",
            "Raincloud Plot",
            "Boxplot + Stripplot",
            "Bar + Error Bar",
        ]
    if test_type == "anova_one_way":
        return grouped_rich
    if test_type == "anova_two_way":
        return [
            "Interaction Plot",
            "Bar + Error Bar",
            "Violin + Stripplot",
            "Boxplot + Stripplot",
            "Forest Plot",
        ]
    if test_type == "anova_rm":
        return [
            "Paired Dot-Line Plot",
            "Group Mean Step Plot",
            "Violin + Stripplot",
            "Raincloud Plot",
            "Boxplot + Stripplot",
            "Bar + Error Bar",
            "Forest Plot",
        ]
    if test_type == "friedman_test":
        return [
            "Paired Dot-Line Plot",
            "Group Mean Step Plot",
            "Violin + Stripplot",
            "Raincloud Plot",
            "Boxplot + Stripplot",
            "Bar + Error Bar",
        ]
    if test_type == "chi_square":
        return [
            "Grouped Bar (Count)",
            "Grouped Bar (Percentage)",
            "Stacked Bar (100%)",
            "Contingency Heatmap",
        ]
    if test_type == "mcnemar_test":
        return [
            "Contingency Heatmap",
            "Grouped Bar (Count)",
            "Stacked Bar (100%)",
            "Forest Plot",
        ]
    if test_type == "cochran_armitage":
        return [
            "Group Mean Step Plot",
            "Forest Plot",
            "Stacked Bar (100%)",
            "Grouped Bar (Percentage)",
            "Contingency Heatmap",
        ]
    if test_type == "correlation":
        return ["Scatter + Regression Line"]
    if test_type == "correlation_matrix":
        return ["Correlation Heatmap", "Forest Plot"]
    if test_type == "linear_regression":
        return ["Forest Plot", "Scatter + Regression Line", "Residual vs Fitted Plot"]
    if test_type == "logistic_regression":
        return ["Forest Plot", "ROC Curve"]
    if test_type == "kaplan_meier":
        base_km = ["Kaplan-Meier Step Plot", "Cumulative Incidence Step Plot"]
        return base_km + (["Forest Plot"] if has_group else [])
    if test_type == "cox_ph":
        return ["Forest Plot", "Kaplan-Meier Step Plot", "Cumulative Incidence Step Plot"]
    if test_type == "roc_analysis":
        return [
            "ROC Curve",
            "Violin + Stripplot",
            "Raincloud Plot",
            "Boxplot + Stripplot",
            "ECDF Step Plot",
        ]
    if test_type == "bland_altman":
        return ["Bland-Altman Plot", "Scatter + Regression Line", "Paired Dot-Line Plot"]
    if test_type == "cohens_kappa":
        return ["Contingency Heatmap", "Grouped Bar (Count)", "Stacked Bar (100%)"]
    if test_type == "icc_analysis":
        return [
            "Forest Plot",
            "Paired Dot-Line Plot",
            "Violin + Stripplot",
            "Raincloud Plot",
            "Boxplot + Stripplot",
        ]
    if test_type == "power_analysis":
        return ["Power Curve"]
    if test_type == "variable_cutpoint":
        return [
            "Cutpoint Histogram + KDE",
            "Violin + Stripplot",
            "Raincloud Plot",
            "Boxplot + Stripplot",
            "ECDF Step Plot",
            "Bar + Error Bar",
        ]
    return ["Bar + Error Bar", "Boxplot + Stripplot", "Violin + Stripplot"]


def _get_installed_font_names() -> set:
    """Collect installed font family names available to Matplotlib."""
    return {f.name for f in fm.fontManager.ttflist}


def _resolve_font_rcparams(font_choice: str) -> Dict[str, Any]:
    """Build a safe Matplotlib font fallback chain supporting Latin + CJK glyphs."""
    installed = _get_installed_font_names()
    cjk_fallbacks = [
        f
        for f in (
            "Arial Unicode MS",
            "PingFang TC",
            "PingFang HK",
            "Hiragino Sans CNS",
            "Heiti TC",
            "STHeiti",
            "Hiragino Sans GB",
            "Songti SC",
            "Noto Sans CJK TC",
            "Noto Sans TC",
            "Microsoft JhengHei",
            "SimHei",
        )
        if f in installed
    ]

    if font_choice in ("Times New Roman", "serif"):
        primary = ["Times New Roman"] if (font_choice == "Times New Roman" and "Times New Roman" in installed) else []
        serif_fallbacks = [f for f in ("Times", "Georgia", "Songti SC", "STFangsong", "DejaVu Serif") if f in installed]
        chain = list(dict.fromkeys(primary + serif_fallbacks + cjk_fallbacks + ["DejaVu Serif", "DejaVu Sans"]))
        return {
            "font.family": chain,
            "font.serif": chain,
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
        }

    # Sans-serif choices: Arial, Helvetica, sans-serif
    primary = [font_choice] if (font_choice in ("Arial", "Helvetica") and font_choice in installed) else []
    sans_fallbacks = [f for f in ("Arial", "Helvetica", "DejaVu Sans", "Liberation Sans") if f in installed]
    chain = list(dict.fromkeys(primary + sans_fallbacks + cjk_fallbacks + ["DejaVu Sans"]))
    return {
        "font.family": chain,
        "font.sans-serif": chain,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
    }


def _get_palette(palette_name: str, n_colors: int) -> List[Any]:
    """Generate a publication-ready color palette (handling Grayscale safely)."""
    n_colors = max(1, n_colors)
    if palette_name == "Greys":
        # Avoid pure white and pure black so bars/boxes remain readable with borders
        vals = np.linspace(0.32, 0.80, n_colors) if n_colors > 1 else [0.55]
        return [plt.cm.Greys(float(v)) for v in vals]
    if palette_name == "viridis":
        vals = np.linspace(0.18, 0.85, n_colors) if n_colors > 1 else [0.45]
        return [plt.cm.viridis(float(v)) for v in vals]
    return sns.color_palette(palette_name, n_colors=n_colors)


def _exact_errorbar_callable(mode: str) -> Callable[[Any], Tuple[float, float]]:
    """
    Return an exact deterministic errorbar callable for Seaborn (ddof=1),
    matching SPSS & GraphPad Prism calculations.
    """
    def _calc(x: Any) -> Tuple[float, float]:
        arr = np.asarray(x, dtype=float)
        arr = arr[~np.isnan(arr)]
        n = len(arr)
        if n == 0:
            return (np.nan, np.nan)
        mean = float(np.mean(arr))
        if n < 2:
            return (mean, mean)
        if mode == "SD":
            sd = float(np.std(arr, ddof=1))
            return (mean - sd, mean + sd)
        if mode == "SEM":
            sem = float(stats.sem(arr, ddof=1))
            return (mean - sem, mean + sem)
        # Default: exact parametric 95% CI using Student's t
        sem = float(stats.sem(arr, ddof=1))
        if sem == 0.0:
            return (mean, mean)
        low, high = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem)
        return (float(low), float(high))

    return _calc


def _draw_sig_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    h: float,
    label: str,
    fontsize: float,
) -> None:
    """Draw a clean publication-style significance bracket between x1 and x2."""
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        lw=1.2,
        c="#222222",
        clip_on=False,
    )
    ax.text(
        (x1 + x2) * 0.5,
        y + h + (h * 0.2),
        label,
        ha="center",
        va="bottom",
        color="#111111",
        fontsize=fontsize,
        fontweight="bold" if label != "ns" else "normal",
    )


def _apply_common_styling(
    ax: plt.Axes,
    cfg: PlotConfig,
    is_x_numeric: bool = False,
    is_y_numeric: bool = True,
    has_legend: bool = False,
) -> None:
    """Apply typography, labels, axis limits, tick intervals, grid, and spines."""
    if cfg.title:
        ax.set_title(cfg.title, fontsize=cfg.title_size, fontweight="bold", pad=12)
    if cfg.xlabel:
        ax.set_xlabel(cfg.xlabel, fontsize=cfg.axis_label_size, labelpad=8)
    if cfg.ylabel:
        ax.set_ylabel(cfg.ylabel, fontsize=cfg.axis_label_size, labelpad=8)

    ax.tick_params(axis="both", which="major", labelsize=cfg.tick_size, width=1.1, length=5)
    if cfg.x_tick_rotation:
        ha = "right" if cfg.x_tick_rotation in (30, 45) else "center"
        for tick_label in ax.get_xticklabels():
            tick_label.set_rotation(cfg.x_tick_rotation)
            tick_label.set_ha(ha)

    # Axis limits (only apply user overrides)
    if is_x_numeric:
        cur_xmin, cur_xmax = ax.get_xlim()
        new_xmin = cfg.x_min if cfg.x_min is not None else cur_xmin
        new_xmax = cfg.x_max if cfg.x_max is not None else cur_xmax
        if new_xmin < new_xmax:
            ax.set_xlim(new_xmin, new_xmax)

    if is_y_numeric:
        cur_ymin, cur_ymax = ax.get_ylim()
        new_ymin = cfg.y_min if cfg.y_min is not None else cur_ymin
        new_ymax = cfg.y_max if cfg.y_max is not None else cur_ymax
        if new_ymin < new_ymax:
            ax.set_ylim(new_ymin, new_ymax)

    # Custom tick intervals
    if is_x_numeric and cfg.x_tick_step is not None and cfg.x_tick_step > 0:
        ax.xaxis.set_major_locator(mticker.MultipleLocator(cfg.x_tick_step))
    if is_y_numeric and cfg.y_tick_step is not None and cfg.y_tick_step > 0:
        ax.yaxis.set_major_locator(mticker.MultipleLocator(cfg.y_tick_step))

    # Grid
    if cfg.grid_mode == "y":
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#888888")
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
    elif cfg.grid_mode == "both":
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")
        ax.set_axisbelow(True)
    else:
        ax.grid(False)

    # Spines
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
        spine.set_color("#222222")
    if cfg.despine:
        sns.despine(ax=ax, top=True, right=True)
    else:
        sns.despine(ax=ax, top=False, right=False)

    # Legend styling
    if has_legend:
        leg = ax.get_legend()
        if leg is not None:
            if cfg.legend_title:
                leg.set_title(cfg.legend_title)
            if leg.get_title() is not None:
                leg.get_title().set_fontsize(cfg.legend_size)
            for text in leg.get_texts():
                text.set_fontsize(cfg.legend_size)
            leg.get_frame().set_linewidth(0.8)
            leg.get_frame().set_edgecolor("#CCCCCC")
            leg.get_frame().set_facecolor("white")


def create_publication_figure(
    test_type: str,
    df: pd.DataFrame,
    stats_result: Dict[str, Any],
    cfg: PlotConfig,
    value_col: Optional[str] = None,
    group_col: Optional[str] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    paired_cols: Optional[List[str]] = None,
) -> plt.Figure:
    """Create a publication-ready Matplotlib/Seaborn figure based on test type and PlotConfig."""
    rc_params = _resolve_font_rcparams(cfg.font_family)
    sns.set_style("ticks")

    with plt.rc_context(rc_params):
        fig, ax = plt.subplots(figsize=(cfg.fig_width, cfg.fig_height), dpi=min(cfg.dpi, 200))
        fig._biostat_rc_params = rc_params  # type: ignore[attr-defined]
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        is_x_numeric = False
        is_y_numeric = True
        has_legend = False

        # Global chart-type dispatchers that apply across statistical families
        if cfg.chart_type == "Forest Plot":
            is_x_numeric, is_y_numeric = plot_forest(ax, stats_result, cfg, _get_palette)

        elif cfg.chart_type == "ECDF Step Plot":
            sub_ecdf = stats_result.get("filtered_df", df)
            v_col = value_col or stats_result.get("value_col") or stats_result.get("marker_col")
            g_col = group_col or stats_result.get("new_col_name") or stats_result.get("outcome_col")
            ord_list = stats_result.get("groups") or stats_result.get("group_labels")
            is_x_numeric, is_y_numeric, has_legend = plot_ecdf_step(
                ax,
                sub_ecdf,
                str(v_col),
                cfg,
                _get_palette,
                group_col=g_col if (g_col and g_col in sub_ecdf.columns) else None,
                order=ord_list,
                cutpoints=stats_result.get("cutpoints"),
            )

        elif test_type == "descriptive":
            if group_col and group_col in df.columns:
                _plot_grouped_continuous(ax, df, group_col, value_col, cfg)
            else:
                is_x_numeric = _plot_single_continuous(ax, df, value_col, cfg)

        elif test_type in ("ttest_one_sample", "wilcoxon_one_sample"):
            _plot_one_sample(ax, df, value_col, stats_result, cfg)

        elif test_type in ("ttest_independent", "mann_whitney"):
            sub = stats_result.get("filtered_df", df)
            order = stats_result.get("groups")
            _plot_grouped_continuous(ax, sub, group_col, value_col, cfg, order=order)
            if cfg.show_sig and order and len(order) == 2:
                _annotate_two_group_sig(
                    ax,
                    sub[value_col].to_numpy(dtype=float),
                    stats_result.get("recommended_stars", stats_result.get("stars", "ns")),
                    stats_result.get("recommended_p", stats_result.get("p_value", np.nan)),
                    cfg,
                )

        elif test_type in ("ttest_paired", "wilcoxon_paired"):
            cols = paired_cols or stats_result.get("cols", [])
            sub = stats_result.get("filtered_df", df[cols].dropna())
            if cfg.chart_type == "Group Mean Step Plot":
                plot_multi_repeated(ax, sub, cols, cfg, _get_palette, _exact_errorbar_callable, _plot_grouped_continuous)
            else:
                _plot_paired(ax, sub, cols[0], cols[1], stats_result, cfg)

        elif test_type in ("anova_one_way", "kruskal_wallis"):
            sub = stats_result.get("filtered_df", df)
            order = stats_result.get("groups")
            _plot_grouped_continuous(ax, sub, group_col, value_col, cfg, order=order)
            if cfg.show_sig and order:
                _annotate_anova_tukey(ax, sub, group_col, value_col, order, stats_result, cfg)

        elif test_type == "anova_two_way":
            sub = stats_result.get("filtered_df", df)
            has_legend = plot_two_way_interaction(ax, sub, stats_result, cfg, _get_palette, _exact_errorbar_callable)

        elif test_type in ("anova_rm", "friedman_test", "icc_analysis"):
            cols = paired_cols or stats_result.get("cols", [])
            sub = stats_result.get("filtered_df", df[cols].dropna())
            plot_multi_repeated(ax, sub, cols, cfg, _get_palette, _exact_errorbar_callable, _plot_grouped_continuous)

        elif test_type in ("chi_square", "mcnemar_test", "cohens_kappa"):
            has_legend, is_y_numeric = _plot_chi_square(ax, stats_result, cfg)

        elif test_type == "cochran_armitage":
            if cfg.chart_type == "Group Mean Step Plot":
                plot_trend_proportion_step(ax, stats_result, cfg, _get_palette)
            else:
                has_legend, is_y_numeric = _plot_chi_square(ax, stats_result, cfg)

        elif test_type == "correlation":
            sub = stats_result.get("filtered_df", df[[x_col, y_col]].dropna())
            _plot_correlation(ax, sub, x_col, y_col, stats_result, cfg)
            is_x_numeric = True

        elif test_type == "correlation_matrix":
            is_x_numeric, is_y_numeric = plot_correlation_heatmap(ax, stats_result, cfg)

        elif test_type == "linear_regression":
            preds = stats_result.get("predictors", [])
            sub = stats_result.get("filtered_df", df)
            if cfg.chart_type == "Scatter + Regression Line" and len(preds) == 1 and preds[0] in sub.columns and pd.api.types.is_numeric_dtype(sub[preds[0]]):
                sns.regplot(
                    data=sub,
                    x=preds[0],
                    y=stats_result["y_col"],
                    ci=95,
                    scatter_kws={"s": cfg.point_size * 9.5, "alpha": cfg.point_alpha, "color": _get_palette(cfg.palette, 2)[0], "edgecolor": "#222222", "linewidths": 0.6},
                    line_kws={"color": "#111111", "linewidth": 2.0},
                    ax=ax,
                )
                is_x_numeric = True
            else:
                is_x_numeric, is_y_numeric = plot_regression_diagnostics(ax, stats_result, cfg, _get_palette)

        elif test_type == "logistic_regression":
            is_x_numeric, is_y_numeric = plot_roc_curve(ax, stats_result, cfg, _get_palette)

        elif test_type in ("kaplan_meier", "cox_ph"):
            cum_inc = cfg.chart_type == "Cumulative Incidence Step Plot"
            is_x_numeric, is_y_numeric, has_legend = plot_kaplan_meier_step(
                ax, stats_result, cfg, _get_palette, cumulative_incidence=cum_inc
            )

        elif test_type == "roc_analysis":
            if cfg.chart_type == "ROC Curve":
                is_x_numeric, is_y_numeric = plot_roc_curve(ax, stats_result, cfg, _get_palette)
            else:
                sub = stats_result.get("filtered_df", df)
                out_c = stats_result["outcome_col"]
                mk_c = stats_result["marker_col"]
                _plot_grouped_continuous(ax, sub, out_c, mk_c, cfg)
                ax.axhline(float(stats_result["real_cutoff"]), color="#DC2626", linestyle="--", linewidth=1.6)

        elif test_type == "bland_altman":
            m1_c = stats_result["method1_col"]
            m2_c = stats_result["method2_col"]
            sub = stats_result.get("filtered_df", df)
            if cfg.chart_type == "Bland-Altman Plot":
                is_x_numeric, is_y_numeric = plot_bland_altman(ax, stats_result, cfg, _get_palette)
            elif cfg.chart_type == "Scatter + Regression Line":
                sns.regplot(
                    data=sub,
                    x=m1_c,
                    y=m2_c,
                    ci=95,
                    scatter_kws={"s": cfg.point_size * 9.5, "alpha": cfg.point_alpha, "color": _get_palette(cfg.palette, 2)[0], "edgecolor": "#222222", "linewidths": 0.6},
                    line_kws={"color": "#111111", "linewidth": 2.0},
                    ax=ax,
                )
                lo = float(min(sub[m1_c].min(), sub[m2_c].min()))
                hi = float(max(sub[m1_c].max(), sub[m2_c].max()))
                ax.plot([lo, hi], [lo, hi], color="#DC2626", linestyle=":", linewidth=1.4)
                is_x_numeric = True
            else:
                _plot_paired(ax, sub, m1_c, m2_c, stats_result, cfg)

        elif test_type == "power_analysis":
            is_x_numeric, is_y_numeric, has_legend = plot_power_curve(ax, stats_result, cfg, _get_palette)

        elif test_type == "variable_cutpoint":
            if cfg.chart_type == "Cutpoint Histogram + KDE":
                is_x_numeric = plot_cutpoint_histogram(ax, df, stats_result, cfg, _get_palette)
            else:
                sub = stats_result["filtered_df"]
                _plot_grouped_continuous(
                    ax,
                    sub,
                    stats_result["new_col_name"],
                    stats_result["value_col"],
                    cfg,
                    order=stats_result.get("group_labels"),
                )

        _apply_common_styling(
            ax,
            cfg,
            is_x_numeric=is_x_numeric,
            is_y_numeric=is_y_numeric,
            has_legend=has_legend,
        )
        fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# Internal plot builders
# ---------------------------------------------------------------------------

def _plot_single_continuous(
    ax: plt.Axes,
    df: pd.DataFrame,
    value_col: str,
    cfg: PlotConfig,
) -> bool:
    """Plot a single ungrouped numeric variable. Returns True if X axis is numeric."""
    vals = df[value_col].dropna()
    palette = _get_palette(cfg.palette, 2)
    color = palette[0]

    if cfg.chart_type == "Histogram + KDE":
        sns.histplot(
            vals,
            kde=True,
            ax=ax,
            color=color,
            edgecolor="#222222",
            linewidth=0.9,
            alpha=0.72,
        )
        return True

    plot_df = pd.DataFrame({"Group": [value_col] * len(vals), value_col: vals.values})
    if cfg.chart_type == "Violin Plot (Quartiles)":
        plot_violin_quartiles(ax, plot_df, "Group", value_col, [value_col], [color], cfg)
        return False
    if cfg.chart_type == "Raincloud Plot":
        plot_raincloud(ax, plot_df, "Group", value_col, [value_col], [color], cfg)
        return False
    if cfg.chart_type == "Violin + Stripplot":
        sns.violinplot(
            data=plot_df,
            x="Group",
            y=value_col,
            ax=ax,
            color=color,
            inner="box",
            linewidth=1.2,
            width=0.5,
        )
        if cfg.show_points:
            sns.stripplot(
                data=plot_df,
                x="Group",
                y=value_col,
                ax=ax,
                color="#222222",
                size=cfg.point_size,
                alpha=cfg.point_alpha,
                jitter=0.14,
            )
    else:
        sns.boxplot(
            data=plot_df,
            x="Group",
            y=value_col,
            ax=ax,
            color=color,
            width=0.42,
            linewidth=1.3,
            showfliers=not cfg.show_points,
        )
        if cfg.show_points:
            sns.stripplot(
                data=plot_df,
                x="Group",
                y=value_col,
                ax=ax,
                color="#222222",
                size=cfg.point_size,
                alpha=cfg.point_alpha,
                jitter=0.14,
            )
    return False


def _plot_one_sample(
    ax: plt.Axes,
    df: pd.DataFrame,
    value_col: str,
    stats_result: Dict[str, Any],
    cfg: PlotConfig,
) -> None:
    """Plot one-sample t-test with dashed reference line at popmean."""
    vals = df[value_col].dropna()
    popmean = float(stats_result.get("popmean", 0.0))
    plot_df = pd.DataFrame({"Sample": [value_col] * len(vals), value_col: vals.values})
    palette = _get_palette(cfg.palette, 2)
    color = palette[0]

    if cfg.chart_type == "Bar + Error Bar":
        sns.barplot(
            data=plot_df,
            x="Sample",
            y=value_col,
            ax=ax,
            color=color,
            errorbar=_exact_errorbar_callable(cfg.error_bar),
            capsize=cfg.capsize,
            err_kws={"linewidth": 1.4, "color": "#222222"},
            edgecolor="#222222",
            linewidth=1.2,
            width=min(cfg.bar_width, 0.5),
        )
        if cfg.show_points:
            sns.stripplot(
                data=plot_df,
                x="Sample",
                y=value_col,
                ax=ax,
                color="#222222",
                size=cfg.point_size,
                alpha=cfg.point_alpha,
                jitter=0.12,
            )
    elif cfg.chart_type == "Violin Plot (Quartiles)":
        plot_violin_quartiles(ax, plot_df, "Sample", value_col, [value_col], [color], cfg)
    elif cfg.chart_type == "Raincloud Plot":
        plot_raincloud(ax, plot_df, "Sample", value_col, [value_col], [color], cfg)
    elif cfg.chart_type == "Violin + Stripplot":
        sns.violinplot(
            data=plot_df,
            x="Sample",
            y=value_col,
            ax=ax,
            color=color,
            inner="box",
            linewidth=1.2,
            width=0.5,
        )
        if cfg.show_points:
            sns.stripplot(
                data=plot_df,
                x="Sample",
                y=value_col,
                ax=ax,
                color="#222222",
                size=cfg.point_size,
                alpha=cfg.point_alpha,
                jitter=0.14,
            )
    else:
        sns.boxplot(
            data=plot_df,
            x="Sample",
            y=value_col,
            ax=ax,
            color=color,
            width=0.4,
            linewidth=1.3,
            showfliers=not cfg.show_points,
        )
        if cfg.show_points:
            sns.stripplot(
                data=plot_df,
                x="Sample",
                y=value_col,
                ax=ax,
                color="#222222",
                size=cfg.point_size,
                alpha=cfg.point_alpha,
                jitter=0.14,
            )

    ax.axhline(
        popmean,
        color="#C0392B",
        linestyle="--",
        linewidth=1.5,
        label=f"Test value = {popmean:g}",
        zorder=5,
    )
    if cfg.show_sig:
        stars = stats_result.get("stars", "ns")
        p_txt = format_p_value(stats_result.get("p_value", np.nan))
        ax.text(
            0.97,
            0.96,
            f"Test value = {popmean:g}\np = {p_txt} ({stars})",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=max(cfg.tick_size, 9.5),
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )


def _plot_grouped_continuous(
    ax: plt.Axes,
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    cfg: PlotConfig,
    order: Optional[List[str]] = None,
) -> None:
    """Plot grouped continuous data (Bar+Error, Boxplot+Stripplot, or Violin+Stripplot)."""
    sub = df[[group_col, value_col]].dropna().copy()
    sub[group_col] = sub[group_col].astype(str)
    if order is None:
        order = list(dict.fromkeys(sub[group_col].tolist()))
    palette = _get_palette(cfg.palette, len(order))

    if cfg.chart_type == "Bar + Error Bar":
        sns.barplot(
            data=sub,
            x=group_col,
            y=value_col,
            hue=group_col,
            order=order,
            hue_order=order,
            palette=palette,
            errorbar=_exact_errorbar_callable(cfg.error_bar),
            capsize=cfg.capsize,
            err_kws={"linewidth": 1.4, "color": "#222222"},
            edgecolor="#222222",
            linewidth=1.2,
            width=cfg.bar_width,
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
                size=cfg.point_size,
                alpha=cfg.point_alpha,
                jitter=0.14,
                edgecolor="white",
                linewidth=0.5,
                ax=ax,
            )
    elif cfg.chart_type == "Violin Plot (Quartiles)":
        plot_violin_quartiles(ax, sub, group_col, value_col, order, palette, cfg)
    elif cfg.chart_type == "Raincloud Plot":
        plot_raincloud(ax, sub, group_col, value_col, order, palette, cfg)
    elif cfg.chart_type == "Point + Error Bar Plot":
        plot_point_errorbar(ax, sub, group_col, value_col, order, palette, cfg, _exact_errorbar_callable)
    elif cfg.chart_type == "Group Mean Step Plot":
        plot_group_mean_step(ax, sub, group_col, value_col, cfg, _get_palette, _exact_errorbar_callable, order=order)
    elif cfg.chart_type == "Violin + Stripplot":
        sns.violinplot(
            data=sub,
            x=group_col,
            y=value_col,
            hue=group_col,
            order=order,
            hue_order=order,
            palette=palette,
            inner="box",
            linewidth=1.2,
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
                size=cfg.point_size,
                alpha=cfg.point_alpha,
                jitter=0.12,
                edgecolor="white",
                linewidth=0.4,
                ax=ax,
            )
    else:
        # Boxplot + Stripplot
        sns.boxplot(
            data=sub,
            x=group_col,
            y=value_col,
            hue=group_col,
            order=order,
            hue_order=order,
            palette=palette,
            width=cfg.bar_width,
            linewidth=1.3,
            showfliers=not cfg.show_points,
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
                size=cfg.point_size,
                alpha=cfg.point_alpha,
                jitter=0.14,
                edgecolor="white",
                linewidth=0.5,
                ax=ax,
            )


def _annotate_two_group_sig(
    ax: plt.Axes,
    values: np.ndarray,
    stars: str,
    p_val: float,
    cfg: PlotConfig,
) -> None:
    """Add significance bracket above a 2-group comparison plot."""
    ymin, ymax = ax.get_ylim()
    yrange = max(ymax - ymin, 1e-6)
    data_max = float(np.nanmax(values)) if len(values) > 0 else ymax
    y_base = max(ymax, data_max) + yrange * 0.04
    h = yrange * 0.035
    label = stars if stars != "ns" else f"ns (p={format_p_value(p_val)})"
    _draw_sig_bracket(ax, 0, 1, y_base, h, label, fontsize=max(cfg.tick_size, 10.0))
    ax.set_ylim(ymin, y_base + h * 3.8)


def _plot_paired(
    ax: plt.Axes,
    df: pd.DataFrame,
    col1: str,
    col2: str,
    stats_result: Dict[str, Any],
    cfg: PlotConfig,
) -> None:
    """Plot paired samples comparison (Paired Dot-Line Plot, Bar+Error, or Boxplot)."""
    long_df = pd.DataFrame(
        {
            "Condition": [col1] * len(df) + [col2] * len(df),
            "Value": np.concatenate([df[col1].to_numpy(dtype=float), df[col2].to_numpy(dtype=float)]),
        }
    )
    order = [col1, col2]
    palette = _get_palette(cfg.palette, 2)

    if cfg.chart_type == "Paired Dot-Line Plot":
        x1 = df[col1].to_numpy(dtype=float)
        x2 = df[col2].to_numpy(dtype=float)
        # Draw subtle paired lines
        for v1, v2 in zip(x1, x2):
            ax.plot([0, 1], [v1, v2], color="#7F8C8D", alpha=0.45, linewidth=1.1, zorder=1)
        # Draw points
        ax.scatter(
            np.zeros_like(x1),
            x1,
            color=palette[0],
            edgecolor="#222222",
            linewidth=0.8,
            s=cfg.point_size * 11,
            alpha=min(cfg.point_alpha + 0.15, 1.0),
            zorder=3,
        )
        ax.scatter(
            np.ones_like(x2),
            x2,
            color=palette[1],
            edgecolor="#222222",
            linewidth=0.8,
            s=cfg.point_size * 11,
            alpha=min(cfg.point_alpha + 0.15, 1.0),
            zorder=3,
        )
        # Overlay mean ± error bar slightly offset or bold horizontal mean markers
        err_fn = _exact_errorbar_callable(cfg.error_bar)
        for idx, vals in enumerate((x1, x2)):
            m = float(np.mean(vals))
            lo, hi = err_fn(vals)
            offset = -0.14 if idx == 0 else 0.14
            ax.errorbar(
                idx + offset,
                m,
                yerr=[[m - lo], [hi - m]],
                fmt="s",
                color="#111111",
                markersize=6.5,
                elinewidth=1.6,
                capsize=5,
                zorder=4,
            )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(order)
        ax.set_xlim(-0.42, 1.42)
    else:
        _plot_grouped_continuous(ax, long_df, "Condition", "Value", cfg, order=order)

    if cfg.show_sig:
        _annotate_two_group_sig(
            ax,
            long_df["Value"].to_numpy(dtype=float),
            stats_result.get("stars", "ns"),
            stats_result.get("p_value", np.nan),
            cfg,
        )


def _annotate_anova_tukey(
    ax: plt.Axes,
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    order: List[str],
    stats_result: Dict[str, Any],
    cfg: PlotConfig,
) -> None:
    """Draw stacked significance brackets for significant Tukey HSD pairs."""
    tukey_df = stats_result.get("tukey_table")
    if tukey_df is None or tukey_df.empty:
        return

    sig_rows = tukey_df[tukey_df["顯著性"] != "ns"]
    if sig_rows.empty:
        # Show overall ANOVA p-value badge if no pairs are significant
        p_txt = format_p_value(stats_result.get("p_value", np.nan))
        ax.text(
            0.98,
            0.97,
            f"One-way ANOVA: p = {p_txt} ({stats_result.get('stars', 'ns')})",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=max(cfg.tick_size - 0.5, 9.0),
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.9},
        )
        return

    pos_map = {str(g): i for i, g in enumerate(order)}
    pairs_to_draw = []
    for _, row in sig_rows.iterrows():
        g1, g2 = str(row["Group 1"]), str(row["Group 2"])
        if g1 in pos_map and g2 in pos_map:
            x1, x2 = sorted([pos_map[g1], pos_map[g2]])
            pairs_to_draw.append((x2 - x1, x1, x2, str(row["顯著性"])))

    # Sort by span so narrower brackets sit lower (publication standard)
    pairs_to_draw.sort(key=lambda item: (item[0], item[1]))
    # Cap at 6 brackets to keep figure uncluttered
    pairs_to_draw = pairs_to_draw[:6]

    ymin, ymax = ax.get_ylim()
    yrange = max(ymax - ymin, 1e-6)
    data_max = float(df[value_col].max())
    y_cursor = max(ymax, data_max) + yrange * 0.04
    h = yrange * 0.028
    step = yrange * 0.095

    for _, x1, x2, stars in pairs_to_draw:
        _draw_sig_bracket(ax, x1, x2, y_cursor, h, stars, fontsize=max(cfg.tick_size, 10.0))
        y_cursor += step

    ax.set_ylim(ymin, y_cursor + yrange * 0.04)


def _plot_chi_square(
    ax: plt.Axes,
    stats_result: Dict[str, Any],
    cfg: PlotConfig,
) -> Tuple[bool, bool]:
    """Plot contingency table for Chi-square test. Returns (has_legend, is_y_numeric)."""
    observed: pd.DataFrame = stats_result["observed_table"]
    n_cols = observed.shape[1]
    palette = _get_palette(cfg.palette, n_cols)

    if cfg.chart_type == "Contingency Heatmap":
        cmap = "Greys" if cfg.palette == "Greys" else ("viridis" if cfg.palette == "viridis" else "Blues")
        sns.heatmap(
            observed,
            annot=True,
            fmt="d",
            cmap=cmap,
            linewidths=0.8,
            linecolor="#FFFFFF",
            cbar_kws={"label": "Count"},
            annot_kws={"size": max(cfg.tick_size, 10.0), "weight": "bold"},
            ax=ax,
        )
        return (False, False)

    if cfg.chart_type == "Stacked Bar (100%)":
        pct_df = observed.div(observed.sum(axis=1), axis=0) * 100.0
        bottom = np.zeros(len(pct_df))
        x_pos = np.arange(len(pct_df))
        for idx, col in enumerate(pct_df.columns):
            vals = pct_df[col].to_numpy(dtype=float)
            ax.bar(
                x_pos,
                vals,
                bottom=bottom,
                width=cfg.bar_width,
                color=palette[idx],
                edgecolor="#222222",
                linewidth=1.0,
                label=str(col),
            )
            bottom += vals
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(idx) for idx in pct_df.index])
        ax.set_ylim(0, 108)
        ax.legend(title=cfg.legend_title or str(observed.columns.name or ""), frameon=True, loc="upper right")
        return (True, True)

    # Grouped Bar (Count or Percentage)
    if cfg.chart_type == "Grouped Bar (Percentage)":
        plot_src = observed.div(observed.sum(axis=1), axis=0) * 100.0
        val_name = "Percentage (%)"
    else:
        plot_src = observed.copy()
        val_name = "Count"

    row_name = str(observed.index.name or "Row")
    col_name = str(observed.columns.name or "Column")
    long_df = plot_src.reset_index().melt(id_vars=plot_src.index.name or "index", var_name=col_name, value_name=val_name)
    x_key = plot_src.index.name or "index"

    sns.barplot(
        data=long_df,
        x=x_key,
        y=val_name,
        hue=col_name,
        palette=palette,
        edgecolor="#222222",
        linewidth=1.0,
        width=min(cfg.bar_width + 0.15, 0.85),
        ax=ax,
    )
    ax.legend(title=cfg.legend_title or col_name, frameon=True, loc="best")
    return (True, True)


def _plot_correlation(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    stats_result: Dict[str, Any],
    cfg: PlotConfig,
) -> None:
    """Plot scatter plot with linear regression fit and 95% CI band."""
    palette = _get_palette(cfg.palette, 3)
    point_color = palette[0]
    line_color = "#111111" if cfg.palette == "Greys" else palette[min(1, len(palette) - 1)]

    sns.regplot(
        data=df,
        x=x_col,
        y=y_col,
        ci=95,
        scatter_kws={
            "s": cfg.point_size * 9.5,
            "alpha": cfg.point_alpha,
            "color": point_color,
            "edgecolor": "#222222",
            "linewidths": 0.6,
        },
        line_kws={"color": line_color, "linewidth": 2.0},
        ax=ax,
    )

    if cfg.show_sig:
        sym = stats_result.get("coeff_symbol", "r")
        r_val = stats_result.get("r", np.nan)
        p_val = stats_result.get("p_value", np.nan)
        stars = stats_result.get("stars", "ns")
        ci_l = stats_result.get("ci_low", np.nan)
        ci_u = stats_result.get("ci_high", np.nan)
        n_val = stats_result.get("n", len(df))
        text = (
            f"{sym} = {r_val:.3f} (95% CI: {ci_l:.3f} to {ci_u:.3f})\n"
            f"p = {format_p_value(p_val)} ({stars}), N = {n_val}"
        )
        ax.text(
            0.04,
            0.96,
            text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=max(cfg.tick_size - 0.5, 9.0),
            bbox={"boxstyle": "round,pad=0.38", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )


def export_figure_bytes(fig: plt.Figure, fmt: str = "png", dpi: int = 300) -> bytes:
    """Export figure to PNG (high-DPI) or SVG (vector) bytes with bbox_inches='tight'."""
    buf = io.BytesIO()
    save_kwargs: Dict[str, Any] = {
        "format": fmt,
        "bbox_inches": "tight",
        "facecolor": "white",
        "edgecolor": "none",
    }
    if fmt.lower() == "png":
        save_kwargs["dpi"] = dpi
    rc_params = getattr(fig, "_biostat_rc_params", {})
    with plt.rc_context(rc_params):
        fig.savefig(buf, **save_kwargs)
    buf.seek(0)
    return buf.getvalue()
