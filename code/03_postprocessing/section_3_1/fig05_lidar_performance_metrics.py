# -*- coding: utf-8 -*-
"""
Paper 1 - Section 3.1
Standalone SCI Fig. 5 redesign: 2 x 3 MAE / RMSE / r layout

Scientific content is taken directly from the existing Section 3.1 all-height summary:
    03_01_diurnal_variability_only/
    3_1_full_period_all_height_summary_equal_weight.csv

NO raw WRF or OBS files are re-read.
NO metrics are recomputed here.

Layout
------
Top row    : Wind speed      -> MAE, RMSE, Pearson r
Bottom row : Wind direction  -> circular MAE, circular RMSE, circular r

Each panel compares Site 1 and Site 2.  Within each site group the four bars are:
WRF, WRF-DA, SRTM-WRF, SRTM-WRF-DA.

For MAE/RMSE panels, the error bars are the across-height SD values already written
by the original Section 3.1 script.  Correlations are the Fisher-z means already
written by that script.

Two versions are produced automatically:
    1) WITH_VALUES : numbers above bars
    2) NO_VALUES   : identical layout without bar-value annotations

Outputs: 1200-dpi PNG + vector PDF + SVG.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# =============================================================================
# 0. PATHS / USER SETTINGS
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
SECTION31_DIR = SCRIPT_DIR / "03_01_diurnal_variability_only"
INPUT_CSV = SECTION31_DIR / "3_1_full_period_all_height_summary_equal_weight.csv"
OUTPUT_DIR = SECTION31_DIR

PNG_DPI = 1200
SAVE_PNG = True
SAVE_PDF = True
SAVE_SVG = True

CASE_ORDER = ["WRF", "WRF-DA", "SRTM-WRF", "SRTM-WRF-DA"]
SITE_ORDER = ["Site 1", "Site 2"]

# Keep exactly the same case colors used throughout Paper 1.
CASE_COLORS = {
    "WRF": "#0072B2",
    "WRF-DA": "#E69F00",
    "SRTM-WRF": "#009E73",
    "SRTM-WRF-DA": "#CC79A7",
}

# SCI-oriented typography: larger than the original Fig. 5, but not crowded.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 14.5,
    "axes.labelsize": 16.2,
    "axes.titlesize": 16.5,
    "xtick.labelsize": 13.5,
    "ytick.labelsize": 13.5,
    "legend.fontsize": 14.0,
    "axes.linewidth": 1.05,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# =============================================================================
# 1. METRIC DEFINITIONS
# =============================================================================
# NOTE: wind-direction metrics remain circular, exactly as in the original script.
PANEL_SPECS = [
    # row 0: wind speed
    dict(
        row=0, col=0, variable="WS", title="Wind speed: MAE",
        value_col="WS_MAE_mps_mean_across_heights",
        sd_col="WS_MAE_mps_sd_across_heights",
        ylabel=r"MAE (m s$^{-1}$)", fmt="{:.2f}", is_r=False,
    ),
    dict(
        row=0, col=1, variable="WS", title="Wind speed: RMSE",
        value_col="WS_RMSE_mps_mean_across_heights",
        sd_col="WS_RMSE_mps_sd_across_heights",
        ylabel=r"RMSE (m s$^{-1}$)", fmt="{:.2f}", is_r=False,
    ),
    dict(
        row=0, col=2, variable="WS", title=r"Wind speed: $r$",
        value_col="WS_Pearson_r_Fisher_mean",
        sd_col=None,
        ylabel=r"$r$", fmt="{:.2f}", is_r=True,
    ),
    # row 1: wind direction
    dict(
        row=1, col=0, variable="WD", title="Wind direction: cMAE",
        value_col="WD_cMAE_deg_mean_across_heights",
        sd_col="WD_cMAE_deg_sd_across_heights",
        ylabel=r"cMAE (°)", fmt="{:.1f}", is_r=False,
    ),
    dict(
        row=1, col=1, variable="WD", title="Wind direction: cRMSE",
        value_col="WD_cRMSE_deg_mean_across_heights",
        sd_col="WD_cRMSE_deg_sd_across_heights",
        ylabel=r"cRMSE (°)", fmt="{:.1f}", is_r=False,
    ),
    dict(
        row=1, col=2, variable="WD", title=r"Wind direction: $r$",
        value_col="WD_circular_r_Fisher_mean",
        sd_col=None,
        ylabel=r"$r$", fmt="{:.2f}", is_r=True,
    ),
]


# =============================================================================
# 2. HELPERS
# =============================================================================
def load_summary() -> pd.DataFrame:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            "Required Section 3.1 summary CSV was not found:\n"
            f"  {INPUT_CSV}\n\n"
            "Run the existing Section 3.1 script once so that this CSV exists. "
            "This plotting script itself does not re-read raw WRF/OBS data."
        )

    df = pd.read_csv(INPUT_CSV)
    required_base = {"site", "case"}
    missing_base = sorted(required_base - set(df.columns))
    if missing_base:
        raise KeyError(f"Missing required columns in {INPUT_CSV.name}: {missing_base}")

    required_metric_cols = set()
    for spec in PANEL_SPECS:
        required_metric_cols.add(spec["value_col"])
        if spec["sd_col"] is not None:
            required_metric_cols.add(spec["sd_col"])
    missing = sorted(required_metric_cols - set(df.columns))
    if missing:
        raise KeyError(
            "The all-height summary CSV does not contain the columns expected by "
            f"the current Section 3.1 workflow:\n{missing}"
        )

    return df.copy()


def panel_table(summary: pd.DataFrame, value_col: str, sd_col: Optional[str]) -> Dict[str, np.ndarray]:
    """Return [site, case] arrays in fixed Site/CASE order."""
    values = np.full((len(SITE_ORDER), len(CASE_ORDER)), np.nan, dtype=float)
    sds = np.full_like(values, np.nan)

    for i, site in enumerate(SITE_ORDER):
        g = summary[summary["site"] == site].set_index("case").reindex(CASE_ORDER)
        if value_col in g.columns:
            values[i, :] = pd.to_numeric(g[value_col], errors="coerce").to_numpy(float)
        if sd_col is not None and sd_col in g.columns:
            sds[i, :] = pd.to_numeric(g[sd_col], errors="coerce").to_numpy(float)

    return {"value": values, "sd": sds}


def _set_error_axis_limits(ax: plt.Axes, values: np.ndarray, sds: np.ndarray) -> None:
    top_vals = values.copy()
    finite_sd = np.where(np.isfinite(sds), sds, 0.0)
    top_vals = top_vals + finite_sd
    finite = top_vals[np.isfinite(top_vals)]

    if finite.size == 0:
        ax.set_ylim(0.0, 1.0)
        return

    ymax = float(np.nanmax(finite))
    if ymax <= 0:
        ymax = 1.0
    # Leave enough headroom for the SD caps + optional value labels.
    ax.set_ylim(0.0, ymax * 1.24)


def _set_r_axis(ax: plt.Axes) -> None:
    # Keep the scientifically interpretable full correlation range while leaving
    # a little room above +1 / below -1 for labels.
    ax.set_ylim(-1.08, 1.12)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.axhline(0.0, color="0.28", linewidth=0.85, zorder=1)


def _annotate_error_bars(
    ax: plt.Axes,
    bar_containers,
    values: np.ndarray,
    sds: np.ndarray,
    fmt: str,
) -> None:
    """Place values above the error-bar caps rather than on the bar tops."""
    y0, y1 = ax.get_ylim()
    span = max(y1 - y0, 1e-12)
    pad = 0.016 * span

    for j, bars in enumerate(bar_containers):
        for i, rect in enumerate(bars):
            v = values[i, j]
            if not np.isfinite(v):
                continue
            e = sds[i, j] if np.isfinite(sds[i, j]) else 0.0
            y = v + max(e, 0.0) + pad
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                y,
                fmt.format(v),
                ha="center", va="bottom",
                fontsize=10.2,
                clip_on=False,
                zorder=10,
            )


def _annotate_r_bars(ax: plt.Axes, bar_containers, values: np.ndarray, fmt: str) -> None:
    """Place r values with sign-aware offsets so negative bars stay readable."""
    for j, bars in enumerate(bar_containers):
        for i, rect in enumerate(bars):
            v = values[i, j]
            if not np.isfinite(v):
                continue

            if v >= 0:
                y = v + 0.045
                va = "bottom"
            else:
                y = v - 0.055
                va = "top"

            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                y,
                fmt.format(v),
                ha="center", va=va,
                fontsize=10.2,
                clip_on=False,
                zorder=10,
            )


def _add_panel_label(ax: plt.Axes, label: str) -> None:
    # Put the subfigure marker just above the upper-left axis corner.  This keeps it
    # separate from the tallest bar/value annotations and from the centered title.
    ax.text(
        0.0, 1.025, label,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=15.2, fontweight="bold",
        clip_on=False,
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    common = dict(bbox_inches="tight", pad_inches=0.08, facecolor="white")
    if SAVE_PNG:
        fig.savefig(OUTPUT_DIR / f"{stem}.png", dpi=PNG_DPI, **common)
    if SAVE_PDF:
        fig.savefig(OUTPUT_DIR / f"{stem}.pdf", **common)
    if SAVE_SVG:
        fig.savefig(OUTPUT_DIR / f"{stem}.svg", **common)
    plt.close(fig)


# =============================================================================
# 3. MAIN 2 x 3 FIGURE
# =============================================================================
def plot_metrics_2x3(summary: pd.DataFrame, show_values: bool) -> None:
    """Create the requested 2 x 3 SCI layout.

    Rows    : WS / WD
    Columns : MAE / RMSE / r
    X groups: Site 1 / Site 2
    Bar color: model case
    """
    fig, axes = plt.subplots(
        2, 3,
        figsize=(16.8, 8.25),
        constrained_layout=False,
    )

    # Two site groups, each containing four model bars.
    group_x = np.array([0.0, 1.18], dtype=float)
    width = 0.175
    offsets = (np.arange(len(CASE_ORDER), dtype=float) - 1.5) * width

    letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    for k, spec in enumerate(PANEL_SPECS):
        ax = axes[spec["row"], spec["col"]]
        dat = panel_table(summary, spec["value_col"], spec["sd_col"])
        values = dat["value"]
        sds = dat["sd"]

        bar_containers = []
        for j, case in enumerate(CASE_ORDER):
            xj = group_x + offsets[j]
            yj = values[:, j]

            if spec["is_r"]:
                bars = ax.bar(
                    xj, yj, width=width,
                    color=CASE_COLORS[case],
                    edgecolor="white", linewidth=0.65,
                    zorder=3,
                )
            else:
                yerr = sds[:, j].copy()
                yerr[~np.isfinite(yerr)] = 0.0
                bars = ax.bar(
                    xj, yj, width=width,
                    yerr=yerr,
                    capsize=3.8,
                    error_kw=dict(ecolor="black", elinewidth=1.15, capthick=1.15),
                    color=CASE_COLORS[case],
                    edgecolor="white", linewidth=0.65,
                    zorder=3,
                )
            bar_containers.append(bars)

        # Axes ranges before annotations, so label offsets are stable.
        if spec["is_r"]:
            _set_r_axis(ax)
        else:
            _set_error_axis_limits(ax, values, sds)

        if show_values:
            if spec["is_r"]:
                _annotate_r_bars(ax, bar_containers, values, spec["fmt"])
            else:
                _annotate_error_bars(ax, bar_containers, values, sds, spec["fmt"])

        ax.set_title(spec["title"], pad=12.0)
        ax.set_ylabel(spec["ylabel"], labelpad=7.0)
        ax.set_xticks(group_x)
        ax.set_xticklabels(SITE_ORDER)
        ax.set_xlim(group_x[0] - 0.50, group_x[-1] + 0.50)

        ax.grid(axis="y", alpha=0.18, linewidth=0.60, zorder=0)
        ax.tick_params(axis="both", direction="out", length=4.2, width=0.9, pad=4)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        _add_panel_label(ax, letters[k])

    legend_handles = [
        Patch(facecolor=CASE_COLORS[case], edgecolor="none", label=case)
        for case in CASE_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.988),
        ncol=4,
        frameon=False,
        columnspacing=2.0,
        handlelength=2.15,
        handletextpad=0.65,
    )

    # Deliberately no global suptitle: this leaves a cleaner main-paper figure and
    # gives the four-case legend enough space.  Caption can carry the figure-level text.
    fig.subplots_adjust(
        left=0.070,
        right=0.990,
        bottom=0.095,
        top=0.875,
        wspace=0.27,
        hspace=0.40,
    )

    suffix = "WITH_VALUES" if show_values else "NO_VALUES"
    save_figure(fig, f"Fig_5_MAE_RMSE_r_2x3_{suffix}")


# =============================================================================
# 4. RUN
# =============================================================================
def main() -> None:
    summary = load_summary()

    # Preserve only the two intended sites/cases, but do not silently change values.
    summary = summary[
        summary["site"].isin(SITE_ORDER) & summary["case"].isin(CASE_ORDER)
    ].copy()

    plot_metrics_2x3(summary, show_values=True)
    plot_metrics_2x3(summary, show_values=False)

    print("[OK] 2x3 Fig. 5 generated from:")
    print("    ", INPUT_CSV)
    print("[OK] Outputs written to:")
    print("    ", OUTPUT_DIR)
    print("    Fig_5_MAE_RMSE_r_2x3_WITH_VALUES.[png/pdf/svg]")
    print("    Fig_5_MAE_RMSE_r_2x3_NO_VALUES.[png/pdf/svg]")


if __name__ == "__main__":
    main()
