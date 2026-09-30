# -*- coding: utf-8 -*-
"""
Paper 1 - SCI combined WS metric figure (2 x 3)
================================================

Purpose
-------
Create ONE publication-ready 2 x 3 figure from the selected validation metrics
already produced by the V5 SELECT script.

Layout
------
Top row    : surface wind speed (WS)    -> MAE, RMSE, r
Bottom row : sounding wind speed (WS)   -> MAE, RMSE, r

Two versions are saved automatically:
1) WITH_VALUES : numeric values above/below bars
2) NO_VALUES   : same figure without numeric bar labels

Important
---------
- This script does NOT read raw WRF files.
- This script does NOT download/read raw observations.
- It only reads the two metric CSV files already written by the V5 SELECT script.
- Pearson/circular correlation is displayed as r (not "Correlation").
- PNG resolution is 1200 dpi; PDF is also saved for vector publication use.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


# =============================================================================
# 0. PATHS / USER SETTINGS
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
VALIDATION_DIR = SCRIPT_DIR / "station_wrf_validation"
SCI_DIR = VALIDATION_DIR / "SCI_selected"
OUT_DIR = SCI_DIR / "SCI_06_WS_metrics_2x3"

SURFACE_METRIC_CSV = SCI_DIR / "SCI_00_selected_surface_error_metrics_all_cases.csv"
SOUNDING_METRIC_CSV = SCI_DIR / "SCI_00_selected_sounding_WS_error_metrics_all_cases.csv"

# Publication output
PNG_DPI = 1200
SAVE_PDF = True
SAVE_PNG = True

# Figure geometry. These are intentionally exposed for easy final tuning.
FIGSIZE = (12.6, 7.35)
LEFT = 0.070
RIGHT = 0.988
BOTTOM = 0.105
TOP = 0.895
WSPACE = 0.25
HSPACE = 0.38

# Group/bar spacing. Increasing GROUP_STEP increases station-to-station spacing;
# increasing CASE_STEP increases spacing between cases within each station group.
GROUP_STEP = 1.38
GROUP_WIDTH = 0.78
BAR_WIDTH_MAX = 0.160
CASE_STEP = 1.85

# Numeric annotation settings
VALUE_FONTSIZE = 9.2
VALUE_PAD_FRAC = 0.018
VALUE_STAGGER_FRAC = 0.028
VALUE_CLOSE_FRAC = 0.040

# Consistent case order + colors from the user's V5 plotting script.
CASE_ORDER = ["WRF", "WRF-DA", "SRTM-WRF", "SRTM-WRF-DA"]
CASE_COLORS = {
    "WRF": "#0072B2",
    "WRF-DA": "#E69F00",
    "SRTM-WRF": "#009E73",
    "SRTM-WRF-DA": "#CC79A7",
}

# Column order follows the manuscript metric equations: MAE, RMSE, r.
METRICS = ["MAE", "RMSE", "r"]

# Explicit SCI selection order.
SURFACE_STATIONS = [
    "Site1_Yushe_surface",
    "Site1_Taiyuan_surface",
    "Site2_Luxi_surface",
]
SOUNDING_STATIONS = [
    "Site1_Taiyuan_sounding",
    "Site2_Kunming_sounding",
    "Site2_Mengzi_sounding",
]


# =============================================================================
# 1. GLOBAL SCI STYLE
# =============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 14.0,
    "axes.labelsize": 15.6,
    "axes.titlesize": 15.8,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.6,
    "legend.fontsize": 13.2,
    "axes.linewidth": 1.10,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# =============================================================================
# 2. HELPERS
# =============================================================================
def ensure_inputs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [p for p in (SURFACE_METRIC_CSV, SOUNDING_METRIC_CSV) if not p.exists()]
    if missing:
        msg = "\n".join(str(p) for p in missing)
        raise FileNotFoundError(
            "Required V5 metric CSV file(s) not found:\n"
            f"{msg}\n\n"
            "Run the existing V5 SELECT script once so it writes the selected metric CSVs."
        )


def station_label(station_key: str) -> str:
    """Compact station label used under grouped bars."""
    s = str(station_key).replace("_surface", "").replace("_sounding", "")
    s = s.replace("Site1_", "S1 ").replace("Site2_", "S2 ")
    return s


def metric_ylabel(metric: str) -> str:
    if metric == "MAE":
        return r"MAE (m s$^{-1}$)"
    if metric == "RMSE":
        return r"RMSE (m s$^{-1}$)"
    if metric == "r":
        return r"$r$"
    return metric


def metric_title(metric: str) -> str:
    return r"$r$" if metric == "r" else metric


def panel_label(ax: plt.Axes, idx: int) -> None:
    """Place panel letters just above the axes, away from bars/value labels."""
    label = f"({chr(ord('a') + idx)})"
    ax.text(
        0.0, 1.018, label,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=14.6, fontweight="bold",
        zorder=20,
        clip_on=False,
    )


def ordered_present_cases(g: pd.DataFrame) -> List[str]:
    present = set(g["case"].astype(str))
    return [c for c in CASE_ORDER if c in present]


def value_limits(values: np.ndarray, metric: str) -> Tuple[float, float]:
    """Stable limits with extra headroom so value labels never hit the frame."""
    finite = values[np.isfinite(values)]
    if metric == "r":
        return -1.12, 1.12
    if finite.size == 0:
        return 0.0, 1.0

    vmin = min(0.0, float(np.nanmin(finite)))
    vmax = max(0.0, float(np.nanmax(finite)))
    span = max(vmax - vmin, abs(vmax), abs(vmin), 1.0e-8)

    # MAE/RMSE are non-negative in this figure; leave generous upper room for numbers.
    if vmin >= 0:
        return -0.035 * span, vmax + 0.18 * span
    return vmin - 0.14 * span, vmax + 0.18 * span


def draw_metric_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    stations: List[str],
    metric: str,
    panel_idx: int,
    show_values: bool,
) -> None:
    """Draw one grouped-bar metric panel with compact, station-local case spacing."""
    g = data.copy()
    g["station_key"] = g["station_key"].astype(str)
    g["case"] = g["case"].astype(str)

    # Keep only the explicit SCI station order and WS.
    g = g[(g["station_key"].isin(stations)) & (g["variable"].astype(str) == "WS")].copy()

    centers = np.arange(len(stations), dtype=float) * GROUP_STEP
    all_values: List[float] = []
    annotations: List[Tuple[object, float, int]] = []

    for i, station in enumerate(stations):
        sg = g[g["station_key"] == station].copy()
        cases = ordered_present_cases(sg)
        ncase = len(cases)
        if ncase == 0:
            continue

        bar_w = min(BAR_WIDTH_MAX, GROUP_WIDTH / max(ncase, 1) * 0.82)
        offsets = (
            np.arange(ncase, dtype=float) - (ncase - 1) / 2.0
        ) * (bar_w * CASE_STEP)

        for offset, case in zip(offsets, cases):
            q = sg[sg["case"] == case]
            if q.empty:
                continue
            value = float(pd.to_numeric(q[metric], errors="coerce").iloc[0])
            if not np.isfinite(value):
                continue

            rect = ax.bar(
                centers[i] + offset,
                value,
                width=bar_w,
                color=CASE_COLORS.get(case, "0.55"),
                edgecolor="none",
                alpha=0.94,
                zorder=3,
            )[0]
            all_values.append(value)
            annotations.append((rect, value, i))

    values = np.asarray(all_values, dtype=float)
    ymin, ymax = value_limits(values, metric)
    ax.set_ylim(ymin, ymax)

    # Zero reference is especially important for r; subtle line for all panels.
    ax.axhline(0.0, color="0.35", lw=0.85, zorder=1)

    if show_values and values.size:
        span = max(ymax - ymin, 1.0e-9)
        base_pad = VALUE_PAD_FRAC * span
        stagger = VALUE_STAGGER_FRAC * span
        close_threshold = VALUE_CLOSE_FRAC * span

        # Stagger only labels that are vertically very close within the SAME station
        # group. This avoids 0.98/0.99 or 1.42/1.37 collisions without making all
        # annotations look artificially stepped.
        for station_idx in range(len(stations)):
            grp = [(rect, value) for rect, value, si in annotations if si == station_idx]
            grp.sort(key=lambda rv: rv[0].get_x())
            previous_y: Optional[float] = None
            for rect, value in grp:
                sign = 1.0 if value >= 0 else -1.0
                y = value + sign * base_pad
                if previous_y is not None and abs(y - previous_y) < close_threshold:
                    y += sign * stagger
                previous_y = y

                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    y,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom" if value >= 0 else "top",
                    fontsize=VALUE_FONTSIZE,
                    clip_on=False,
                    zorder=8,
                )

    ax.set_xticks(centers)
    ax.set_xticklabels([station_label(s) for s in stations])
    ax.tick_params(axis="x", pad=6)
    ax.set_ylabel(metric_ylabel(metric), labelpad=6)

    # Light horizontal guide lines only; no vertical grid clutter.
    ax.grid(axis="y", alpha=0.17, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.margins(x=0.035)

    if metric == "r":
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    else:
        # Let Matplotlib choose the major ticks but avoid excessive density.
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=6))

    panel_label(ax, panel_idx)


# =============================================================================
# 3. FIGURE
# =============================================================================
def make_figure(surface_metrics: pd.DataFrame, sounding_metrics: pd.DataFrame, show_values: bool) -> plt.Figure:
    fig, axs = plt.subplots(2, 3, figsize=FIGSIZE, constrained_layout=False)
    fig.subplots_adjust(
        left=LEFT, right=RIGHT, bottom=BOTTOM, top=TOP,
        wspace=WSPACE, hspace=HSPACE,
    )

    # Top row: selected 24-h surface WS metrics.
    for j, metric in enumerate(METRICS):
        draw_metric_panel(
            axs[0, j], surface_metrics, SURFACE_STATIONS,
            metric=metric, panel_idx=j, show_values=show_values,
        )

    # Bottom row: selected 0-4000 m AGL sounding WS metrics.
    for j, metric in enumerate(METRICS):
        draw_metric_panel(
            axs[1, j], sounding_metrics, SOUNDING_STATIONS,
            metric=metric, panel_idx=3 + j, show_values=show_values,
        )

    # Compact panel titles: no global title, so the legend and panel titles never collide.
    for j, metric in enumerate(METRICS):
        axs[0, j].set_title(f"Surface WS: {metric_title(metric)}", pad=8)
        axs[1, j].set_title(f"Sounding WS: {metric_title(metric)}", pad=8)

    # One shared case legend.
    present_cases = []
    all_case_values = set(surface_metrics["case"].astype(str)) | set(sounding_metrics["case"].astype(str))
    for case in CASE_ORDER:
        if case in all_case_values:
            present_cases.append(case)

    handles = [
        Line2D([0], [0], color=CASE_COLORS[c], lw=6.0, solid_capstyle="butt", label=c)
        for c in present_cases
    ]
    if handles:
        fig.legend(
            handles=handles,
            ncol=len(handles),
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            columnspacing=1.65,
            handlelength=2.05,
            handletextpad=0.65,
        )

    return fig


def save_figure(fig: plt.Figure, stem: str) -> None:
    if SAVE_PNG:
        fig.savefig(
            OUT_DIR / f"{stem}.png",
            dpi=PNG_DPI,
            bbox_inches="tight",
            pad_inches=0.035,
            facecolor="white",
        )
    if SAVE_PDF:
        fig.savefig(
            OUT_DIR / f"{stem}.pdf",
            bbox_inches="tight",
            pad_inches=0.035,
            facecolor="white",
        )


# =============================================================================
# 4. MAIN
# =============================================================================
def main() -> None:
    ensure_inputs()

    surface_metrics = pd.read_csv(SURFACE_METRIC_CSV)
    sounding_metrics = pd.read_csv(SOUNDING_METRIC_CSV)

    required = {"station_key", "case", "variable", "MAE", "RMSE", "r"}
    for name, df in [("surface", surface_metrics), ("sounding", sounding_metrics)]:
        missing = required.difference(df.columns)
        if missing:
            raise KeyError(f"{name} metric CSV is missing columns: {sorted(missing)}")

    # Version 1: bar values shown.
    fig = make_figure(surface_metrics, sounding_metrics, show_values=True)
    save_figure(fig, "SCI_06_WS_surface_sounding_MAE_RMSE_r_2x3_WITH_VALUES")
    plt.close(fig)

    # Version 2: same geometry/limits, but no numeric bar labels.
    fig = make_figure(surface_metrics, sounding_metrics, show_values=False)
    save_figure(fig, "SCI_06_WS_surface_sounding_MAE_RMSE_r_2x3_NO_VALUES")
    plt.close(fig)

    print("\n=== FINISHED: SCI 2x3 WS METRIC FIGURE ===")
    print(f"Input surface metrics : {SURFACE_METRIC_CSV}")
    print(f"Input sounding metrics: {SOUNDING_METRIC_CSV}")
    print(f"Output folder         : {OUT_DIR}")
    print("Saved BOTH versions: WITH_VALUES and NO_VALUES")
    print(f"PNG resolution        : {PNG_DPI} dpi")
    print("Correlation label     : r")


if __name__ == "__main__":
    main()
