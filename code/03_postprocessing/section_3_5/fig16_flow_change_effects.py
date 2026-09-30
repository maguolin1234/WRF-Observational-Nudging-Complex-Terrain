# -*- coding: utf-8 -*-
"""
Paper 1 - Section 3.5
Selected flow-change dependence figure (2x3, SCI layout)

This script reads the CSV outputs already written by:
    paper1_3_5_wind_condition_effects_LOCAL_HPC_V6_2_LAYOUT_AND_SUBPLOTS.py
and combines the six user-selected panels into ONE 2x3 figure:

Row 1 (Site 1):
    (a) WS RMSE vs observed |ΔU|
    (b) WD circular RMSE vs observed |ΔWD|
    (c) WD circular RMSE vs observed |Δα|

Row 2 (Site 2):
    (d) WS RMSE vs observed |ΔU|
    (e) WD circular RMSE vs observed |ΔWD|
    (f) WD circular RMSE vs observed |Δα|

The script preserves the four-case color/style system from the main 3.5 script,
uses slightly darker scatter points for better visibility in publication output,
and saves PNG/PDF/SVG versions at publication quality.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# =============================================================================
# 0. USER SETTINGS
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_OUTPUT_DIR = SCRIPT_DIR / "03_05_flow_condition_dependence_continuous"
OUTPUT_DIR = SOURCE_OUTPUT_DIR / "selected_2x3_flow_change"

FLOW_CSV = SOURCE_OUTPUT_DIR / "3_5_flow_change_timestampwise_metrics.csv"
CORR_CSV = SOURCE_OUTPUT_DIR / "3_5_flow_change_4case_WS_WD_RMSE_correlation_summary.csv"

SAVE_PNG = True
SAVE_PDF = True
SAVE_SVG = True
PNG_DPI = 1200

SCATTER_SIZE = 16
SCATTER_ALPHA = 0.28   # slightly darker than the original for clearer SCI reproduction
TREND_LINEWIDTH = 1.95
ANNOTATION_FONTSIZE = 8.0
PANEL_LABEL_FONTSIZE = 13.0

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 12.6,
    "axes.labelsize": 15.5,
    "axes.titlesize": 15.2,
    "xtick.labelsize": 12.2,
    "ytick.labelsize": 12.2,
    "legend.fontsize": 12.0,
    "figure.titlesize": 16.2,
    "axes.linewidth": 0.95,
    "lines.linewidth": 1.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

CASE_ORDER = ["WRF", "WRF-DA", "SRTM-WRF", "SRTM-WRF-DA"]
CASE_STYLE = {
    "WRF": dict(color="#0072B2", linestyle="-", linewidth=1.75),
    "WRF-DA": dict(color="#E69F00", linestyle="-", linewidth=1.85),
    "SRTM-WRF": dict(color="#009E73", linestyle="-", linewidth=1.85),
    "SRTM-WRF-DA": dict(color="#CC79A7", linestyle="-", linewidth=2.00),
}

PREDICTOR_META = {
    "dU_step_mps": {
        "title": "Wind-speed variability",
        "xlabel": r"Observed $|\Delta U|$ (m s$^{-1}$)",
    },
    "dWD_step_deg": {
        "title": "Direction variability",
        "xlabel": r"Observed $|\Delta WD|$ ($^\circ$)",
    },
    "dalpha_step": {
        "title": "Shear variability",
        "xlabel": r"Observed $|\Delta \alpha|$",
    },
}

PANEL_SPECS = [
    ("Site 1", "WS", "dU_step_mps",  "(a) Site 1"),
    ("Site 1", "WD", "dWD_step_deg", "(b) Site 1"),
    ("Site 1", "WD", "dalpha_step",  "(c) Site 1"),
    ("Site 2", "WS", "dU_step_mps",  "(d) Site 2"),
    ("Site 2", "WD", "dWD_step_deg", "(e) Site 2"),
    ("Site 2", "WD", "dalpha_step",  "(f) Site 2"),
]


# =============================================================================
# 1. BASIC HELPERS
# =============================================================================


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.08, facecolor="white")
    if SAVE_PNG:
        fig.savefig(OUTPUT_DIR / f"{stem}.png", dpi=PNG_DPI, **kw)
    if SAVE_PDF:
        fig.savefig(OUTPUT_DIR / f"{stem}.pdf", **kw)
    if SAVE_SVG:
        fig.savefig(OUTPUT_DIR / f"{stem}.svg", **kw)
    plt.close(fig)


def add_panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.012, 0.982, text,
        transform=ax.transAxes,
        ha="left", va="top",
        fontweight="bold", fontsize=PANEL_LABEL_FONTSIZE,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.5),
        zorder=20,
    )


def _smooth_xy(x, y, frac: float = 0.28):
    """LOWESS when available; otherwise deterministic quantile-bin median fallback."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if x.size < 6:
        o = np.argsort(x)
        return x[o], y[o], "raw-sorted"
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        z = lowess(y, x, frac=float(frac), it=2, return_sorted=True)
        return z[:, 0], z[:, 1], "LOWESS"
    except Exception:
        q = min(14, max(5, int(round(np.sqrt(x.size)))))
        tmp = pd.DataFrame({"x": x, "y": y}).sort_values("x")
        try:
            tmp["bin"] = pd.qcut(tmp["x"].rank(method="first"), q=q, duplicates="drop")
            g = tmp.groupby("bin", observed=True).agg(x=("x", "median"), y=("y", "median"))
            return g["x"].to_numpy(float), g["y"].to_numpy(float), "quantile-bin median"
        except Exception:
            o = np.argsort(x)
            return x[o], y[o], "raw-sorted"


def _corr_annotation(corr: pd.DataFrame, site: str, response: str, predictor: str) -> str:
    q = corr[(corr["site"] == site) & (corr["response"] == response) & (corr["predictor"] == predictor)]
    if q.empty:
        return ""
    short = {"WRF": "WRF", "WRF-DA": "WRF-DA", "SRTM-WRF": "SRTM", "SRTM-WRF-DA": "SRTM-DA"}
    lines = []
    for case in CASE_ORDER:
        z = q[q["case"] == case]
        if z.empty:
            continue
        r = z.iloc[0]
        rho = pd.to_numeric(r.get("Spearman_rho", np.nan), errors="coerce")
        lo = pd.to_numeric(r.get("Spearman_block_bootstrap_CI95_low", np.nan), errors="coerce")
        hi = pd.to_numeric(r.get("Spearman_block_bootstrap_CI95_high", np.nan), errors="coerce")
        if np.isfinite(rho) and np.isfinite(lo) and np.isfinite(hi):
            lines.append(f"{short[case]}: ρ={rho:.2f} [{lo:.2f},{hi:.2f}]")
        elif np.isfinite(rho):
            lines.append(f"{short[case]}: ρ={rho:.2f}")
    return "\n".join(lines)


def _robust_axis_max(s: pd.Series, pad_frac: float = 0.07) -> float:
    x = pd.to_numeric(s, errors="coerce")
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1.0
    hi = float(np.nanpercentile(x, 99.5))
    abs_hi = float(np.nanmax(x))
    hi = max(hi, abs_hi * 0.92)
    if hi <= 0:
        hi = abs_hi if abs_hi > 0 else 1.0
    return hi * (1.0 + pad_frac)


# =============================================================================
# 2. MAIN PLOT
# =============================================================================


def plot_selected_flow_change_2x3(flow: pd.DataFrame, corr: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.9), constrained_layout=False)

    for ax, (site, response, predictor, panel_label) in zip(axes.ravel(), PANEL_SPECS):
        dsite = flow[flow["site"] == site].copy()
        if response == "WS":
            ycol = "{}_WS_RMSE_1h_mps"
            ylabel = "1-h WS RMSE (m s$^{-1}$)"
        else:
            ycol = "{}_WD_cRMSE_1h_deg"
            ylabel = r"1-h WD circular RMSE ($^\circ$)"

        combined_x = []
        combined_y = []
        for case in CASE_ORDER:
            yy = ycol.format(case)
            if predictor not in dsite.columns or yy not in dsite.columns:
                continue
            q = dsite[[predictor, yy]].dropna()
            if q.empty:
                continue
            style = CASE_STYLE[case]
            ax.scatter(
                q[predictor], q[yy],
                s=SCATTER_SIZE,
                alpha=SCATTER_ALPHA,
                color=style["color"],
                linewidths=0,
                rasterized=True,
                zorder=1,
            )
            xx, yy_s, _ = _smooth_xy(q[predictor].to_numpy(float), q[yy].to_numpy(float), frac=0.28)
            if len(xx):
                ax.plot(xx, yy_s, color=style["color"], linestyle=style["linestyle"],
                        linewidth=TREND_LINEWIDTH, zorder=4)
            combined_x.append(q[predictor])
            combined_y.append(q[yy])

        ax.grid(True, alpha=0.16, linewidth=0.55)
        ax.set_xlabel(PREDICTOR_META[predictor]["xlabel"])
        ax.set_ylabel(ylabel)
        ax.set_title(PREDICTOR_META[predictor]["title"])
        ax.tick_params(direction="out", length=4.0, width=0.9)

        if combined_x:
            xall = pd.concat(combined_x, axis=0)
            ax.set_xlim(-0.02 * _robust_axis_max(xall), _robust_axis_max(xall))
        if combined_y:
            yall = pd.concat(combined_y, axis=0)
            ymin = 0.0
            ymax = _robust_axis_max(yall, pad_frac=0.08)
            ax.set_ylim(ymin, ymax)

        ann = _corr_annotation(corr, site, response, predictor)
        if ann:
            ax.text(
                0.985, 0.975, ann,
                transform=ax.transAxes,
                ha="right", va="top",
                fontsize=ANNOTATION_FONTSIZE,
                bbox=dict(facecolor="white", edgecolor="0.78", alpha=0.92, boxstyle="round,pad=0.22"),
                zorder=20,
            )

        add_panel_label(ax, panel_label)

    handles = [
        Line2D([0], [0], label=case, color=CASE_STYLE[case]["color"],
               linestyle=CASE_STYLE[case]["linestyle"], linewidth=2.1)
        for case in CASE_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.996),
        ncol=4,
        frameon=False,
        handlelength=2.4,
        columnspacing=1.4,
    )
    fig.suptitle(
        "Selected flow-change dependence of model error",
        y=0.965,
        fontsize=16.2,
    )
    fig.subplots_adjust(
        left=0.065,
        right=0.992,
        bottom=0.088,
        top=0.86,
        hspace=0.33,
        wspace=0.26,
    )

    save_figure(fig, "Fig_3_5_selected_flow_change_case_RMSE_2x3")


# =============================================================================
# 3. MAIN
# =============================================================================


def main() -> None:
    if not FLOW_CSV.exists():
        raise FileNotFoundError(
            f"Required input CSV not found:\n  {FLOW_CSV}\n"
            "Please run the Section 3.5 local script first so that the timestampwise flow-change table is generated."
        )
    if not CORR_CSV.exists():
        raise FileNotFoundError(
            f"Required input CSV not found:\n  {CORR_CSV}\n"
            "Please run the Section 3.5 local script first so that the correlation summary is generated."
        )

    flow = pd.read_csv(FLOW_CSV)
    corr = pd.read_csv(CORR_CSV)

    plot_selected_flow_change_2x3(flow, corr)
    print("DONE")
    print(f"Saved figure(s) under:\n  {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
