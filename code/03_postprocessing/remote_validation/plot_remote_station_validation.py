# -*- coding: utf-8 -*-
"""
Paper 1 - SCI SELECT from SAVED validation data only
V5 MODIFIED OBS SCATTER SUBFIG - USER-SELECTED FINAL

IMPORTANT
---------
This is Code 2. It NEVER reads raw WRF station files and NEVER downloads raw OBS.
It reads ONLY the reusable CSV cache produced by Code 1:

    paper1_station_wrf_validation_01_ALL_SAVE_FINAL.py

Scientific scope of this version
--------------------------------
A. USER-SELECTED surface windows (exactly as marked in the user's red boxes):
   1) Site 1 - Yushe   : 2022-12-21 00:00 -> 2022-12-22 00:00 LT
   2) Site 1 - Taiyuan : 2022-12-22 00:00 -> 2022-12-23 00:00 LT
   3) Site 2 - Luxi    : 2023-09-17 00:00 -> 2023-09-18 00:00 LT

   For EVERY selected surface window:
   - plot and evaluate WS, WD, T, P;
   - OBS is scatter only at the real observation timestamps;
   - WRF curves use the native-resolution Code-1 cache when available;
   - error metrics use ONLY the matched OBS timestamps from Code 1;
   - all cases in one station/variable use the SAME common valid timestamps.

B. USER-SELECTED soundings (exact launches marked in the red boxes):
   1) Site 1 - Taiyuan : 2022-12-22 08:00 LT
   2) Site 2 - Kunming : 2023-09-17 08:00 LT
   3) Site 2 - Mengzi  : 2023-09-17 08:00 LT

   Sounding SCI figure/statistics:
   - WIND SPEED ONLY;
   - 0-4000 m AGL ONLY;
   - model values are the already matched Code-1 profiles;
   - all cases use the SAME common valid OBS heights for metrics.

C. Figures generated
   1) Surface 4x3 SCI composite: rows = WS/WD/T/P, columns = Yushe/Taiyuan/Luxi.
   2) Surface 4x1 standalone station figures.
   3) Surface single-panel subfigures for every station x variable.
   4) Sounding 1x3 WS-profile SCI composite, 0-4000 m AGL.
   5) Sounding standalone WS-profile figures.
   6) Surface error-metric figures (RMSE/MAE/MBE/r; each is a 2x2 variable composite).
   7) Sounding WS error-metric 2x2 composite (RMSE/MAE/MBE/r).
   8) Selected RMSE-improvement summary figure + CSV tables.

D. Wind-direction plotting
   - original WD remains 0-360 degrees in all CSV/statistics;
   - circular statistics are unchanged;
   - plotting chooses an adaptive compass cut from N/NE/E/SE/S/SW/W/NW for EACH
     station/window so the visible time series has as few artificial wrap jumps as possible;
   - all cases + OBS in a station share the SAME cut.

E. Site-1 interpretation
   Site 1 currently contains WRF and SRTM-WRF-DA only. Therefore
   WRF -> SRTM-WRF-DA is a COMBINED terrain + DA configuration comparison,
   NOT a clean isolated DA effect.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D


# =============================================================================
# 0. USER SETTINGS
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
VALIDATION_DIR = SCRIPT_DIR / "station_wrf_validation"
CACHE_DIR = VALIDATION_DIR / "00_saved_validation_data"
SCI_DIR = VALIDATION_DIR / "SCI_selected"

# -----------------------------------------------------------------------------
# Exact user-selected SCI windows. End time is the PLOT boundary and is treated
# as EXCLUSIVE for error statistics, i.e. [start, end), so each window is exactly 24 h.
# -----------------------------------------------------------------------------
SURFACE_SELECTIONS: List[Dict[str, object]] = [
    dict(
        site="Site1", station_key="Site1_Yushe_surface", station_label="Site 1 - Yushe",
        start_local=pd.Timestamp("2022-12-21 00:00:00"),
        end_local=pd.Timestamp("2022-12-22 00:00:00"),
    ),
    dict(
        site="Site1", station_key="Site1_Taiyuan_surface", station_label="Site 1 - Taiyuan",
        start_local=pd.Timestamp("2022-12-22 00:00:00"),
        end_local=pd.Timestamp("2022-12-23 00:00:00"),
    ),
    dict(
        site="Site2", station_key="Site2_Luxi_surface", station_label="Site 2 - Luxi",
        start_local=pd.Timestamp("2023-09-17 00:00:00"),
        end_local=pd.Timestamp("2023-09-18 00:00:00"),
    ),
]

SOUNDING_SELECTIONS: List[Dict[str, object]] = [
    dict(
        site="Site1", station_key="Site1_Taiyuan_sounding", station_label="Site 1 - Taiyuan",
        launch_local=pd.Timestamp("2022-12-22 08:00:00"),
    ),
    dict(
        site="Site2", station_key="Site2_Kunming_sounding", station_label="Site 2 - Kunming",
        launch_local=pd.Timestamp("2023-09-17 08:00:00"),
    ),
    dict(
        site="Site2", station_key="Site2_Mengzi_sounding", station_label="Site 2 - Mengzi",
        launch_local=pd.Timestamp("2023-09-17 08:00:00"),
    ),
]

SURFACE_VARS = ["WS", "WD", "T", "P"]
SOUNDING_VAR = "WS"
SOUNDING_ZMIN_M = 0.0
SOUNDING_ZMAX_M = 4000.0
MIN_METRIC_POINTS = 3
MIN_SOUNDING_METRIC_POINTS = 4

# WD display only: Code-1 native WRF output can be near-second scale.
# For the SCI WD panel, average native U10/V10 as vectors over 10 min, then
# reconstruct WD. This changes ONLY the plotted WD curve; all error metrics
# still use the exact selected OBS-time matched data.
WD_PLOT_VECTOR_AVG_MIN = 10

CASE_ORDER = ["WRF", "WRF-DA", "SRTM-WRF", "SRTM-WRF-DA"]
CASE_STYLE = {
    "WRF": dict(color="#0072B2", linestyle="-", linewidth=1.85),
    "WRF-DA": dict(color="#E69F00", linestyle="-", linewidth=1.90),
    "SRTM-WRF": dict(color="#009E73", linestyle="-", linewidth=1.90),
    "SRTM-WRF-DA": dict(color="#CC79A7", linestyle="-", linewidth=2.05),
}
OBS_SCATTER = dict(
    color="black", s=34, marker="o", edgecolors="black", linewidths=0.30,
    zorder=8,
)
OBS_PROFILE_SCATTER = dict(
    color="black", s=33, marker="o", edgecolors="black", linewidths=0.30,
    zorder=9,
)

VAR_META = {
    "WS": ("Wind speed", r"m s$^{-1}$"),
    "WD": ("Wind direction", ""),
    "T": ("Temperature", "°C"),
    "P": ("Pressure at station elevation", "hPa"),
}

METRIC_LABEL = {
    "RMSE": "RMSE",
    "MAE": "MAE",
    "MBE": "MBE",
    "r": "Correlation",
}

PNG_DPI = 500
SAVE_PDF = True
SAVE_PNG = True
SAVE_SVG = False

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 14.5,
    "axes.labelsize": 16.0,
    "axes.titlesize": 16.2,
    "xtick.labelsize": 13.0,
    "ytick.labelsize": 13.0,
    "legend.fontsize": 12.3,
    "axes.linewidth": 1.05,
    "lines.linewidth": 1.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# =============================================================================
# 1. GENERAL HELPERS
# =============================================================================
def ensure_dirs() -> None:
    SCI_DIR.mkdir(parents=True, exist_ok=True)


def savefig(fig, stem: str) -> None:
    if SAVE_PNG:
        fig.savefig(SCI_DIR / f"{stem}.png", dpi=PNG_DPI, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(SCI_DIR / f"{stem}.pdf", bbox_inches="tight")
    if SAVE_SVG:
        fig.savefig(SCI_DIR / f"{stem}.svg", bbox_inches="tight")


def _cache_candidates(pattern: str) -> List[Path]:
    hits = sorted(CACHE_DIR.glob(pattern)) if CACHE_DIR.exists() else []
    if hits:
        return hits
    # Backward compatibility with older Code-1 layouts.
    return sorted(VALIDATION_DIR.glob(pattern))


def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _site_tag(station_key: str) -> str:
    if station_key.startswith("Site1_"):
        return "Site1"
    if station_key.startswith("Site2_"):
        return "Site2"
    return "Other"


def _present_cases(df: pd.DataFrame, variable: str) -> List[str]:
    return [c for c in CASE_ORDER if f"{c}_{variable}" in df.columns]


def _union_legend(fig, axes: Iterable[plt.Axes], ncol: int = 5, y: float = 0.995) -> None:
    handles: List[object] = []
    labels: List[str] = []
    seen = set()
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll and ll not in seen:
                handles.append(hh); labels.append(ll); seen.add(ll)
    if handles:
        fig.legend(
            handles, labels, ncol=min(ncol, len(labels)), frameon=False,
            loc="upper center", bbox_to_anchor=(0.5, y),
            columnspacing=1.45, handlelength=2.4, borderaxespad=0.0,
        )


def _panel_label(index: int) -> str:
    if 0 <= index < 26:
        return f"({chr(ord('a') + index)})"
    return f"({index + 1})"


def _add_panel_label(ax, index: int, x: float = 0.018, y: float = 0.965) -> None:
    ax.text(
        x, y, _panel_label(index), transform=ax.transAxes,
        ha="left", va="top", fontsize=15.0, fontweight="bold", zorder=30,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.76, pad=0.55),
    )


def _window_mask(t: pd.Series, start: pd.Timestamp, end: pd.Timestamp, include_end: bool = False):
    tt = pd.to_datetime(t, errors="coerce")
    return (tt >= start) & (tt <= end if include_end else tt < end)


def _format_window_date(start: pd.Timestamp, end: pd.Timestamp) -> str:
    # Exact user-selected windows are one local day; keep titles compact.
    if end - start == pd.Timedelta(hours=24):
        return start.strftime("%d %b %Y")
    return f"{start:%d %b %Y %H:%M}–{end:%d %b %Y %H:%M}"


def _set_time_axis(ax, start: pd.Timestamp, end: pd.Timestamp, bottom_labels: bool = True) -> None:
    ax.set_xlim(start, end)
    duration_h = (end - start).total_seconds() / 3600.0
    if duration_h <= 12:
        interval = 3
    elif duration_h <= 30:
        interval = 6
    else:
        interval = 12
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", pad=4, labelbottom=bottom_labels)


def _metric_unit(variable: str, metric: str) -> str:
    if metric == "r":
        return ""
    if variable == "WD":
        return "°"
    return VAR_META[variable][1]


# =============================================================================
# 2. SAVED-DATA READERS ONLY
# =============================================================================
def load_surface_matched(station_key: str) -> pd.DataFrame:
    hits = _cache_candidates(f"surface_{station_key}_matched_local_time.csv")
    if not hits:
        raise FileNotFoundError(
            f"Saved matched surface data not found for {station_key}.\n"
            f"Expected under: {CACHE_DIR}\nRun Code 1 first."
        )
    df = _load_csv(hits[0])
    if "time_local" not in df.columns:
        raise KeyError(f"time_local missing in {hits[0]}")
    df["time_local"] = pd.to_datetime(df["time_local"], errors="coerce")
    if "time_utc" in df.columns:
        df["time_utc"] = pd.to_datetime(df["time_utc"], errors="coerce")
    return df.dropna(subset=["time_local"]).sort_values("time_local").reset_index(drop=True)


def load_surface_native(station_key: str, case: str) -> Optional[pd.DataFrame]:
    hits = _cache_candidates(f"surface_{station_key}_{case}_WRF_native.csv")
    if not hits:
        return None
    df = _load_csv(hits[0])
    if "time_local" not in df.columns:
        return None
    df["time_local"] = pd.to_datetime(df["time_local"], errors="coerce")
    if "time_utc" in df.columns:
        df["time_utc"] = pd.to_datetime(df["time_utc"], errors="coerce")
    return df.dropna(subset=["time_local"]).sort_values("time_local").reset_index(drop=True)


def load_sounding_matched(station_key: str) -> pd.DataFrame:
    hits = _cache_candidates(f"sounding_{station_key}_matched_profiles.csv")
    if not hits:
        raise FileNotFoundError(
            f"Saved sounding profile data not found for {station_key}.\n"
            f"Expected under: {CACHE_DIR}\nRun Code 1 first."
        )
    df = _load_csv(hits[0])
    if "launch_local" not in df.columns:
        raise KeyError(f"launch_local missing in {hits[0]}")
    df["launch_local"] = pd.to_datetime(df["launch_local"], errors="coerce")
    if "launch_utc" in df.columns:
        df["launch_utc"] = pd.to_datetime(df["launch_utc"], errors="coerce")
    return df.dropna(subset=["launch_local"]).copy()


def available_sounding_launches(station_key: str) -> List[pd.Timestamp]:
    df = load_sounding_matched(station_key)
    return [pd.Timestamp(x) for x in sorted(pd.to_datetime(df.launch_local.dropna().unique()))]


# =============================================================================
# 3. METRICS - SAME SUPPORT FOR ALL CASES
# =============================================================================
def angular_difference_deg(sim, obs):
    return (np.asarray(sim, float) - np.asarray(obs, float) + 180.0) % 360.0 - 180.0


def circular_corr_deg(obs_deg, sim_deg) -> float:
    a = np.deg2rad(np.asarray(obs_deg, float))
    b = np.deg2rad(np.asarray(sim_deg, float))
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 3:
        return np.nan
    a0 = np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a)))
    b0 = np.arctan2(np.mean(np.sin(b)), np.mean(np.cos(b)))
    sa = np.sin(a - a0)
    sb = np.sin(b - b0)
    den = math.sqrt(float(np.sum(sa * sa) * np.sum(sb * sb)))
    return np.nan if den == 0 else float(np.sum(sa * sb) / den)


def metrics_scalar(obs, sim) -> Dict[str, float]:
    o = np.asarray(obs, float)
    s = np.asarray(sim, float)
    m = np.isfinite(o) & np.isfinite(s)
    o, s = o[m], s[m]
    if len(o) == 0:
        return dict(N=0, MAE=np.nan, RMSE=np.nan, MBE=np.nan, r=np.nan)
    e = s - o
    r = np.corrcoef(o, s)[0, 1] if len(o) >= 3 and np.std(o) > 0 and np.std(s) > 0 else np.nan
    return dict(
        N=int(len(o)),
        MAE=float(np.mean(np.abs(e))),
        RMSE=float(np.sqrt(np.mean(e * e))),
        MBE=float(np.mean(e)),
        r=float(r) if np.isfinite(r) else np.nan,
    )


def metrics_direction(obs, sim) -> Dict[str, float]:
    o = np.asarray(obs, float)
    s = np.asarray(sim, float)
    m = np.isfinite(o) & np.isfinite(s)
    o, s = o[m], s[m]
    if len(o) == 0:
        return dict(N=0, MAE=np.nan, RMSE=np.nan, MBE=np.nan, r=np.nan)
    e = angular_difference_deg(s, o)
    return dict(
        N=int(len(o)),
        MAE=float(np.mean(np.abs(e))),
        RMSE=float(np.sqrt(np.mean(e * e))),
        MBE=float(np.mean(e)),
        r=circular_corr_deg(o, s),
    )


def common_support(df: pd.DataFrame, variable: str, cases: List[str]) -> pd.DataFrame:
    obs_col = f"OBS_{variable}"
    cols = [obs_col] + [f"{c}_{variable}" for c in cases]
    cols = [c for c in cols if c in df.columns]
    if obs_col not in cols or len(cols) < 2:
        return pd.DataFrame(index=df.index)
    return df[cols].apply(pd.to_numeric, errors="coerce").dropna()


def all_case_metrics_from_common(
    df: pd.DataFrame,
    station_key: str,
    variable: str,
    selection_type: str,
    start_local: Optional[pd.Timestamp] = None,
    end_local: Optional[pd.Timestamp] = None,
    launch_local: Optional[pd.Timestamp] = None,
) -> List[Dict[str, object]]:
    cases = _present_cases(df, variable)
    obs_col = f"OBS_{variable}"
    if obs_col not in df.columns or not cases:
        return []

    common = common_support(df, variable, cases)
    if common.empty:
        return []

    rows: List[Dict[str, object]] = []
    for case in cases:
        if variable == "WD":
            met = metrics_direction(common[obs_col], common[f"{case}_{variable}"])
        else:
            met = metrics_scalar(common[obs_col], common[f"{case}_{variable}"])
        rows.append(dict(
            selection_type=selection_type,
            site=_site_tag(station_key),
            station_key=station_key,
            variable=variable,
            start_local=start_local,
            end_local=end_local,
            launch_local=launch_local,
            support=(
                "same OBS timestamps common to OBS + all available cases"
                if selection_type == "surface_window" else
                "same OBS AGL levels common to OBS + all available cases"
            ),
            case=case,
            **met,
        ))
    return rows


def comparison_specs(station_key: str) -> List[Dict[str, str]]:
    if _site_tag(station_key) == "Site1":
        return [dict(
            baseline="WRF", target="SRTM-WRF-DA",
            pair="WRF -> SRTM-WRF-DA",
            short_label="Combined",
            comparison_type="Combined terrain + DA",
        )]
    if _site_tag(station_key) == "Site2":
        return [
            dict(
                baseline="WRF", target="WRF-DA",
                pair="WRF -> WRF-DA", short_label="WRF→WRF-DA",
                comparison_type="DA at 1-km terrain",
            ),
            dict(
                baseline="SRTM-WRF", target="SRTM-WRF-DA",
                pair="SRTM-WRF -> SRTM-WRF-DA", short_label="SRTM→SRTM-DA",
                comparison_type="DA with refined terrain",
            ),
        ]
    return []


def pair_improvement_from_metric_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    if metrics_df.empty:
        return pd.DataFrame()

    group_cols = ["selection_type", "site", "station_key", "variable", "start_local", "end_local", "launch_local"]
    for keys, g in metrics_df.groupby(group_cols, dropna=False):
        base = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        station_key = str(base["station_key"])
        for spec in comparison_specs(station_key):
            a = g[g.case == spec["baseline"]]
            b = g[g.case == spec["target"]]
            if a.empty or b.empty:
                continue
            r0 = float(a.RMSE.iloc[0])
            r1 = float(b.RMSE.iloc[0])
            imp = np.nan if (not np.isfinite(r0) or r0 == 0 or not np.isfinite(r1)) else (r0 - r1) / r0 * 100.0
            rows.append({
                **base,
                "comparison_type": spec["comparison_type"],
                "pair": spec["pair"],
                "short_label": spec["short_label"],
                "N_common": int(min(a.N.iloc[0], b.N.iloc[0])),
                "RMSE_baseline": r0,
                "RMSE_target": r1,
                "RMSE_improvement_pct": imp,
            })
    return pd.DataFrame(rows)


# =============================================================================
# 4. ADAPTIVE WIND-DIRECTION PLOTTING
# =============================================================================
def _compass_label(angle_deg: float) -> str:
    labels = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int(np.round((float(angle_deg) % 360.0) / 45.0)) % 8
    return labels[idx]


def _wd_plot_transform(values, cut_deg: float) -> np.ndarray:
    """Map 0..360 wind direction into [cut, cut+360)."""
    x = np.asarray(values, float)
    return ((x - cut_deg) % 360.0) + cut_deg


def _wd_vector_mean_for_plot(df: pd.DataFrame, avg_min: int = WD_PLOT_VECTOR_AVG_MIN) -> pd.DataFrame:
    """Display-only vector-mean wind direction from native U/V.

    U and V are averaged first; direction itself is never arithmetically averaged.
    The plotted timestamp is placed at the center of each averaging bin.
    """
    if df is None or df.empty or "time_local" not in df.columns:
        return pd.DataFrame(columns=["time_local", "WD"])

    g = df.copy()
    g["time_local"] = pd.to_datetime(g["time_local"], errors="coerce")
    g = g.dropna(subset=["time_local"]).sort_values("time_local")
    if g.empty:
        return pd.DataFrame(columns=["time_local", "WD"])

    if {"U", "V"}.issubset(g.columns):
        q = g[["time_local", "U", "V"]].copy()
        q["U"] = pd.to_numeric(q["U"], errors="coerce")
        q["V"] = pd.to_numeric(q["V"], errors="coerce")
        q = q.set_index("time_local")
        freq = f"{int(avg_min)}min"
        uv = q[["U", "V"]].resample(freq, origin="start_day").mean().dropna(how="all")
        if uv.empty:
            return pd.DataFrame(columns=["time_local", "WD"])
        out = uv.reset_index()
        out["time_local"] = out["time_local"] + pd.Timedelta(minutes=float(avg_min)/2.0)
        out["WD"] = (270.0 - np.degrees(np.arctan2(out["V"], out["U"]))) % 360.0
        return out[["time_local", "WD"]]

    if "WD" in g.columns:
        return pd.DataFrame({
            "time_local": g["time_local"].to_numpy(),
            "WD": pd.to_numeric(g["WD"], errors="coerce").to_numpy(float),
        })

    return pd.DataFrame(columns=["time_local", "WD"])


def _wd_wrap_count(values, cut_deg: float) -> int:
    y = _wd_plot_transform(values, cut_deg)
    if y.size < 2:
        return 0
    good = np.isfinite(y[:-1]) & np.isfinite(y[1:])
    if not good.any():
        return 0
    return int(np.sum(np.abs(np.diff(y))[good] > 180.0))


def choose_adaptive_wd_cut(obs_wd, model_wd_series: List[np.ndarray]) -> float:
    candidates = np.arange(0.0, 360.0, 45.0)
    arrays = [np.asarray(obs_wd, float)] + [np.asarray(x, float) for x in model_wd_series]
    finite_chunks = [a[np.isfinite(a)] for a in arrays if np.isfinite(a).any()]
    finite_all = np.concatenate(finite_chunks) if finite_chunks else np.array([])

    best_cut = 180.0
    best_score = None
    for cut in candidates:
        crossings = sum(_wd_wrap_count(x, cut) for x in model_wd_series)
        # Secondary criterion: do not put a dense cluster right on the boundary.
        if finite_all.size:
            dist = np.abs((finite_all - cut + 180.0) % 360.0 - 180.0)
            near_boundary = int(np.sum(dist <= 22.5))
        else:
            near_boundary = 0
        score = (crossings, near_boundary)
        if best_score is None or score < best_score:
            best_score = score
            best_cut = float(cut)
    return best_cut


def _break_wd_wraps(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float).copy()
    if y.size <= 1:
        return y
    dy = np.abs(np.diff(y))
    bad = np.r_[False, np.isfinite(dy) & (dy > 180.0)]
    y[bad] = np.nan
    return y


def _configure_wd_axis(ax, cut: float) -> None:
    ticks = cut + np.arange(0.0, 361.0, 45.0)
    ax.set_ylim(cut, cut + 360.0)
    ax.set_yticks(ticks)
    ax.set_yticklabels([_compass_label(x) for x in ticks])


# =============================================================================
# 5. PREPARE EXACT USER-SELECTED DATA
# =============================================================================
def prepare_surface_selection(cfg: Dict[str, object]) -> Dict[str, object]:
    station_key = str(cfg["station_key"])
    start = pd.Timestamp(cfg["start_local"])
    end = pd.Timestamp(cfg["end_local"])
    matched_all = load_surface_matched(station_key)

    # Statistics use exactly [start, end), never the next day's 00:00 value.
    matched = matched_all[_window_mask(matched_all.time_local, start, end, include_end=False)].copy()
    if matched.empty:
        raise RuntimeError(f"{station_key}: no matched OBS rows inside selected window {start} -> {end}")

    native_by_case: Dict[str, pd.DataFrame] = {}
    present_cases = _present_cases(matched, "WS")
    for case in present_cases:
        native = load_surface_native(station_key, case)
        if native is None:
            warnings.warn(
                f"{station_key} {case}: native Code-1 cache not found; plotting will fall back to matched OBS-time model values."
            )
        else:
            # Include the right boundary for a visually complete 24-h axis endpoint.
            native = native[_window_mask(native.time_local, start, end, include_end=True)].copy()
        native_by_case[case] = native

    # Wind-direction cut uses all available plot data in THIS selected window.
    obs_wd = pd.to_numeric(matched.get("OBS_WD"), errors="coerce").to_numpy(float)
    model_wd_series: List[np.ndarray] = []
    for case in present_cases:
        n = native_by_case.get(case)
        if n is not None and not n.empty:
            wd_plot = _wd_vector_mean_for_plot(n)
            if not wd_plot.empty:
                model_wd_series.append(pd.to_numeric(wd_plot["WD"], errors="coerce").to_numpy(float))
                continue
        if f"{case}_WD" in matched.columns:
            model_wd_series.append(pd.to_numeric(matched[f"{case}_WD"], errors="coerce").to_numpy(float))
    # Choose the seam from the actual display-resolution WD data, not from the
    # near-second native samples.
    wd_cut = choose_adaptive_wd_cut(obs_wd, model_wd_series)

    out = dict(cfg)
    out.update(
        matched=matched,
        native_by_case=native_by_case,
        cases=present_cases,
        wd_cut=wd_cut,
        duration_h=(end - start).total_seconds() / 3600.0,
    )
    return out


def prepare_sounding_selection(cfg: Dict[str, object]) -> Dict[str, object]:
    station_key = str(cfg["station_key"])
    launch = pd.Timestamp(cfg["launch_local"])
    all_df = load_sounding_matched(station_key)
    launches = available_sounding_launches(station_key)

    g = all_df[all_df.launch_local == launch].copy()
    if g.empty:
        launch_txt = "\n".join(f"  - {x}" for x in launches)
        raise RuntimeError(
            f"{station_key}: requested launch {launch} is not in the saved Code-1 cache.\n"
            f"Available launches are:\n{launch_txt}"
        )

    g["z_agl_m"] = pd.to_numeric(g["z_agl_m"], errors="coerce")
    g = g[(g.z_agl_m >= SOUNDING_ZMIN_M) & (g.z_agl_m <= SOUNDING_ZMAX_M)].copy()
    g = g.sort_values("z_agl_m")
    if g.empty:
        raise RuntimeError(f"{station_key} {launch}: no matched sounding levels in 0-4000 m AGL")

    cases = _present_cases(g, SOUNDING_VAR)
    out = dict(cfg)
    out.update(data=g, cases=cases)
    if "launch_utc" in g.columns and g["launch_utc"].notna().any():
        out["launch_utc"] = pd.Timestamp(pd.to_datetime(g.loc[g.launch_utc.notna(), "launch_utc"].iloc[0]))
    else:
        out["launch_utc"] = pd.NaT
    return out


# =============================================================================
# 6. SURFACE PLOTTING - COMPOSITE + STANDALONE + SINGLE SUBFIGURES
# =============================================================================
def _surface_plot_data(selection: Dict[str, object], case: str, variable: str) -> Tuple[pd.Series, pd.Series]:
    native = selection["native_by_case"].get(case)

    # WD is circular and the native WRF cache can be near-second scale. For
    # plotting only, use a vector mean of U/V over 10 min, then reconstruct WD.
    # WS/T/P remain at native WRF resolution. Metrics are unaffected.
    if variable == "WD" and native is not None and not native.empty:
        wd_plot = _wd_vector_mean_for_plot(native)
        if not wd_plot.empty:
            return wd_plot["time_local"], wd_plot["WD"]

    if native is not None and variable in native.columns:
        return native["time_local"], native[variable]

    # Backward-compatible fallback: matched model values at OBS timestamps.
    matched = selection["matched"]
    col = f"{case}_{variable}"
    if col in matched.columns:
        return matched["time_local"], matched[col]
    return pd.Series(dtype="datetime64[ns]"), pd.Series(dtype=float)


def _draw_surface_panel(
    ax,
    selection: Dict[str, object],
    variable: str,
    panel_index: Optional[int] = None,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
    show_title: bool = False,
) -> None:
    matched = selection["matched"]
    start = pd.Timestamp(selection["start_local"])
    end = pd.Timestamp(selection["end_local"])
    cases: List[str] = list(selection["cases"])

    obs_col = f"OBS_{variable}"
    if obs_col in matched.columns:
        oy = pd.to_numeric(matched[obs_col], errors="coerce")
        if variable == "WD":
            oy = _wd_plot_transform(oy, float(selection["wd_cut"]))
        ax.scatter(matched.time_local, oy, label="OBS", **OBS_SCATTER)

    for case in cases:
        tx, yy = _surface_plot_data(selection, case, variable)
        if len(tx) == 0:
            continue
        yy = pd.to_numeric(yy, errors="coerce").to_numpy(float)
        if variable == "WD":
            yy = _break_wd_wraps(_wd_plot_transform(yy, float(selection["wd_cut"])))
        ax.plot(tx, yy, label=case, zorder=3, **CASE_STYLE[case])

    name, unit = VAR_META[variable]
    if show_ylabel:
        ax.set_ylabel(f"{name}" + (f" ({unit})" if unit else ""))
    if variable == "WD":
        _configure_wd_axis(ax, float(selection["wd_cut"]))
    ax.grid(alpha=0.19, linewidth=0.65)
    _set_time_axis(ax, start, end, bottom_labels=show_xlabel)
    if show_xlabel:
        ax.set_xlabel("Local time (UTC+8)")
    if show_title:
        ax.set_title(
            f"{selection['station_label']} | {_format_window_date(start, end)}",
            pad=10, fontweight="semibold",
        )
    if panel_index is not None:
        _add_panel_label(ax, panel_index)


def plot_surface_composite(surface_sel: List[Dict[str, object]]) -> None:
    """Main SCI surface composite: 4 rows (variables) x 3 columns (stations)."""
    ncol = len(surface_sel)
    nrow = len(SURFACE_VARS)
    fig, axs = plt.subplots(
        nrow, ncol,
        figsize=(18.9, 13.9),
        squeeze=False,
        sharex="col",
        constrained_layout=False,
    )
    fig.subplots_adjust(left=0.068, right=0.992, bottom=0.075, top=0.925, wspace=0.18, hspace=0.16)

    panel = 0
    for col, s in enumerate(surface_sel):
        start = pd.Timestamp(s["start_local"])
        end = pd.Timestamp(s["end_local"])
        axs[0, col].set_title(
            f"{s['station_label']}\n{_format_window_date(start, end)}",
            fontsize=16.5, fontweight="semibold", pad=12,
        )
        for row, var in enumerate(SURFACE_VARS):
            _draw_surface_panel(
                axs[row, col], s, var,
                panel_index=panel,
                show_ylabel=(col == 0),
                show_xlabel=(row == nrow - 1),
                show_title=False,
            )
            panel += 1

    _union_legend(fig, axs.flat, ncol=5, y=0.987)
    savefig(fig, "SCI_01_surface_COMPOSITE_4vars_3stations")
    plt.close(fig)


def plot_surface_station_standalones(surface_sel: List[Dict[str, object]]) -> None:
    for i, s in enumerate(surface_sel, 1):
        fig, axs = plt.subplots(4, 1, figsize=(12.8, 11.2), sharex=True, constrained_layout=False)
        fig.subplots_adjust(left=0.105, right=0.985, bottom=0.085, top=0.90, hspace=0.12)
        for j, var in enumerate(SURFACE_VARS):
            _draw_surface_panel(
                axs[j], s, var,
                panel_index=j,
                show_ylabel=True,
                show_xlabel=(j == 3),
                show_title=False,
            )
        start = pd.Timestamp(s["start_local"]); end = pd.Timestamp(s["end_local"])
        fig.suptitle(
            f"{s['station_label']} surface station | {_format_window_date(start, end)}",
            fontsize=17.0, y=0.965,
        )
        _union_legend(fig, axs, ncol=5, y=0.935)
        tag = f"{i:02d}_{s['station_key']}"
        savefig(fig, f"SCI_01_surface_STANDALONE_4vars_{tag}")
        plt.close(fig)


def plot_surface_single_subfigures(surface_sel: List[Dict[str, object]]) -> None:
    for si, s in enumerate(surface_sel, 1):
        for vi, var in enumerate(SURFACE_VARS, 1):
            fig, ax = plt.subplots(figsize=(10.4, 4.75), constrained_layout=False)
            fig.subplots_adjust(left=0.12, right=0.985, bottom=0.19, top=0.80)
            _draw_surface_panel(
                ax, s, var,
                panel_index=None,
                show_ylabel=True,
                show_xlabel=True,
                show_title=True,
            )
            _union_legend(fig, [ax], ncol=5, y=0.975)
            savefig(fig, f"SCI_01_surface_SUBFIG_{si:02d}_{s['station_key']}_{var}")
            plt.close(fig)


# =============================================================================
# 7. SOUNDING WS ONLY, 0-4000 m AGL
# =============================================================================
def _draw_sounding_ws_panel(
    ax,
    selection: Dict[str, object],
    panel_index: Optional[int] = None,
    show_ylabel: bool = True,
    show_title: bool = True,
) -> None:
    g = selection["data"]
    z = pd.to_numeric(g["z_agl_m"], errors="coerce")

    if "OBS_WS" in g.columns:
        ax.scatter(pd.to_numeric(g["OBS_WS"], errors="coerce"), z, label="OBS", **OBS_PROFILE_SCATTER)
    for case in selection["cases"]:
        col = f"{case}_WS"
        if col in g.columns:
            ax.plot(pd.to_numeric(g[col], errors="coerce"), z, label=case, **CASE_STYLE[case])

    ax.set_ylim(SOUNDING_ZMIN_M, SOUNDING_ZMAX_M)
    ax.set_xlabel(r"Wind speed (m s$^{-1}$)")
    if show_ylabel:
        ax.set_ylabel("Height AGL (m)")
    ax.grid(alpha=0.19, linewidth=0.65)
    ax.margins(x=0.08)

    if show_title:
        launch = pd.Timestamp(selection["launch_local"])
        ax.set_title(
            f"{selection['station_label']}\n{launch:%d %b %Y, %H:%M} LT",
            pad=10, fontsize=16.0, fontweight="semibold",
        )
    if panel_index is not None:
        _add_panel_label(ax, panel_index)


def plot_sounding_composite(sounding_sel: List[Dict[str, object]]) -> None:
    fig, axs = plt.subplots(1, len(sounding_sel), figsize=(16.4, 6.25), sharey=True, constrained_layout=False)
    axs = np.atleast_1d(axs)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.13, top=0.82, wspace=0.22)
    for i, (ax, s) in enumerate(zip(axs, sounding_sel)):
        _draw_sounding_ws_panel(ax, s, panel_index=i, show_ylabel=(i == 0), show_title=True)
    _union_legend(fig, axs, ncol=5, y=0.975)
    savefig(fig, "SCI_02_sounding_WS_COMPOSITE_0_4000m")
    plt.close(fig)


def plot_sounding_standalones(sounding_sel: List[Dict[str, object]]) -> None:
    for i, s in enumerate(sounding_sel, 1):
        fig, ax = plt.subplots(figsize=(6.35, 7.0), constrained_layout=False)
        fig.subplots_adjust(left=0.18, right=0.965, bottom=0.13, top=0.79)
        _draw_sounding_ws_panel(ax, s, panel_index=None, show_ylabel=True, show_title=True)
        _union_legend(fig, [ax], ncol=2 if len(s["cases"]) <= 2 else 3, y=0.975)
        launch = pd.Timestamp(s["launch_local"])
        savefig(fig, f"SCI_02_sounding_WS_STANDALONE_{i:02d}_{s['station_key']}_{launch:%Y%m%d_%H%M_LT}")
        plt.close(fig)


# =============================================================================
# 8. BUILD SELECTED ERROR METRICS
# =============================================================================
def build_surface_metrics(surface_sel: List[Dict[str, object]]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for s in surface_sel:
        df = s["matched"]
        for var in SURFACE_VARS:
            rows.extend(all_case_metrics_from_common(
                df=df,
                station_key=str(s["station_key"]),
                variable=var,
                selection_type="surface_window",
                start_local=pd.Timestamp(s["start_local"]),
                end_local=pd.Timestamp(s["end_local"]),
            ))
    return pd.DataFrame(rows)


def build_sounding_metrics(sounding_sel: List[Dict[str, object]]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for s in sounding_sel:
        rows.extend(all_case_metrics_from_common(
            df=s["data"],
            station_key=str(s["station_key"]),
            variable=SOUNDING_VAR,
            selection_type="sounding_launch",
            launch_local=pd.Timestamp(s["launch_local"]),
        ))
    return pd.DataFrame(rows)


def _metric_station_label(station_key: str) -> str:
    """Compact station-only x-axis label for grouped metric bars."""
    st = str(station_key).replace("_surface", "").replace("_sounding", "")
    st = st.replace("Site1_", "S1 ").replace("Site2_", "S2 ")
    return st


def _case_bar_colors(cases: List[str]) -> List[str]:
    # Reuse the same case colors as the time series/profile plots.
    return [CASE_STYLE.get(c, {}).get("color", "0.55") for c in cases]


def _ordered_metric_stations(g: pd.DataFrame) -> List[str]:
    """Keep the explicit SCI-selection order instead of alphabetical ordering."""
    preferred = [
        "Site1_Yushe_surface", "Site1_Taiyuan_surface", "Site2_Luxi_surface",
        "Site1_Taiyuan_sounding", "Site2_Kunming_sounding", "Site2_Mengzi_sounding",
    ]
    present = set(g["station_key"].astype(str))
    out = [k for k in preferred if k in present]
    out.extend([k for k in g["station_key"].astype(str).unique() if k not in out])
    return out


def _plot_metric_panel(ax, g: pd.DataFrame, variable: str, metric: str, panel_index: Optional[int] = None) -> None:
    """Grouped-by-station metric bars with non-overlapping labels and numeric values."""
    if g.empty:
        ax.axis("off")
        return

    g = g.copy().reset_index(drop=True)
    g["station_key"] = g["station_key"].astype(str)
    g["case"] = g["case"].astype(str)
    stations = _ordered_metric_stations(g)
    centers = np.arange(len(stations), dtype=float)

    # Draw each station as one compact group. Cases within a station are centered
    # locally, so S1 stations with only two cases do not inherit artificial gaps from
    # the four-case Site-2 layout. The legend carries the case names; the x-axis only
    # needs one readable station label per group.
    group_width = 0.78
    all_vals: List[float] = []
    annotated: List[Tuple[object, float]] = []

    for i, station_key in enumerate(stations):
        sg = g[g.station_key == station_key].copy()
        present_cases = [c for c in CASE_ORDER if c in set(sg.case)]
        if not present_cases:
            continue
        ncase = len(present_cases)
        bar_w = min(0.22, group_width / max(ncase, 1) * 0.82)
        offsets = (np.arange(ncase, dtype=float) - (ncase - 1) / 2.0) * (bar_w * 1.22)

        for off, case in zip(offsets, present_cases):
            q = sg[sg.case == case]
            if q.empty:
                continue
            val = float(pd.to_numeric(q[metric], errors="coerce").iloc[0])
            if not np.isfinite(val):
                continue
            rects = ax.bar(
                centers[i] + off, val, width=bar_w,
                color=CASE_STYLE.get(case, {}).get("color", "0.55"),
                alpha=0.90, zorder=3,
            )
            rect = rects[0]
            all_vals.append(val)
            annotated.append((rect, val))

    vals = np.asarray(all_vals, dtype=float)
    finite_vals = vals[np.isfinite(vals)]
    if metric == "MBE":
        ax.axhline(0, color="0.25", lw=0.9, zorder=2)

    # Numeric value labels. A little more vertical padding is reserved than before,
    # while the grouped x-layout prevents station/case text from colliding below.
    if finite_vals.size:
        vmin0 = float(np.nanmin(np.r_[finite_vals, 0.0]))
        vmax0 = float(np.nanmax(np.r_[finite_vals, 0.0]))
        span0 = max(vmax0 - vmin0, float(np.nanmax(np.abs(finite_vals))), 1.0e-6)
        label_pad = 0.025 * span0
        for rect, val in annotated:
            ypos = val + (label_pad if val >= 0 else -label_pad)
            ax.text(
                rect.get_x() + rect.get_width() / 2.0, ypos, f"{val:.2f}",
                ha="center", va="bottom" if val >= 0 else "top",
                fontsize=8.9, clip_on=False, zorder=6,
            )

    ax.set_xticks(centers)
    ax.set_xticklabels([_metric_station_label(k) for k in stations], fontsize=11.2)
    ax.tick_params(axis="x", pad=7)
    unit = _metric_unit(variable, metric)
    ylabel = METRIC_LABEL[metric] + (f" ({unit})" if unit else "")
    ax.set_ylabel(ylabel)
    ax.set_title(VAR_META[variable][0], pad=9)
    ax.grid(axis="y", alpha=0.18, zorder=0)
    ax.margins(x=0.06)

    if metric != "r" and finite_vals.size:
        vmin = float(np.nanmin(np.r_[finite_vals, 0.0]))
        vmax = float(np.nanmax(np.r_[finite_vals, 0.0]))
        span = max(vmax - vmin, float(np.nanmax(np.abs(finite_vals))), 1.0e-6)
        ax.set_ylim(vmin - 0.12 * span, vmax + 0.20 * span)
    elif metric == "r":
        ax.set_ylim(-1.14, 1.14)

    if panel_index is not None:
        _add_panel_label(ax, panel_index)


def plot_surface_metric_figures(surface_metrics: pd.DataFrame) -> None:
    if surface_metrics.empty:
        return
    for metric in ["RMSE", "MAE", "MBE", "r"]:
        fig, axs = plt.subplots(2, 2, figsize=(16.3, 10.3), constrained_layout=False)
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.89, wspace=0.20, hspace=0.44)
        for i, (ax, var) in enumerate(zip(axs.flat, SURFACE_VARS)):
            g = surface_metrics[surface_metrics.variable == var].copy()
            _plot_metric_panel(ax, g, var, metric, panel_index=i)
        # Legend with case colors, only cases actually present.
        present = [c for c in CASE_ORDER if c in set(surface_metrics.case.astype(str))]
        handles = [Line2D([0], [0], color=CASE_STYLE[c]["color"], lw=5, label=c) for c in present]
        if handles:
            fig.legend(handles=handles, ncol=min(4, len(handles)), frameon=False,
                       loc="upper center", bbox_to_anchor=(0.5, 0.985))
        fig.suptitle(
            f"Selected surface-window {METRIC_LABEL[metric]} | WS, WD, T and P",
            fontsize=17.2, y=0.945,
        )
        savefig(fig, f"SCI_03_surface_error_metrics_{metric}_2x2")
        plt.close(fig)


def plot_sounding_metric_figure(sounding_metrics: pd.DataFrame) -> None:
    if sounding_metrics.empty:
        return
    fig, axs = plt.subplots(2, 2, figsize=(15.8, 10.0), constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.14, top=0.88, wspace=0.20, hspace=0.42)
    for i, (ax, metric) in enumerate(zip(axs.flat, ["RMSE", "MAE", "MBE", "r"])):
        _plot_metric_panel(ax, sounding_metrics, SOUNDING_VAR, metric, panel_index=i)
        ax.set_title(METRIC_LABEL[metric], pad=9)
        if metric != "r":
            ax.set_ylabel(f"{METRIC_LABEL[metric]} (m s$^{{-1}}$)")
        else:
            ax.set_ylabel("Correlation")
    present = [c for c in CASE_ORDER if c in set(sounding_metrics.case.astype(str))]
    handles = [Line2D([0], [0], color=CASE_STYLE[c]["color"], lw=5, label=c) for c in present]
    if handles:
        fig.legend(handles=handles, ncol=min(4, len(handles)), frameon=False,
                   loc="upper center", bbox_to_anchor=(0.5, 0.982))
    fig.suptitle("Selected sounding WS error metrics | 0–4000 m AGL", fontsize=17.2, y=0.94)
    savefig(fig, "SCI_04_sounding_WS_error_metrics_2x2_0_4000m")
    plt.close(fig)


def _pair_label(r) -> str:
    st = str(r.station_key).replace("_surface", "").replace("_sounding", "")
    st = st.replace("Site1_", "S1 ").replace("Site2_", "S2 ")
    if str(r.selection_type) == "surface_window":
        var = str(r.variable)
        return f"{st} | {var} | {r.short_label}"
    return f"{st} | WS | {r.short_label}"


def plot_pair_improvements(pair_df: pd.DataFrame) -> None:
    if pair_df.empty:
        return

    # Two-panel summary keeps surface and sounding evidence visually distinct.
    fig, axs = plt.subplots(1, 2, figsize=(17.4, 8.2), constrained_layout=False)
    fig.subplots_adjust(left=0.20, right=0.985, bottom=0.10, top=0.88, wspace=0.36)
    subsets = [
        (pair_df[pair_df.selection_type == "surface_window"].copy(), "Surface selected windows"),
        (pair_df[pair_df.selection_type == "sounding_launch"].copy(), "Sounding WS, 0–4000 m AGL"),
    ]
    for i, (ax, (g, title)) in enumerate(zip(axs, subsets)):
        if g.empty:
            ax.axis("off")
            continue
        g = g.reset_index(drop=True)
        y = np.arange(len(g))
        vals = pd.to_numeric(g.RMSE_improvement_pct, errors="coerce").to_numpy(float)
        ax.barh(y, vals, alpha=0.90)
        ax.axvline(0, color="0.25", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([_pair_label(r) for r in g.itertuples()], fontsize=10.5)
        ax.set_xlabel("RMSE improvement relative to baseline (%)")
        ax.set_title(title, pad=10)
        ax.grid(axis="x", alpha=0.18)
        ax.invert_yaxis()
        span = np.nanmax(np.abs(vals)) if np.isfinite(vals).any() else 1.0
        pad = max(0.7, 0.025 * span)
        for yi, v in zip(y, vals):
            if np.isfinite(v):
                ax.text(v + (pad if v >= 0 else -pad), yi, f"{v:+.1f}%",
                        va="center", ha="left" if v >= 0 else "right", fontsize=10.3)
        _add_panel_label(ax, i)
    fig.suptitle("Selected-period RMSE changes", fontsize=17.2, y=0.95)
    savefig(fig, "SCI_05_selected_RMSE_improvement_surface_sounding")
    plt.close(fig)


# =============================================================================
# 9. MANIFEST / AUDIT OUTPUT
# =============================================================================
def write_selection_manifest(surface_sel: List[Dict[str, object]], sounding_sel: List[Dict[str, object]]) -> None:
    rows: List[Dict[str, object]] = []
    for s in surface_sel:
        rows.append(dict(
            selection_type="surface_window",
            site=s["site"],
            station_key=s["station_key"],
            selected_variables="WS;WD;T;P",
            start_local=s["start_local"],
            end_local=s["end_local"],
            end_inclusion="exclusive for metrics; visible axis boundary for plots",
            sounding_height_range_m="",
            launch_local=pd.NaT,
            selection_rule="explicit user-selected red-box 24-h window",
            wd_plot_cut_deg=s["wd_cut"],
            wd_plot_cut_label=_compass_label(float(s["wd_cut"])),
        ))
    for s in sounding_sel:
        rows.append(dict(
            selection_type="sounding_launch",
            site=s["site"],
            station_key=s["station_key"],
            selected_variables="WS",
            start_local=pd.NaT,
            end_local=pd.NaT,
            end_inclusion="",
            sounding_height_range_m="0-4000 AGL",
            launch_local=s["launch_local"],
            selection_rule="explicit user-selected red-box launch; WS only",
            wd_plot_cut_deg=np.nan,
            wd_plot_cut_label="",
        ))
    pd.DataFrame(rows).to_csv(
        SCI_DIR / "SCI_00_selection_manifest.csv", index=False, encoding="utf-8-sig"
    )


def write_policy_note() -> None:
    txt = f"""SCI SELECT policy - V5 user-selected final
========================================

Code 2 reads ONLY saved Code-1 validation CSVs from:
  {CACHE_DIR}

No raw WRF / raw OBS extraction is performed here.

USER-SELECTED SURFACE WINDOWS
-----------------------------
Site 1 - Yushe   : 2022-12-21 00:00 -> 2022-12-22 00:00 LT
Site 1 - Taiyuan : 2022-12-22 00:00 -> 2022-12-23 00:00 LT
Site 2 - Luxi    : 2023-09-17 00:00 -> 2023-09-18 00:00 LT

Variables: WS, WD, T, P.
Statistics use [start, end), so each selection is exactly 24 h.
WRF plotting uses the native-resolution Code-1 cache when available.
Metrics use the matched OBS timestamps and require the SAME valid timestamps
across OBS + every available case in that station/variable.

USER-SELECTED SOUNDINGS
-----------------------
Site 1 - Taiyuan : 2022-12-22 08:00 LT
Site 2 - Kunming : 2023-09-17 08:00 LT
Site 2 - Mengzi  : 2023-09-17 08:00 LT

Only wind speed is shown/evaluated in the SCI-selected sounding product.
Height range: {SOUNDING_ZMIN_M:g}-{SOUNDING_ZMAX_M:g} m AGL.
Metrics require the SAME valid AGL levels across OBS + every available case.

WIND DIRECTION DISPLAY
----------------------
Original WD and all circular statistics remain in 0-360 degrees.
For plotting only, each selected surface station chooses an adaptive compass cut
from N/NE/E/SE/S/SW/W/NW to minimize artificial circular wrap jumps. OBS and all
cases share exactly the same cut in a panel.

SITE-1 INTERPRETATION
---------------------
WRF -> SRTM-WRF-DA is a combined terrain + DA configuration change, not a pure DA effect.

OUTPUT GROUPS
-------------
SCI_01 : selected surface time series (composite + station standalone + single subfigures)
SCI_02 : selected sounding WS profiles, 0-4000 m AGL (composite + standalone)
SCI_03 : selected surface error metrics (RMSE/MAE/MBE/r)
SCI_04 : selected sounding WS error metrics (RMSE/MAE/MBE/r)
SCI_05 : selected RMSE improvement summaries
SCI_00 : CSV metrics + selection manifest + policy note
"""
    (SCI_DIR / "SCI_00_selection_policy.txt").write_text(txt, encoding="utf-8")


# =============================================================================
# 10. MAIN
# =============================================================================
def main() -> None:
    ensure_dirs()

    print("\n=== SCI SELECT V5 USER-SELECTED FINAL ===")
    print(f"Reading saved Code-1 data only from: {CACHE_DIR}")

    # Prepare exact user-selected data. No automatic ranking/re-selection occurs.
    surface_sel: List[Dict[str, object]] = []
    for cfg in SURFACE_SELECTIONS:
        s = prepare_surface_selection(cfg)
        surface_sel.append(s)
        print(
            f"[SURFACE] {s['station_key']} | {s['start_local']} -> {s['end_local']} LT | "
            f"vars=WS,WD,T,P | WD cut={s['wd_cut']:.0f}° ({_compass_label(float(s['wd_cut']))})"
        )

    sounding_sel: List[Dict[str, object]] = []
    for cfg in SOUNDING_SELECTIONS:
        s = prepare_sounding_selection(cfg)
        sounding_sel.append(s)
        print(
            f"[SOUNDING] {s['station_key']} | {s['launch_local']} LT | "
            f"WS only | {SOUNDING_ZMIN_M:g}-{SOUNDING_ZMAX_M:g} m AGL"
        )

    # Figures: composite + standalone + subfigures.
    plot_surface_composite(surface_sel)
    plot_surface_station_standalones(surface_sel)
    plot_surface_single_subfigures(surface_sel)
    plot_sounding_composite(sounding_sel)
    plot_sounding_standalones(sounding_sel)

    # Error metrics on the exact selected time/variable/height supports.
    surface_metrics = build_surface_metrics(surface_sel)
    sounding_metrics = build_sounding_metrics(sounding_sel)
    all_metrics = pd.concat([surface_metrics, sounding_metrics], ignore_index=True, sort=False)

    surface_metrics.to_csv(
        SCI_DIR / "SCI_00_selected_surface_error_metrics_all_cases.csv",
        index=False, encoding="utf-8-sig"
    )
    sounding_metrics.to_csv(
        SCI_DIR / "SCI_00_selected_sounding_WS_error_metrics_all_cases.csv",
        index=False, encoding="utf-8-sig"
    )
    all_metrics.to_csv(
        SCI_DIR / "SCI_00_selected_error_metrics_all_cases.csv",
        index=False, encoding="utf-8-sig"
    )

    pair_imp = pair_improvement_from_metric_table(all_metrics)
    pair_imp.to_csv(
        SCI_DIR / "SCI_00_selected_pair_RMSE_improvement.csv",
        index=False, encoding="utf-8-sig"
    )

    plot_surface_metric_figures(surface_metrics)
    plot_sounding_metric_figure(sounding_metrics)
    plot_pair_improvements(pair_imp)

    write_selection_manifest(surface_sel, sounding_sel)
    write_policy_note()

    print("\n=== FINISHED ===")
    print(f"SCI output: {SCI_DIR}")
    print("Sounding SCI products: WS only, 0-4000 m AGL.")
    print("Surface SCI products: WS + WD + T + P for the exact three red-box 24-h windows.")
    print("Surface plots use native-resolution WRF cache when available; metrics use matched OBS timestamps only.")
    print(f"WD display only: {WD_PLOT_VECTOR_AVG_MIN}-min vector mean of native U/V, then reconstruct WD.")
    print("All case metrics use exactly the same common OBS timestamps/heights within each selected station-variable.")


if __name__ == "__main__":
    main()
