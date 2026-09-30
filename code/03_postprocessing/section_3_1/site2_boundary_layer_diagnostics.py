#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper 1 - Section 3.1 auxiliary boundary-layer diagnostics (Site 2 only)
=======================================================================

Updated from:
    site2_aux_3_1_pblh_stability_from_wrfout.py

Purpose
-------
Extract physical diagnostics DIRECTLY from the four Site-2 wrfout_d04 experiments
and supplement the existing Section 3.1 diurnal WS/WD and hourly-error analysis.

FINAL SCI MECHANISM FIGURE (2 x 2):
    (a) HFX                : surface thermal forcing
    (b) PBLH               : boundary-layer depth
    (c) bulk Ri (40-200 m) : stability regime across the LiDAR layer
    (d) 40-200 m shear     : mechanical vertical coupling

Each of these four panels is also saved separately for flexible manuscript layout.
UST and the old 2 m-to-first-level Ri are retained only as diagnostic/audit variables
and are not used in the recommended SCI mechanism figure.

Time handling
-------------
WRF "Times" are interpreted as UTC.
ALL figures and analysis-day filtering are LOCAL TIME (UTC+8):
    local time = WRF UTC + 8 h

No time interpolation is performed.
The four archived wrfout collections have different output cadences. Native
time-series plots show ACTUAL archived samples. Quantitative DA/terrain differences
are calculated ONLY at exact common timestamps.

Cases
-----
/data/home/maguolin/ask/nudging/mile/
    mile2_USGS_1km_without_nudging
    mile2_USGS_1km_with_nudging
    mile2_SRTM_200m_without_nudging_test1
    mile2_SRTM_200m_with_nudging

Site 2:
    23.869833 N, 103.230806 E

Analysis day:
    2023-09-17 local time (UTC+8)

Outputs
-------
site2_3_1_pblh_stability/
    site2_3_1_pblh_stability_timeseries.csv
    site2_3_1_pblh_stability_summary.csv
    site2_3_1_time_inventory.csv
    site2_3_1_exact_common_effects.csv
    site2_3_1_exact_common_effects_summary.csv

    site2_3_1_SCI_MECHANISM_4PANEL.png/.pdf
    site2_3_1_SINGLE_HFX.png/.pdf
    site2_3_1_SINGLE_PBLH.png/.pdf
    site2_3_1_SINGLE_Ri_40_200m.png/.pdf
    site2_3_1_SINGLE_shear_40_200m.png/.pdf
    site2_3_1_DIAGNOSTIC_UST.png/.pdf

Dependencies
------------
netCDF4, numpy, pandas, matplotlib
"""

from pathlib import Path
from datetime import datetime
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from netCDF4 import Dataset, chartostring

# =============================================================================
# 0. USER SETTINGS
# =============================================================================
ROOT = Path("/data/home/maguolin/ask/nudging/mile")

CASES = {
    "WRF": ROOT / "mile2_USGS_1km_without_nudging",
    "WRF-DA": ROOT / "mile2_USGS_1km_with_nudging",
    "SRTM-WRF": ROOT / "mile2_SRTM_200m_without_nudging_test1",
    "SRTM-WRF-DA": ROOT / "mile2_SRTM_200m_with_nudging",
}

DOMAIN = "d04"

SITE_LAT = 23.869833
SITE_LON = 103.230806

UTC_OFFSET_H = 8

LOCAL_START = pd.Timestamp("2023-09-17 00:00:00")
LOCAL_END   = pd.Timestamp("2023-09-18 00:00:00")  # exclusive

# Same Site-2 representative hour used in the current 3.1 / 3.3 workflow.
HIGHLIGHT_START = pd.Timestamp("2023-09-17 04:00:00")
HIGHLIGHT_END   = pd.Timestamp("2023-09-17 05:00:00")

# Common physical layer for Ri and shear.
Z_LOW_M = 40.0
Z_HIGH_M = 200.0

OUTDIR = Path.cwd() / "site2_3_1_pblh_stability"
PNG_DPI = 1200

# Ri plotting:
# - NEVER clip the Ri data.
# - Show the complete raw range in the figure.
# - If the raw range is very large because shear approaches zero, switch
#   automatically to a symmetrical-log y axis so that both the near-zero
#   transition and the large stable/unstable values remain visible.
RI_AUTO_SYMLOG_ABS_THRESHOLD = 8.0
RI_SYMLOG_LINTHRESH = 0.25

CASE_STYLE = {
    "WRF": dict(color="#0072B2", linestyle="-", linewidth=1.55, marker="o", markersize=2.8),
    "WRF-DA": dict(color="#E69F00", linestyle="-", linewidth=1.70, marker="s", markersize=2.8),
    "SRTM-WRF": dict(color="#009E73", linestyle="-", linewidth=1.70, marker="^", markersize=3.0),
    "SRTM-WRF-DA": dict(color="#CC79A7", linestyle="-", linewidth=1.85, marker="D", markersize=2.7),
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 12.5,
    "axes.labelsize": 13.5,
    "axes.titlesize": 14.0,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 10.0,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

G = 9.81
RD = 287.05
CP = 1004.0
P0 = 100000.0


# =============================================================================
# 1. WRF I/O HELPERS
# =============================================================================
def discover_wrfout_files(case_dir: Path):
    """Find wrfout_d04 files in case root, wrfout subdir, or recursively."""
    files = []
    files.extend([p for p in case_dir.glob(f"wrfout_{DOMAIN}_*") if p.is_file()])
    files.extend([p for p in (case_dir / "wrfout").glob(f"wrfout_{DOMAIN}_*") if p.is_file()])

    if not files:
        files = [p for p in case_dir.rglob(f"wrfout_{DOMAIN}_*") if p.is_file()]

    return sorted(set(files))


def decode_times(ds: Dataset):
    """Decode WRF Times. Returned datetimes are model UTC."""
    if "Times" not in ds.variables:
        raise KeyError("Times not found in wrfout")

    raw = ds.variables["Times"][:]

    try:
        strings = chartostring(raw)
    except Exception:
        strings = [b"".join(row).decode("ascii") for row in raw]

    out = []
    for s in strings:
        s = str(s).strip()
        out.append(datetime.strptime(s, "%Y-%m-%d_%H:%M:%S"))

    return out


def to_local(t_utc):
    """WRF UTC -> local time UTC+8."""
    return pd.Timestamp(t_utc) + pd.Timedelta(hours=UTC_OFFSET_H)


def nearest_ji(ds: Dataset):
    """Nearest horizontal WRF mass-grid cell to Site 2."""
    lat = np.asarray(ds.variables["XLAT"][0, :, :], dtype=float)
    lon = np.asarray(ds.variables["XLONG"][0, :, :], dtype=float)

    cost = (
        (lat - SITE_LAT) ** 2
        + ((lon - SITE_LON) * np.cos(np.deg2rad(SITE_LAT))) ** 2
    )
    j, i = np.unravel_index(np.nanargmin(cost), cost.shape)

    return int(j), int(i), float(lat[j, i]), float(lon[j, i])


def scalar_at(ds: Dataset, name: str, it: int, j: int, i: int):
    """Read a surface/scalar variable at one time and grid cell."""
    if name not in ds.variables:
        return np.nan

    v = ds.variables[name]

    try:
        if v.ndim == 3:
            return float(v[it, j, i])
        if v.ndim == 2:
            return float(v[j, i])
    except Exception:
        return np.nan

    return np.nan


# =============================================================================
# 2. VERTICAL DIAGNOSTICS
# =============================================================================
def mass_level_profiles(ds: Dataset, it: int, j: int, i: int):
    """
    Return z_AGL, U, V, theta_v on WRF mass levels.
    U/V are horizontally destaggered to the mass point.
    """
    needed = ["U", "V", "PH", "PHB", "HGT", "T", "QVAPOR"]
    missing = [x for x in needed if x not in ds.variables]
    if missing:
        raise KeyError(f"Missing variables for vertical diagnostics: {missing}")

    u = 0.5 * (
        np.asarray(ds.variables["U"][it, :, j, i], dtype=float)
        + np.asarray(ds.variables["U"][it, :, j, i + 1], dtype=float)
    )

    v = 0.5 * (
        np.asarray(ds.variables["V"][it, :, j, i], dtype=float)
        + np.asarray(ds.variables["V"][it, :, j + 1, i], dtype=float)
    )

    z_w = (
        np.asarray(ds.variables["PH"][it, :, j, i], dtype=float)
        + np.asarray(ds.variables["PHB"][it, :, j, i], dtype=float)
    ) / G

    z_mass_msl = 0.5 * (z_w[:-1] + z_w[1:])

    hgt_var = ds.variables["HGT"]
    if hgt_var.ndim == 3:
        hgt = float(hgt_var[it, j, i])
    else:
        hgt = float(hgt_var[j, i])

    z_agl = z_mass_msl - hgt

    theta = np.asarray(ds.variables["T"][it, :, j, i], dtype=float) + 300.0
    qv = np.asarray(ds.variables["QVAPOR"][it, :, j, i], dtype=float)
    theta_v = theta * (1.0 + 0.61 * qv)

    return z_agl, u, v, theta_v


def interp_profile(z, x, target_z):
    """Linear vertical interpolation with no extrapolation."""
    z = np.asarray(z, dtype=float)
    x = np.asarray(x, dtype=float)

    mask = np.isfinite(z) & np.isfinite(x)
    z = z[mask]
    x = x[mask]

    if len(z) < 2:
        return np.nan

    order = np.argsort(z)
    z = z[order]
    x = x[order]

    if target_z < z[0] or target_z > z[-1]:
        return np.nan

    return float(np.interp(target_z, z, x))


def bulk_shear_and_ri_40_200(ds: Dataset, it: int, j: int, i: int):
    """
    Vector bulk shear and bulk Richardson number between 40 and 200 m AGL.

    shear = sqrt[(U2-U1)^2 + (V2-V1)^2] / dz

    Ri_b = (g/theta_v_mean) * (theta_v2-theta_v1) * dz
           ------------------------------------------------
                     (U2-U1)^2 + (V2-V1)^2
    """
    z, u, v, theta_v = mass_level_profiles(ds, it, j, i)

    u1 = interp_profile(z, u, Z_LOW_M)
    v1 = interp_profile(z, v, Z_LOW_M)
    th1 = interp_profile(z, theta_v, Z_LOW_M)

    u2 = interp_profile(z, u, Z_HIGH_M)
    v2 = interp_profile(z, v, Z_HIGH_M)
    th2 = interp_profile(z, theta_v, Z_HIGH_M)

    vals = [u1, v1, th1, u2, v2, th2]
    if not np.all(np.isfinite(vals)):
        return np.nan, np.nan

    dz = Z_HIGH_M - Z_LOW_M
    du = u2 - u1
    dv = v2 - v1
    dtheta = th2 - th1

    delta_v2 = du * du + dv * dv
    shear = np.sqrt(delta_v2) / dz

    theta_ref = 0.5 * (th1 + th2)

    if delta_v2 <= 1.0e-8 or theta_ref <= 0.0:
        ri = np.nan
    else:
        ri = (G / theta_ref) * dtheta * dz / delta_v2

    return float(shear), float(ri) if np.isfinite(ri) else np.nan


def first_mass_level_wind(ds: Dataset, it: int, j: int, i: int):
    """First model mass-level U/V."""
    u = 0.5 * (
        float(ds.variables["U"][it, 0, j, i])
        + float(ds.variables["U"][it, 0, j, i + 1])
    )
    v = 0.5 * (
        float(ds.variables["V"][it, 0, j, i])
        + float(ds.variables["V"][it, 0, j + 1, i])
    )
    return u, v


def first_mass_level_height_agl(ds: Dataset, it: int, j: int, i: int):
    """First WRF mass-level height AGL."""
    ph = ds.variables["PH"]
    phb = ds.variables["PHB"]

    z0 = (float(ph[it, 0, j, i]) + float(phb[it, 0, j, i])) / G
    z1 = (float(ph[it, 1, j, i]) + float(phb[it, 1, j, i])) / G
    z_mass = 0.5 * (z0 + z1)

    hgt_var = ds.variables["HGT"]
    if hgt_var.ndim == 3:
        hgt = float(hgt_var[it, j, i])
    else:
        hgt = float(hgt_var[j, i])

    return z_mass - hgt


def low_level_bulk_ri_2m_first(ds: Dataset, it: int, j: int, i: int):
    """
    Original 2 m-to-first-model-level bulk Ri retained only as an audit variable.
    It is not used in the main figure.
    """
    needed = [
        "T2", "PSFC", "Q2", "T", "QVAPOR",
        "PH", "PHB", "U", "V", "HGT"
    ]
    missing = [x for x in needed if x not in ds.variables]
    if missing:
        return np.nan

    t2 = float(ds.variables["T2"][it, j, i])
    psfc = float(ds.variables["PSFC"][it, j, i])
    q2 = float(ds.variables["Q2"][it, j, i])

    theta2 = t2 * (P0 / psfc) ** (RD / CP)
    theta_v2 = theta2 * (1.0 + 0.61 * q2)

    theta1 = float(ds.variables["T"][it, 0, j, i]) + 300.0
    q1 = float(ds.variables["QVAPOR"][it, 0, j, i])
    theta_v1 = theta1 * (1.0 + 0.61 * q1)

    z1 = first_mass_level_height_agl(ds, it, j, i)
    u1, v1 = first_mass_level_wind(ds, it, j, i)

    dz = max(z1 - 2.0, 0.5)
    wind2 = u1 * u1 + v1 * v1

    if wind2 <= 1.0e-8:
        return np.nan

    theta_ref = 0.5 * (theta_v1 + theta_v2)

    return (G / theta_ref) * (theta_v1 - theta_v2) * dz / wind2


# =============================================================================
# 3. EXTRACT ONE CASE
# =============================================================================
def extract_case(case: str, files):
    rows = []

    j = i = None
    grid_lat = grid_lon = np.nan
    seen = set()

    for fn in files:
        try:
            with Dataset(fn) as ds:

                if j is None:
                    j, i, grid_lat, grid_lon = nearest_ji(ds)
                    print(
                        f"[{case}] nearest d04 cell: "
                        f"j={j}, i={i}, lat={grid_lat:.6f}, lon={grid_lon:.6f}"
                    )

                if "PBLH" not in ds.variables:
                    raise KeyError(f"PBLH not found in {fn}")

                times_utc = decode_times(ds)

                for it, t_utc in enumerate(times_utc):
                    t_utc = pd.Timestamp(t_utc)
                    t_local = to_local(t_utc)

                    if not (LOCAL_START <= t_local < LOCAL_END):
                        continue

                    if t_local in seen:
                        continue
                    seen.add(t_local)

                    pblh = scalar_at(ds, "PBLH", it, j, i)
                    hfx = scalar_at(ds, "HFX", it, j, i)
                    ust = scalar_at(ds, "UST", it, j, i)

                    shear_40_200, ri_40_200 = bulk_shear_and_ri_40_200(
                        ds, it, j, i
                    )

                    ri_surface_audit = low_level_bulk_ri_2m_first(
                        ds, it, j, i
                    )

                    rows.append({
                        "case": case,
                        "time_utc": t_utc,
                        "time_local_utc8": t_local,

                        "pblh_m": pblh,
                        "hfx_Wm2": hfx,
                        "Ri_bulk_40_200m": ri_40_200,

                        "ust_ms": ust,
                        "shear_40_200_s-1": shear_40_200,

                        # Retained for checking only.
                        "Ri_bulk_2m_firstlevel_audit": ri_surface_audit,

                        "grid_j": j,
                        "grid_i": i,
                        "grid_lat": grid_lat,
                        "grid_lon": grid_lon,
                        "source_file": str(fn),
                    })

        except OSError as e:
            warnings.warn(f"Skip unreadable file {fn}: {e}")

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError(
            f"No records extracted for {case} within "
            f"{LOCAL_START} to {LOCAL_END} local time"
        )

    return (
        df.sort_values("time_local_utc8")
          .drop_duplicates(["case", "time_local_utc8"])
          .reset_index(drop=True)
    )


# =============================================================================
# 4. EXACT-COMMON-TIME DA / TERRAIN EFFECTS
# =============================================================================
PAIR_DEFS = [
    ("DA", "WRF-DA - WRF", "WRF-DA", "WRF"),
    ("DA", "SRTM-WRF-DA - SRTM-WRF", "SRTM-WRF-DA", "SRTM-WRF"),

    ("Terrain", "SRTM-WRF - WRF", "SRTM-WRF", "WRF"),
    ("Terrain", "SRTM-WRF-DA - WRF-DA", "SRTM-WRF-DA", "WRF-DA"),
]

EFFECT_VARS = [
    "pblh_m",
    "hfx_Wm2",
    "Ri_bulk_40_200m",
    "ust_ms",
    "shear_40_200_s-1",
]


def exact_common_effects(all_df):
    """
    Compute paired DA and terrain/grid effects ONLY at exact common timestamps.
    """
    by_case = {
        case: (
            all_df[all_df["case"] == case]
            .set_index("time_local_utc8")
            .sort_index()
        )
        for case in CASES
    }

    rows = []

    for effect_type, label, high_case, reference_case in PAIR_DEFS:
        a = by_case[high_case]
        b = by_case[reference_case]

        common = a.index.intersection(b.index)

        print(
            f"[COMMON] {label}: "
            f"{len(common)} exact paired timestamps"
        )

        for t in common:
            row = {
                "effect_type": effect_type,
                "effect_label": label,
                "high_case": high_case,
                "reference_case": reference_case,
                "time_local_utc8": t,
                "time_utc": t - pd.Timedelta(hours=UTC_OFFSET_H),
            }

            for var in EFFECT_VARS:
                x1 = a.loc[t, var]
                x0 = b.loc[t, var]

                if isinstance(x1, pd.Series):
                    x1 = x1.iloc[0]
                if isinstance(x0, pd.Series):
                    x0 = x0.iloc[0]

                row[f"delta_{var}"] = (
                    float(x1) - float(x0)
                    if np.isfinite(x1) and np.isfinite(x0)
                    else np.nan
                )

            rows.append(row)

    return pd.DataFrame(rows)


def summarize_effects(effects):
    rows = []

    for (etype, label), d in effects.groupby(
        ["effect_type", "effect_label"], sort=False
    ):
        row = {
            "effect_type": etype,
            "effect_label": label,
            "n_exact_common_times": d["time_local_utc8"].nunique(),
        }

        for var in EFFECT_VARS:
            col = f"delta_{var}"
            vals = pd.to_numeric(d[col], errors="coerce")

            row[f"{col}_mean"] = vals.mean()
            row[f"{col}_median"] = vals.median()
            row[f"{col}_min"] = vals.min()
            row[f"{col}_max"] = vals.max()

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# 5. SUMMARIES
# =============================================================================
def build_time_inventory(all_df):
    rows = []

    for case in CASES:
        d = (
            all_df[all_df["case"] == case]
            .sort_values("time_local_utc8")
            .drop_duplicates("time_local_utc8")
        )

        tt = d["time_local_utc8"]

        if len(tt) >= 2:
            dt_min = (
                tt.diff()
                .dropna()
                .dt.total_seconds()
                .div(60.0)
            )
            median_dt = float(dt_min.median())
            min_dt = float(dt_min.min())
            max_dt = float(dt_min.max())
        else:
            median_dt = np.nan
            min_dt = np.nan
            max_dt = np.nan

        rows.append({
            "case": case,
            "n_native_times": len(d),
            "first_local_time": tt.min(),
            "last_local_time": tt.max(),
            "median_interval_min": median_dt,
            "min_interval_min": min_dt,
            "max_interval_min": max_dt,
        })

    return pd.DataFrame(rows)


def build_native_summary(all_df):
    return (
        all_df.groupby("case", sort=False)
        .agg(
            n_native=("time_local_utc8", "nunique"),

            pblh_mean_m=("pblh_m", "mean"),
            pblh_min_m=("pblh_m", "min"),
            pblh_max_m=("pblh_m", "max"),

            hfx_mean_Wm2=("hfx_Wm2", "mean"),
            hfx_min_Wm2=("hfx_Wm2", "min"),
            hfx_max_Wm2=("hfx_Wm2", "max"),

            Ri40_200_mean=("Ri_bulk_40_200m", "mean"),
            Ri40_200_min=("Ri_bulk_40_200m", "min"),
            Ri40_200_max=("Ri_bulk_40_200m", "max"),

            ust_mean_ms=("ust_ms", "mean"),
            ust_min_ms=("ust_ms", "min"),
            ust_max_ms=("ust_ms", "max"),

            shear40_200_mean_s1=("shear_40_200_s-1", "mean"),
            shear40_200_min_s1=("shear_40_200_s-1", "min"),
            shear40_200_max_s1=("shear_40_200_s-1", "max"),
        )
        .reset_index()
    )


# =============================================================================
# 6. PLOTTING
# =============================================================================
def format_time_axis(ax):
    ax.set_xlim(LOCAL_START, LOCAL_END)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(True, alpha=0.22, linewidth=0.7)
    ax.tick_params(direction="in", top=True, right=True)


def add_highlight(ax):
    ax.axvspan(
        HIGHLIGHT_START,
        HIGHLIGHT_END,
        color="0.88",
        alpha=0.62,
        zorder=0,
    )


def plot_case_series(ax, all_df, var, ylabel, title, ylim=None):
    """
    Plot actual native wrfout samples for the four cases.

    Important:
    - No time interpolation is performed.
    - Values are NOT numerically clipped before plotting.
    - If ylim is supplied, it only controls the visible axis range.
    """
    for case in CASES:
        d = (
            all_df[all_df["case"] == case]
            .sort_values("time_local_utc8")
        )

        y = pd.to_numeric(d[var], errors="coerce").to_numpy(dtype=float)

        ax.plot(
            d["time_local_utc8"],
            y,
            label=case,
            **CASE_STYLE[case],
        )

    add_highlight(ax)
    format_time_axis(ax)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_ylabel(ylabel)
    ax.set_title(title)


def _add_zero_line(ax):
    ax.axhline(0.0, color="0.35", linewidth=0.9, linestyle="--", zorder=1)


def _add_ri_reference(ax):
    _add_zero_line(ax)
    ax.axhline(0.25, color="0.50", linewidth=0.9, linestyle=":", zorder=1)


def _configure_ri_axis_full_range(ax, all_df):
    """
    Show the COMPLETE raw 40-200 m bulk-Ri range.

    Nothing is clipped.  For moderate ranges, use an ordinary linear y axis.
    If |Ri| becomes very large (typically because vector shear is very small),
    automatically use a symmetrical-log y scale.  This keeps:
        * all raw Ri values visible;
        * the sign change around Ri=0 visible;
        * the Ri=0.25 reference region readable.

    The CSV values are never modified.
    """
    vals = pd.to_numeric(
        all_df["Ri_bulk_40_200m"], errors="coerce"
    ).to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]

    if vals.size == 0:
        return "no_finite_Ri"

    vmin = float(np.nanmin(vals))
    vmax = float(np.nanmax(vals))
    max_abs = max(abs(vmin), abs(vmax))

    # Always include the two physically useful reference levels.
    vmin_for_axis = min(vmin, 0.0)
    vmax_for_axis = max(vmax, 0.25)

    if max_abs > RI_AUTO_SYMLOG_ABS_THRESHOLD:
        ax.set_yscale(
            "symlog",
            linthresh=RI_SYMLOG_LINTHRESH,
            linscale=1.0,
            base=10,
        )

        # Add modest multiplicative room at both ends without hiding any data.
        lower = vmin_for_axis
        upper = vmax_for_axis

        if lower < 0:
            lower *= 1.12
        else:
            lower = -0.05

        if upper > 0:
            upper *= 1.12
        else:
            upper = 0.30

        ax.set_ylim(lower, upper)
        return (
            f"symlog(full raw range: {vmin:.4g} to {vmax:.4g}; "
            f"linthresh={RI_SYMLOG_LINTHRESH})"
        )

    # Moderate range: ordinary linear axis with small padding.
    span = max(vmax_for_axis - vmin_for_axis, 0.5)
    pad = 0.06 * span
    ax.set_ylim(vmin_for_axis - pad, vmax_for_axis + pad)

    return f"linear(full raw range: {vmin:.4g} to {vmax:.4g})"


def make_sci_mechanism_figure(all_df):
    """
    Recommended Section 3.1 mechanism figure to be used together with the two
    existing figures from paper1_3_1_diurnal_variability_STANDALONE_WITH_DA_IMPROVEMENT.

    Logical chain:
        HFX -> PBLH -> stability regime / mechanical shear -> WS/WD errors & DA skill
    """
    fig, axes = plt.subplots(
        2, 2,
        figsize=(12.0, 7.8),
        sharex=True,
        constrained_layout=True,
    )

    ax_hfx, ax_pblh = axes[0, 0], axes[0, 1]
    ax_ri, ax_shear = axes[1, 0], axes[1, 1]

    # (a) Thermal forcing
    plot_case_series(
        ax_hfx, all_df,
        "hfx_Wm2",
        r"HFX (W m$^{-2}$)",
        "(a) Surface sensible heat flux",
    )
    _add_zero_line(ax_hfx)

    # (b) Boundary-layer depth
    plot_case_series(
        ax_pblh, all_df,
        "pblh_m",
        "PBLH (m)",
        "(b) Planetary boundary-layer height",
    )

    # (c) Stability regime in the same physical LiDAR layer for all cases
    plot_case_series(
        ax_ri, all_df,
        "Ri_bulk_40_200m",
        r"Bulk $Ri$ (40-200 m)",
        "(c) Stability across the LiDAR layer",
    )
    _add_ri_reference(ax_ri)
    ri_axis_mode_main = _configure_ri_axis_full_range(ax_ri, all_df)

    # (d) Mechanical coupling / vertical shear
    plot_case_series(
        ax_shear, all_df,
        "shear_40_200_s-1",
        r"40-200 m bulk shear (s$^{-1}$)",
        "(d) Mechanical shear across the LiDAR layer",
    )

    for ax in axes[1, :]:
        ax.set_xlabel("Local time (UTC+8), 17 Sep 2023")

    # One common legend; do not repeat it in every panel.
    handles, labels = ax_hfx.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.025),
    )

    fig.savefig(
        OUTDIR / "site2_3_1_SCI_MECHANISM_4PANEL.png",
        dpi=PNG_DPI,
        bbox_inches="tight",
    )
    fig.savefig(
        OUTDIR / "site2_3_1_SCI_MECHANISM_4PANEL.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"[Ri axis] 4-panel mechanism figure: {ri_axis_mode_main}")


def make_single_panel(
    all_df,
    var,
    ylabel,
    title,
    stem,
    ylim=None,
    zero_line=False,
    ri_reference=False,
):
    """Save a single SCI-ready panel (PNG + PDF)."""
    fig, ax = plt.subplots(
        1, 1,
        figsize=(9.4, 4.4),
        constrained_layout=True,
    )

    plot_case_series(
        ax,
        all_df,
        var,
        ylabel,
        title,
        ylim=ylim,
    )

    if ri_reference:
        _add_ri_reference(ax)
    elif zero_line:
        _add_zero_line(ax)

    ax.legend(
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
    )
    ax.set_xlabel("Local time (UTC+8), 17 Sep 2023")

    fig.savefig(
        OUTDIR / f"{stem}.png",
        dpi=PNG_DPI,
        bbox_inches="tight",
    )
    fig.savefig(
        OUTDIR / f"{stem}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def make_single_ri_full_range(all_df):
    """
    Standalone Ri figure that shows EVERY raw Ri value.

    This replaces the old fixed [-1, 2] display.  If the actual Ri range is
    extreme, the y axis automatically switches to symlog rather than hiding
    points outside the frame.
    """
    fig, ax = plt.subplots(
        1, 1,
        figsize=(9.4, 4.8),
        constrained_layout=True,
    )

    plot_case_series(
        ax,
        all_df,
        "Ri_bulk_40_200m",
        r"Bulk $Ri$ (40-200 m)",
        "Stability across the LiDAR layer",
    )

    _add_ri_reference(ax)
    axis_mode = _configure_ri_axis_full_range(ax, all_df)

    ax.legend(
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
    )
    ax.set_xlabel("Local time (UTC+8), 17 Sep 2023")

    fig.savefig(
        OUTDIR / "site2_3_1_SINGLE_Ri_40_200m_FULL_RANGE.png",
        dpi=PNG_DPI,
        bbox_inches="tight",
    )
    fig.savefig(
        OUTDIR / "site2_3_1_SINGLE_Ri_40_200m_FULL_RANGE.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"[Ri axis] standalone figure: {axis_mode}")


def make_single_panel_outputs(all_df):
    """Save the four mechanism panels separately, plus UST as diagnostic only."""
    make_single_panel(
        all_df,
        "hfx_Wm2",
        r"HFX (W m$^{-2}$)",
        "Surface sensible heat flux",
        "site2_3_1_SINGLE_HFX",
        zero_line=True,
    )

    make_single_panel(
        all_df,
        "pblh_m",
        "PBLH (m)",
        "Planetary boundary-layer height",
        "site2_3_1_SINGLE_PBLH",
    )

    # Ri gets its own dedicated full-range figure below.  It is not sent
    # through make_single_panel(), because that generic function does not know
    # whether a linear or symlog axis is needed.
    make_single_ri_full_range(all_df)

    make_single_panel(
        all_df,
        "shear_40_200_s-1",
        r"40-200 m bulk shear (s$^{-1}$)",
        "Mechanical shear across the LiDAR layer",
        "site2_3_1_SINGLE_shear_40_200m",
    )

    # Kept only for mechanism checking / Supplementary use, not recommended as
    # part of the main Section 3.1 mechanism figure.
    make_single_panel(
        all_df,
        "ust_ms",
        r"$u_*$ (m s$^{-1}$)",
        "Friction velocity",
        "site2_3_1_DIAGNOSTIC_UST",
    )


# =============================================================================
# 7. MAIN
# =============================================================================
def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    case_files = {
        case: discover_wrfout_files(path)
        for case, path in CASES.items()
    }

    for case, files in case_files.items():
        if not files:
            raise FileNotFoundError(
                f"No wrfout_{DOMAIN}_* found for {case}: {CASES[case]}"
            )
        print(f"[{case}] {len(files)} wrfout files discovered")

    all_df = pd.concat(
        [
            extract_case(case, case_files[case])
            for case in CASES
        ],
        ignore_index=True,
    )

    # Preserve the old filename, but add the new diagnostics as columns.
    all_df.to_csv(
        OUTDIR / "site2_3_1_pblh_stability_timeseries.csv",
        index=False,
    )

    inventory = build_time_inventory(all_df)
    inventory.to_csv(
        OUTDIR / "site2_3_1_time_inventory.csv",
        index=False,
    )

    summary = build_native_summary(all_df)
    summary.to_csv(
        OUTDIR / "site2_3_1_pblh_stability_summary.csv",
        index=False,
    )

    # Critical: direct effects are calculated only at exact paired timestamps.
    effects = exact_common_effects(all_df)
    effects.to_csv(
        OUTDIR / "site2_3_1_exact_common_effects.csv",
        index=False,
    )

    effects_summary = summarize_effects(effects)
    effects_summary.to_csv(
        OUTDIR / "site2_3_1_exact_common_effects_summary.csv",
        index=False,
    )

    # Final Section 3.1 mechanism figure + standalone panels.
    make_sci_mechanism_figure(all_df)
    make_single_panel_outputs(all_df)

    print("\n" + "=" * 88)
    print("TIME CHECK")
    print("=" * 88)
    print("WRF Times are interpreted as UTC.")
    print("All plotted/filtering times are UTC+8.")
    print(
        "Example: 2023-09-16 20:00 UTC -> "
        "2023-09-17 04:00 local time."
    )

    print("\n" + "=" * 88)
    print("NATIVE WRFOUT TIME INVENTORY")
    print("=" * 88)
    print(inventory.to_string(index=False))

    print("\n" + "=" * 88)
    print("NATIVE-SAMPLE SUMMARY")
    print("=" * 88)
    print(summary.to_string(index=False))

    print("\n" + "=" * 88)
    print("EXACT-COMMON-TIME DA / TERRAIN EFFECT SUMMARY")
    print("=" * 88)
    print(effects_summary.to_string(index=False))

    print("\nSaved to:")
    print(OUTDIR)

    print("\nRecommended Section 3.1 SCI mechanism figure:")
    print("  site2_3_1_SCI_MECHANISM_4PANEL.png/.pdf")

    print("Standalone mechanism panels:")
    print("  site2_3_1_SINGLE_HFX.png/.pdf")
    print("  site2_3_1_SINGLE_PBLH.png/.pdf")
    print("  site2_3_1_SINGLE_Ri_40_200m_FULL_RANGE.png/.pdf")
    print("  site2_3_1_SINGLE_shear_40_200m.png/.pdf")

    print("Diagnostic only (not recommended for the main 3.1 figure):")
    print("  site2_3_1_DIAGNOSTIC_UST.png/.pdf")

    print("\nMechanism logic used with the two existing 3.1 figures:")
    print("  HFX -> PBLH -> stability/shear regime -> WS/WD behavior -> hourly DA skill")
    print(
        "  Quantitative DA/grid statements should use "
        "site2_3_1_exact_common_effects*.csv because native wrfout cadences differ."
    )
    print(
        "  The old 2 m-to-first-model-level Ri remains in CSV only as an audit variable."
    )


if __name__ == "__main__":
    main()
