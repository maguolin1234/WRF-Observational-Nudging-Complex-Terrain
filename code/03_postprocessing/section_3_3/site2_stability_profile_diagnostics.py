#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper 1 - auxiliary diagnostic for Section 3.3 (Site 2 only)
============================================================
FIXED VERSION: robust handling of sparse wrfout output times.

Purpose
-------
Extract a vertical atmospheric-stability diagnostic directly from Site-2 WRF
wrfout_d04 files for the four experiments, to accompany the existing Section 3.3
vertical WS/WD profile figure.

The current Section 3.3 representative profile window is:
    2023-09-17 04:00-05:00 LT (UTC+8)
  = 2023-09-16 20:00-21:00 UTC.

Important timing issue
----------------------
The four archived wrfout collections do NOT necessarily have the same output cadence.
In particular, some cases may not contain a wrfout frame inside 04:00-05:00 LT even
though the post-processed high-frequency profile data used by the main Section 3.3
figure exist for that hour.

Therefore this script:
  1) decodes the actual WRF "Times" variable from every wrfout file;
  2) converts it from model UTC to LT (UTC+8);
  3) finds exact timestamps available in ALL FOUR cases;
  4) uses common times inside 04:00-05:00 LT if they exist;
  5) otherwise selects the nearest exact common WRFout timestamp to the target
     midpoint (04:30 LT), within MAX_COMMON_OFFSET_MIN.

For the current Site-2 archive this is expected to select 05:00 LT
(2023-09-16 21:00 UTC), because WRF-DA and SRTM-WRF do not archive a 20:00 UTC frame.

This is scientifically preferable to linearly interpolating a 3-hourly vertical
thermodynamic profile to 20:00 UTC.

Diagnostic
----------
Gradient Richardson number:
    Ri_g = (g / theta_v) * (d theta_v / dz) /
           [ (du/dz)^2 + (dv/dz)^2 ]

where:
    theta_v = theta * (1 + 0.61 qv)
    theta = WRF T + 300 K

WRF U/V are destaggered to mass points. Geopotential height is derived from PH+PHB
and converted to AGL using HGT.

Outputs
-------
site2_3_3_stability_profile/
  site2_3_3_stability_profile_all_samples.csv
  site2_3_3_stability_profile_mean.csv
  site2_3_3_stability_layer_summary_0_300m.csv
  site2_3_3_time_inventory.csv
  site2_3_3_selected_common_times.csv
  site2_3_3_Rig_thetaV_profiles.png
  site2_3_3_Rig_thetaV_profiles.pdf

Dependencies: netCDF4, numpy, pandas, matplotlib
"""

from pathlib import Path
from datetime import datetime
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from netCDF4 import Dataset, chartostring

# -----------------------------------------------------------------------------
# USER SETTINGS
# -----------------------------------------------------------------------------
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

# WRF timestamps in these experiments are model UTC.
# Plot/reporting time is local China time (UTC+8).
UTC_OFFSET_H = 8

# Main Section 3.3 selected profile window (LOCAL time).
TARGET_LOCAL_START = pd.Timestamp("2023-09-17 04:00:00")
TARGET_LOCAL_END   = pd.Timestamp("2023-09-17 05:00:00")  # main-profile window end
TARGET_LOCAL_MID   = TARGET_LOCAL_START + (TARGET_LOCAL_END - TARGET_LOCAL_START) / 2

# If no exact common wrfout time exists inside the target hour, use the nearest
# exact common time to 04:30 LT, but never farther away than this.
MAX_COMMON_OFFSET_MIN = 90.0

MAX_HEIGHT_M = 1000.0
OUTDIR = Path.cwd() / "site2_3_3_stability_profile"
PNG_DPI = 1200

CASE_STYLE = {
    "WRF": dict(color="#0072B2", linestyle="-", linewidth=1.75),
    "WRF-DA": dict(color="#E69F00", linestyle="-", linewidth=1.90),
    "SRTM-WRF": dict(color="#009E73", linestyle="-", linewidth=1.90),
    "SRTM-WRF-DA": dict(color="#CC79A7", linestyle="-", linewidth=2.05),
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 12.5,
    "axes.labelsize": 13.5,
    "axes.titlesize": 14.0,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 10.5,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

G = 9.81


def discover_wrfout_files(case_dir: Path):
    """Find domain-4 wrfout files in case root / wrfout subdir / recursively."""
    files = []
    files.extend([p for p in case_dir.glob(f"wrfout_{DOMAIN}_*") if p.is_file()])
    files.extend([p for p in (case_dir / "wrfout").glob(f"wrfout_{DOMAIN}_*") if p.is_file()])
    if not files:
        files = [p for p in case_dir.rglob(f"wrfout_{DOMAIN}_*") if p.is_file()]
    return sorted(set(files))


def decode_times(ds: Dataset):
    """Decode WRF Times variable. Returned datetimes are model UTC."""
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
    return pd.Timestamp(t_utc) + pd.Timedelta(hours=UTC_OFFSET_H)


def nearest_ji(ds: Dataset):
    lat = np.asarray(ds.variables["XLAT"][0, :, :], dtype=float)
    lon = np.asarray(ds.variables["XLONG"][0, :, :], dtype=float)
    cost = (lat - SITE_LAT) ** 2 + ((lon - SITE_LON) * np.cos(np.deg2rad(SITE_LAT))) ** 2
    j, i = np.unravel_index(np.nanargmin(cost), cost.shape)
    return int(j), int(i), float(lat[j, i]), float(lon[j, i])


def build_time_inventory(case_files):
    """
    Read the actual Times variable from all files.

    Returns
    -------
    inventory : DataFrame
      One row per unique case/timestamp occurrence.
    case_times : dict[str, set[pd.Timestamp]]
      Exact LOCAL timestamps available per case.
    """
    rows = []
    case_times = {}

    for case, files in case_files.items():
        times = set()
        for fn in files:
            try:
                with Dataset(fn) as ds:
                    for it, t_utc in enumerate(decode_times(ds)):
                        t_utc = pd.Timestamp(t_utc)
                        t_local = to_local(t_utc)
                        times.add(t_local)
                        rows.append({
                            "case": case,
                            "time_index_in_file": int(it),
                            "time_utc": t_utc,
                            "time_local_utc8": t_local,
                            "source_file": str(fn),
                        })
            except OSError as e:
                warnings.warn(f"Skip unreadable file {fn}: {e}")

        case_times[case] = times
        if times:
            print(
                f"[{case}] actual decoded local-time coverage: "
                f"{min(times)} -- {max(times)}; n_unique={len(times)}"
            )
        else:
            print(f"[{case}] WARNING: no decodable Times found.")

    inv = pd.DataFrame(rows)
    if not inv.empty:
        inv = (
            inv.sort_values(["case", "time_local_utc8", "source_file", "time_index_in_file"])
               .drop_duplicates(["case", "time_local_utc8"], keep="first")
               .reset_index(drop=True)
        )
    return inv, case_times


def choose_common_times(case_times):
    """
    Select exact LOCAL timestamps that are present in all four cases.

    Priority:
      A) exact common timestamps inside [04:00, 05:00) LT;
      B) if none, nearest exact common timestamp to 04:30 LT, within tolerance.
    """
    sets = [case_times[c] for c in CASES]
    if any(len(s) == 0 for s in sets):
        raise RuntimeError("At least one case has no decoded WRF times.")

    common = sorted(set.intersection(*sets))
    if not common:
        raise RuntimeError("No exact common wrfout timestamps exist across all four cases.")

    inside = [t for t in common if TARGET_LOCAL_START <= t < TARGET_LOCAL_END]
    if inside:
        mode = "exact_common_times_inside_target_window"
        selected = inside
    else:
        nearest = min(common, key=lambda t: abs((t - TARGET_LOCAL_MID).total_seconds()))
        offset_min = abs((nearest - TARGET_LOCAL_MID).total_seconds()) / 60.0
        if offset_min > MAX_COMMON_OFFSET_MIN:
            raise RuntimeError(
                "No common wrfout time exists inside the target hour, and the nearest "
                f"common time ({nearest}) is {offset_min:.1f} min from the target midpoint, "
                f"exceeding MAX_COMMON_OFFSET_MIN={MAX_COMMON_OFFSET_MIN:.1f}."
            )
        mode = "nearest_common_snapshot_to_target_midpoint"
        selected = [nearest]

    print("\nTime-selection audit")
    print("--------------------")
    print(f"Target profile window : {TARGET_LOCAL_START} -- {TARGET_LOCAL_END} LT (UTC+8)")
    print(f"Target midpoint       : {TARGET_LOCAL_MID} LT")
    print(f"Common wrfout times   : {len(common)}")
    print(f"Selection mode        : {mode}")
    for t in selected:
        print(
            f"Selected local time   : {t} LT | "
            f"UTC = {t - pd.Timedelta(hours=UTC_OFFSET_H)}"
        )

    return selected, mode, common


def read_profile(ds: Dataset, it: int, j: int, i: int):
    required = ["T", "QVAPOR", "U", "V", "PH", "PHB", "HGT"]
    missing = [v for v in required if v not in ds.variables]
    if missing:
        raise KeyError(f"Missing variables needed for Ri_g: {missing}")

    # WRF T is perturbation potential temperature (theta - 300 K).
    theta = np.asarray(ds.variables["T"][it, :, j, i], dtype=float) + 300.0
    qv = np.asarray(ds.variables["QVAPOR"][it, :, j, i], dtype=float)
    theta_v = theta * (1.0 + 0.61 * qv)

    # Destagger U/V to the mass point.
    # Horizontal rotation is unnecessary for shear magnitude because the map-rotation
    # angle is height independent at one horizontal grid cell.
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
    hgt = float(hgt_var[it, j, i]) if hgt_var.ndim == 3 else float(hgt_var[j, i])
    z = z_mass_msl - hgt

    # Irregular vertical coordinate: use z explicitly.
    dthv_dz = np.gradient(theta_v, z, edge_order=1)
    du_dz = np.gradient(u, z, edge_order=1)
    dv_dz = np.gradient(v, z, edge_order=1)
    shear2 = du_dz**2 + dv_dz**2

    # Avoid exploding Ri_g in effectively shear-free layers.
    rig = np.full_like(theta_v, np.nan, dtype=float)
    ok = (
        np.isfinite(theta_v)
        & np.isfinite(dthv_dz)
        & np.isfinite(shear2)
        & (theta_v > 0.0)
        & (shear2 > 1.0e-8)
    )
    rig[ok] = (G / theta_v[ok]) * dthv_dz[ok] / shear2[ok]

    return z, theta_v, u, v, dthv_dz, shear2, rig


def extract_case(case, files, selected_local_times, selection_mode):
    selected_set = set(pd.Timestamp(t) for t in selected_local_times)
    rows = []
    seen = set()
    j = i = None
    glat = glon = np.nan

    for fn in files:
        try:
            with Dataset(fn) as ds:
                if j is None:
                    j, i, glat, glon = nearest_ji(ds)
                    print(
                        f"[{case}] nearest d04 cell: j={j}, i={i}, "
                        f"lat={glat:.6f}, lon={glon:.6f}"
                    )

                for it, t_utc in enumerate(decode_times(ds)):
                    t_utc = pd.Timestamp(t_utc)
                    t_local = to_local(t_utc)

                    if t_local not in selected_set:
                        continue
                    if t_local in seen:
                        continue
                    seen.add(t_local)

                    z, thv, u, v, dthv_dz, shear2, rig = read_profile(ds, it, j, i)
                    mask = np.isfinite(z) & (z >= 0.0) & (z <= MAX_HEIGHT_M)

                    for k in np.where(mask)[0]:
                        rows.append({
                            "case": case,
                            "selection_mode": selection_mode,
                            "target_local_start": TARGET_LOCAL_START,
                            "target_local_end": TARGET_LOCAL_END,
                            "time_local_utc8": t_local,
                            "time_utc": t_utc,
                            "level": int(k),
                            "z_agl_m": float(z[k]),
                            "theta_v_K": float(thv[k]),
                            "u_grid_ms": float(u[k]),
                            "v_grid_ms": float(v[k]),
                            "dtheta_v_dz_Kpm": float(dthv_dz[k]),
                            "shear2_s-2": float(shear2[k]),
                            "Ri_g": float(rig[k]) if np.isfinite(rig[k]) else np.nan,
                            "grid_j": j,
                            "grid_i": i,
                            "grid_lat": glat,
                            "grid_lon": glon,
                            "source_file": str(fn),
                        })
        except OSError as e:
            warnings.warn(f"Skip unreadable file {fn}: {e}")

    df = pd.DataFrame(rows)
    if df.empty:
        available = []
        for fn in files:
            try:
                with Dataset(fn) as ds:
                    available.extend([to_local(t) for t in decode_times(ds)])
            except OSError:
                pass
        near = sorted(
            available,
            key=lambda t: abs((pd.Timestamp(t) - TARGET_LOCAL_MID).total_seconds())
        )[:8]
        raise RuntimeError(
            f"No selected profile data found for {case}.\n"
            f"Requested selected common time(s): {sorted(selected_set)}\n"
            f"Nearest decoded LOCAL times in this case: {near}"
        )

    missing = selected_set.difference(seen)
    if missing:
        raise RuntimeError(
            f"{case} is missing selected common time(s) unexpectedly: {sorted(missing)}"
        )

    return df


def mean_by_model_level(df):
    return (
        df.groupby(["case", "level"], sort=False)
        .agg(
            z_agl_m=("z_agl_m", "mean"),
            theta_v_K=("theta_v_K", "mean"),
            dtheta_v_dz_Kpm=("dtheta_v_dz_Kpm", "mean"),
            shear2_s_2=("shear2_s-2", "mean"),
            Ri_g=("Ri_g", "mean"),
            n_times=("time_local_utc8", "nunique"),
        )
        .reset_index()
    )


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    case_files = {c: discover_wrfout_files(p) for c, p in CASES.items()}
    for c, files in case_files.items():
        if not files:
            raise FileNotFoundError(f"No wrfout_{DOMAIN}_* found for {c}: {CASES[c]}")
        print(f"[{c}] {len(files)} wrfout files discovered")

    # -------------------------------------------------------------------------
    # 1) Audit actual timestamps BEFORE extracting profiles.
    # -------------------------------------------------------------------------
    inventory, case_times = build_time_inventory(case_files)
    inventory.to_csv(OUTDIR / "site2_3_3_time_inventory.csv", index=False)

    selected_times, selection_mode, common_times = choose_common_times(case_times)

    selected_table = pd.DataFrame({
        "selected_time_local_utc8": selected_times,
        "selected_time_utc": [
            pd.Timestamp(t) - pd.Timedelta(hours=UTC_OFFSET_H) for t in selected_times
        ],
        "selection_mode": selection_mode,
        "target_local_start": TARGET_LOCAL_START,
        "target_local_end": TARGET_LOCAL_END,
        "target_local_mid": TARGET_LOCAL_MID,
    })
    selected_table.to_csv(
        OUTDIR / "site2_3_3_selected_common_times.csv", index=False
    )

    # -------------------------------------------------------------------------
    # 2) Extract exactly the SAME selected timestamp(s) from all four cases.
    # -------------------------------------------------------------------------
    raw = pd.concat(
        [
            extract_case(c, case_files[c], selected_times, selection_mode)
            for c in CASES
        ],
        ignore_index=True,
    )
    raw.to_csv(
        OUTDIR / "site2_3_3_stability_profile_all_samples.csv", index=False
    )

    mean = mean_by_model_level(raw)
    mean.to_csv(
        OUTDIR / "site2_3_3_stability_profile_mean.csv", index=False
    )

    # -------------------------------------------------------------------------
    # 3) Plot
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(
        1, 2, figsize=(9.8, 6.4), sharey=True, constrained_layout=True
    )
    ax0, ax1 = axes

    for c in CASES:
        d = mean[mean["case"] == c].sort_values("z_agl_m")
        if d.empty:
            continue

        thv0 = d["theta_v_K"].iloc[0]
        ax0.plot(
            d["theta_v_K"] - thv0, d["z_agl_m"],
            label=c, **CASE_STYLE[c]
        )

        # Clip only for visualization. Raw Ri_g remains unmodified in CSV.
        rig_plot = d["Ri_g"].clip(-1.0, 2.0)
        ax1.plot(
            rig_plot, d["z_agl_m"],
            label=c, **CASE_STYLE[c]
        )

    ax0.axvline(0.0, color="0.4", linestyle="--", linewidth=0.9)
    ax1.axvline(0.0, color="0.4", linestyle="--", linewidth=0.9)
    ax1.axvline(0.25, color="0.45", linestyle=":", linewidth=1.0)

    ax0.set_xlabel(r"$\theta_v-\theta_{v,lowest}$ (K)")
    ax0.set_ylabel("Height AGL (m)")
    ax0.set_title("(a) Virtual potential-temperature stratification")

    ax1.set_xlabel(r"Gradient Richardson number, $Ri_g$")
    ax1.set_title("(b) Dynamic stability")
    ax1.text(
        0.25, 0.97, r"$Ri_g=0.25$",
        transform=ax1.get_xaxis_transform(),
        ha="left", va="top", fontsize=10
    )
    ax1.legend(frameon=False, loc="best")

    for ax in axes:
        ax.set_ylim(0, MAX_HEIGHT_M)
        ax.grid(True, alpha=0.22, linewidth=0.7)
        ax.tick_params(direction="in", top=True, right=True)

    if len(selected_times) == 1:
        tsel = pd.Timestamp(selected_times[0])
        title = (
            "Site 2 stability diagnostic at nearest common WRFout snapshot\n"
            f"{tsel:%H:%M} LT (UTC+8), {tsel:%d %b %Y}; "
            "target profile window 04:00-05:00 LT"
        )
    else:
        t0 = min(selected_times)
        t1 = max(selected_times)
        title = (
            "Site 2 stability diagnostic using common WRFout times\n"
            f"{t0:%H:%M}-{t1:%H:%M} LT (UTC+8), {t0:%d %b %Y}"
        )

    fig.suptitle(title, y=1.035, fontsize=13.6)

    fig.savefig(
        OUTDIR / "site2_3_3_Rig_thetaV_profiles.png",
        dpi=PNG_DPI, bbox_inches="tight"
    )
    fig.savefig(
        OUTDIR / "site2_3_3_Rig_thetaV_profiles.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 4) Compact 0-300 m summary for manuscript interpretation.
    # -------------------------------------------------------------------------
    layer = raw[(raw["z_agl_m"] >= 0) & (raw["z_agl_m"] <= 300)].copy()
    summary = (
        layer.groupby("case", sort=False)
        .agg(
            n_Ri_samples=("Ri_g", "count"),
            n_times=("time_local_utc8", "nunique"),
            Ri_g_median_0_300m=("Ri_g", "median"),
            Ri_g_mean_0_300m=("Ri_g", "mean"),
            frac_Rig_gt_0p25=(
                "Ri_g",
                lambda x: float(np.mean(np.asarray(x.dropna()) > 0.25))
                if x.notna().any() else np.nan
            ),
            mean_abs_shear_s_1=(
                "shear2_s-2",
                lambda x: float(np.sqrt(np.nanmean(x)))
            ),
        )
        .reset_index()
    )

    summary.insert(1, "selection_mode", selection_mode)
    summary.insert(2, "selected_time_local_utc8", str(selected_times[0]) if len(selected_times) == 1 else "multiple")
    summary.to_csv(
        OUTDIR / "site2_3_3_stability_layer_summary_0_300m.csv",
        index=False
    )

    print("\nSaved to:", OUTDIR)
    print("\nSelected common timestamp(s):")
    print(selected_table.to_string(index=False))
    print("\n0-300 m summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
