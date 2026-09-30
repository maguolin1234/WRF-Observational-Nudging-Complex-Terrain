#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare one-station input tables for WRF observational nudging.

The workflow combines LiDAR wind observations and 10-m temperature from an
Excel workbook with WRF tower/profile diagnostics (PR, QV, model-level height,
and terrain height). It writes the three CSV files consumed by the downstream
LITTLE_R conversion workflow.

Time convention
---------------
The first column in the WRF tower files is elapsed model time in hours from the
WRF start time specified below. WRF time is converted to the local observation
clock using the configured UTC offset. Output timestamps follow the LiDAR data.

Vertical convention
-------------------
Model-level heights and terrain height are interpreted as MSL elevations.
Interpolation is performed in AGL coordinates using z_agl = zz - hgt.
"""

import re
import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# 0) USER SETTINGS
# ============================================================
EXCEL_PATH = Path("/path/to/restricted/site2_lidar.xlsx")
EXCEL_SHEET = "弥勒20230917"

WRF_DIR = Path("/path/to/wrf_tower_output")
WRF_TAG = "t001.d04"

WRF_ZZ_DIR = Path("/path/to/wrf_height_extraction")
WRF_ZZ_FILE = WRF_ZZ_DIR / "z_lidar_zz.txt"
WRF_HGT_FILE = WRF_ZZ_DIR / "z_lidar_hgt.txt"  # Verify the filename for your WRF extraction.

OUT_DIR = Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Station elevation (m MSL). Output height remains AGL.
STATION_ALT_M = 1658.363

# Temperature lapse rate used to extrapolate from the 10-m temperature (degC m-1).
LAPSE_C_PER_M = -0.0065
T_REF_HEIGHT_M = 10.0  # Treat the Excel temperature as a 10-m observation.

# Missing-value flag.
MISSING = -888888.0

# Reference height retained in the start/end files (one row per time bin).
REF_HEIGHT_FOR_SE = 40.0

# Automatically infer how the Excel x/y wind components map to meteorological u/v.
AUTO_DETECT_XY_MAPPING = True

# WRF model start time (elapsed hour 0).
WRF_START_DATETIME = "2023-09-16 00:00:00"  # Match the WRF namelist start date/time.

# WRF-to-observation time offset (observations are UTC+8 in this case).
# Add the configured offset to WRF time to align with the observation clock.
WRF_TIME_OFFSET_AUTO = False
WRF_TIME_OFFSET_HOURS = 8.0  # UTC-to-local offset used for this case.

# Whether the WRF text files contain a non-numeric station-name header.
WRF_TEXT_HAS_HEADER = True


# ============================================================
# 1) Utility functions
# ============================================================
def wd_from_uv(u, v):
    """Return meteorological wind direction (from-direction) from eastward u and northward v."""
    return (270.0 - np.degrees(np.arctan2(v, u))) % 360.0


def circ_diff_deg(a, b):
    """Return the absolute circular angular difference in the range 0-180 degrees."""
    d = (a - b + 180.0) % 360.0 - 180.0
    return np.abs(d)


def std_pressure_hpa(z_m, p0=1013.25, T0=288.15, L=0.0065, g=9.80665, R=287.05):
    """Estimate pressure (hPa) from a standard atmosphere; used only as a fallback."""
    return p0 * (1 - L * z_m / T0) ** (g / (R * L))


def rh_from_qv_p_t(qv, p_pa, t_k):
    """
    用 qv(kg/kg, 近似当作混合比 r) + p(Pa) + T(K) 计算 RH(%)
      e = r*p/(0.622+r)
      es(T) Bolton：es(hPa)=6.112*exp(17.67*(T-273.15)/(T-29.65))
      RH = 100*e/es
    """
    r = qv
    e = (r * p_pa) / (0.622 + r)

    es_hpa = 6.112 * np.exp(17.67 * (t_k - 273.15) / (t_k - 29.65))
    es_pa = es_hpa * 100.0

    rh = 100.0 * e / es_pa
    rh = np.clip(rh, 0.0, 100.0)
    return rh


def find_header_row(raw_df):
    """Locate the row containing the required Chinese date/time headers."""
    for i in range(min(400, len(raw_df))):
        row = raw_df.iloc[i].astype(str).tolist()
        if any("年月日" in x for x in row) and any("时间戳" in x for x in row):
            return i
    raise ValueError("Could not find the expected date/time header row in the LiDAR Excel workbook.")


# ============================================================
# 2) Read LiDAR Excel data: multi-level wind and 10-m temperature
# ============================================================
def load_lidar_excel(excel_path: Path, sheet: str):
    raw = pd.read_excel(excel_path, sheet_name=sheet, header=None)
    hdr = find_header_row(raw)
    header = raw.iloc[hdr].tolist()

    def clean_col(x, j):
        if pd.isna(x):
            return f"__col{j}__"
        s = str(x).strip()
        if s == "" or s.lower() == "nan":
            return f"__col{j}__"
        return s

    cols = [clean_col(c, j) for j, c in enumerate(header)]
    df = raw.iloc[hdr + 1:].copy()
    df.columns = cols
    df = df.reset_index(drop=True)

    # Date and time columns.
    date_col = next(c for c in df.columns if "年月日" in str(c))
    time_col = next(c for c in df.columns if "时间戳" in str(c))

    date_series = pd.to_datetime(df[date_col], errors="coerce")

    def parse_time_to_td(v):
        if isinstance(v, (int, float)) and not pd.isna(v):
            return pd.to_timedelta(float(v), unit="D")
        t = pd.to_datetime(str(v), errors="coerce")
        if pd.isna(t):
            return pd.NaT
        return (
            pd.to_timedelta(t.hour, unit="h")
            + pd.to_timedelta(t.minute, unit="m")
            + pd.to_timedelta(t.second, unit="s")
        )

    time_td = df[time_col].apply(parse_time_to_td)
    df["datetime"] = date_series + time_td
    df = df.dropna(subset=["datetime"]).copy()

    # 10-m temperature column.
    temp_col = None
    for c in df.columns:
        if str(c).strip() == "温度":
            temp_col = c
            break
    if temp_col is None:
        raise ValueError("Could not find the 10-m temperature column in the LiDAR Excel workbook.")

    df["T10_C"] = pd.to_numeric(df[temp_col], errors="coerce")

    # Detect height-resolved wind-direction and x/y wind-component columns.
    pat_dir = re.compile(r"^\s*(\d+)\s*m.*水平风向")
    pat_mx = re.compile(r"^\s*(\d+)\s*m.*x方向风速")
    pat_my = re.compile(r"^\s*(\d+)\s*m.*y方向风速")

    dir_col, mx_col, my_col = {}, {}, {}
    for c in df.columns:
        s = str(c)
        m = pat_dir.search(s)
        if m:
            dir_col[int(m.group(1))] = c
        m = pat_mx.search(s)
        if m:
            mx_col[int(m.group(1))] = c
        m = pat_my.search(s)
        if m:
            my_col[int(m.group(1))] = c

    heights = sorted(set(dir_col) & set(mx_col) & set(my_col))
    if not heights:
        raise ValueError("Could not identify the height-resolved wind-direction and x/y wind-component columns.")

    # Determine the x/y-to-u/v mapping from the observed wind direction.
    map_mode = "B"
    if AUTO_DETECT_XY_MAPPING:
        h0 = heights[0]
        d_obs = pd.to_numeric(df[dir_col[h0]], errors="coerce").values
        mx = pd.to_numeric(df[mx_col[h0]], errors="coerce").values
        my = pd.to_numeric(df[my_col[h0]], errors="coerce").values

        n = min(2000, len(df))
        d_obs = d_obs[:n]
        mx = mx[:n]
        my = my[:n]

        dA = wd_from_uv(mx, my)
        dB = wd_from_uv(my, mx)

        errA = np.nanmedian(circ_diff_deg(dA, d_obs))
        errB = np.nanmedian(circ_diff_deg(dB, d_obs))
        map_mode = "A" if errA <= errB else "B"

    # Build a long-form table: one row per time-height sample.
    rec = []
    for h in heights:
        mx = pd.to_numeric(df[mx_col[h]], errors="coerce")
        my = pd.to_numeric(df[my_col[h]], errors="coerce")

        if map_mode == "A":
            u = mx  # east
            v = my  # north
        else:
            u = my
            v = mx

        rec.append(pd.DataFrame({
            "datetime": df["datetime"].values,
            "height": float(h),  # AGL (m)
            "wind_u": u.values,
            "wind_v": v.values,
            "T10_C": df["T10_C"].values,
        }))

    long_df = pd.concat(rec, ignore_index=True)
    return long_df, heights, map_mode


# ============================================================
# 3) Read WRF PR/QV profiles, construct AGL height, and interpolate to LiDAR levels
# ============================================================
def load_wrf_profiles(wrf_dir: Path, wrf_tag: str, zz_file: Path, hgt_file: Path):
    """
    返回 dict：
      datetime: (nt,) datetime（已加 offset，直接与 Excel 对齐）
      z_agl_2d: (nt,nlev) AGL 高度（zz-hgt），与 PR/QV 层数对齐
      p_pa:     (nt,nlev) 压强 Pa
      qv:       (nt,nlev) 水汽混合比 kg/kg
    """
    if not zz_file.exists():
        raise FileNotFoundError(f"File not found: {zz_file}")
    if not hgt_file.exists():
        raise FileNotFoundError(f"File not found: {hgt_file}")

    zz = np.loadtxt(zz_file)
    hgt = np.loadtxt(hgt_file)

    zz = np.asarray(zz, dtype=float)
    hgt = np.asarray(hgt, dtype=float)

    # Normalize terrain height to shape (nt, 1) or (1, 1).
    if hgt.ndim == 0:
        hgt2 = hgt.reshape(1, 1)
    elif hgt.ndim == 1:
        hgt2 = hgt.reshape(-1, 1)
    else:
        hgt2 = hgt
        if hgt2.shape[1] != 1:
            hgt2 = hgt2.reshape(-1, 1)

    # Normalize model-level height to shape (nt, nlev) or (1, nlev).
    if zz.ndim == 1:
        zz2 = zz.reshape(1, -1)
    else:
        zz2 = zz

    # Convert MSL model-level height to AGL.
    z_agl_2d = zz2 - hgt2

    pr_file = wrf_dir / f"{wrf_tag}.PR"
    qv_file = wrf_dir / f"{wrf_tag}.QV"
    if not pr_file.exists():
        raise FileNotFoundError(f"File not found: {pr_file}")
    if not qv_file.exists():
        raise FileNotFoundError(f"File not found: {qv_file}")

    skip = 1 if WRF_TEXT_HAS_HEADER else 0
    PR = np.loadtxt(pr_file, skiprows=skip)  # Skip the station-name header row.
    QV = np.loadtxt(qv_file, skiprows=skip)

    t_hr = PR[:, 0].astype(float)
    pr = PR[:, 1:].astype(float)
    qv = QV[:, 1:].astype(float)

    nt, nlev = pr.shape

    # Broadcast z_agl to (nt, nlev).
    if z_agl_2d.shape[0] == 1 and nt > 1:
        z_agl_2d = np.repeat(z_agl_2d, nt, axis=0)

    if z_agl_2d.shape[1] != nlev:
        raise ValueError(
            f"Vertical-level mismatch: z_agl has {z_agl_2d.shape[1]} levels but PR has {nlev}.\n"
            f"Verify that zz/hgt and PR/QV come from the same WRF vertical grid."
        )

    # Infer pressure units and convert hPa to Pa when needed.
    pr_med = np.nanmedian(pr)
    p_pa = pr * 100.0 if pr_med < 2000 else pr

    # Convert elapsed model hours to absolute WRF time.
    wrf0 = pd.to_datetime(WRF_START_DATETIME)
    dt_raw = wrf0 + pd.to_timedelta(t_hr, unit="h")

    # Convert WRF time to the LiDAR observation clock.
    if WRF_TIME_OFFSET_AUTO:
        # Use the configured offset; automatic inference is intentionally disabled.
        time_offset_hours = float(WRF_TIME_OFFSET_HOURS)
    else:
        time_offset_hours = float(WRF_TIME_OFFSET_HOURS)

    dt = pd.to_datetime(dt_raw) + pd.to_timedelta(time_offset_hours, unit="h")

    return {
        "datetime": pd.to_datetime(dt),
        "z_agl_2d": z_agl_2d,
        "p_pa": p_pa,
        "qv": qv,
    }


def wrf_to_10min_at_lidar_heights(wrf, lidar_bins, lidar_heights, T_by_bin_height_C):
    """
    对每个 10min bin：
      - 时间上平均 WRF 剖面
      - 将 z_agl / PR / QV 垂直插值到 lidar 高度层
      - 用 QV + P + T 计算 RH%
    返回：datetime_bin, height, pressure(hPa), humidity(%)
    """
    dt = pd.to_datetime(wrf["datetime"])
    z2d = np.asarray(wrf["z_agl_2d"], dtype=float)  # (nt,nlev)
    p_pa = np.asarray(wrf["p_pa"], dtype=float)     # (nt,nlev)
    qv = np.asarray(wrf["qv"], dtype=float)         # (nt,nlev)

    df_time = pd.DataFrame({"datetime": dt})
    df_time["bin"] = df_time["datetime"].dt.floor("10min")

    lidar_bins = pd.to_datetime(lidar_bins)
    lidar_bins_set = set(lidar_bins)

    mask = df_time["bin"].isin(lidar_bins_set)
    df_time = df_time[mask].copy()

    if df_time.empty:
        out = []
        for b in lidar_bins:
            for h in lidar_heights:
                out.append({"datetime_bin": b, "height": float(h),
                            "pressure": MISSING, "humidity": MISSING})
        return pd.DataFrame(out)

    df_time = df_time.reset_index(drop=False).rename(columns={"index": "orig_idx"})
    groups = df_time.groupby("bin")["orig_idx"].apply(list).to_dict()

    rows = []
    for b, idx_list in groups.items():
        # Average the WRF profile within each 10-min bin.
        z_mean = np.nanmean(z2d[idx_list, :], axis=0)
        p_mean = np.nanmean(p_pa[idx_list, :], axis=0)
        q_mean = np.nanmean(qv[idx_list, :], axis=0)

        # Sort by height before vertical interpolation.
        order = np.argsort(z_mean)
        z_sorted = z_mean[order]
        p_sorted = p_mean[order]
        q_sorted = q_mean[order]

        for h in lidar_heights:
            h = float(h)
            p_h = np.interp(h, z_sorted, p_sorted, left=np.nan, right=np.nan)  # Pa
            q_h = np.interp(h, z_sorted, q_sorted, left=np.nan, right=np.nan)  # kg/kg

            tC = T_by_bin_height_C.get((pd.to_datetime(b), h), np.nan)
            tK = tC + 273.15

            if np.isnan(p_h) or np.isnan(q_h) or np.isnan(tK):
                rows.append({"datetime_bin": pd.to_datetime(b), "height": h,
                             "pressure": MISSING, "humidity": MISSING})
            else:
                rh = rh_from_qv_p_t(q_h, p_h, tK)
                rows.append({"datetime_bin": pd.to_datetime(b), "height": h,
                             "pressure": float(p_h / 100.0),   # hPa
                             "humidity": float(rh)})

    return pd.DataFrame(rows)


# ============================================================
# 4) Main workflow
# ============================================================
def main():
    # Read LiDAR wind and 10-m temperature.
    lidar_long, heights, map_mode = load_lidar_excel(EXCEL_PATH, EXCEL_SHEET)
    print(f"[Excel] heights = {heights}")
    print(f"[Excel] xy->uv mapping = {map_mode} (A: u=mx,v=my; B: u=my,v=mx)")

    # Define 10-min bins using the LiDAR clock.
    lidar_long["datetime_bin"] = pd.to_datetime(lidar_long["datetime"]).dt.floor("10min")

    # Vector-average u/v within each 10-min bin.
    g = lidar_long.groupby(["datetime_bin", "height"], as_index=False)
    uv = g[["wind_u", "wind_v"]].mean()
    uv["wind_speed"] = np.sqrt(uv["wind_u"] ** 2 + uv["wind_v"] ** 2)
    uv["wind_direction"] = wd_from_uv(uv["wind_u"].values, uv["wind_v"].values)

    # Compute the 10-min mean 10-m temperature.
    T10 = (lidar_long.groupby("datetime_bin", as_index=False)["T10_C"].mean()
           .rename(columns={"T10_C": "T10_10min_C"}))

    # Extrapolate temperature to the LiDAR levels.
    uv = uv.merge(T10, on="datetime_bin", how="left")
    uv["temperature"] = uv["T10_10min_C"] + LAPSE_C_PER_M * (uv["height"] - T_REF_HEIGHT_M)

    # Lookup table used for RH calculation.
    T_map = {(pd.to_datetime(r.datetime_bin), float(r.height)): float(r.temperature)
             for r in uv.itertuples(index=False)}

    # Read WRF PR/QV profiles and align the WRF clock with the LiDAR clock.
    wrf = load_wrf_profiles(WRF_DIR, WRF_TAG, WRF_ZZ_FILE, WRF_HGT_FILE)

    wrf_pr_rh = wrf_to_10min_at_lidar_heights(
        wrf=wrf,
        lidar_bins=uv["datetime_bin"].unique(),
        lidar_heights=sorted(uv["height"].unique()),
        T_by_bin_height_C=T_map
    )

    # Merge LiDAR-derived and WRF-derived fields.
    out = uv.merge(wrf_pr_rh, left_on=["datetime_bin", "height"], right_on=["datetime_bin", "height"], how="left")

    # If WRF support is unavailable, use standard-atmosphere pressure and missing RH.
    out["pressure"] = out["pressure"].fillna(std_pressure_hpa(STATION_ALT_M))
    out["humidity"] = out["humidity"].fillna(MISSING)

    # Output timestamps follow the LiDAR 10-min bins.
    out["time"] = out["datetime_bin"].dt.strftime("%H:%M")
    out["datetime"] = out["datetime_bin"].dt.strftime("%d/%m/%Y %H:%M")

    final = out[[
        "datetime", "time",
        "temperature", "humidity",
        "wind_direction", "wind_speed",
        "wind_u", "wind_v",
        "height", "pressure"
    ]].copy()

    # Replace remaining NaNs with the configured missing-value flag.
    for c in ["temperature", "humidity", "wind_direction", "wind_speed", "wind_u", "wind_v", "pressure", "height"]:
        final[c] = pd.to_numeric(final[c], errors="coerce").fillna(MISSING)

    # Sort first by height and then by time.
    # datetime_bin is retained temporarily as a sorting key.
    # Reattach datetime_bin before sorting the formatted output.
    final = final.merge(out[["datetime", "height", "datetime_bin"]], on=["datetime","height"], how="left")
    final = final.sort_values(["height", "datetime_bin"], ascending=[True, True]).drop(columns=["datetime_bin"])

    # Write the main multi-level table.
    f_main = OUT_DIR / "inputToyData.csv"
    final.to_csv(f_main, index=False, encoding="utf-8-sig")
    print("[OK] saved:", f_main)

    # Start/end tables retain one reference height per time bin.
    all_h = sorted(final["height"].unique().tolist())
    h0 = float(REF_HEIGHT_FOR_SE) if float(REF_HEIGHT_FOR_SE) in all_h else float(min(all_h))
    se = final[final["height"] == h0].drop_duplicates(subset=["datetime"], keep="first")

    f_s = OUT_DIR / "inputToyData_s.csv"
    f_e = OUT_DIR / "inputToyData_e.csv"
    se.to_csv(f_s, index=False, encoding="utf-8-sig")
    se.to_csv(f_e, index=False, encoding="utf-8-sig")
    print("[OK] saved:", f_s)
    print("[OK] saved:", f_e)

    print("\nDONE.")
    print("Heights in inputToyData.csv:", all_h)
    print("Height used for s/e:", h0)
    print(f"WRF 0h datetime = {WRF_START_DATETIME} ; applied offset = {WRF_TIME_OFFSET_HOURS:+g} h")


if __name__ == "__main__":
    main()
