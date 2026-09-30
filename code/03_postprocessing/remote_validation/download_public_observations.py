# -*- coding: utf-8 -*-
"""
Paper 1 - public station observation downloader

Purpose
-------
Download ONLY independent station observations. No WRF reading or plotting is done here.

Sources
-------
1) Surface stations: NOAA/NCEI Global Hourly (ISD) annual CSV files.
2) Soundings: University of Wyoming radiosonde archive (TEXT:LIST).

Time convention
---------------
- Source timestamps are stored as UTC when available.
- A second UTC+8 local-time column is always written.
- China has no DST in these campaigns, so local = UTC + 8 h.
- Downstream plots MUST use time_local.

The script prints [OK] / [MISS] / [ERROR] for every requested download and writes
00_download_status.csv so failed/missing downloads are obvious.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import html
import io
import re
import ssl
import time

import numpy as np
import pandas as pd


# =============================================================================
# 0. USER SETTINGS
# =============================================================================
OUTPUT_DIR = Path(__file__).resolve().parent / "station_obs_public"
RAW_DIR = OUTPUT_DIR / "raw"
PROCESSED_DIR = OUTPUT_DIR / "processed"
STATUS_CSV = OUTPUT_DIR / "00_download_status.csv"

UTC_OFFSET_H = 8
HTTP_TIMEOUT_S = 35
HTTP_RETRIES = 3

# We download full annual NCEI surface files, then keep a generous local campaign
# window in the processed CSV. The comparison script later trims to the ACTUAL
# OBS/WRF overlap, so this end date is not used as a scientific evaluation bound.
CAMPAIGN_START_LOCAL = {
    "Site 1": pd.Timestamp("2022-12-21 00:00:00"),
    "Site 2": pd.Timestamp("2023-09-17 00:00:00"),
}
SURFACE_PROCESSED_PAD_DAYS = 7
SOUNDING_DOWNLOAD_PAD_DAYS = 7

# NOAA/NCEI IDs are USAF(6 digits)+WBAN(5 digits).
# WMO/USAF mapping is consistent with the station coordinates in the user's tslist.
SURFACE_STATIONS = {
    "Site1_Yushe": {
        "site": "Site 1", "name": "Yushe", "ncei_id": "53787099999",
        "wmo": "53787", "lat": 37.0667, "lon": 112.9833, "elev_m": 1041.4,
    },
    "Site1_Taiyuan": {
        "site": "Site 1", "name": "Taiyuan", "ncei_id": "53772099999",
        "wmo": "53772", "lat": 37.6166, "lon": 112.5833, "elev_m": 776.3,
    },
    "Site2_Luxi": {
        "site": "Site 2", "name": "Luxi", "ncei_id": "56886099999",
        "wmo": "56886", "lat": 24.5333, "lon": 103.7666, "elev_m": 1704.0,
    },
}

SOUNDING_STATIONS = {
    "Site1_Taiyuan": {
        "site": "Site 1", "name": "Taiyuan", "wmo": "53772",
        "lat": 37.6200, "lon": 112.5800,
    },
    "Site2_Kunming": {
        "site": "Site 2", "name": "Kunming", "wmo": "56778",
        "lat": 25.0000, "lon": 102.6500,
    },
    "Site2_Mengzi": {
        "site": "Site 2", "name": "Mengzi", "wmo": "56985",
        "lat": 23.3800, "lon": 103.3800,
    },
}

NCEI_URL = "https://www.ncei.noaa.gov/data/global-hourly/access/{year}/{station}.csv"

# University of Wyoming migrated away from the legacy /cgi-bin/sounding endpoint.
# The current server uses /wsgi/sounding with an ISO-like datetime parameter.
# Keep TEXT:LIST so the downstream fixed-width parser receives the familiar
# PRES/HGHT/TEMP/.../SKNT table. src=UNKNOWN lets the server auto-detect the
# available archive format (BUFR/FM35) for older and newer soundings.
UWYO_WSGI_URL = (
    "https://weather.uwyo.edu/wsgi/sounding?"
    "datetime={DATE}%20{TIME}&id={station}&src=UNKNOWN&type=TEXT%3ALIST"
)


# =============================================================================
# 1. HTTP HELPERS
# =============================================================================
def _is_ssl_verify_error(exc: Exception) -> bool:
    """Return True for certificate-chain verification failures wrapped by urllib."""
    reason = getattr(exc, "reason", None)
    if isinstance(reason, ssl.SSLCertVerificationError):
        return True
    txt = f"{type(exc).__name__}: {exc}".upper()
    return "CERTIFICATE_VERIFY_FAILED" in txt or "SELF SIGNED CERTIFICATE" in txt


def fetch_bytes(url: str, allow_insecure_ssl_fallback: bool = False) -> Tuple[Optional[bytes], str]:
    """
    Download bytes with normal TLS verification first.

    For the University of Wyoming archive only, some Windows/Python environments
    sit behind a proxy/antivirus that injects a self-signed certificate. If the
    normal verified request fails specifically because of certificate validation,
    the caller may allow a one-off unverified TLS fallback. The fallback is NEVER
    used for NOAA/NCEI and is announced explicitly in the console.
    """
    last_err = ""
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 Paper1ResearchDownloader/1.1"})

    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            with urlopen(req, timeout=HTTP_TIMEOUT_S) as r:
                data = r.read()
            if not data:
                raise RuntimeError("empty response")
            return data, ""
        except (HTTPError, URLError, TimeoutError, RuntimeError, ssl.SSLError) as e:
            last_err = f"{type(e).__name__}: {e}"

            # Wyoming only: if a certificate-chain verification error occurs,
            # retry once with TLS verification disabled. This solves the common
            # Windows/Python 'self signed certificate in certificate chain' case.
            if allow_insecure_ssl_fallback and _is_ssl_verify_error(e):
                try:
                    ctx = ssl._create_unverified_context()
                    with urlopen(req, timeout=HTTP_TIMEOUT_S, context=ctx) as r:
                        data = r.read()
                    if not data:
                        raise RuntimeError("empty response after SSL fallback")
                    print(f"[SSL-FALLBACK] TLS certificate verification bypassed for: {url}")
                    return data, "SSL_FALLBACK_USED"
                except Exception as e2:
                    last_err = f"verified={last_err}; fallback={type(e2).__name__}: {e2}"

            if attempt < HTTP_RETRIES:
                time.sleep(1.5 * attempt)

    return None, last_err


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. NCEI GLOBAL HOURLY PARSING
# =============================================================================
def _num_scaled(text, scale=10.0, missing_tokens=("9999", "99999", "+9999", "+99999")):
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return np.nan
    s = str(text).strip()
    if not s or s in missing_tokens:
        return np.nan
    try:
        return float(s) / scale
    except Exception:
        return np.nan


def parse_wnd(v) -> Tuple[float, float]:
    # WND = direction, direction-QC, type, speed(0.1 m/s), speed-QC
    if pd.isna(v):
        return np.nan, np.nan
    p = str(v).split(",")
    if len(p) < 5:
        return np.nan, np.nan
    try:
        wd = float(p[0])
        if wd >= 999:
            wd = np.nan
    except Exception:
        wd = np.nan
    try:
        ws_raw = float(p[3])
        ws = np.nan if ws_raw >= 9999 else ws_raw / 10.0
    except Exception:
        ws = np.nan
    return wd, ws


def parse_ma1_station_pressure(v) -> float:
    # MA1 = altimeter(0.1 hPa), alt-QC, station pressure(0.1 hPa), stn-QC
    if pd.isna(v):
        return np.nan
    p = str(v).split(",")
    if len(p) < 4:
        return np.nan
    return _num_scaled(p[2], 10.0)


def saturation_vapor_pressure_hpa(t_c: np.ndarray) -> np.ndarray:
    return 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))


def process_ncei_surface(raw_csv: Path, site: str, station_key: str, elev_m: float) -> pd.DataFrame:
    df = pd.read_csv(raw_csv, low_memory=False)
    if "DATE" not in df.columns:
        raise ValueError(f"DATE column missing in {raw_csv}")

    t_utc = pd.to_datetime(df["DATE"], errors="coerce", utc=True).dt.tz_convert(None)
    out = pd.DataFrame({"time_utc": t_utc})
    out["time_local"] = out["time_utc"] + pd.Timedelta(hours=UTC_OFFSET_H)

    if "WND" in df.columns:
        tmp = df["WND"].apply(parse_wnd)
        out["wd_deg"] = [x[0] for x in tmp]
        out["ws_mps"] = [x[1] for x in tmp]
    else:
        out["wd_deg"] = np.nan
        out["ws_mps"] = np.nan

    out["temp_C"] = df["TMP"].astype(str).str.split(",").str[0].map(lambda x: _num_scaled(x, 10.0)) if "TMP" in df.columns else np.nan
    out["dewpoint_C"] = df["DEW"].astype(str).str.split(",").str[0].map(lambda x: _num_scaled(x, 10.0)) if "DEW" in df.columns else np.nan
    out["slp_hPa"] = df["SLP"].astype(str).str.split(",").str[0].map(lambda x: _num_scaled(x, 10.0)) if "SLP" in df.columns else np.nan
    out["station_pressure_hPa"] = df["MA1"].map(parse_ma1_station_pressure) if "MA1" in df.columns else np.nan

    # Pressure used for comparison: prefer reported station pressure. If MA1 is absent,
    # convert sea-level pressure to station pressure with the same standard-atmosphere
    # reduction used in the user's original MATLAB surface-station scripts.
    factor = (1.0 - 0.0065 * float(elev_m) / 288.15) ** (9.8 * 0.0289644 / (8.314 * 0.0065))
    derived_stp = out["slp_hPa"] * factor
    out["pressure_hPa"] = out["station_pressure_hPa"].where(out["station_pressure_hPa"].notna(), derived_stp)
    out["pressure_source"] = np.where(out["station_pressure_hPa"].notna(), "NCEI_MA1_station_pressure", "derived_from_SLP_MATLAB_formula")

    T = out["temp_C"].to_numpy(float)
    Td = out["dewpoint_C"].to_numpy(float)
    with np.errstate(all="ignore"):
        rh = 100.0 * saturation_vapor_pressure_hpa(Td) / saturation_vapor_pressure_hpa(T)
    rh[(rh < 0) | (rh > 105)] = np.nan
    out["rh_pct"] = rh

    # Keep the original report type so duplicate reports at the same timestamp can be
    # audited/merged. NCEI Global Hourly may contain e.g. FM-15 and FM-12 reports at
    # exactly the same time. Simply keeping the first row can silently discard useful
    # fields (Taiyuan is a concrete example: FM-15 often has WS/T while FM-12 supplies
    # station pressure/SLP at the same timestamp).
    out["report_type"] = df["REPORT_TYPE"].astype(str) if "REPORT_TYPE" in df.columns else ""

    out["station_key"] = station_key
    out["site"] = site
    out["source"] = "NOAA/NCEI Global Hourly"

    start = CAMPAIGN_START_LOCAL[site]
    end = start + pd.Timedelta(days=SURFACE_PROCESSED_PAD_DAYS)
    out = out[(out["time_local"] >= start) & (out["time_local"] < end)].copy()
    out = out.dropna(subset=["time_local"]).sort_values("time_local")

    # IMPORTANT: merge duplicate reports field-by-field instead of drop_duplicates().
    # Preserve the first finite value in original NCEI order for each meteorological
    # variable, while allowing a second report at the same timestamp to fill a missing
    # field. This keeps the original observation time support and does NOT interpolate
    # or fabricate observations.
    if out["time_local"].duplicated(keep=False).any():
        value_cols = [
            "wd_deg", "ws_mps", "temp_C", "dewpoint_C", "slp_hPa",
            "station_pressure_hPa", "pressure_hPa", "rh_pct",
        ]

        def first_finite(series):
            z = series.dropna()
            return z.iloc[0] if not z.empty else np.nan

        def merged_text(series):
            vals = []
            for v in series:
                sv = str(v).strip()
                if sv and sv.lower() != "nan" and sv not in vals:
                    vals.append(sv)
            return ";".join(vals)

        agg = {c: first_finite for c in value_cols}
        agg.update({
            "time_utc": "first",
            "report_type": merged_text,
            "station_key": "first",
            "site": "first",
            "source": "first",
            "pressure_source": merged_text,
        })
        counts = out.groupby("time_local").size().rename("reports_merged")
        out = out.groupby("time_local", as_index=False, sort=True).agg(agg)
        out = out.merge(counts.reset_index(), on="time_local", how="left")

        # Recompute pressure/source after duplicate coalescing so station pressure from
        # any same-time report is preferred; otherwise use coalesced SLP.
        factor = (1.0 - 0.0065 * float(elev_m) / 288.15) ** (9.8 * 0.0289644 / (8.314 * 0.0065))
        derived_stp = out["slp_hPa"] * factor
        out["pressure_hPa"] = out["station_pressure_hPa"].where(
            out["station_pressure_hPa"].notna(), derived_stp
        )
        out["pressure_source"] = np.where(
            out["station_pressure_hPa"].notna(),
            "NCEI_MA1_station_pressure",
            np.where(out["slp_hPa"].notna(), "derived_from_SLP_MATLAB_formula", "missing"),
        )
    else:
        out["reports_merged"] = 1

    out = out.sort_values("time_local").reset_index(drop=True)
    return out


# =============================================================================
# 3. UNIVERSITY OF WYOMING SOUNDING PARSING
# =============================================================================
SOUNDING_COLUMNS = ["PRES", "HGHT", "TEMP", "DWPT", "RELH", "MIXR", "DRCT", "SKNT", "THTA", "THTE", "THTV"]


def parse_uwyo_text_list(page_bytes: bytes) -> pd.DataFrame:
    """Parse the current Wyoming TEXT:LIST fixed-width sounding table.

    The current /wsgi/sounding page normally contains one <PRE> block.  Each
    sounding variable occupies a 7-character field.  Parsing by fixed width is
    important because missing values are represented by blanks; a simple
    ``split()`` would shift later columns into the wrong variables.
    """
    text = page_bytes.decode("utf-8", errors="replace")
    low = text.lower()
    if ("can't get" in low or "no data" in low or "invalid" in low or
            "service unavailable" in low):
        raise ValueError("archive returned no sounding data")

    blocks = re.findall(r"<PRE[^>]*>(.*?)</PRE>", text, flags=re.I | re.S)
    if blocks:
        block = html.unescape(blocks[0])
    else:
        # Defensive fallback in case the server returns plain text rather than HTML.
        block = html.unescape(text)

    lines = [ln.rstrip("\r\n") for ln in block.splitlines()]
    header_idx = None
    for i, ln in enumerate(lines):
        if "PRES" in ln and "HGHT" in ln and ("SKNT" in ln or "SPED" in ln):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Wyoming response did not contain the sounding table header")

    rows: List[List[float]] = []
    for ln in lines[header_idx + 1:]:
        if not ln.strip():
            continue
        if set(ln.strip()) <= {"-"}:
            continue
        if "Station information" in ln or "Observations at" in ln:
            break

        # Current Wyoming TEXT:LIST uses eleven 7-character fixed-width fields.
        padded = ln.ljust(77)
        vals: List[float] = []
        for j in range(11):
            tok = padded[j * 7:(j + 1) * 7].strip()
            if not tok:
                vals.append(np.nan)
            else:
                try:
                    vals.append(float(tok))
                except Exception:
                    vals.append(np.nan)

        # A valid data row needs at least pressure or height, and generally both.
        if np.isnan(vals[0]) and np.isnan(vals[1]):
            continue
        rows.append(vals)

    if not rows:
        raise ValueError("no numeric sounding rows parsed from Wyoming TEXT:LIST")

    df = pd.DataFrame(rows, columns=SOUNDING_COLUMNS)
    df["ws_mps"] = df["SKNT"] * 0.514444
    return df


def sounding_times_utc(site: str) -> List[pd.Timestamp]:
    start_local = CAMPAIGN_START_LOCAL[site]
    end_local = start_local + pd.Timedelta(days=SOUNDING_DOWNLOAD_PAD_DAYS)
    # Enumerate UTC 00Z/12Z soundings whose UTC+8 launch falls in the generous local window.
    utc0 = (start_local - pd.Timedelta(hours=UTC_OFFSET_H)).floor("D") - pd.Timedelta(days=1)
    utc1 = (end_local - pd.Timedelta(hours=UTC_OFFSET_H)).ceil("D") + pd.Timedelta(days=1)
    times = []
    for d in pd.date_range(utc0, utc1, freq="D"):
        for h in (0, 12):
            t = pd.Timestamp(d.date()) + pd.Timedelta(hours=h)
            tl = t + pd.Timedelta(hours=UTC_OFFSET_H)
            if start_local <= tl < end_local:
                times.append(t)
    return times


# =============================================================================
# 4. DOWNLOAD WORKFLOW
# =============================================================================
def main() -> None:
    ensure_dirs()
    status_rows: List[Dict] = []

    print("\n=== Surface observations: NOAA/NCEI Global Hourly ===")
    for key, cfg in SURFACE_STATIONS.items():
        site = cfg["site"]
        year = CAMPAIGN_START_LOCAL[site].year
        url = NCEI_URL.format(year=year, station=cfg["ncei_id"])
        raw_path = RAW_DIR / f"surface_{key}_{year}_NCEI.csv"
        proc_path = PROCESSED_DIR / f"surface_{key}.csv"

        data, err = fetch_bytes(url)
        if data is None:
            print(f"[ERROR] {key}: download failed | {err}")
            status_rows.append(dict(kind="surface", station=key, requested_time=str(year), status="DOWNLOAD_ERROR", rows=0, url=url, output="", message=err))
            continue
        raw_path.write_bytes(data)
        try:
            df = process_ncei_surface(raw_path, site, key, cfg["elev_m"])
            if df.empty:
                raise ValueError("download succeeded but no records fall in configured campaign window")
            df.to_csv(proc_path, index=False, encoding="utf-8-sig")
            dt_h = df["time_local"].sort_values().diff().dt.total_seconds().div(3600.0).dropna()
            median_dt_h = float(dt_h.median()) if not dt_h.empty else np.nan
            finite_ws = int(df["ws_mps"].notna().sum()) if "ws_mps" in df else 0
            finite_wd = int(df["wd_deg"].notna().sum()) if "wd_deg" in df else 0
            finite_t = int(df["temp_C"].notna().sum()) if "temp_C" in df else 0
            finite_p = int(df["pressure_hPa"].notna().sum()) if "pressure_hPa" in df else 0
            cadence_txt = f"median dt={median_dt_h:.2f} h" if np.isfinite(median_dt_h) else "median dt=NA"
            print(
                f"[OK] {key}: {len(df)} processed rows | {df.time_local.min()} -> {df.time_local.max()} | "
                f"{cadence_txt} | finite WS/WD/T/P={finite_ws}/{finite_wd}/{finite_t}/{finite_p}"
            )
            msg = ""
            if np.isfinite(median_dt_h) and median_dt_h > 1.5:
                msg = f"SPARSE_SURFACE_OBS: median interval {median_dt_h:.2f} h; use all available records but do not assume hourly completeness"
                print(f"[WARN] {key}: {msg}")
            status_rows.append(dict(kind="surface", station=key, requested_time=str(year), status="OK", rows=len(df), url=url, output=str(proc_path), message=msg))
        except Exception as e:
            print(f"[ERROR] {key}: parse failed | {e}")
            status_rows.append(dict(kind="surface", station=key, requested_time=str(year), status="PARSE_ERROR", rows=0, url=url, output=str(raw_path), message=str(e)))

    print("\n=== Soundings: University of Wyoming ===")
    for key, cfg in SOUNDING_STATIONS.items():
        all_frames = []
        for t_utc in sounding_times_utc(cfg["site"]):
            params = dict(
                DATE=t_utc.strftime("%Y-%m-%d"),
                TIME=t_utc.strftime("%H:%M:%S"),
                station=cfg["wmo"],
            )
            url = UWYO_WSGI_URL.format(**params)
            data, err = fetch_bytes(url, allow_insecure_ssl_fallback=True)
            used_url = url if data is not None else ""

            tag = t_utc.strftime("%Y%m%d_%HZ")
            if data is None:
                print(f"[ERROR] {key} {tag}: download failed | {err}")
                status_rows.append(dict(kind="sounding", station=key, requested_time=str(t_utc), status="DOWNLOAD_ERROR", rows=0, url=used_url or url, output="", message=err))
                continue

            raw_path = RAW_DIR / f"sounding_{key}_{tag}.html"
            raw_path.write_bytes(data)
            try:
                df = parse_uwyo_text_list(data)
                df["launch_utc"] = t_utc
                df["launch_local"] = t_utc + pd.Timedelta(hours=UTC_OFFSET_H)
                df["station_key"] = key
                df["site"] = cfg["site"]
                df["source"] = "University of Wyoming Radiosonde Archive"
                proc_path = PROCESSED_DIR / f"sounding_{key}_{tag}.csv"
                df.to_csv(proc_path, index=False, encoding="utf-8-sig")
                all_frames.append(df)
                print(f"[OK] {key} {tag}: {len(df)} levels | local {df['launch_local'].iloc[0]}")
                status_rows.append(dict(kind="sounding", station=key, requested_time=str(t_utc), status="OK", rows=len(df), url=used_url, output=str(proc_path), message=(err if err else "")))
            except Exception as e:
                # This normally means that particular 00/12Z sounding is not available.
                print(f"[MISS] {key} {tag}: {e}")
                status_rows.append(dict(kind="sounding", station=key, requested_time=str(t_utc), status="NO_DATA_OR_PARSE_ERROR", rows=0, url=used_url, output=str(raw_path), message=str(e)))

        if all_frames:
            master = pd.concat(all_frames, ignore_index=True)
            master_path = PROCESSED_DIR / f"sounding_{key}_ALL.csv"
            master.to_csv(master_path, index=False, encoding="utf-8-sig")
            print(f"[OK] {key}: combined {master['launch_utc'].nunique()} soundings -> {master_path.name}")
        else:
            print(f"[WARN] {key}: no usable sounding was downloaded in the configured window")

    status = pd.DataFrame(status_rows)
    status.to_csv(STATUS_CSV, index=False, encoding="utf-8-sig")

    ok = int((status["status"] == "OK").sum()) if not status.empty else 0
    bad = int((status["status"] != "OK").sum()) if not status.empty else 0
    print("\n=== Download summary ===")
    print(f"OK={ok}, non-OK={bad}")
    print(f"Status table: {STATUS_CSV}")
    print("IMPORTANT: all processed files contain BOTH UTC and UTC+8 local time; downstream plots use local time.")


if __name__ == "__main__":
    main()
