# -*- coding: utf-8 -*-
"""
Paper 1 - COMPLETE validation: extract once, save all matched data, plot all statistics

This script is intentionally SEPARATE from the observation downloader.
Run order:
    1) paper1_station_obs_download.py
    2) Set RUN_VALIDATION = False for PRE-FLIGHT only
    3) Set RUN_VALIDATION = True for formal plots + metrics

What this script does
---------------------
A. PRE-FLIGHT FIRST: checks every observation file, every configured WRF path,
   every required t003/t004/t005 file, row/column counts, model time ranges,
   and sounding-height files. It writes 00_preflight_data_audit.csv BEFORE plotting.
B. Surface stations: OBS + all AVAILABLE cases; WRF native-resolution time series using
   tslist .TS diagnostics (U10/V10, T2, PSFC), with OBS-time matching used only for metrics.
C. Soundings: every AVAILABLE sounding launch within the actual OBS/WRF overlap;
   WS, WD, potential temperature, P profiles compared on AGL height.  The default
   model-equivalent sampling is ascent-aware (approximate release time + ascent rate).
D. Error metrics: MAE, RMSE, MBE, Pearson r; WD uses circular errors and circular r.
E. DA improvement (%) is produced only when both no-DA and DA members exist.

Time convention
---------------
- Public observations contain time_utc and time_local (= UTC+8).
- WRF profile files use the first column as the station-file hour; .TS uses ts_hour in column 2.
  Absolute time is file_clock_origin + station_file_hour, then UTC+8 for local time.
- Site 2 ALL cases use a file-clock origin of 2023-09-16 00 UTC.  The two DA cases begin
  formal assimilation at file hour 16; pre-DA rows before hour 16 are excluded from DA validation.
- ALL plots use LOCAL time (UTC+8).
- Surface metrics use common OBS timestamps across all available model cases.
- Sounding profile metrics use common OBS heights across all available model cases.
- Sounding heights are AGL.  Default model-equivalent sampling follows an approximate
  radiosonde ascent (nominal time -45 min release; 5 m/s ascent); the old trailing 1-h
  mean remains available as a switch for sensitivity/legacy comparison.

Current case availability configured from the user's paths
----------------------------------------------------------
Site 1: WRF + SRTM-WRF-DA configured; WRF-DA and SRTM-WRF left None and skipped.
Site 2: all four cases configured. WRF/USGS-noDA uses last3/last4/last5.  Root/tslist_01
segments are audited/merged by their file-time coordinate, but for DA cases only rows at/after
file hour 16 enter formal validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import gc
import math
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# =============================================================================
# 0. USER SETTINGS
# =============================================================================
# Run mode switch:
#   True  = run preflight first, then formal validation/plots/metrics
#   False = preflight only
RUN_VALIDATION = True

SCRIPT_DIR = Path(__file__).resolve().parent
OBS_ROOT = SCRIPT_DIR / "station_obs_public" / "processed"
OUTPUT_DIR = SCRIPT_DIR / "station_wrf_validation"
# Code 1 writes a reusable validation cache. Code 2 (SCI SELECT) reads ONLY these
# saved files and never returns to the raw WRF/OBS inputs.
DATA_DIR = OUTPUT_DIR / "00_saved_validation_data"
ALL_PLOT_DIR = OUTPUT_DIR / "01_all_validation_figures"
METRIC_PLOT_DIR = OUTPUT_DIR / "02_all_error_metric_figures"
PREFLIGHT_CSV = OUTPUT_DIR / "00_preflight_data_audit.csv"

UTC_OFFSET_H = 8
LOCAL_START = {
    "Site 1": pd.Timestamp("2022-12-21 00:00:00"),
    "Site 2": pd.Timestamp("2023-09-17 00:00:00"),
}

# WRF station-file clock origins.
# IMPORTANT: this is the origin of the FIRST COLUMN / ts_hour coordinate, which is
# not necessarily the same as the time when observational nudging starts.
#
# Site 1 (confirmed from namelists + original MATLAB scripts):
#   WRF file hour 0          = 2022-12-20 16 UTC
#   SRTM-WRF-DA file hour 0  = 2022-12-20 17 UTC
#
# Site 2 (confirmed by the user from the actual station files):
#   ALL FOUR cases use 2023-09-16 00 UTC as the file-time origin.
#   For the two DA cases, observational nudging begins at FILE HOUR 16
#   (= 2023-09-16 16 UTC = 2023-09-17 00 LT).  The tslist_01 segment before
#   hour 16 is pre-DA and must not be treated as DA validation data.
MODEL_ORIGIN_UTC = {
    ("Site 1", "WRF"): pd.Timestamp("2022-12-20 16:00:00"),
    ("Site 1", "SRTM-WRF-DA"): pd.Timestamp("2022-12-20 17:00:00"),
    ("Site 2", "WRF"): pd.Timestamp("2023-09-16 00:00:00"),
    ("Site 2", "WRF-DA"): pd.Timestamp("2023-09-16 00:00:00"),
    ("Site 2", "SRTM-WRF"): pd.Timestamp("2023-09-16 00:00:00"),
    ("Site 2", "SRTM-WRF-DA"): pd.Timestamp("2023-09-16 00:00:00"),
}

# Formal DA support begins at file hour 16 for Site 2.  Earlier rows found in
# tslist_01 are retained only for auditing; they are filtered out of formal DA
# surface/sounding validation.
FORMAL_START_ELAPSED_H = {
    ("Site 2", "WRF-DA"): 16.0,
    ("Site 2", "SRTM-WRF-DA"): 16.0,
}

# Site-1 sounding MATLAB scripts hard-code terrain height and load only zz.txt.
# Keep those exact values as a fallback so the already-working Site-1 reading is preserved
# even when no standalone hgt.txt exists in last5.
SITE1_MATLAB_SOUNDING_HGT_M = {
    "WRF": 774.6803,
    "SRTM-WRF-DA": 774.2039,
}

NCL_HEIGHT_ROOT = Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\ncl\station_height_extract")
NCL_HEIGHT_CASE_DIR = {
    "WRF-DA": "mile2_USGS_1km_with_nudging",
    "SRTM-WRF": "mile2_SRTM_200m_without_nudging_test1",
    "SRTM-WRF-DA": "mile2_SRTM_200m_with_nudging",
}
MODEL_TIME_KEY_DECIMALS = 10

CASE_ORDER = ["WRF", "WRF-DA", "SRTM-WRF", "SRTM-WRF-DA"]
CASE_STYLE = {
    "WRF": dict(color="#0072B2", linestyle="-", linewidth=1.6),
    "WRF-DA": dict(color="#E69F00", linestyle="-", linewidth=1.7),
    "SRTM-WRF": dict(color="#009E73", linestyle="-", linewidth=1.7),
    "SRTM-WRF-DA": dict(color="#CC79A7", linestyle="-", linewidth=1.9),
}
OBS_STYLE = dict(color="#000000", linewidth=1.9)

# Surface-station comparison protocol
# -----------------------------------
# NOAA/NCEI Global Hourly supplies surface observations.  The ISD CSV itself does
# not encode a station-specific sensor height for WND/TMP.  For Chinese operational
# surface stations, wind is conventionally observed at 10 m AGL and screen-level air
# temperature is ~1.5 m AGL (within the WMO 1.25--2 m range).  Therefore use WRF's
# native tslist surface diagnostics: U10/V10 and T2.  Pressure is different: station
# pressure is tied to the actual station elevation, whereas WRF PSFC is tied to model
# terrain.  We hydrostatically adjust PSFC to the station elevation and ALSO save the
# raw PSFC so the correction remains transparent.
SURFACE_OBS_WIND_HEIGHT_M = 10.0
SURFACE_OBS_TEMP_NOMINAL_HEIGHT_M = 1.5
SURFACE_WRF_WIND_HEIGHT_M = 10.0
SURFACE_WRF_TEMP_HEIGHT_M = 2.0
SURFACE_PRESSURE_ADJUST_TO_STATION_ELEV = True

SURFACE_STATION_ELEV_M = {
    "Site1_Yushe_surface": 1041.4,
    "Site1_Taiyuan_surface": 776.3,
    "Site2_Luxi_surface": 1704.0,
}

# Sounding comparison uses AGL height.  Main model-equivalent sampling follows the
# radiosonde ascent rather than averaging the whole profile over one hour.  The
# nominal Chinese synoptic sounding time is approximated as 45 min after release,
# and a representative 5 m/s ascent rate is used.  This is an ascent-aware
# pseudo-sounding (fixed station horizontal position), not an exact balloon track.
SOUNDING_MAX_AGL_M = 5000.0
SOUNDING_PROFILE_MODE = "ascent_aware"   # ascent_aware | nominal_instantaneous | trailing_1h_mean
SOUNDING_RELEASE_LEAD_MIN = 45.0
SOUNDING_ASCENT_RATE_MPS = 5.0
SOUNDING_MODEL_WINDOW_H = 1.0             # retained for trailing_1h_mean sensitivity/legacy comparison
SOUNDING_TIME_INTERP_PAD_H = 0.10          # 6 min pad around requested instantaneous/ascent window
MODEL_TIME_WINDOW_TOL_H = 0.002            # 7.2 s tolerance for tiny station-extractor offsets
PNG_DPI = 400
MIN_SOUNDING_POINTS_FOR_METRICS = 4

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 12.5,
    "axes.labelsize": 13.5,
    "axes.titlesize": 13.5,
    "legend.fontsize": 10.5,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


# =============================================================================
# 1. STATION / PATH CONFIGURATION
# =============================================================================
@dataclass(frozen=True)
class StationCfg:
    key: str
    site: str
    name: str
    kind: str  # surface | sounding
    prefix: str
    obs_key: str


STATIONS = {
    "Site1_Yushe_surface": StationCfg("Site1_Yushe_surface", "Site 1", "Yushe", "surface", "t003", "Site1_Yushe"),
    "Site1_Taiyuan_surface": StationCfg("Site1_Taiyuan_surface", "Site 1", "Taiyuan", "surface", "t004", "Site1_Taiyuan"),
    "Site1_Taiyuan_sounding": StationCfg("Site1_Taiyuan_sounding", "Site 1", "Taiyuan", "sounding", "t005", "Site1_Taiyuan"),
    "Site2_Luxi_surface": StationCfg("Site2_Luxi_surface", "Site 2", "Luxi", "surface", "t003", "Site2_Luxi"),
    "Site2_Kunming_sounding": StationCfg("Site2_Kunming_sounding", "Site 2", "Kunming", "sounding", "t004", "Site2_Kunming"),
    "Site2_Mengzi_sounding": StationCfg("Site2_Mengzi_sounding", "Site 2", "Mengzi", "sounding", "t005", "Site2_Mengzi"),
}

# Site 1 uses separate last3/last4/last5 folders.
SITE1_PATHS = {
    "WRF": {
        "t003": Path(r"I:\tian\shujuchuli\GW\yushe\yushe_oldmap\27_9_3_1km\data_new\last3"),
        "t004": Path(r"I:\tian\shujuchuli\GW\yushe\yushe_oldmap\27_9_3_1km\data_new\last4"),
        "t005": Path(r"I:\tian\shujuchuli\GW\yushe\yushe_oldmap\27_9_3_1km\data_new\last5"),
    },
    "WRF-DA": None,      # intentionally unavailable for now
    "SRTM-WRF": None,   # intentionally unavailable for now
    "SRTM-WRF-DA": {
        "t003": Path(r"I:\tian\shujuchuli\GW\yushe\yushe_nudging\data_new\last3"),
        "t004": Path(r"I:\tian\shujuchuli\GW\yushe\yushe_nudging\data_new\last4"),
        "t005": Path(r"I:\tian\shujuchuli\GW\yushe\yushe_nudging\data_new\last5"),
    },
}

# Site 2 paths, corrected from the user's directory screenshots.
#
# WRF (USGS 1 km, no DA): each station is stored in its own last3/last4/last5 folder.
#   t003 = Luxi surface station  -> last3
#   t004 = Kunming sounding      -> last4
#   t005 = Mengzi sounding       -> last5
#
# The other three Site-2 cases store t003/t004/t005 directly under the case root.
SITE2_PATHS = {
    "WRF": {
        "t003": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_USGS_1km_without_nudging\last3"),
        "t004": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_USGS_1km_without_nudging\last4"),
        "t005": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_USGS_1km_without_nudging\last5"),
    },
    "WRF-DA": {
        "t003": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_USGS_1km_with_nudging"),
        "t004": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_USGS_1km_with_nudging"),
        "t005": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_USGS_1km_with_nudging"),
    },
    "SRTM-WRF": {
        "t003": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_SRTM_200m_without_nudging_test1"),
        "t004": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_SRTM_200m_without_nudging_test1"),
        "t005": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_SRTM_200m_without_nudging_test1"),
    },
    "SRTM-WRF-DA": {
        "t003": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_SRTM_200m_with_nudging"),
        "t004": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_SRTM_200m_with_nudging"),
        "t005": Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_SRTM_200m_with_nudging"),
    },
}

def case_station_dir(st: StationCfg, case: str) -> Optional[Path]:
    """Return the exact station-data directory for one configured case."""
    if st.site == "Site 1":
        group = SITE1_PATHS.get(case)
    else:
        group = SITE2_PATHS.get(case)
    if group is None:
        return None
    return group.get(st.prefix)


# =============================================================================
# 2. FILE RESOLUTION / PRE-FLIGHT
# =============================================================================
def station_domain(st: StationCfg, case: str) -> str:
    """Return the station-output domain required by the existing WRF setup."""
    if st.site == "Site 2" and case in ("SRTM-WRF", "SRTM-WRF-DA") and st.prefix == "t004":
        return "d03"  # 200-m Kunming: d04 lacks VV/PR/TH; d03 is the valid output.
    return "d04"


def wrf_search_dirs(base: Path) -> List[Path]:
    """Return WRF station-output search folders in deterministic precedence order.

    The corrected Site-2 DA split folder is ``tslist_01``.  ``tslist`` is retained only
    as a backward-compatible legacy candidate.  Root is first, so a duplicated boundary
    time (for example model hour 16) keeps the root value while complementary earlier
    rows from tslist_01 are still merged.
    """
    out: List[Path] = []
    for d in (base, base / "tslist_01", base / "tslist"):
        if d not in out:
            out.append(d)
    return out


def _case_insensitive_exact_file(directory: Path, filename: str) -> Optional[Path]:
    if not directory.exists() or not directory.is_dir():
        return None
    direct = directory / filename
    if direct.exists():
        return direct
    target = filename.lower()
    try:
        for p in directory.iterdir():
            if p.is_file() and p.name.lower() == target:
                return p
    except OSError:
        return None
    return None


def resolve_wrf_files(base: Path, prefix: str, domain: str, suffix: str) -> List[Path]:
    """Return exact station files found in root/tslist_01/legacy-tslist precedence order."""
    filename = f"{prefix}.{domain}.{suffix}"
    files: List[Path] = []
    for d in wrf_search_dirs(base):
        p = _case_insensitive_exact_file(d, filename)
        if p is not None and p not in files:
            files.append(p)
    return files


def numeric_data_start_line(path: Path, min_numeric_cols: int = 2) -> int:
    """Number of leading non-numeric/header lines before the WRF numeric table.

    Site-2 tslist files can start with ``tower3``, ``tower4`` or ``tower5``.
    Both preflight and formal analysis use this same routine.
    """
    with path.open("r", errors="ignore") as f:
        for i, line in enumerate(f):
            txt = line.strip()
            if not txt:
                continue
            toks = txt.replace(",", " ").split()
            if len(toks) < min_numeric_cols:
                continue
            ok = True
            for tok in toks[:min_numeric_cols]:
                try:
                    float(tok)
                except Exception:
                    ok = False
                    break
            if ok:
                return i
    raise ValueError(f"No numeric data rows found in {path}")


def load_numeric_matrix(path: Path) -> np.ndarray:
    skip = numeric_data_start_line(path)
    a = np.loadtxt(path, skiprows=skip)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return np.asarray(a, dtype=float)


def load_time_col(path: Path) -> np.ndarray:
    """Read only first-column model time, using the exact same header detection as formal reading."""
    skip = numeric_data_start_line(path)
    a = np.loadtxt(path, skiprows=skip, usecols=(0,), ndmin=1)
    return np.asarray(a, dtype=float).reshape(-1)


def first_row_ncols(path: Path) -> int:
    skip = numeric_data_start_line(path)
    with path.open("r", errors="ignore") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            txt = line.strip()
            if txt:
                return len(txt.replace(",", " ").split())
    return 0


def _time_key(x: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(x, dtype=float), MODEL_TIME_KEY_DECIMALS)


def inspect_variable_files(files: List[Path]) -> Dict[str, object]:
    """Time-only audit for one WRF variable across all configured search folders."""
    if not files:
        raise FileNotFoundError("no matching file found")
    all_t: List[np.ndarray] = []
    header_skips: List[int] = []
    ncols: List[int] = []
    per_file_ranges: List[str] = []
    for p in files:
        t = load_time_col(p)
        if t.size == 0:
            raise ValueError(f"No model times in {p}")
        all_t.append(t)
        header_skips.append(numeric_data_start_line(p))
        ncols.append(first_row_ncols(p))
        per_file_ranges.append(f"{p.name}:{np.nanmin(t):.10g}->{np.nanmax(t):.10g}")
    tt = np.concatenate(all_t)
    finite = np.isfinite(tt)
    if not finite.any():
        raise ValueError("all model times are non-finite")
    keys = _time_key(tt[finite])
    uniq = np.unique(keys)
    return {
        "files": files,
        "used_files": ";".join(str(x) for x in files),
        "header_lines_skipped": ";".join(str(x) for x in header_skips),
        "ncols": ";".join(str(x) for x in ncols),
        "per_file_ranges": ";".join(per_file_ranges),
        "raw_rows_total": int(tt.size),
        "finite_rows_total": int(finite.sum()),
        "unique_time_rows": int(uniq.size),
        "duplicate_time_rows_removed": int(finite.sum() - uniq.size),
        "time_min": float(np.nanmin(keys)),
        "time_max": float(np.nanmax(keys)),
        "time_keys": uniq,
    }


def merge_wrf_variable(files: List[Path]) -> Tuple[np.ndarray, Dict[str, object]]:
    """Merge complementary root/split files by first-column model time and de-duplicate overlaps."""
    if not files:
        raise FileNotFoundError("no matching file found")
    arrays: List[np.ndarray] = []
    ncols: Optional[int] = None
    header_skips: List[int] = []
    for p in files:
        a = load_numeric_matrix(p)
        if a.shape[1] < 2:
            raise ValueError(f"Unexpected WRF station matrix shape {a.shape} in {p}")
        if ncols is None:
            ncols = a.shape[1]
        elif a.shape[1] != ncols:
            raise ValueError(f"Column mismatch while merging {files}: {a.shape[1]} vs {ncols}")
        arrays.append(a)
        header_skips.append(numeric_data_start_line(p))
    cat = np.vstack(arrays)
    finite = np.isfinite(cat[:, 0])
    cat = cat[finite]
    if cat.size == 0:
        raise ValueError("No finite model-time rows after merging")
    key = _time_key(cat[:, 0])
    order = np.argsort(key, kind="mergesort")
    cat = cat[order]
    key = key[order]
    # Root precedes split folders in files; stable sort + keep-first gives deterministic precedence
    # for duplicate model times, while complementary time segments are retained.
    keep = np.r_[True, key[1:] != key[:-1]]
    merged = cat[keep]
    meta = {
        "used_files": ";".join(str(x) for x in files),
        "header_lines_skipped": ";".join(str(x) for x in header_skips),
        "raw_rows_total": int(sum(len(a) for a in arrays)),
        "unique_time_rows": int(len(merged)),
        "duplicate_time_rows_removed": int(len(cat) - len(merged)),
        "time_min": float(np.nanmin(merged[:, 0])),
        "time_max": float(np.nanmax(merged[:, 0])),
    }
    return merged, meta


def load_case_station_matrices(st: StationCfg, case: str) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Formal WRF reader: discover, merge and exact-time-align UU/VV/PR/TH."""
    base = case_station_dir(st, case)
    if base is None:
        raise FileNotFoundError(f"{st.site} {case} is not configured")
    domain = station_domain(st, case)
    mats: Dict[str, np.ndarray] = {}
    var_meta: Dict[str, Dict[str, object]] = {}
    for suffix in ("UU", "VV", "PR", "TH"):
        files = resolve_wrf_files(base, st.prefix, domain, suffix)
        if not files:
            searched = ";".join(str(d / f"{st.prefix}.{domain}.{suffix}") for d in wrf_search_dirs(base))
            raise FileNotFoundError(f"Missing {suffix}; searched {searched}")
        mats[suffix], var_meta[suffix] = merge_wrf_variable(files)

    common: Optional[np.ndarray] = None
    key_by_var: Dict[str, np.ndarray] = {}
    for suffix, a in mats.items():
        key = _time_key(a[:, 0])
        key_by_var[suffix] = key
        common = key if common is None else np.intersect1d(common, key, assume_unique=False)
    if common is None or common.size == 0:
        raise ValueError("UU/VV/PR/TH have no common model times")
    common = np.sort(np.unique(common))

    aligned: Dict[str, np.ndarray] = {}
    dropped: Dict[str, int] = {}
    for suffix, a in mats.items():
        key = key_by_var[suffix]
        index = {float(k): i for i, k in enumerate(key)}
        idx = np.asarray([index[float(k)] for k in common], dtype=int)
        aligned[suffix] = a[idx]
        dropped[suffix] = int(len(a) - len(idx))

    # Site-2 DA files use the SAME file-time origin as the no-DA cases, but formal
    # assimilation starts at file hour 16.  Rows before hour 16 (e.g. tslist_01)
    # are pre-DA and must not enter DA validation.
    start_h = formal_start_elapsed_h(st.site, case)
    if start_h is not None:
        formal_mask = common >= start_h - MODEL_TIME_WINDOW_TOL_H
        common = common[formal_mask]
        for suffix in aligned:
            aligned[suffix] = aligned[suffix][formal_mask]
        if common.size == 0:
            raise ValueError(f"No formal {case} rows at/after file hour {start_h:g}")

    meta: Dict[str, object] = {
        "base": base,
        "domain": domain,
        "common_time_rows": int(len(common)),
        "common_time_min": float(common.min()),
        "common_time_max": float(common.max()),
        "formal_start_elapsed_h": start_h,
        "dropped_for_cross_variable_alignment": dropped,
        "variables": var_meta,
    }
    return aligned, meta



def load_numeric_matrix_window(path: Path, start_h: float, end_h: float, tol_h: float = MODEL_TIME_WINDOW_TOL_H) -> np.ndarray:
    """Stream only numeric rows whose first-column model time falls in [start_h, end_h].

    This is used for soundings so a 1-h profile mean does not load an entire
    high-frequency station file (up to thousands of rows per model hour) into RAM.
    Leading labels such as tower3/tower4/tower5 are skipped with the same detector
    used by the full reader. Files are assumed monotonic in the first column.
    """
    skip = numeric_data_start_line(path)
    rows: List[np.ndarray] = []
    ncols: Optional[int] = None
    with path.open("r", errors="ignore") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            txt = line.strip()
            if not txt:
                continue
            vals = np.fromstring(txt.replace(",", " "), sep=" ")
            if vals.size < 2 or not np.isfinite(vals[0]):
                continue
            t = float(vals[0])
            if t < start_h - tol_h:
                continue
            if t > end_h + tol_h:
                # Station extractor files are time ordered, so later rows are not needed.
                break
            if ncols is None:
                ncols = int(vals.size)
            elif vals.size != ncols:
                raise ValueError(f"Column mismatch inside {path}: {vals.size} vs {ncols}")
            rows.append(vals)
    if not rows:
        return np.empty((0, 0), dtype=float)
    return np.vstack(rows).astype(float, copy=False)


def merge_wrf_variable_window(files: List[Path], start_h: float, end_h: float) -> Tuple[np.ndarray, Dict[str, object]]:
    """Merge only a requested model-time window across root/tslist_01/tslist files."""
    if not files:
        raise FileNotFoundError("no matching file found")
    arrays: List[np.ndarray] = []
    ncols: Optional[int] = None
    used: List[str] = []
    for p in files:
        a = load_numeric_matrix_window(p, start_h, end_h)
        if a.size == 0:
            continue
        if ncols is None:
            ncols = a.shape[1]
        elif a.shape[1] != ncols:
            raise ValueError(f"Column mismatch while merging window {files}: {a.shape[1]} vs {ncols}")
        arrays.append(a)
        used.append(str(p))
    if not arrays:
        raise ValueError(f"No rows in requested model-hour window {start_h:.6f}..{end_h:.6f}")
    cat = np.vstack(arrays)
    key = _time_key(cat[:, 0])
    order = np.argsort(key, kind="mergesort")
    cat = cat[order]
    key = key[order]
    keep = np.r_[True, key[1:] != key[:-1]]
    merged = cat[keep]
    return merged, {
        "used_files": ";".join(used),
        "raw_rows_total": int(sum(len(a) for a in arrays)),
        "unique_time_rows": int(len(merged)),
        "duplicate_time_rows_removed": int(len(cat) - len(merged)),
        "time_min": float(np.nanmin(merged[:, 0])),
        "time_max": float(np.nanmax(merged[:, 0])),
        "requested_time_min": float(start_h),
        "requested_time_max": float(end_h),
    }


def load_case_station_matrices_window(
    st: StationCfg, case: str, start_h: float, end_h: float
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Low-memory formal reader for one sounding model-time window."""
    formal_start = formal_start_elapsed_h(st.site, case)
    if formal_start is not None and start_h < formal_start - MODEL_TIME_WINDOW_TOL_H:
        raise ValueError(
            f"requested {case} window starts at file hour {start_h:.6f}, before formal DA start {formal_start:.6f}"
        )
    base = case_station_dir(st, case)
    if base is None:
        raise FileNotFoundError(f"{st.site} {case} is not configured")
    domain = station_domain(st, case)
    mats: Dict[str, np.ndarray] = {}
    var_meta: Dict[str, Dict[str, object]] = {}
    for suffix in ("UU", "VV", "PR", "TH"):
        files = resolve_wrf_files(base, st.prefix, domain, suffix)
        if not files:
            searched = ";".join(str(d / f"{st.prefix}.{domain}.{suffix}") for d in wrf_search_dirs(base))
            raise FileNotFoundError(f"Missing {suffix}; searched {searched}")
        mats[suffix], var_meta[suffix] = merge_wrf_variable_window(files, start_h, end_h)

    common: Optional[np.ndarray] = None
    key_by_var: Dict[str, np.ndarray] = {}
    for suffix, a in mats.items():
        key = _time_key(a[:, 0])
        key_by_var[suffix] = key
        common = key if common is None else np.intersect1d(common, key, assume_unique=False)
    if common is None or common.size == 0:
        raise ValueError("UU/VV/PR/TH have no common model times inside sounding window")
    common = np.sort(np.unique(common))

    aligned: Dict[str, np.ndarray] = {}
    for suffix, a in mats.items():
        key = key_by_var[suffix]
        index = {float(k): i for i, k in enumerate(key)}
        idx = np.asarray([index[float(k)] for k in common], dtype=int)
        aligned[suffix] = a[idx]

    actual_min = float(common.min())
    actual_max = float(common.max())
    if actual_min > start_h + MODEL_TIME_WINDOW_TOL_H or actual_max < end_h - MODEL_TIME_WINDOW_TOL_H:
        raise ValueError(
            f"requested trailing window {start_h:.6f}..{end_h:.6f} h is not fully covered; "
            f"common actual rows span {actual_min:.6f}..{actual_max:.6f} h"
        )

    return aligned, {
        "base": base,
        "domain": domain,
        "common_time_rows": int(len(common)),
        "common_time_min": actual_min,
        "common_time_max": actual_max,
        "variables": var_meta,
        "reader_mode": "streamed_sounding_window",
    }

def resolve_legacy_height_files(base: Path, prefix: str) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    triples = [
        (base / f"{prefix}.hgt.txt", base / f"{prefix}.z.txt", base / f"{prefix}.zz.txt"),
        (base / f"hgt_{prefix}.txt", base / f"z_{prefix}.txt", base / f"zz_{prefix}.txt"),
        (base / f"{prefix}_hgt.txt", base / f"{prefix}_z.txt", base / f"{prefix}_zz.txt"),
        (base / "hgt.txt", base / "z.txt", base / "zz.txt"),
    ]
    for hgt, z, zz in triples:
        if hgt.exists() and zz.exists():
            return hgt, (z if z.exists() else None), zz
    return None, None, None


def resolve_height_files_for_case(
    st: StationCfg, case: str
) -> Tuple[Optional[Path], Optional[Path], Optional[Path], str, Optional[float]]:
    """Resolve model terrain/mass-level heights.

    Returns ``(hgt_file, z_file, zz_file, source, fallback_hgt_m)``.  Site-2
    WRF-DA/SRTM cases must use the station-specific NCL extraction.  Site-1 sounding
    keeps the original MATLAB hard-coded terrain height as a fallback when only zz.txt
    exists in last5.
    """
    base = case_station_dir(st, case)
    if base is None:
        return None, None, None, "NOT_CONFIGURED", None

    if st.site == "Site 2" and case in NCL_HEIGHT_CASE_DIR:
        d = NCL_HEIGHT_ROOT / NCL_HEIGHT_CASE_DIR[case]
        hgt, z, zz = d / f"{st.prefix}.hgt.txt", d / f"{st.prefix}.z.txt", d / f"{st.prefix}.zz.txt"
        if hgt.exists() and zz.exists():
            return hgt, (z if z.exists() else None), zz, "NCL_station_height_extract", None
        # Do not silently substitute a generic case-root height for these cases: the NCL
        # extraction was created specifically to avoid wrong-station / wrong-domain heights.
        return None, None, None, "NCL_station_height_extract_MISSING", None

    hgt, z, zz = resolve_legacy_height_files(base, st.prefix)
    if hgt is not None and zz is not None:
        return hgt, z, zz, "legacy_case_station_folder", None

    # Original Site-1 sounding scripts load last5/zz.txt and hard-code the WRF terrain.
    if st.site == "Site 1" and st.kind == "sounding" and case in SITE1_MATLAB_SOUNDING_HGT_M:
        zz0 = base / "zz.txt"
        z0 = base / "z.txt"
        if zz0.exists():
            return None, (z0 if z0.exists() else None), zz0, "legacy_zz_plus_MATLAB_hgt", float(SITE1_MATLAB_SOUNDING_HGT_M[case])

    return hgt, z, zz, "legacy_case_station_folder_MISSING", None


def _load_vector_file(path: Path) -> np.ndarray:
    # Height files are normally one-column numeric text. Allow leading text defensively.
    try:
        skip = numeric_data_start_line(path, min_numeric_cols=1)
        return np.asarray(np.loadtxt(path, skiprows=skip), float).reshape(-1)
    except Exception:
        return np.asarray(np.loadtxt(path), float).reshape(-1)


def model_origin_utc(site: str, case: str) -> pd.Timestamp:
    key = (site, case)
    if key not in MODEL_ORIGIN_UTC:
        raise KeyError(f"No model-clock origin configured for {site} / {case}")
    return pd.Timestamp(MODEL_ORIGIN_UTC[key])


def formal_start_elapsed_h(site: str, case: str) -> Optional[float]:
    """Earliest station-file hour allowed in formal validation for this case."""
    x = FORMAL_START_ELAPSED_H.get((site, case))
    return None if x is None else float(x)


def _apply_formal_time_filter_array(a: np.ndarray, site: str, case: str, time_col: int = 0) -> np.ndarray:
    """Remove pre-DA rows from formal Site-2 DA validation without altering file clocks."""
    start_h = formal_start_elapsed_h(site, case)
    if start_h is None:
        return a
    keep = np.isfinite(a[:, time_col]) & (a[:, time_col] >= start_h - MODEL_TIME_WINDOW_TOL_H)
    return a[keep]


def model_hours_to_utc_local(site: str, case: str, model_hours: np.ndarray) -> Tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    h = np.asarray(model_hours, dtype=float)
    utc = pd.DatetimeIndex(model_origin_utc(site, case) + pd.to_timedelta(h, unit="h"))
    local = utc + pd.Timedelta(hours=UTC_OFFSET_H)
    return utc, local


def obs_path(st: StationCfg) -> Path:
    if st.kind == "surface":
        return OBS_ROOT / f"surface_{st.obs_key}.csv"
    return OBS_ROOT / f"sounding_{st.obs_key}_ALL.csv"


def _read_obs_time_range(st: StationCfg) -> Tuple[pd.Timestamp, pd.Timestamp, int, int, Dict[str, int]]:
    """Audit the processed downloader output expected by validation."""
    op = obs_path(st)
    odf = pd.read_csv(op)
    if st.kind == "surface":
        required = ["time_utc", "time_local", "ws_mps", "wd_deg", "temp_C", "pressure_hPa"]
        finite_cols = ["ws_mps", "wd_deg", "temp_C", "pressure_hPa"]
        tcol = "time_local"
    else:
        required = ["launch_utc", "launch_local", "PRES", "HGHT", "DRCT", "THTA", "ws_mps"]
        finite_cols = ["PRES", "HGHT", "DRCT", "THTA", "ws_mps"]
        tcol = "launch_local"
    missing = [c for c in required if c not in odf.columns]
    if missing:
        raise KeyError(f"Missing processed OBS columns {missing} in {op}")
    tt = pd.to_datetime(odf[tcol], errors="coerce")
    tt = tt[tt >= LOCAL_START[st.site]]
    if tt.dropna().empty:
        raise ValueError(f"No valid {tcol} at/after {LOCAL_START[st.site]} in {op}")
    finite_counts = {c: int(pd.to_numeric(odf[c], errors="coerce").notna().sum()) for c in finite_cols}
    return tt.min(), tt.max(), len(odf), len(odf.columns), finite_counts


def build_preflight() -> pd.DataFrame:
    rows = []
    obs_ranges: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {}
    for st in STATIONS.values():
        op = obs_path(st)
        row_obs = dict(site=st.site, station=st.name, station_key=st.key, kind=st.kind,
                       case="OBS", path=str(op), status="MISSING", detail="",
                       analysis_local_start=LOCAL_START[st.site])
        if op.exists():
            try:
                obs_start, obs_end, nr, nc, finite_counts = _read_obs_time_range(st)
                obs_ranges[st.key] = (obs_start, obs_end)
                row_obs.update(status="OK", n_rows=nr, n_cols=nc,
                               obs_local_start=obs_start, obs_local_end=obs_end,
                               local_start=obs_start, local_end=obs_end,
                               detail="finite_counts=" + ",".join(f"{k}:{v}" for k, v in finite_counts.items()))
            except Exception as e:
                row_obs.update(status="READ_ERROR", detail=str(e))
        rows.append(row_obs)

        for case in CASE_ORDER:
            base = case_station_dir(st, case)
            if base is None:
                rows.append(dict(site=st.site, station=st.name, station_key=st.key, kind=st.kind,
                                 case=case, path="", status="NOT_CONFIGURED",
                                 analysis_local_start=LOCAL_START[st.site],
                                 detail="case path intentionally unavailable"))
                continue
            domain = station_domain(st, case)
            row = dict(site=st.site, station=st.name, station_key=st.key, kind=st.kind,
                       case=case, path=str(base), domain=domain, status="READ_ERROR", detail="",
                       model_origin_utc=model_origin_utc(st.site, case),
                       analysis_local_start=LOCAL_START[st.site])
            try:
                # Surface validation uses WRF's canonical .TS diagnostics (T2/U10/V10/PSFC).
                # Sounding validation uses UU/VV/PR/TH profiles on true AGL heights.
                if st.kind == "surface":
                    ts_files = resolve_wrf_files(base, st.prefix, domain, "TS")
                    row["used_files_TS"] = ";".join(str(x) for x in ts_files)
                    if not ts_files:
                        row.update(status="MISSING_FILES", detail="Missing: TS")
                        rows.append(row)
                        continue
                    ts_arr, ts_meta = merge_surface_ts_files(ts_files, st, case)
                    common = _time_key(ts_arr[:, 1])
                    source_min = float(ts_meta["source_time_min"])
                    source_max = float(ts_meta["source_time_max"])
                    row.update(
                        raw_model_time_min=source_min,
                        raw_model_time_max=source_max,
                        formal_model_time_min=float(np.nanmin(common)),
                        formal_model_time_max=float(np.nanmax(common)),
                        n_common_model_times=len(common),
                    )
                else:
                    audits: Dict[str, Dict[str, object]] = {}
                    missing: List[str] = []
                    for suffix in ("UU", "VV", "PR", "TH"):
                        files = resolve_wrf_files(base, st.prefix, domain, suffix)
                        if not files:
                            missing.append(suffix)
                            row[f"used_files_{suffix}"] = ""
                            continue
                        a = inspect_variable_files(files)
                        audits[suffix] = a
                        row[f"used_files_{suffix}"] = a["used_files"]
                        row[f"header_lines_skipped_{suffix}"] = a["header_lines_skipped"]
                        row[f"raw_rows_{suffix}"] = a["raw_rows_total"]
                        row[f"unique_time_rows_{suffix}"] = a["unique_time_rows"]
                        row[f"duplicate_time_rows_removed_{suffix}"] = a["duplicate_time_rows_removed"]
                        row[f"raw_time_min_{suffix}"] = a["time_min"]
                        row[f"raw_time_max_{suffix}"] = a["time_max"]
                    if missing:
                        row.update(status="MISSING_FILES", detail="Missing: " + ",".join(missing))
                        rows.append(row)
                        continue

                    common = None
                    for suffix in ("UU", "VV", "PR", "TH"):
                        tk = np.asarray(audits[suffix]["time_keys"], dtype=float)
                        common = tk if common is None else np.intersect1d(common, tk)
                    if common is None or len(common) == 0:
                        row.update(status="TIME_ANOMALY", detail="UU/VV/PR/TH have no common model times")
                        rows.append(row)
                        continue
                    common = np.sort(np.unique(common))
                    source_min, source_max = float(common.min()), float(common.max())
                    start_h = formal_start_elapsed_h(st.site, case)
                    if start_h is not None:
                        common = common[common >= start_h - MODEL_TIME_WINDOW_TOL_H]
                    if common.size == 0:
                        row.update(status="TIME_ANOMALY", detail="No model rows remain after formal DA-start filter")
                        rows.append(row)
                        continue
                    row.update(
                        raw_model_time_min=source_min,
                        raw_model_time_max=source_max,
                        formal_model_time_min=float(common.min()),
                        formal_model_time_max=float(common.max()),
                        n_common_model_times=len(common),
                    )

                # Absolute time conversion ALWAYS uses the station-file clock origin.
                utc, local = model_hours_to_utc_local(st.site, case, common)
                formal_min, formal_max = float(np.nanmin(common)), float(np.nanmax(common))
                row.update(
                    formal_start_elapsed_h=formal_start_elapsed_h(st.site, case),
                    converted_utc_start=utc.min(), converted_utc_end=utc.max(),
                    converted_local_start=local.min(), converted_local_end=local.max(),
                    local_start=local.min(), local_end=local.max(),
                )

                hgt, zfile, zz, hsrc, fallback_hgt_m = resolve_height_files_for_case(st, case)
                hgt_value_m = fallback_hgt_m
                if hgt_value_m is None and hgt is not None:
                    try:
                        hv = _load_vector_file(hgt)
                        hgt_value_m = float(hv[0]) if hv.size else None
                    except Exception:
                        hgt_value_m = None
                if st.kind == "surface" and hgt_value_m is None:
                    try:
                        hgt_value_m = _surface_model_terrain_m(st, case, ts_files)
                        if hsrc.endswith("MISSING"):
                            hsrc = "TS_header_model_elevation"
                    except Exception:
                        pass
                row.update(
                    height_source=hsrc,
                    hgt_file="" if hgt is None else str(hgt),
                    hgt_value_m=hgt_value_m,
                    z_file="" if zfile is None else str(zfile),
                    zz_file="" if zz is None else str(zz),
                )

                obs_start, obs_end = obs_ranges.get(st.key, (pd.NaT, pd.NaT))
                row.update(obs_local_start=obs_start, obs_local_end=obs_end)
                if pd.notna(obs_start) and pd.notna(obs_end):
                    model_support_start = pd.Timestamp(local.min())
                    if st.kind == "sounding":
                        if SOUNDING_PROFILE_MODE == "ascent_aware":
                            model_support_start += pd.Timedelta(
                                minutes=SOUNDING_RELEASE_LEAD_MIN + 60.0*SOUNDING_TIME_INTERP_PAD_H
                            )
                        elif SOUNDING_PROFILE_MODE == "trailing_1h_mean":
                            model_support_start += pd.Timedelta(hours=SOUNDING_MODEL_WINDOW_H)
                        else:
                            model_support_start += pd.Timedelta(hours=SOUNDING_TIME_INTERP_PAD_H)
                    overlap_start = max(pd.Timestamp(LOCAL_START[st.site]), pd.Timestamp(obs_start), model_support_start)
                    overlap_end = min(pd.Timestamp(obs_end), pd.Timestamp(local.max()))
                    row.update(
                        validation_model_support_start_local=model_support_start,
                        actual_overlap_start_local=overlap_start,
                        actual_overlap_end_local=overlap_end,
                        actual_overlap_h=max(0.0, (overlap_end-overlap_start).total_seconds()/3600.0),
                    )
                else:
                    overlap_start = overlap_end = pd.NaT

                status = "OK"
                problems: List[str] = []
                if st.kind == "sounding" and (zz is None or (hgt is None and fallback_hgt_m is None)):
                    status = "MISSING_HEIGHT"
                    problems.append("sounding requires zz plus either hgt file or validated MATLAB hgt fallback")
                if not np.isfinite(formal_min) or not np.isfinite(formal_max) or formal_max < formal_min:
                    status = "TIME_ANOMALY"
                    problems.append("invalid formal model-time range")
                if pd.notna(overlap_start) and pd.notna(overlap_end) and overlap_end < overlap_start:
                    status = "NO_OVERLAP"
                    problems.append("no OBS/WRF overlap after absolute UTC->LT conversion")
                detail_parts = [
                    "searched=" + " + ".join(str(d) for d in wrf_search_dirs(base)),
                    f"domain={domain}",
                    f"height_source={hsrc}",
                    f"file_time_origin_utc={model_origin_utc(st.site, case)}",
                    f"formal_start_elapsed_h={formal_start_elapsed_h(st.site, case)}",
                    ("surface=.TS T2/U10/V10/PSFC" if st.kind == "surface" else f"sounding={SOUNDING_PROFILE_MODE}, AGL=zz-hgt"),
                ] + problems
                row.update(status=status, detail="; ".join(detail_parts))
            except Exception as e:
                row.update(status="READ_ERROR", detail=str(e))
            rows.append(row)
    return pd.DataFrame(rows)


def available_cases(preflight: pd.DataFrame, station_key: str) -> List[str]:
    g = preflight[(preflight.station_key == station_key) & (preflight.case.isin(CASE_ORDER))]
    ok = set(g.loc[g.status == "OK", "case"])
    return [c for c in CASE_ORDER if c in ok]


# =============================================================================
# 3. BASIC METRICS
# =============================================================================
def angular_difference_deg(sim, obs):
    return (np.asarray(sim, float) - np.asarray(obs, float) + 180.0) % 360.0 - 180.0


def circular_corr_deg(a_deg, b_deg):
    a = np.deg2rad(np.asarray(a_deg, float)); b = np.deg2rad(np.asarray(b_deg, float))
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    a, b = a[m], b[m]
    a0 = np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a)))
    b0 = np.arctan2(np.mean(np.sin(b)), np.mean(np.cos(b)))
    sa, sb = np.sin(a-a0), np.sin(b-b0)
    den = math.sqrt(float(np.sum(sa**2) * np.sum(sb**2)))
    return np.nan if den == 0 else float(np.sum(sa*sb)/den)


def scalar_metrics(obs, sim):
    o, s = np.asarray(obs, float), np.asarray(sim, float)
    m = np.isfinite(o) & np.isfinite(s); o, s = o[m], s[m]
    if len(o) == 0:
        return dict(N=0, MAE=np.nan, RMSE=np.nan, MBE=np.nan, r=np.nan)
    e = s-o
    r = np.corrcoef(o, s)[0,1] if len(o) >= 3 and np.std(o)>0 and np.std(s)>0 else np.nan
    return dict(N=len(o), MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e**2)), MBE=np.mean(e), r=r)


def direction_metrics(obs, sim):
    o, s = np.asarray(obs, float), np.asarray(sim, float)
    m = np.isfinite(o) & np.isfinite(s); o, s = o[m], s[m]
    if len(o) == 0:
        return dict(N=0, MAE=np.nan, RMSE=np.nan, MBE=np.nan, r=np.nan)
    e = angular_difference_deg(s, o)
    return dict(N=len(o), MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e**2)), MBE=np.mean(e), r=circular_corr_deg(o,s))


# =============================================================================
# 4. MODEL READING
# =============================================================================
def load_z_agl(st: StationCfg, case: str, nlev: int) -> Optional[np.ndarray]:
    """Read true AGL mass-level heights using the MATLAB/NCL ``zz - hgt`` rule."""
    hgtp, _zp, zzp, _source, fallback_hgt_m = resolve_height_files_for_case(st, case)
    if zzp is None:
        return None
    if hgtp is not None:
        hgtv = _load_vector_file(hgtp)
        if hgtv.size < 1:
            return None
        hgt = float(hgtv[0])
    elif fallback_hgt_m is not None:
        hgt = float(fallback_hgt_m)
    else:
        return None
    zz = _load_vector_file(zzp)
    if zz.size == nlev + 1:
        zz = 0.5 * (zz[:-1] + zz[1:])
    elif zz.size > nlev:
        zz = zz[:nlev]
    if zz.size != nlev:
        return None
    return zz.astype(float) - hgt


def vertical_interp_matrix(values: np.ndarray, z_agl: np.ndarray, target_m: float) -> np.ndarray:
    z = np.asarray(z_agl, float)
    order = np.argsort(z); z = z[order]; v = values[:, order]
    if target_m < z[0] or target_m > z[-1]:
        return np.full(v.shape[0], np.nan)
    j = np.searchsorted(z, target_m)
    if j == 0:
        return v[:,0]
    if j >= len(z):
        return v[:,-1]
    z0, z1 = z[j-1], z[j]
    w = (target_m-z0)/(z1-z0) if z1 != z0 else 0.0
    return v[:,j-1]*(1-w) + v[:,j]*w


def _ts_header_model_elevation_m(path: Path) -> Optional[float]:
    """Extract model-grid elevation from the WRF tslist .TS header, if present."""
    try:
        with path.open("r", errors="ignore") as f:
            for _ in range(8):
                line = f.readline()
                if not line:
                    break
                m = re.search(r"([-+]?\d+(?:\.\d+)?)\s*meters\b", line, flags=re.I)
                if m:
                    return float(m.group(1))
    except Exception:
        pass
    return None


def _surface_model_terrain_m(st: StationCfg, case: str, ts_files: List[Path]) -> float:
    """Get the WRF grid terrain at the station; prefer validated hgt, fallback to .TS header."""
    hgtp, _zp, _zzp, _source, fallback_hgt_m = resolve_height_files_for_case(st, case)
    if hgtp is not None:
        hv = _load_vector_file(hgtp)
        if hv.size and np.isfinite(hv[0]):
            return float(hv[0])
    if fallback_hgt_m is not None and np.isfinite(fallback_hgt_m):
        return float(fallback_hgt_m)
    for fp in ts_files:
        z = _ts_header_model_elevation_m(fp)
        if z is not None and np.isfinite(z):
            return float(z)
    raise ValueError(f"Cannot determine model terrain elevation for {st.key} {case}")


def merge_surface_ts_files(files: List[Path], st: StationCfg, case: str) -> Tuple[np.ndarray, Dict[str, object]]:
    """Merge WRF pfx.dNN.TS files by ts_hour (column 2), with root precedence."""
    if not files:
        raise FileNotFoundError("no .TS files found")
    arrays: List[np.ndarray] = []
    used: List[str] = []
    for fp in files:
        a = load_numeric_matrix(fp)
        if a.shape[1] < 10:
            raise ValueError(f"WRF .TS file needs >=10 numeric columns, got {a.shape} in {fp}")
        # Only the canonical first 10 columns are needed:
        # id, ts_hour, id_tsloc, ix, iy, T2, Q2, U10, V10, PSFC
        arrays.append(a[:, :10])
        used.append(str(fp))
    cat = np.vstack(arrays)
    finite = np.isfinite(cat[:, 1])
    cat = cat[finite]
    if cat.size == 0:
        raise ValueError("No finite ts_hour rows in WRF .TS files")
    key = _time_key(cat[:, 1])
    order = np.argsort(key, kind="mergesort")
    cat = cat[order]
    key = key[order]
    keep = np.r_[True, key[1:] != key[:-1]]
    merged = cat[keep]

    source_min = float(np.nanmin(merged[:, 1]))
    source_max = float(np.nanmax(merged[:, 1]))
    start_h = formal_start_elapsed_h(st.site, case)
    if start_h is not None:
        merged = merged[merged[:, 1] >= start_h - MODEL_TIME_WINDOW_TOL_H]
        if merged.size == 0:
            raise ValueError(f"No formal {case} .TS rows at/after file hour {start_h:g}")

    meta = {
        "used_files": ";".join(used),
        "source_time_min": source_min,
        "source_time_max": source_max,
        "formal_time_min": float(np.nanmin(merged[:, 1])),
        "formal_time_max": float(np.nanmax(merged[:, 1])),
        "formal_start_elapsed_h": start_h,
        "raw_rows_total": int(sum(len(a) for a in arrays)),
        "unique_formal_time_rows": int(len(merged)),
    }
    return merged, meta


def _pressure_at_station_elevation_hpa(
    psfc_pa: np.ndarray,
    t2_k: np.ndarray,
    q2_kgkg: np.ndarray,
    model_terrain_m: float,
    station_elev_m: float,
) -> np.ndarray:
    """Hydrostatically move WRF PSFC from model terrain to the actual station elevation.

    A near-surface virtual temperature based on WRF T2/Q2 is used.  This correction is
    deliberately small and transparent; raw PSFC is also retained in the saved data.
    """
    p = np.asarray(psfc_pa, float)
    t = np.asarray(t2_k, float)
    q = np.asarray(q2_kgkg, float)
    tv = t * (1.0 + 0.61 * np.where(np.isfinite(q), np.maximum(q, 0.0), 0.0))
    tv = np.where(np.isfinite(tv) & (tv > 150.0), tv, np.nan)
    dz = float(station_elev_m) - float(model_terrain_m)
    with np.errstate(over="ignore", invalid="ignore"):
        p_adj = p * np.exp(-9.80665 * dz / (287.05 * tv))
    return p_adj / 100.0


def surface_target_series(st: StationCfg, case: str) -> pd.DataFrame:
    """Return native-resolution WRF surface diagnostics comparable with surface OBS.

    Uses the canonical WRF tslist .TS variables rather than arbitrary model mass levels:
      - U10/V10 -> 10 m wind
      - T2      -> 2 m air temperature
      - PSFC    -> surface pressure
    PSFC is additionally adjusted from model terrain to the observed station elevation
    for the formal pressure comparison; raw PSFC remains in the output.
    """
    base = case_station_dir(st, case)
    if base is None:
        raise FileNotFoundError(f"{st.site} {case} is not configured")
    domain = station_domain(st, case)
    ts_files = resolve_wrf_files(base, st.prefix, domain, "TS")
    if not ts_files:
        searched = ";".join(str(d / f"{st.prefix}.{domain}.TS") for d in wrf_search_dirs(base))
        raise FileNotFoundError(
            f"Surface validation now requires WRF tslist .TS (T2/U10/V10/PSFC); searched {searched}"
        )
    a, meta = merge_surface_ts_files(ts_files, st, case)

    # README.tslist canonical columns:
    # 0=id, 1=ts_hour, 2=id_tsloc, 3=ix, 4=iy,
    # 5=T2(K), 6=Q2(kg/kg), 7=U10, 8=V10, 9=PSFC(Pa)
    t_h = a[:, 1]
    t2_k, q2, u10, v10, psfc_pa = a[:, 5], a[:, 6], a[:, 7], a[:, 8], a[:, 9]
    utc, local = model_hours_to_utc_local(st.site, case, t_h)

    station_elev = SURFACE_STATION_ELEV_M.get(st.key)
    if station_elev is None:
        raise KeyError(f"No actual station elevation configured for {st.key}")
    model_hgt = _surface_model_terrain_m(st, case, ts_files)
    p_raw_hpa = psfc_pa / 100.0
    p_station_hpa = _pressure_at_station_elevation_hpa(
        psfc_pa, t2_k, q2, model_hgt, float(station_elev)
    )
    p_compare = p_station_hpa if SURFACE_PRESSURE_ADJUST_TO_STATION_ELEV else p_raw_hpa

    out = pd.DataFrame({
        "time_utc": utc,
        "time_local": local,
        "model_elapsed_h": t_h,
        "U": u10,
        "V": v10,
        "WS": np.sqrt(u10*u10 + v10*v10),
        "WD": (270.0 - np.degrees(np.arctan2(v10, u10))) % 360.0,
        "T": t2_k - 273.15,
        "P": p_compare,
        "T2_K": t2_k,
        "Q2_kgkg": q2,
        "PSFC_raw_hPa": p_raw_hpa,
        "PSFC_at_station_elev_hPa": p_station_hpa,
        "model_terrain_m": model_hgt,
        "station_elev_m": float(station_elev),
        "terrain_minus_station_m": model_hgt - float(station_elev),
        "wrf_wind_height_agl_m": SURFACE_WRF_WIND_HEIGHT_M,
        "wrf_temp_height_agl_m": SURFACE_WRF_TEMP_HEIGHT_M,
    }).drop_duplicates("time_local").sort_values("time_local")
    out.attrs["surface_method"] = "WRF tslist .TS: U10/V10, T2, PSFC; PSFC adjusted to station elevation"
    out.attrs["reader_meta"] = meta
    return out


def interp_model_to_times(model: pd.DataFrame, times: pd.Series) -> pd.DataFrame:
    # Interpolate U/V/scalars in time ONLY inside the actual model range; no extrapolation.
    # WD is reconstructed from interpolated U/V and is never directly interpolated.
    xi = pd.to_datetime(times).astype("int64").to_numpy(float)
    xm = pd.to_datetime(model["time_local"]).astype("int64").to_numpy(float)
    out = pd.DataFrame({"time_local": pd.to_datetime(times).to_numpy()})
    inside = (xi >= np.nanmin(xm)) & (xi <= np.nanmax(xm))
    for col in ("U","V","T","P"):
        y = model[col].to_numpy(float); good = np.isfinite(xm) & np.isfinite(y)
        a = np.full(len(xi), np.nan)
        if good.sum() >= 2:
            a[inside] = np.interp(xi[inside], xm[good], y[good])
        elif good.sum() == 1:
            exact = inside & (xi == xm[good][0])
            a[exact] = y[good][0]
        out[col] = a
    out["WS"] = np.sqrt(out.U**2 + out.V**2)
    out["WD"] = (270.0 - np.degrees(np.arctan2(out.V, out.U))) % 360.0
    return out


def _elapsed_hour_from_local(site: str, case: str, t_local: pd.Timestamp) -> float:
    origin_local = model_origin_utc(site, case) + pd.Timedelta(hours=UTC_OFFSET_H)
    return (pd.Timestamp(t_local) - origin_local).total_seconds() / 3600.0


def _time_interp_profile(times_h: np.ndarray, values: np.ndarray, target_h: float) -> np.ndarray:
    """Interpolate every vertical model level to one target elapsed hour."""
    t = np.asarray(times_h, float)
    v = np.asarray(values, float)
    out = np.full(v.shape[1], np.nan, dtype=float)
    if not np.isfinite(target_h) or len(t) == 0:
        return out
    for j in range(v.shape[1]):
        y = v[:, j]
        good = np.isfinite(t) & np.isfinite(y)
        if good.sum() >= 2 and target_h >= np.nanmin(t[good]) and target_h <= np.nanmax(t[good]):
            out[j] = np.interp(target_h, t[good], y[good])
        elif good.sum() == 1 and abs(target_h - t[good][0]) <= MODEL_TIME_WINDOW_TOL_H:
            out[j] = y[good][0]
    return out


def model_profile_for_launch_trailing_mean(st: StationCfg, case: str, launch_local: pd.Timestamp) -> pd.DataFrame:
    """Legacy MATLAB-consistent trailing [launch-1 h, launch] mean profile."""
    launch_local = pd.Timestamp(launch_local)
    window_start = launch_local - pd.Timedelta(hours=SOUNDING_MODEL_WINDOW_H)
    window_end = launch_local
    start_h = _elapsed_hour_from_local(st.site, case, window_start)
    end_h = _elapsed_hour_from_local(st.site, case, window_end)

    mats, meta = load_case_station_matrices_window(st, case, start_h, end_h)
    nlev = min(a.shape[1] - 1 for a in mats.values())
    if nlev <= 0:
        raise ValueError(f"no vertical model levels for {st.key} {case}")
    for k in mats:
        mats[k] = mats[k][:, :nlev + 1]
    z = load_z_agl(st, case, nlev)
    if z is None:
        raise ValueError(f"hgt/zz missing or incompatible for {st.key} {case}")

    mean = {k: np.nanmean(a[:, 1:], axis=0) for k, a in mats.items()}
    u, v, p, th = mean["UU"], mean["VV"], mean["PR"], mean["TH"]
    p_hpa = p / 100.0 if np.nanmedian(np.abs(p)) > 2000 else p
    out = pd.DataFrame({
        "z_agl_m": z,
        "U": u, "V": v,
        "WS": np.sqrt(u*u + v*v),
        "WD": (270.0 - np.degrees(np.arctan2(v, u))) % 360.0,
        "THETA": th,
        "P": p_hpa,
    }).sort_values("z_agl_m")
    out.attrs["sampling_mode"] = "trailing_1h_mean"
    out.attrs["model_window_start_local"] = window_start
    out.attrs["model_window_end_local"] = window_end
    out.attrs["reader_meta"] = meta
    return out


def model_sounding_values_at_obs_heights(
    st: StationCfg,
    case: str,
    launch_local: pd.Timestamp,
    z_obs_agl_m: np.ndarray,
    mode: Optional[str] = None,
) -> pd.DataFrame:
    """Build a model-equivalent sounding at the observed AGL heights.

    ascent_aware:
        nominal synoptic time - 45 min is used as the approximate release time;
        each observation height is assigned release + z/ascent_rate.
    nominal_instantaneous:
        all heights use the nominal sounding time.
    trailing_1h_mean:
        old MATLAB [launch-1 h, launch] mean retained for sensitivity/legacy checks.
    """
    mode = str(mode or SOUNDING_PROFILE_MODE).strip().lower()
    zt = np.asarray(z_obs_agl_m, float)
    launch_local = pd.Timestamp(launch_local)

    if mode == "trailing_1h_mean":
        prof = model_profile_for_launch_trailing_mean(st, case, launch_local)
        ui = interp_profile(prof.z_agl_m, prof.U, zt)
        vi = interp_profile(prof.z_agl_m, prof.V, zt)
        return pd.DataFrame({
            "z_agl_m": zt,
            "sample_time_local": launch_local,
            "U": ui,
            "V": vi,
            "WS": np.sqrt(ui*ui + vi*vi),
            "WD": (270.0 - np.degrees(np.arctan2(vi, ui))) % 360.0,
            "THETA": interp_profile(prof.z_agl_m, prof.THETA, zt),
            "P": interp_profile(prof.z_agl_m, prof.P, zt),
        })

    if mode == "nominal_instantaneous":
        sample_times = np.array([launch_local] * len(zt), dtype="datetime64[ns]")
    elif mode == "ascent_aware":
        release = launch_local - pd.Timedelta(minutes=SOUNDING_RELEASE_LEAD_MIN)
        dt_s = np.maximum(zt, 0.0) / SOUNDING_ASCENT_RATE_MPS
        sample_times = np.array(
            [release + pd.Timedelta(seconds=float(x)) for x in dt_s],
            dtype="datetime64[ns]"
        )
    else:
        raise ValueError(f"Unknown SOUNDING_PROFILE_MODE={mode!r}")

    target_h = np.asarray([
        _elapsed_hour_from_local(st.site, case, pd.Timestamp(x)) for x in sample_times
    ], float)
    if not np.isfinite(target_h).any():
        raise ValueError("no finite target sounding times")

    start_h = float(np.nanmin(target_h) - SOUNDING_TIME_INTERP_PAD_H)
    end_h = float(np.nanmax(target_h) + SOUNDING_TIME_INTERP_PAD_H)
    mats, meta = load_case_station_matrices_window(st, case, start_h, end_h)
    nlev = min(a.shape[1] - 1 for a in mats.values())
    if nlev <= 0:
        raise ValueError(f"no vertical model levels for {st.key} {case}")
    for k in mats:
        mats[k] = mats[k][:, :nlev + 1]
    zmod = load_z_agl(st, case, nlev)
    if zmod is None:
        raise ValueError(f"hgt/zz missing or incompatible for {st.key} {case}")

    common_times = mats["UU"][:, 0].astype(float)
    rows = []
    for z_target, thour, tloc in zip(zt, target_h, sample_times):
        vals_at_t: Dict[str, np.ndarray] = {}
        for key in ("UU", "VV", "PR", "TH"):
            vals_at_t[key] = _time_interp_profile(common_times, mats[key][:, 1:], float(thour))
        u = interp_profile(zmod, vals_at_t["UU"], np.asarray([z_target]))[0]
        v = interp_profile(zmod, vals_at_t["VV"], np.asarray([z_target]))[0]
        pr = interp_profile(zmod, vals_at_t["PR"], np.asarray([z_target]))[0]
        theta = interp_profile(zmod, vals_at_t["TH"], np.asarray([z_target]))[0]
        p_hpa = pr / 100.0 if np.isfinite(pr) and abs(pr) > 2000 else pr
        rows.append(dict(
            z_agl_m=float(z_target),
            sample_time_local=pd.Timestamp(tloc),
            U=u, V=v,
            WS=np.sqrt(u*u + v*v) if np.isfinite(u) and np.isfinite(v) else np.nan,
            WD=(270.0 - np.degrees(np.arctan2(v, u))) % 360.0 if np.isfinite(u) and np.isfinite(v) else np.nan,
            THETA=theta,
            P=p_hpa,
        ))
    out = pd.DataFrame(rows)
    out.attrs["sampling_mode"] = mode
    out.attrs["reader_meta"] = meta
    return out


def model_profile_for_launch(st: StationCfg, case: str, launch_local: pd.Timestamp) -> pd.DataFrame:
    """Compatibility wrapper returning a model profile on native model heights.

    For legacy callers this keeps the old trailing-1h profile.  Formal sounding
    validation below uses model_sounding_values_at_obs_heights(), which supports the
    ascent-aware method and exact observed AGL levels.
    """
    return model_profile_for_launch_trailing_mean(st, case, launch_local)


# =============================================================================
# 5. OBS READERS
# =============================================================================
def load_surface_obs(st: StationCfg) -> pd.DataFrame:
    p = obs_path(st); df = pd.read_csv(p)
    df["time_utc"] = pd.to_datetime(df["time_utc"], errors="coerce")
    df["time_local"] = pd.to_datetime(df["time_local"], errors="coerce")
    df = df.dropna(subset=["time_local"])
    df = df[df.time_local >= LOCAL_START[st.site]].copy().sort_values("time_local")
    df = df.rename(columns={"ws_mps":"OBS_WS", "wd_deg":"OBS_WD", "temp_C":"OBS_T", "pressure_hPa":"OBS_P"})

    # NCEI Global Hourly does not encode station-specific sensor heights in WND/TMP.
    # Record the applicable Chinese/WMO standard exposure used for the model match.
    df["OBS_wind_height_agl_m_nominal"] = SURFACE_OBS_WIND_HEIGHT_M
    df["OBS_temp_height_agl_m_nominal"] = SURFACE_OBS_TEMP_NOMINAL_HEIGHT_M
    df["OBS_station_elev_m"] = SURFACE_STATION_ELEV_M.get(st.key, np.nan)
    df["OBS_height_basis"] = "CMA/WMO standard exposure; exact NCEI sensor height not encoded"
    return df


def load_sounding_obs(st: StationCfg) -> pd.DataFrame:
    p = obs_path(st); df = pd.read_csv(p)
    df["launch_utc"] = pd.to_datetime(df["launch_utc"], errors="coerce")
    df["launch_local"] = pd.to_datetime(df["launch_local"], errors="coerce")
    df = df.dropna(subset=["launch_local"])
    df = df[df.launch_local >= LOCAL_START[st.site]].copy()
    return df


# =============================================================================
# 6. SURFACE VALIDATION
# =============================================================================
def process_surface_station(st: StationCfg, cases: List[str]) -> Tuple[pd.DataFrame,pd.DataFrame]:
    """Surface validation with native-resolution WRF curves and OBS-time metrics."""
    obs = load_surface_obs(st)

    keep_obs = [
        "time_utc", "time_local", "OBS_WS", "OBS_WD", "OBS_T", "OBS_P",
        "station_pressure_hPa", "slp_hPa", "pressure_source", "report_type", "reports_merged",
        "OBS_wind_height_agl_m_nominal", "OBS_temp_height_agl_m_nominal",
        "OBS_station_elev_m", "OBS_height_basis", "source",
    ]
    keep_obs = [c for c in keep_obs if c in obs.columns]
    merged = obs[keep_obs].copy()

    model_ranges: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    native_by_case: Dict[str, pd.DataFrame] = {}
    terrain_rows: List[Dict[str, object]] = []

    for case in cases:
        m = surface_target_series(st, case)
        native_by_case[case] = m
        model_ranges.append((pd.Timestamp(m.time_local.min()), pd.Timestamp(m.time_local.max())))

        # Save the native WRF time series BEFORE interpolation to sparse OBS times.
        m.to_csv(
            DATA_DIR / f"surface_{st.key}_{case}_WRF_native.csv",
            index=False, encoding="utf-8-sig"
        )

        terrain_rows.append(dict(
            site=st.site,
            station=st.name,
            station_key=st.key,
            case=case,
            station_elev_m=float(m["station_elev_m"].iloc[0]),
            model_terrain_m=float(m["model_terrain_m"].iloc[0]),
            terrain_minus_station_m=float(m["terrain_minus_station_m"].iloc[0]),
            wind_comparison="OBS nominal 10 m AGL vs WRF U10/V10 10 m AGL",
            temperature_comparison="OBS screen-level (~1.5 m nominal) vs WRF T2 (2 m AGL)",
            pressure_comparison=(
                "OBS station pressure vs WRF PSFC hydrostatically adjusted to actual station elevation"
                if SURFACE_PRESSURE_ADJUST_TO_STATION_ELEV else
                "OBS station pressure vs raw WRF PSFC at model terrain"
            ),
        ))

        # Only metrics/matched cache are resampled to the actual OBS timestamps.
        im = interp_model_to_times(m, merged.time_local)
        for var in ("WS", "WD", "T", "P"):
            merged[f"{case}_{var}"] = im[var].to_numpy()

    # Common evaluation support across OBS and all available model cases.
    if model_ranges:
        lo = max([pd.Timestamp(LOCAL_START[st.site])] + [x[0] for x in model_ranges])
        hi = min([pd.Timestamp(obs.time_local.max())] + [x[1] for x in model_ranges])
        merged = merged[(merged.time_local >= lo) & (merged.time_local <= hi)].copy()
    else:
        lo = pd.Timestamp(LOCAL_START[st.site]); hi = pd.Timestamp(obs.time_local.max())

    if terrain_rows:
        pd.DataFrame(terrain_rows).to_csv(
            DATA_DIR / f"surface_{st.key}_terrain_height_audit.csv",
            index=False, encoding="utf-8-sig"
        )

    metrics = []
    obs_col = {"WS":"OBS_WS", "WD":"OBS_WD", "T":"OBS_T", "P":"OBS_P"}
    for var in ("WS", "WD", "T", "P"):
        cols = [obs_col[var]] + [f"{c}_{var}" for c in cases]
        common = merged[cols].dropna()
        for case in cases:
            met = (
                direction_metrics(common[obs_col[var]], common[f"{case}_{var}"])
                if var == "WD" else
                scalar_metrics(common[obs_col[var]], common[f"{case}_{var}"])
            )
            metrics.append(dict(
                site=st.site, station=st.name, station_key=st.key, kind="surface", variable=var,
                case=case, support="common OBS timestamps across all available cases",
                start_local=merged.time_local.min(), end_local=merged.time_local.max(),
                model_temporal_resolution="native for plot; interpolated only to OBS timestamps for metrics",
                **met
            ))

    # Plot: OBS at its REAL sampling times; WRF at its NATIVE station-output resolution.
    labels = [
        ("WS", "Wind speed (m s$^{-1}$)"),
        # Plot WD on a compass axis centered at north.  The plotting transform
        # moves the 0/360 discontinuity from N to S, which avoids artificial
        # vertical jumps when the flow oscillates around northerly directions.
        ("WD", "Wind direction"),
        ("T", "Temperature (°C)"),
        ("P", "Pressure at station elevation (hPa)" if SURFACE_PRESSURE_ADJUST_TO_STATION_ELEV else "Surface pressure (hPa)"),
    ]
    fig, axs = plt.subplots(4, 1, figsize=(12.2, 10.6), sharex=True, constrained_layout=True)
    obs_plot = obs[(obs.time_local >= lo) & (obs.time_local <= hi)].copy()
    def _wd_compass_plot_values(values):
        """Map meteorological WD [0,360) to [-180,180) for a N-centered compass axis.

        Tick interpretation after this transform:
          -180 S, -135 SW, -90 W, -45 NW, 0 N, 45 NE, 90 E, 135 SE, 180 S.
        This is a plotting-only transform; saved WD values and all metrics remain in
        the original meteorological 0--360 degree convention.
        """
        a = np.asarray(values, dtype=float)
        return (a + 180.0) % 360.0 - 180.0

    for ax, (var, ylab) in zip(axs, labels):
        # Scatter only: do not imply unobserved values between sparse reports.
        if var == "WD":
            obs_y = _wd_compass_plot_values(obs_plot[obs_col[var]])
        else:
            obs_y = obs_plot[obs_col[var]]
        ax.scatter(
            obs_plot.time_local, obs_y,
            s=20, marker="o", facecolors="black", edgecolors="black",
            linewidths=0.3, label="OBS", zorder=5
        )
        for case in cases:
            m = native_by_case[case]
            q = m[(m.time_local >= lo) & (m.time_local <= hi)]
            if var == "WD":
                y = _wd_compass_plot_values(q[var])
                # Break the line at the remaining S/S wrap to avoid drawing an
                # artificial near-vertical segment across the full compass axis.
                y = np.asarray(y, dtype=float).copy()
                if y.size > 1:
                    wrap = np.r_[False, np.abs(np.diff(y)) > 180.0]
                    y[wrap] = np.nan
                ax.plot(q.time_local, y, label=case, **CASE_STYLE[case])
            else:
                ax.plot(q.time_local, q[var], label=case, **CASE_STYLE[case])
        ax.set_ylabel(ylab)
        ax.grid(alpha=.22)
        if var == "WD":
            ax.set_ylim(-180, 180)
            ax.set_yticks([-180, -135, -90, -45, 0, 45, 90, 135, 180])
            ax.set_yticklabels(["S", "SW", "W", "NW", "N", "NE", "E", "SE", "S"])
    axs[0].legend(ncol=min(5, 1+len(cases)), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.26))
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    axs[-1].set_xlabel("Local time (UTC+8)")
    fig.suptitle(f"{st.site} - {st.name} surface station")
    fig.savefig(ALL_PLOT_DIR / f"surface_{st.key}_timeseries.png", dpi=PNG_DPI, bbox_inches="tight")
    fig.savefig(ALL_PLOT_DIR / f"surface_{st.key}_timeseries.pdf", bbox_inches="tight")
    plt.close(fig)
    return merged, pd.DataFrame(metrics)


# =============================================================================
# 7. SOUNDING VALIDATION
# =============================================================================
def interp_profile(z_src, y_src, z_tgt):
    z=np.asarray(z_src,float); y=np.asarray(y_src,float); zt=np.asarray(z_tgt,float)
    m=np.isfinite(z)&np.isfinite(y); z,y=z[m],y[m]
    if len(z)<2: return np.full(len(zt),np.nan)
    order=np.argsort(z); z,y=z[order],y[order]
    out=np.full(len(zt),np.nan); inside=(zt>=z[0])&(zt<=z[-1]); out[inside]=np.interp(zt[inside],z,y)
    return out


def process_sounding_station(
    st: StationCfg,
    cases: List[str],
    launch_start_local: Optional[pd.Timestamp] = None,
    launch_end_local: Optional[pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    obs_all = load_sounding_obs(st)
    all_match: List[pd.DataFrame] = []
    all_metrics: List[Dict[str, object]] = []

    launches = sorted(pd.to_datetime(obs_all.launch_local.dropna().unique()))
    if launch_start_local is not None:
        launches = [x for x in launches if pd.Timestamp(x) >= pd.Timestamp(launch_start_local)]
    if launch_end_local is not None:
        launches = [x for x in launches if pd.Timestamp(x) <= pd.Timestamp(launch_end_local)]

    if not launches:
        warnings.warn(
            f"{st.key}: no observed sounding launch lies inside the common actual OBS/WRF overlap "
            f"{launch_start_local} .. {launch_end_local}"
        )
        return pd.DataFrame(), pd.DataFrame()

    print(
        f"[SOUNDING] {st.key}: {len(launches)} launch(es) in common support "
        f"{launches[0]} -> {launches[-1]}"
    )

    for launch in launches:
        launch = pd.Timestamp(launch)
        g = obs_all[obs_all.launch_local == launch].copy()
        if g.empty:
            continue

        # Use the lowest reported geometric height as the observed station-level MSL
        # reference, then compare only within the shared vertical support.
        surface_msl = float(pd.to_numeric(g["HGHT"], errors="coerce").min())
        g["z_agl_m"] = pd.to_numeric(g["HGHT"], errors="coerce") - surface_msl
        g = g[(g.z_agl_m >= 0) & (g.z_agl_m <= SOUNDING_MAX_AGL_M)].copy()
        g["OBS_WS"] = pd.to_numeric(g["ws_mps"], errors="coerce")
        g["OBS_WD"] = pd.to_numeric(g["DRCT"], errors="coerce")
        g["OBS_THETA"] = pd.to_numeric(g["THTA"], errors="coerce")
        g["OBS_P"] = pd.to_numeric(g["PRES"], errors="coerce")
        matched = g[["launch_utc", "launch_local", "z_agl_m", "OBS_WS", "OBS_WD", "OBS_THETA", "OBS_P"]].copy()

        # Build a model-equivalent profile at the EXACT observed AGL heights.
        # Main mode is ascent-aware; no MSL-height comparison is used.
        launch_profiles: Dict[str, pd.DataFrame] = {}
        failed = False
        zt = matched.z_agl_m.to_numpy(float)
        for case in cases:
            try:
                launch_profiles[case] = model_sounding_values_at_obs_heights(
                    st, case, launch, zt, mode=SOUNDING_PROFILE_MODE
                )
            except Exception as e:
                warnings.warn(f"{st.key} {case} {launch}: {e}; launch skipped for all cases")
                failed = True
                break
        if failed:
            launch_profiles.clear()
            gc.collect()
            continue

        for case in cases:
            prof = launch_profiles[case]
            matched[f"{case}_WS"] = prof["WS"].to_numpy(float)
            matched[f"{case}_WD"] = prof["WD"].to_numpy(float)
            matched[f"{case}_THETA"] = prof["THETA"].to_numpy(float)
            matched[f"{case}_P"] = prof["P"].to_numpy(float)
            # Save the effective model sampling time used at each height; this makes the
            # ascent-aware approximation auditable by Code 2 and by the manuscript record.
            matched[f"{case}_sample_time_local"] = pd.to_datetime(prof["sample_time_local"]).to_numpy()

        for var in ("WS", "WD", "THETA", "P"):
            cols = [f"OBS_{var}"] + [f"{c}_{var}" for c in cases]
            common = matched[cols].dropna()
            for case in cases:
                met = (
                    direction_metrics(common[f"OBS_{var}"], common[f"{case}_{var}"])
                    if var == "WD"
                    else scalar_metrics(common[f"OBS_{var}"], common[f"{case}_{var}"])
                )
                if met["N"] < MIN_SOUNDING_POINTS_FOR_METRICS:
                    met = {k: (0 if k == "N" else np.nan) for k in met}
                all_metrics.append(dict(
                    site=st.site, station=st.name, station_key=st.key, kind="sounding",
                    launch_utc=pd.to_datetime(g.launch_utc.iloc[0]), launch_local=launch,
                    variable=var, case=case,
                    support="common launch + common heights across all available cases",
                    model_window=SOUNDING_PROFILE_MODE,
                    release_lead_min=(SOUNDING_RELEASE_LEAD_MIN if SOUNDING_PROFILE_MODE == "ascent_aware" else np.nan),
                    ascent_rate_mps=(SOUNDING_ASCENT_RATE_MPS if SOUNDING_PROFILE_MODE == "ascent_aware" else np.nan),
                    **met,
                ))

        fig, axs = plt.subplots(1, 4, figsize=(15.6, 5.0), sharey=True, constrained_layout=True)
        defs = [
            ("WS", "Wind speed (m s$^{-1}$)"),
            ("WD", "Wind direction (°)"),
            ("THETA", "Potential temperature (K)"),
            ("P", "Pressure (hPa)"),
        ]
        for ax, (var, xlab) in zip(axs, defs):
            ax.plot(matched[f"OBS_{var}"], matched.z_agl_m, "o-", ms=3.4, label="OBS", **OBS_STYLE)
            for case in cases:
                ax.plot(matched[f"{case}_{var}"], matched.z_agl_m, label=case, **CASE_STYLE[case])
            ax.set_xlabel(xlab)
            ax.grid(alpha=.22)
            ax.set_ylim(0, SOUNDING_MAX_AGL_M)
            if var == "WD":
                ax.set_xlim(0, 360)
                ax.set_xticks([0, 90, 180, 270, 360])
        axs[0].set_ylabel("Height AGL (m)")
        axs[0].legend(frameon=False, fontsize=9)
        lt = launch
        ut = pd.to_datetime(g.launch_utc.iloc[0])
        fig.suptitle(
            f"{st.site} - {st.name} sounding | {lt:%Y-%m-%d %H:%M} LT (UTC+8) | "
            f"{ut:%Y-%m-%d %H:%M} UTC"
        )
        tag = lt.strftime("%Y%m%d_%H%M_LT")
        fig.savefig(ALL_PLOT_DIR / f"sounding_{st.key}_{tag}.png", dpi=PNG_DPI, bbox_inches="tight")
        fig.savefig(ALL_PLOT_DIR / f"sounding_{st.key}_{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
        all_match.append(matched)

        launch_profiles.clear()
        gc.collect()

    return (
        pd.concat(all_match, ignore_index=True) if all_match else pd.DataFrame(),
        pd.DataFrame(all_metrics),
    )


# =============================================================================
# 8. SUMMARIES / DA IMPROVEMENT
# =============================================================================
def metric_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty: return pd.DataFrame()
    # Surface has one line/case/variable; sounding is summarized across launches.
    rows=[]
    for keys,g in metrics.groupby(["site","station","station_key","kind","variable","case"],dropna=False):
        row=dict(zip(["site","station","station_key","kind","variable","case"],keys))
        row["n_groups"]=len(g)
        for c in ("N","MAE","RMSE","MBE","r"):
            x=pd.to_numeric(g[c],errors="coerce")
            row[f"{c}_mean"]=x.mean(); row[f"{c}_median"]=x.median(); row[f"{c}_min"]=x.min(); row[f"{c}_max"]=x.max()
        rows.append(row)
    return pd.DataFrame(rows)


def da_improvement(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty: return pd.DataFrame()
    pairs=[("WRF","WRF-DA"),("SRTM-WRF","SRTM-WRF-DA")]
    group_cols=[c for c in ["site","station","station_key","kind","launch_local","variable"] if c in metrics.columns]
    rows=[]
    for key,g in metrics.groupby(group_cols,dropna=False):
        base=dict(zip(group_cols,key if isinstance(key,tuple) else (key,)))
        for no,da in pairs:
            a=g[g.case==no]; b=g[g.case==da]
            if a.empty or b.empty: continue
            r0=float(a.RMSE.iloc[0]); r1=float(b.RMSE.iloc[0])
            imp=np.nan if not np.isfinite(r0) or r0==0 else (r0-r1)/r0*100.0
            rows.append({**base,"pair":f"{no} -> {da}","RMSE_noDA":r0,"RMSE_DA":r1,"RMSE_improvement_pct":imp})
    return pd.DataFrame(rows)



# =============================================================================
# 8B. COMPLETE ERROR-METRIC FIGURES
# =============================================================================
VAR_LABEL = {
    "WS": "Wind speed",
    "WD": "Wind direction",
    "T": "Temperature",
    "THETA": "Potential temperature",
    "P": "Pressure",
}
VAR_UNIT = {
    "WS": r"m s$^{-1}$",
    "WD": "°",
    "T": "°C",
    "THETA": "K",
    "P": "hPa",
}


def _case_order_present(g: pd.DataFrame) -> List[str]:
    return [c for c in CASE_ORDER if c in set(g["case"].astype(str))]


def _station_order(g: pd.DataFrame) -> List[str]:
    keys = []
    for k in STATIONS:
        if k in set(g["station_key"].astype(str)):
            keys.append(k)
    for k in g["station_key"].dropna().astype(str).unique():
        if k not in keys:
            keys.append(k)
    return keys


def _bar_panel(ax, g: pd.DataFrame, value_col: str, variable: str, metric_name: str):
    if g.empty:
        ax.axis("off")
        return
    stations = _station_order(g)
    cases = _case_order_present(g)
    x = np.arange(len(stations), dtype=float)
    width = 0.82 / max(1, len(cases))
    offsets = (np.arange(len(cases)) - (len(cases)-1)/2.0) * width

    for j, case in enumerate(cases):
        vals = []
        for key in stations:
            q = g[(g.station_key == key) & (g.case == case)]
            vals.append(float(q[value_col].iloc[0]) if not q.empty else np.nan)
        style = CASE_STYLE.get(case, {})
        ax.bar(
            x + offsets[j], vals, width=width*0.92, label=case,
            color=style.get("color", None), alpha=0.88,
        )
    labels = []
    for key in stations:
        q = g[g.station_key == key]
        if q.empty:
            labels.append(key)
        else:
            labels.append(f"{q.site.iloc[0]}\n{q.station.iloc[0]}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    unit = VAR_UNIT.get(variable, "")
    ax.set_ylabel(f"{metric_name} ({unit})" if unit else metric_name)
    ax.set_title(VAR_LABEL.get(variable, variable))
    ax.grid(axis="y", alpha=.20)
    if metric_name == "r":
        ax.set_ylim(-1.0, 1.0)
        ax.axhline(0, color="0.5", lw=.8)
    if metric_name == "MBE":
        ax.axhline(0, color="0.5", lw=.8)


def plot_all_metric_matrices(summary: pd.DataFrame):
    if summary.empty:
        return
    METRIC_PLOT_DIR.mkdir(parents=True, exist_ok=True)

    for kind in ("surface", "sounding"):
        gkind = summary[summary.kind == kind].copy()
        if gkind.empty:
            continue
        variables = ["WS", "WD", "T", "P"] if kind == "surface" else ["WS", "WD", "THETA", "P"]

        # Figure A: RMSE + MAE
        fig, axs = plt.subplots(2, 4, figsize=(16.0, 8.0), constrained_layout=True)
        for j, var in enumerate(variables):
            gv = gkind[gkind.variable == var]
            _bar_panel(axs[0, j], gv, "RMSE_mean", var, "RMSE")
            _bar_panel(axs[1, j], gv, "MAE_mean", var, "MAE")
        handles, labels = axs[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, ncol=min(4, len(labels)), frameon=False,
                       loc="upper center", bbox_to_anchor=(0.5, 1.02))
        fig.suptitle(f"All {kind} validation errors: RMSE and MAE", y=1.055)
        fig.savefig(METRIC_PLOT_DIR / f"ALL_{kind}_RMSE_MAE.png", dpi=PNG_DPI, bbox_inches="tight")
        fig.savefig(METRIC_PLOT_DIR / f"ALL_{kind}_RMSE_MAE.pdf", bbox_inches="tight")
        plt.close(fig)

        # Figure B: MBE + correlation
        fig, axs = plt.subplots(2, 4, figsize=(16.0, 8.0), constrained_layout=True)
        for j, var in enumerate(variables):
            gv = gkind[gkind.variable == var]
            _bar_panel(axs[0, j], gv, "MBE_mean", var, "MBE")
            _bar_panel(axs[1, j], gv, "r_mean", var, "r")
        handles, labels = axs[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, ncol=min(4, len(labels)), frameon=False,
                       loc="upper center", bbox_to_anchor=(0.5, 1.02))
        fig.suptitle(f"All {kind} validation errors: MBE and correlation", y=1.055)
        fig.savefig(METRIC_PLOT_DIR / f"ALL_{kind}_MBE_r.png", dpi=PNG_DPI, bbox_inches="tight")
        fig.savefig(METRIC_PLOT_DIR / f"ALL_{kind}_MBE_r.pdf", bbox_inches="tight")
        plt.close(fig)


def plot_all_da_improvement(imp: pd.DataFrame):
    if imp.empty:
        return
    METRIC_PLOT_DIR.mkdir(parents=True, exist_ok=True)

    var_order = [v for v in ["WS", "WD", "T", "THETA", "P"] if v in set(imp.variable)]
    pair_color = {
        "WRF -> WRF-DA": CASE_STYLE["WRF-DA"]["color"],
        "SRTM-WRF -> SRTM-WRF-DA": CASE_STYLE["SRTM-WRF-DA"]["color"],
    }
    for var in var_order:
        g = imp[imp.variable == var].copy()
        if g.empty:
            continue
        g["launch_local"] = pd.to_datetime(g.get("launch_local"), errors="coerce")
        def make_label(r):
            st = f"{r['site']} {r['station']}"
            if pd.notna(r.get("launch_local")):
                st += f" | {pd.Timestamp(r['launch_local']):%m-%d %H:%M}"
            short_pair = "WRF→WRF-DA" if str(r["pair"]).startswith("WRF ->") else "SRTM→SRTM-DA"
            return f"{st} | {short_pair}"
        g["label"] = g.apply(make_label, axis=1)
        g = g.sort_values(["site", "station", "launch_local", "pair"], na_position="first")

        h = max(4.2, 0.40*len(g) + 1.8)
        fig, ax = plt.subplots(figsize=(10.5, h), constrained_layout=True)
        y = np.arange(len(g))
        colors = [pair_color.get(p, "0.55") for p in g["pair"]]
        vals = pd.to_numeric(g["RMSE_improvement_pct"], errors="coerce").to_numpy(float)
        ax.barh(y, vals, color=colors, alpha=.88)
        ax.axvline(0, color="0.25", lw=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(g["label"], fontsize=9)
        ax.set_xlabel("RMSE improvement after DA (%)")
        ax.set_title(f"All DA RMSE changes — {VAR_LABEL.get(var, var)}")
        ax.grid(axis="x", alpha=.20)
        for yi, val in zip(y, vals):
            if np.isfinite(val):
                ax.text(val, yi, f" {val:+.1f}%", va="center",
                        ha="left" if val >= 0 else "right", fontsize=8.5)
        fig.savefig(METRIC_PLOT_DIR / f"ALL_DA_RMSE_improvement_{var}.png",
                    dpi=PNG_DPI, bbox_inches="tight")
        fig.savefig(METRIC_PLOT_DIR / f"ALL_DA_RMSE_improvement_{var}.pdf",
                    bbox_inches="tight")
        plt.close(fig)


def build_vertical_level_audit() -> pd.DataFrame:
    """Save the ACTUAL WRF mass-level heights for every available station/case.

    No fixed assumptions such as "column 2 = 5 m" or "column 4 = 14 m" are used.
    File data column j+2 corresponds to mass level j+1, whose AGL height is zz-hgt.
    """
    rows: List[Dict[str, object]] = []
    for st in STATIONS.values():
        for case in CASE_ORDER:
            base = case_station_dir(st, case)
            if base is None:
                continue
            domain = station_domain(st, case)
            files = resolve_wrf_files(base, st.prefix, domain, "UU")
            if not files:
                continue
            try:
                ncols = first_row_ncols(files[0])
                nlev = max(0, ncols - 1)
                if nlev <= 0:
                    continue
                z_agl = load_z_agl(st, case, nlev)
                if z_agl is None:
                    continue
                hgtp, _zp, _zzp, hsrc, fallback_hgt_m = resolve_height_files_for_case(st, case)
                if hgtp is not None:
                    hv = _load_vector_file(hgtp)
                    hgt = float(hv[0]) if hv.size else np.nan
                elif fallback_hgt_m is not None:
                    hgt = float(fallback_hgt_m)
                else:
                    hgt = np.nan
                for j, zagl in enumerate(np.asarray(z_agl, float)):
                    rows.append(dict(
                        site=st.site,
                        station=st.name,
                        station_key=st.key,
                        case=case,
                        domain=domain,
                        level_index=j+1,
                        data_column=j+2,
                        z_agl_m=float(zagl),
                        z_msl_m=(float(zagl+hgt) if np.isfinite(hgt) else np.nan),
                        model_terrain_m=hgt,
                        height_source=hsrc,
                        uu_file=str(files[0]),
                    ))
            except Exception as e:
                rows.append(dict(
                    site=st.site, station=st.name, station_key=st.key, case=case,
                    domain=domain, error=str(e)
                ))
    return pd.DataFrame(rows)


def write_saved_data_manifest():
    rows = []
    for p in sorted(DATA_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(p)
            rec = {"file": p.name, "rows": len(df), "columns": ";".join(df.columns)}
            if "time_local" in df.columns:
                t = pd.to_datetime(df["time_local"], errors="coerce")
                rec["time_start_local"] = t.min()
                rec["time_end_local"] = t.max()
            if "launch_local" in df.columns:
                t = pd.to_datetime(df["launch_local"], errors="coerce")
                rec["launch_start_local"] = t.min()
                rec["launch_end_local"] = t.max()
                rec["n_launches"] = int(t.nunique())
            rows.append(rec)
        except Exception as e:
            rows.append({"file": p.name, "read_error": str(e)})
    pd.DataFrame(rows).to_csv(DATA_DIR / "00_saved_data_manifest.csv",
                              index=False, encoding="utf-8-sig")


def common_case_overlap_from_preflight(
    preflight: pd.DataFrame, station_key: str, cases: List[str]
) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """Common actual local-time support across all readable cases for one station."""
    g = preflight[
        (preflight.station_key == station_key)
        & (preflight.case.isin(cases))
        & (preflight.status == "OK")
    ].copy()
    if g.empty:
        return None, None
    starts = pd.to_datetime(g["actual_overlap_start_local"], errors="coerce").dropna()
    ends = pd.to_datetime(g["actual_overlap_end_local"], errors="coerce").dropna()
    if starts.empty or ends.empty:
        return None, None
    lo, hi = pd.Timestamp(starts.max()), pd.Timestamp(ends.min())
    if hi < lo:
        return None, None
    return lo, hi


# =============================================================================
# 9. MAIN
# =============================================================================
def main(preflight_only: bool = False):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ALL_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # PRE-FLIGHT FIRST, before any scientific plot/statistic.
    pf=build_preflight(); pf.to_csv(PREFLIGHT_CSV,index=False,encoding="utf-8-sig")
    vertical_audit = build_vertical_level_audit()
    vertical_audit.to_csv(OUTPUT_DIR / "00_vertical_level_audit.csv", index=False, encoding="utf-8-sig")
    print("\n=== PRE-FLIGHT DATA AUDIT ===")
    show_cols=[
        "site","station","kind","case","status","domain",
        "raw_model_time_min","raw_model_time_max","formal_model_time_min","formal_model_time_max","formal_start_elapsed_h",
        "converted_utc_start","converted_utc_end",
        "converted_local_start","converted_local_end",
        "analysis_local_start","obs_local_start","obs_local_end","validation_model_support_start_local","actual_overlap_start_local","actual_overlap_end_local",
        "used_files_TS","used_files_UU","used_files_VV","used_files_PR","used_files_TH",
        "height_source","hgt_value_m","hgt_file","zz_file","detail"
    ]
    print(pf.reindex(columns=show_cols).to_string(index=False))
    print(f"\nAudit written: {PREFLIGHT_CSV}")
    bad=pf[~pf.status.isin(["OK","NOT_CONFIGURED"])]
    if not bad.empty:
        print("\n[WARNING] Found missing/read-error/time-overlap inputs. They are recorded above and affected cases will be skipped.")
    if preflight_only:
        print("\n[PRE-FLIGHT ONLY] No validation plots or metrics were generated in this run.")
        return

    all_surface_metrics=[]; all_sounding_metrics=[]
    for st in STATIONS.values():
        op=pf[(pf.station_key==st.key)&(pf.case=="OBS")]
        if op.empty or op.status.iloc[0] != "OK":
            print(f"[SKIP] {st.key}: observation file not ready")
            continue
        cases=available_cases(pf,st.key)
        if not cases:
            print(f"[SKIP] {st.key}: no readable WRF case")
            continue
        print(f"\n[RUN] {st.key}: cases={cases}")
        try:
            if st.kind == "surface":
                matched, met = process_surface_station(st, cases)
                matched.to_csv(DATA_DIR / f"surface_{st.key}_matched_local_time.csv", index=False, encoding="utf-8-sig")
                all_surface_metrics.append(met)
            else:
                launch_lo, launch_hi = common_case_overlap_from_preflight(pf, st.key, cases)
                if launch_lo is None or launch_hi is None:
                    print(f"[SKIP] {st.key}: no common OBS/WRF launch-time overlap across cases {cases}")
                    continue
                print(f"[SUPPORT] {st.key}: common launch support {launch_lo} -> {launch_hi} LT")
                matched, met = process_sounding_station(st, cases, launch_lo, launch_hi)
                if not matched.empty:
                    matched.to_csv(DATA_DIR / f"sounding_{st.key}_matched_profiles.csv", index=False, encoding="utf-8-sig")
                all_sounding_metrics.append(met)
        except Exception as e:
            warnings.warn(f"{st.key} validation failed and was skipped: {e}")
            continue
        finally:
            # Release large temporary arrays/figure buffers between stations.
            plt.close("all")
            gc.collect()

    sm=pd.concat(all_surface_metrics,ignore_index=True) if all_surface_metrics else pd.DataFrame()
    rm=pd.concat(all_sounding_metrics,ignore_index=True) if all_sounding_metrics else pd.DataFrame()
    metrics=pd.concat([sm,rm],ignore_index=True,sort=False) if (not sm.empty or not rm.empty) else pd.DataFrame()
    metrics.to_csv(OUTPUT_DIR/"01_error_metrics_detailed.csv",index=False,encoding="utf-8-sig")
    summary = metric_summary(metrics)
    improvement = da_improvement(metrics)
    summary.to_csv(OUTPUT_DIR/"02_error_metrics_summary.csv",index=False,encoding="utf-8-sig")
    improvement.to_csv(OUTPUT_DIR/"03_DA_improvement_RMSE.csv",index=False,encoding="utf-8-sig")

    # NEW: plot ALL error metrics, not CSV only.
    plot_all_metric_matrices(summary)
    plot_all_da_improvement(improvement)

    # NEW: index all reusable matched data for Code 2.
    write_saved_data_manifest()

    print("\n=== FINISHED ===")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Saved reusable validation data: {DATA_DIR}")
    print(f"All validation figures: {ALL_PLOT_DIR}")
    print(f"All error-metric figures: {METRIC_PLOT_DIR}")
    print("Plots use LOCAL time (UTC+8).")
    print("Surface plots: WRF native .TS resolution; OBS at actual report times; metrics use matched OBS timestamps only.")
    print("Surface variables: U10/V10 (10 m), T2 (2 m), PSFC adjusted to actual station elevation; raw PSFC is also saved.")
    print(f"Soundings: AGL height, sampling mode={SOUNDING_PROFILE_MODE}; release lead={SOUNDING_RELEASE_LEAD_MIN:g} min, ascent={SOUNDING_ASCENT_RATE_MPS:g} m/s when ascent-aware.")
    print("Error metrics: scalar MAE/RMSE/MBE/Pearson-r; WD circular MAE/RMSE/MBE/circular-r.")


if __name__ == "__main__":
    if RUN_VALIDATION:
        print("[MODE] RUN_VALIDATION = True -> preflight + full validation")
    else:
        print("[MODE] RUN_VALIDATION = False -> preflight only")
    main(preflight_only=not RUN_VALIDATION)
