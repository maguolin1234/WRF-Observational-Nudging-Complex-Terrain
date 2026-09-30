#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Site 2: WRF DA / terrain-grid effect diagnostics
=================================================

Produces two publication-style 2x4 figures from FULL WRF wrfout files:

Figure A: 100-m AGL horizontal wind field
  Row 1: WRF (USGS 1 km) | WRF-DA | SRTM-WRF (200 m) | SRTM-WRF-DA
  Row 2: DA effect @USGS-1km | DA effect @SRTM-200m | terrain/grid refinement NoDA | terrain/grid refinement DA

Figure B: wind-aligned vertical cross section through the Site-2 LiDAR
  Row 1: same four absolute cases
  Row 2: same four difference diagnostics

Representative time selection
-----------------------------
1) Preferred mode: if OBS_FILE is supplied, select a common WRF time where BOTH
   DA/no-DA pairs reduce the 100-m LiDAR wind-speed absolute error. Among those
   times, maximize the mean DA improvement.
2) Fallback mode: if no observation file is supplied, select a time with the
   largest consistent DA response magnitude at the LiDAR. This fallback shows a
   representative DA response, NOT evidence of DA superiority.
3) You can always override the selector by setting MANUAL_TIME_LOCAL.

Time convention
---------------
WRF Times are assumed UTC. Site-2 observation/figure time is local UTC+8.

Dependencies
------------
  numpy, pandas, scipy, netCDF4, matplotlib
  openpyxl only if OBS_FILE is an .xlsx file.

The script avoids cartopy intentionally; the domain is local and is plotted in
lat/lon with an aspect correction.
"""

from __future__ import annotations

import os
import re
import glob
import math
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
from netCDF4 import Dataset
import matplotlib
matplotlib.use("Agg")  # safe on headless HPC/login nodes
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from matplotlib.colors import Normalize
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree


# =============================================================================
# 0. USER SETTINGS
# =============================================================================

# ---- Site-2 four main cases on the supercomputer ----
# IMPORTANT: these are the exact directories shown/provided by the user.
# USGS 1-km and SRTM 200-m configurations change both terrain data and
# horizontal resolution, so cross-configuration differences are described as
# "terrain/grid refinement" rather than a pure terrain-only or grid-only effect.
ROOT_DIR = Path("/data/home/maguolin/ask/nudging/mile")
CASE_DIRS: Dict[str, str] = {
    "WRF":          str(ROOT_DIR / "mile2_USGS_1km_without_nudging"),
    "WRF_DA":       str(ROOT_DIR / "mile2_USGS_1km_with_nudging"),
    "SRTM_WRF":     str(ROOT_DIR / "mile2_SRTM_200m_without_nudging_test1"),
    "SRTM_WRF_DA":  str(ROOT_DIR / "mile2_SRTM_200m_with_nudging"),
}

# All four supplied file lists contain d04 wrfout files.
WRF_GLOB = "wrfout_d04_*"

# Site-2 LiDAR location from the existing analysis.
LIDAR_LAT = 23.869833
LIDAR_LON = 103.230806

# Horizontal slice height.
TARGET_AGL_M = 100.0

# Local evaluation window (UTC+8), end exclusive.
EVAL_START_LOCAL = pd.Timestamp("2023-09-17 00:00:00")
EVAL_END_LOCAL   = pd.Timestamp("2023-09-18 00:00:00")
UTC_OFFSET_H = 8

# Optional manual override. Example: "2023-09-17 14:00:00"
MANUAL_TIME_LOCAL: Optional[str] = None

# -----------------------------------------------------------------------------
# Observation input for objective time selection + wind-aligned transect.
# Leave as None if the file is not yet on the HPC.
#
# Supported input A: processed CSV, with columns such as
#   time_local_UTC8, WS, WD
# or
#   time, ws100, wd100
#
# Supported input B: original Site-2 Excel file. The parser uses the existing
# column map: 100-m WS=AW, WD=AX, hour=DI, minute=DJ, second=DK and MATLAB rows
# 13:86411 (1-based).
# -----------------------------------------------------------------------------
OBS_FILE: Optional[str] = None
# Example after you copy it to HPC:
# OBS_FILE = "/data/home/maguolin/ask/nudging/mile/obs/mile_20230917.xlsx"

# Horizontal map radius around LiDAR.
MAP_HALF_WIDTH_KM = 25.0

# Wind-aligned section: LiDAR at x=0, upstream negative, downstream positive.
SECTION_HALF_LENGTH_KM = 20.0
SECTION_NPOINTS = 161
SECTION_TOP_AGL_M = 1200.0
SECTION_DZ_M = 20.0

# Vector plotting controls.
HORIZONTAL_QUIVER_TARGET = 13  # slightly sparser arrows across x direction
SECTION_QUIVER_X_STEP = 16
SECTION_QUIVER_Z_STEP = 8
W_DISPLAY_EXAGGERATION = 5.0

# Terrain contour interval.
TERRAIN_CONTOUR_INTERVAL_M = 100.0

# Color limits. None = robust automatic limits.
ABS_WS_VMIN = 0.0
ABS_WS_VMAX = None
DELTA_WS_VMAX = None

# Common regular plotting grid for the horizontal map, used to ensure all
# four cases are shown over the same geographic extent and to avoid pcolormesh
# artefacts on curvilinear WRF latitude/longitude grids.
PLOT_GRID_NX = 240
PLOT_GRID_NY = 220

# Figure styling for the LiDAR marker and wind-aligned transect.
# No DA influence-radius circle is drawn in these local mechanism figures.
TRANSECT_COLOR = "#d81b60"   # strong magenta
TRANSECT_LW = 1.9
TRANSECT_DASH = (4, 2)
LIDAR_FACE_TOP = "#ffffff"
LIDAR_FACE_BOTTOM = "#ffeb3b"
LIDAR_FACE_SECTION = "#ffeb3b"
LIDAR_EDGE = "black"
PANEL_LABEL_X = -0.12
PANEL_LABEL_Y = 1.02

# Output.
OUT_DIR = Path.cwd()  # outputs go directly to the folder where the script is run
SAVE_DPI = 1800
PNG_SAVE_DPI = 1200  # higher-resolution PNG; PDF remains unchanged
SAVE_PDF = True
SAVE_PNG = True


# =============================================================================
# 1. BASIC UTILITIES
# =============================================================================

CASE_ORDER = ["WRF", "WRF_DA", "SRTM_WRF", "SRTM_WRF_DA"]
ABS_TITLES = [
    "WRF (USGS 1 km)",
    "WRF-DA (USGS 1 km)",
    "SRTM-WRF (200 m)",
    "SRTM-WRF-DA (200 m)",
]
DIFF_TITLES = [
    "DA effect @ USGS 1 km\n(WRF-DA − WRF)",
    "DA effect @ SRTM 200 m\n(SRTM-WRF-DA − SRTM-WRF)",
    "Terrain/grid refinement, NoDA\n(SRTM-WRF − WRF)",
    "Terrain/grid refinement, DA\n(SRTM-WRF-DA − WRF-DA)",
]


@dataclass
class TimeRef:
    file: str
    timeidx: int


@dataclass
class HField:
    lat: np.ndarray
    lon: np.ndarray
    ter: np.ndarray
    ws100: np.ndarray
    u100: np.ndarray
    v100: np.ndarray
    file: str
    timeidx: int


@dataclass
class SectionField:
    dist_km: np.ndarray
    z_msl: np.ndarray
    terrain_msl: np.ndarray
    ws: np.ndarray
    along: np.ndarray
    w: np.ndarray


def print_header(msg: str) -> None:
    print("\n" + "=" * 88)
    print(msg)
    print("=" * 88)


def parse_wrf_times(nc: Dataset, file_path: str) -> List[datetime]:
    if "Times" in nc.variables:
        arr = nc.variables["Times"][:]
        out = []
        for row in arr:
            if getattr(row, "dtype", None) is not None and row.dtype.kind == "S":
                s = b"".join(row.tolist()).decode("ascii", errors="ignore")
            else:
                chars = []
                for x in row:
                    if isinstance(x, bytes):
                        chars.append(x.decode("ascii", errors="ignore"))
                    else:
                        chars.append(str(x))
                s = "".join(chars)
            s = s.strip().replace("\x00", "")
            out.append(datetime.strptime(s, "%Y-%m-%d_%H:%M:%S"))
        return out

    m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2})", os.path.basename(file_path))
    if m:
        return [datetime.strptime(m.group(1), "%Y-%m-%d_%H:%M:%S")]
    raise ValueError(f"Cannot determine WRF time for {file_path}")


def build_time_index(case_dir: str) -> Dict[pd.Timestamp, TimeRef]:
    """Build timestamp -> file map.

    The supplied Site-2 files are one-time-per-file wrfout_d04_YYYY-mm-dd_HH:MM:SS,
    so parse the filename first. This avoids opening ~150 NetCDF files merely to
    discover timestamps. A NetCDF fallback is retained for nonstandard files.
    """
    files = sorted(glob.glob(os.path.join(case_dir, WRF_GLOB)))
    if not files:
        raise FileNotFoundError(f"No files found: {case_dir}/{WRF_GLOB}")

    idx: Dict[pd.Timestamp, TimeRef] = {}
    for fp in files:
        m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2})", os.path.basename(fp))
        if m:
            t = pd.Timestamp(datetime.strptime(m.group(1), "%Y-%m-%d_%H:%M:%S"))
            idx[t] = TimeRef(fp, 0)
            continue
        try:
            with Dataset(fp) as nc:
                times = parse_wrf_times(nc, fp)
            for it, t in enumerate(times):
                idx[pd.Timestamp(t)] = TimeRef(fp, it)
        except Exception as exc:
            warnings.warn(f"Skip unreadable WRF file {fp}: {exc}")
    if not idx:
        raise RuntimeError(f"No valid WRF times found under {case_dir}")
    return idx


def local_from_utc(t_utc: pd.Timestamp) -> pd.Timestamp:
    return t_utc + pd.Timedelta(hours=UTC_OFFSET_H)


def utc_from_local(t_local: pd.Timestamp) -> pd.Timestamp:
    return t_local - pd.Timedelta(hours=UTC_OFFSET_H)


def meteorological_wd_from_uv(u_east: float, v_north: float) -> float:
    """Meteorological FROM direction, degrees clockwise from north."""
    if not np.isfinite(u_east) or not np.isfinite(v_north):
        return np.nan
    return float((np.degrees(np.arctan2(u_east, v_north)) + 180.0) % 360.0)


def circular_mean_deg(values: np.ndarray) -> float:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan
    r = np.deg2rad(a)
    s = np.mean(np.sin(r))
    c = np.mean(np.cos(r))
    return float(np.degrees(np.arctan2(s, c)) % 360.0)


def km_to_dlat(km: float) -> float:
    return km / 111.32


def km_to_dlon(km: float, lat_deg: float) -> float:
    return km / (111.32 * np.cos(np.deg2rad(lat_deg)))


def map_extent() -> Tuple[float, float, float, float]:
    dlat = km_to_dlat(MAP_HALF_WIDTH_KM)
    dlon = km_to_dlon(MAP_HALF_WIDTH_KM, LIDAR_LAT)
    return (LIDAR_LON - dlon, LIDAR_LON + dlon, LIDAR_LAT - dlat, LIDAR_LAT + dlat)


def destination_local(lat0: float, lon0: float, bearing_deg: float, dist_km: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Local small-domain approximation; accurate enough over ~20-30 km."""
    th = np.deg2rad(bearing_deg)
    north_km = dist_km * np.cos(th)
    east_km = dist_km * np.sin(th)
    lat = lat0 + north_km / 111.32
    lon = lon0 + east_km / (111.32 * np.cos(np.deg2rad(lat0)))
    return lat, lon


def get_latlon(nc: Dataset, timeidx: int) -> Tuple[np.ndarray, np.ndarray]:
    latv = nc.variables["XLAT"]
    lonv = nc.variables["XLONG"]
    if latv.ndim == 3:
        lat = np.asarray(latv[timeidx, :, :], dtype=float)
        lon = np.asarray(lonv[timeidx, :, :], dtype=float)
    else:
        lat = np.asarray(latv[:, :], dtype=float)
        lon = np.asarray(lonv[:, :], dtype=float)
    return lat, lon


_IDW_CACHE = {}

def _xy_km(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    x = (lon - LIDAR_LON) * 111.32 * np.cos(np.deg2rad(LIDAR_LAT))
    y = (lat - LIDAR_LAT) * 111.32
    return x, y

def _idw_geometry(src_lat: np.ndarray, src_lon: np.ndarray, tgt_lat: np.ndarray, tgt_lon: np.ndarray,
                  k: int = 4, use_cache: bool = False):
    key = (id(src_lat), id(src_lon), id(tgt_lat), id(tgt_lon), k)
    if use_cache and key in _IDW_CACHE:
        return _IDW_CACHE[key]
    sx, sy = _xy_km(src_lat, src_lon)
    tx, ty = _xy_km(tgt_lat, tgt_lon)
    pts = np.column_stack([sx.ravel(), sy.ravel()])
    tree = cKDTree(pts)
    dist, ind = tree.query(np.column_stack([tx.ravel(), ty.ravel()]), k=k)
    if k == 1:
        dist = dist[:, None]
        ind = ind[:, None]
    w = 1.0 / np.maximum(dist, 1.0e-9) ** 2
    exact = dist[:, 0] < 1.0e-10
    if np.any(exact):
        w[exact, :] = 0.0
        w[exact, 0] = 1.0
    else:
        w /= np.sum(w, axis=1, keepdims=True)
    nonexact = ~exact
    if np.any(nonexact):
        w[nonexact, :] /= np.sum(w[nonexact, :], axis=1, keepdims=True)

    # Conservative outside-domain mask using source geographic envelope.
    slat = np.asarray(src_lat)
    slon = np.asarray(src_lon)
    margin = 0.02
    outside = ((np.asarray(tgt_lat).ravel() < np.nanmin(slat)-margin) |
               (np.asarray(tgt_lat).ravel() > np.nanmax(slat)+margin) |
               (np.asarray(tgt_lon).ravel() < np.nanmin(slon)-margin) |
               (np.asarray(tgt_lon).ravel() > np.nanmax(slon)+margin))
    out = (ind, w, outside, np.asarray(tgt_lat).shape)
    if use_cache:
        _IDW_CACHE[key] = out
    return out

def idw_sample_2d(field2d: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray,
                  tgt_lat: np.ndarray, tgt_lon: np.ndarray, use_cache: bool = False) -> np.ndarray:
    ind, w, outside, shape = _idw_geometry(src_lat, src_lon, tgt_lat, tgt_lon, k=4, use_cache=use_cache)
    flat = np.asarray(field2d, dtype=float).ravel()
    vals = flat[ind]
    good = np.isfinite(vals)
    ww = w * good
    denom = np.sum(ww, axis=1)
    out = np.sum(np.where(good, vals, 0.0) * w, axis=1) / np.where(denom > 0, denom, np.nan)
    out[outside] = np.nan
    return out.reshape(shape)

def idw_sample_3d(field3d: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray,
                  tgt_lat: np.ndarray, tgt_lon: np.ndarray) -> np.ndarray:
    ind, w, outside, shape = _idw_geometry(src_lat, src_lon, tgt_lat, tgt_lon, k=4, use_cache=False)
    f = np.asarray(field3d, dtype=float)
    nz = f.shape[0]
    flat = f.reshape(nz, -1)
    vals = flat[:, ind]  # (nz, ntarget, 4)
    good = np.isfinite(vals)
    ww = w[None, :, :] * good
    denom = np.sum(ww, axis=2)
    out = np.sum(np.where(good, vals, 0.0) * w[None, :, :], axis=2) / np.where(denom > 0, denom, np.nan)
    out[:, outside] = np.nan
    return out.reshape((nz,) + shape)

def _var_at_time(nc: Dataset, name: str, timeidx: int) -> np.ndarray:
    v = nc.variables[name]
    if v.ndim >= 3 and v.dimensions[0].lower() == "time":
        return np.asarray(v[timeidx], dtype=float)
    return np.asarray(v[:], dtype=float)

def destagger(arr: np.ndarray, axis: int) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    sl0 = [slice(None)] * a.ndim
    sl1 = [slice(None)] * a.ndim
    sl0[axis] = slice(0, -1)
    sl1[axis] = slice(1, None)
    return 0.5 * (a[tuple(sl0)] + a[tuple(sl1)])

def read_wrf_mass_fields(nc: Dataset, timeidx: int, need_w: bool = False):
    """Read earth-relative U/V, mass-level height MSL, terrain and optional W.

    This replaces wrf-python using standard native WRF variables.
    """
    required = ["U", "V", "PH", "PHB", "HGT", "XLAT", "XLONG"]
    missing = [x for x in required if x not in nc.variables]
    if missing:
        raise KeyError(f"Missing standard WRF variables: {missing}")

    u_stag = _var_at_time(nc, "U", timeidx)
    v_stag = _var_at_time(nc, "V", timeidx)
    u_grid = destagger(u_stag, axis=2)
    v_grid = destagger(v_stag, axis=1)

    if "COSALPHA" in nc.variables and "SINALPHA" in nc.variables:
        cosa = _var_at_time(nc, "COSALPHA", timeidx)
        sina = _var_at_time(nc, "SINALPHA", timeidx)
        u = u_grid * cosa[None, :, :] - v_grid * sina[None, :, :]
        v = v_grid * cosa[None, :, :] + u_grid * sina[None, :, :]
    else:
        warnings.warn("COSALPHA/SINALPHA absent; treating grid-relative U/V as earth-relative.")
        u, v = u_grid, v_grid

    ph = _var_at_time(nc, "PH", timeidx)
    phb = _var_at_time(nc, "PHB", timeidx)
    z_stag = (ph + phb) / 9.81
    z_msl = destagger(z_stag, axis=0)
    ter = _var_at_time(nc, "HGT", timeidx)

    w = None
    if need_w:
        if "W" in nc.variables:
            w = destagger(_var_at_time(nc, "W", timeidx), axis=0)
        else:
            warnings.warn("W is absent; vertical vectors will use W=0.")
            w = np.zeros_like(u)
    return u, v, z_msl, ter, w

def subset_bounds(lat2d: np.ndarray, lon2d: np.ndarray, lat_min: float, lat_max: float,
                  lon_min: float, lon_max: float, pad: int = 3) -> Tuple[int, int, int, int]:
    m = ((lat2d >= lat_min) & (lat2d <= lat_max) &
         (lon2d >= lon_min) & (lon2d <= lon_max))
    if not np.any(m):
        raise ValueError("Requested plotting/section area does not overlap WRF domain")
    jj, ii = np.where(m)
    j0 = max(0, int(jj.min()) - pad)
    j1 = min(lat2d.shape[0], int(jj.max()) + pad + 1)
    i0 = max(0, int(ii.min()) - pad)
    i1 = min(lat2d.shape[1], int(ii.max()) + pad + 1)
    return j0, j1, i0, i1

def read_wrf_mass_fields_subset(nc: Dataset, timeidx: int, j0: int, j1: int, i0: int, i1: int,
                                need_w: bool = False):
    """Read only a horizontal subdomain from standard native WRF variables."""
    U = np.asarray(nc.variables["U"][timeidx, :, j0:j1, i0:i1+1], dtype=float)
    V = np.asarray(nc.variables["V"][timeidx, :, j0:j1+1, i0:i1], dtype=float)
    u_grid = destagger(U, axis=2)
    v_grid = destagger(V, axis=1)

    if "COSALPHA" in nc.variables and "SINALPHA" in nc.variables:
        ca = np.asarray(nc.variables["COSALPHA"][timeidx, j0:j1, i0:i1], dtype=float)
        sa = np.asarray(nc.variables["SINALPHA"][timeidx, j0:j1, i0:i1], dtype=float)
        u = u_grid * ca[None, :, :] - v_grid * sa[None, :, :]
        v = v_grid * ca[None, :, :] + u_grid * sa[None, :, :]
    else:
        u, v = u_grid, v_grid

    ph = np.asarray(nc.variables["PH"][timeidx, :, j0:j1, i0:i1], dtype=float)
    phb = np.asarray(nc.variables["PHB"][timeidx, :, j0:j1, i0:i1], dtype=float)
    z_msl = destagger((ph + phb) / 9.81, axis=0)
    ter = np.asarray(nc.variables["HGT"][timeidx, j0:j1, i0:i1], dtype=float)

    w = None
    if need_w:
        if "W" in nc.variables:
            W = np.asarray(nc.variables["W"][timeidx, :, j0:j1, i0:i1], dtype=float)
            w = destagger(W, axis=0)
        else:
            w = np.zeros_like(u)
    return u, v, z_msl, ter, w

def vertical_interp_3d(field3d: np.ndarray, z3d: np.ndarray, target_m: float) -> np.ndarray:
    """Column-wise linear interpolation to a scalar vertical level.

    z3d and field3d must both be (bottom_top, south_north, west_east).
    """
    f = np.asarray(field3d, dtype=float)
    z = np.asarray(z3d, dtype=float)
    if f.shape != z.shape:
        raise ValueError(f"vertical interpolation shape mismatch: {f.shape} vs {z.shape}")

    above = z >= target_m
    has_above = np.any(above, axis=0)
    has_below = np.any(z <= target_m, axis=0)
    k1 = np.argmax(above, axis=0)
    k0 = np.maximum(k1 - 1, 0)

    z0 = np.take_along_axis(z, k0[None, :, :], axis=0)[0]
    z1 = np.take_along_axis(z, k1[None, :, :], axis=0)[0]
    f0 = np.take_along_axis(f, k0[None, :, :], axis=0)[0]
    f1 = np.take_along_axis(f, k1[None, :, :], axis=0)[0]

    den = z1 - z0
    frac = np.where(np.abs(den) > 1e-8, (target_m - z0) / den, 0.0)
    out = f0 + frac * (f1 - f0)

    exact0 = (k1 == 0) & np.isclose(z1, target_m, atol=1e-6)
    if np.any(exact0):
        out[exact0] = f1[exact0]
    valid = has_above & has_below & ((k1 > 0) | exact0)
    out[~valid] = np.nan
    return out

def robust_percentile(arrays: List[np.ndarray], q: float, extent=None, latlons=None) -> float:
    vals = []
    for i, a in enumerate(arrays):
        aa = np.asarray(a, dtype=float)
        if extent is not None and latlons is not None:
            lat, lon = latlons[i]
            xmin, xmax, ymin, ymax = extent
            m = (lon >= xmin) & (lon <= xmax) & (lat >= ymin) & (lat <= ymax)
            x = aa[m]
        else:
            x = aa.ravel()
        x = x[np.isfinite(x)]
        if x.size:
            vals.append(x)
    if not vals:
        return np.nan
    return float(np.nanpercentile(np.concatenate(vals), q))


def set_local_map_aspect(ax) -> None:
    ax.set_aspect(1.0 / np.cos(np.deg2rad(LIDAR_LAT)))


def common_plot_grid(extent: Optional[Tuple[float, float, float, float]] = None) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    if extent is None:
        xmin, xmax, ymin, ymax = map_extent()
    else:
        xmin, xmax, ymin, ymax = extent
    lon1d = np.linspace(xmin, xmax, PLOT_GRID_NX)
    lat1d = np.linspace(ymin, ymax, PLOT_GRID_NY)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    return lat2d, lon2d, (xmin, xmax, ymin, ymax)


def common_overlap_extent(fields: Dict[str, HField], pad_deg: float = 0.002) -> Tuple[float, float, float, float]:
    """Return the geographic intersection shared by all loaded horizontal fields.

    This avoids blank strips in panels when one configuration has slightly
    smaller domain coverage than another.
    """
    xmin = max(float(np.nanmin(fields[c].lon)) for c in CASE_ORDER) + pad_deg
    xmax = min(float(np.nanmax(fields[c].lon)) for c in CASE_ORDER) - pad_deg
    ymin = max(float(np.nanmin(fields[c].lat)) for c in CASE_ORDER) + pad_deg
    ymax = min(float(np.nanmax(fields[c].lat)) for c in CASE_ORDER) - pad_deg
    if not (xmin < xmax and ymin < ymax):
        raise ValueError("No common overlap across the four case domains.")
    return xmin, xmax, ymin, ymax


def _field_boundary_polygon(field: HField) -> np.ndarray:
    """Return the curvilinear WRF subdomain boundary as lon/lat polygon."""
    lon = np.asarray(field.lon, dtype=float)
    lat = np.asarray(field.lat, dtype=float)

    top = np.column_stack([lon[0, :], lat[0, :]])
    right = np.column_stack([lon[1:, -1], lat[1:, -1]])
    bottom = np.column_stack([lon[-1, -2::-1], lat[-1, -2::-1]])
    left = np.column_stack([lon[-2:0:-1, 0], lat[-2:0:-1, 0]])
    poly = np.vstack([top, right, bottom, left])

    good = np.isfinite(poly).all(axis=1)
    return poly[good]


def _square_perimeter_lonlat(half_km: float, nedge: int = 61) -> np.ndarray:
    """Dense perimeter points of a physically square box centered on the LiDAR."""
    coslat = np.cos(np.deg2rad(LIDAR_LAT))
    dlat = half_km / 111.32
    dlon = half_km / (111.32 * coslat)

    xs = np.linspace(LIDAR_LON - dlon, LIDAR_LON + dlon, nedge)
    ys = np.linspace(LIDAR_LAT - dlat, LIDAR_LAT + dlat, nedge)

    bottom = np.column_stack([xs, np.full_like(xs, LIDAR_LAT - dlat)])
    right = np.column_stack([np.full_like(ys[1:], LIDAR_LON + dlon), ys[1:]])
    top = np.column_stack([xs[-2::-1], np.full_like(xs[-2::-1], LIDAR_LAT + dlat)])
    left = np.column_stack([np.full_like(ys[-2:0:-1], LIDAR_LON - dlon), ys[-2:0:-1]])
    return np.vstack([bottom, right, top, left])


def common_square_overlap_extent(fields: Dict[str, HField], pad_km: float = 1.2) -> Tuple[float, float, float, float]:
    """Largest physically square map centered on Site 2 inside ALL case footprints.

    Unlike a simple min/max longitude-latitude intersection, this explicitly
    respects each curvilinear/rotated WRF footprint.  This prevents blank white
    strips in a panel when one case has a slanted domain edge.
    """
    polygons = {}
    paths = {}

    for c in CASE_ORDER:
        poly = _field_boundary_polygon(fields[c])
        if poly.shape[0] < 4:
            raise ValueError(f"Insufficient boundary points for {c}")
        polygons[c] = poly
        paths[c] = MplPath(poly, closed=True)

    # Conservative upper bound from all polygon coordinate envelopes.
    coslat = np.cos(np.deg2rad(LIDAR_LAT))
    candidates = []
    for c in CASE_ORDER:
        poly = polygons[c]
        candidates.extend([
            (LIDAR_LON - np.nanmin(poly[:, 0])) * 111.32 * coslat,
            (np.nanmax(poly[:, 0]) - LIDAR_LON) * 111.32 * coslat,
            (LIDAR_LAT - np.nanmin(poly[:, 1])) * 111.32,
            (np.nanmax(poly[:, 1]) - LIDAR_LAT) * 111.32,
        ])

    hi = max(2.0, min(candidates) - pad_km)
    lo = 1.0

    # Binary-search the largest square whose full perimeter lies inside every
    # WRF footprint. A small negative radius shrinks the polygon boundary test
    # slightly inward, avoiding edge-touch numerical artifacts.
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        pts = _square_perimeter_lonlat(mid)
        inside_all = all(np.all(paths[c].contains_points(pts, radius=-1.0e-10))
                         for c in CASE_ORDER)
        if inside_all:
            lo = mid
        else:
            hi = mid

    half_km = lo - pad_km
    if half_km <= 2.0:
        raise ValueError("Common square footprint around LiDAR is too small.")

    dlat = half_km / 111.32
    dlon = half_km / (111.32 * coslat)

    print(f"Common footprint-limited half width: {half_km:.2f} km")

    return (
        LIDAR_LON - dlon, LIDAR_LON + dlon,
        LIDAR_LAT - dlat, LIDAR_LAT + dlat
    )


def add_panel_label(ax, label: str) -> None:
    # Panel label is deliberately placed ABOVE the axes, at the upper-left.
    # This avoids covering contours/vectors and keeps the eight panels consistent.
    ax.text(0.00, 1.115, label, transform=ax.transAxes,
            va="bottom", ha="left", fontweight="bold", fontsize=13.5,
            color="black", clip_on=False)

def draw_visible_quiver(ax, x, y, u, v, scale: float, pivot: str = "middle") -> None:
    """Draw clearly visible vectors without any white underlay.

    v15 geometry is retained exactly; only the color is changed so vectors
    remain visible over the dark-blue/purple parts of the wind-speed field.
    """
    ax.quiver(
        x, y, u, v,
        color="#E64B35", alpha=1.0, pivot=pivot,
        scale=scale, width=0.00320,
        headwidth=7.6, headlength=9.0, headaxislength=7.7,
        minshaft=1.10, minlength=0.1,
        zorder=8,
    )



def draw_transect_and_lidar_on_map(ax, section_lon: np.ndarray, section_lat: np.ndarray, bottom_row: bool = False) -> None:
    ax.plot(section_lon, section_lat, color=TRANSECT_COLOR, lw=TRANSECT_LW, ls="--", dashes=TRANSECT_DASH, zorder=8)
    face = LIDAR_FACE_BOTTOM if bottom_row else LIDAR_FACE_TOP
    ax.scatter([LIDAR_LON], [LIDAR_LAT], marker="*", s=130, c=face, edgecolors=LIDAR_EDGE, linewidths=1.0, zorder=9)


def draw_lidar_reference_on_section(ax, x0: float, y0: float) -> None:
    ax.axvline(x0, color=TRANSECT_COLOR, ls="--", lw=1.8, dashes=TRANSECT_DASH, zorder=8)
    ax.scatter([x0], [y0], marker="*", s=105, c=LIDAR_FACE_SECTION, edgecolors=LIDAR_EDGE, linewidths=0.9, zorder=9)


def format_horizontal_axes(ax, show_xlabel: bool, show_ylabel: bool) -> None:
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    if show_xlabel:
        ax.set_xlabel("Longitude (°E)", fontsize=10.4)
    if show_ylabel:
        ax.set_ylabel("Latitude (°N)", fontsize=10.4)


def format_vertical_axes(ax, show_xlabel: bool, show_ylabel: bool) -> None:
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(250))
    if show_xlabel:
        ax.set_xlabel("Distance along mean flow from LiDAR (km)\nupstream  ←   0   →  downstream", fontsize=10.0)
    if show_ylabel:
        ax.set_ylabel("Elevation (m MSL)", fontsize=10.4)


# =============================================================================
# 2. OBSERVATION READER
# =============================================================================


def excel_col_to_idx(col: str) -> int:
    n = 0
    for c in col.upper():
        n = n * 26 + (ord(c) - ord("A") + 1)
    return n - 1


def read_site2_obs(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    if p.suffix.lower() in {".csv", ".txt"}:
        df = pd.read_csv(p)
        lower = {c.lower(): c for c in df.columns}
        time_col = next((lower[k] for k in ["time_local_utc8", "time", "datetime", "timestamp"] if k in lower), None)
        ws_col = next((lower[k] for k in ["ws", "ws100", "wind_speed", "windspeed"] if k in lower), None)
        wd_col = next((lower[k] for k in ["wd", "wd100", "wind_direction", "winddir"] if k in lower), None)
        if time_col is None or ws_col is None:
            raise ValueError("CSV must contain time and 100-m wind-speed columns; WD is strongly recommended.")
        out = pd.DataFrame(index=pd.to_datetime(df[time_col]))
        out["WS"] = pd.to_numeric(df[ws_col], errors="coerce").to_numpy()
        out["WD"] = pd.to_numeric(df[wd_col], errors="coerce").to_numpy() if wd_col else np.nan
        out = out.sort_index()
        return out

    if p.suffix.lower() in {".xlsx", ".xls"}:
        # Existing Site-2 raw LiDAR map from the current manuscript workflow:
        # 100 m WS=AW, WD=AX; time H/M/S=DI/DJ/DK; MATLAB rows 13:86411.
        raw = pd.read_excel(p, header=None, engine="openpyxl")
        raw = raw.iloc[12:86411].copy()  # 1-based rows 13:86411
        i_ws = excel_col_to_idx("AW")
        i_wd = excel_col_to_idx("AX")
        i_h = excel_col_to_idx("DI")
        i_m = excel_col_to_idx("DJ")
        i_s = excel_col_to_idx("DK")
        h = pd.to_numeric(raw.iloc[:, i_h], errors="coerce")
        m = pd.to_numeric(raw.iloc[:, i_m], errors="coerce")
        s = pd.to_numeric(raw.iloc[:, i_s], errors="coerce")
        ws = pd.to_numeric(raw.iloc[:, i_ws], errors="coerce")
        wd = pd.to_numeric(raw.iloc[:, i_wd], errors="coerce")
        base = pd.Timestamp("2023-09-17 00:00:00")
        t = base + pd.to_timedelta(h, unit="h") + pd.to_timedelta(m, unit="m") + pd.to_timedelta(s, unit="s")
        df = pd.DataFrame({"WS": ws.to_numpy(), "WD": wd.to_numpy()}, index=pd.DatetimeIndex(t))
        df = df[~df.index.isna()].sort_index()

        # Reduce to 10-min bins. WS arithmetic mean; WD circular mean.
        ws10 = df["WS"].resample("10min").mean()
        wd10 = df["WD"].resample("10min").apply(lambda x: circular_mean_deg(x.to_numpy()))
        return pd.concat([ws10.rename("WS"), wd10.rename("WD")], axis=1)

    raise ValueError(f"Unsupported OBS file: {p.suffix}")


# =============================================================================
# 3. LOAD POINT / HORIZONTAL / 3-D FIELDS
# =============================================================================


def point_100m(ref: TimeRef) -> Tuple[float, float, float, float]:
    """Return WS, WD, U, V at LiDAR and 100 m AGL.

    For representative-time scanning, read only a small horizontal patch around
    the LiDAR instead of loading the entire 3-D d04 field.
    """
    with Dataset(ref.file) as nc:
        lat_full, lon_full = get_latlon(nc, ref.timeidx)
        metric = (lat_full - LIDAR_LAT) ** 2 + ((lon_full - LIDAR_LON) * np.cos(np.deg2rad(LIDAR_LAT))) ** 2
        j0c, i0c = np.unravel_index(np.nanargmin(metric), metric.shape)
        rad = 2
        j0 = max(0, j0c - rad); j1 = min(lat_full.shape[0], j0c + rad + 1)
        i0 = max(0, i0c - rad); i1 = min(lat_full.shape[1], i0c + rad + 1)

        lat = lat_full[j0:j1, i0:i1]
        lon = lon_full[j0:j1, i0:i1]

        U = np.asarray(nc.variables["U"][ref.timeidx, :, j0:j1, i0:i1+1], dtype=float)
        V = np.asarray(nc.variables["V"][ref.timeidx, :, j0:j1+1, i0:i1], dtype=float)
        u_grid = destagger(U, axis=2)
        v_grid = destagger(V, axis=1)

        if "COSALPHA" in nc.variables and "SINALPHA" in nc.variables:
            ca = np.asarray(nc.variables["COSALPHA"][ref.timeidx, j0:j1, i0:i1], dtype=float)
            sa = np.asarray(nc.variables["SINALPHA"][ref.timeidx, j0:j1, i0:i1], dtype=float)
            u3 = u_grid * ca[None, :, :] - v_grid * sa[None, :, :]
            v3 = v_grid * ca[None, :, :] + u_grid * sa[None, :, :]
        else:
            u3, v3 = u_grid, v_grid

        ph = np.asarray(nc.variables["PH"][ref.timeidx, :, j0:j1, i0:i1], dtype=float)
        phb = np.asarray(nc.variables["PHB"][ref.timeidx, :, j0:j1, i0:i1], dtype=float)
        z_msl = destagger((ph + phb) / 9.81, axis=0)
        ter = np.asarray(nc.variables["HGT"][ref.timeidx, j0:j1, i0:i1], dtype=float)
        z_agl = z_msl - ter[None, :, :]

        u100 = vertical_interp_3d(u3, z_agl, TARGET_AGL_M)
        v100 = vertical_interp_3d(v3, z_agl, TARGET_AGL_M)
        up = float(idw_sample_2d(u100, lat, lon, np.array([LIDAR_LAT]), np.array([LIDAR_LON]))[0])
        vp = float(idw_sample_2d(v100, lat, lon, np.array([LIDAR_LAT]), np.array([LIDAR_LON]))[0])
        ws = float(np.hypot(up, vp))
        wd = meteorological_wd_from_uv(up, vp)
        return ws, wd, up, vp

def load_horizontal(ref: TimeRef) -> HField:
    with Dataset(ref.file) as nc:
        lat_full, lon_full = get_latlon(nc, ref.timeidx)
        xmin, xmax, ymin, ymax = map_extent()

        # Keep the v15 final plotting extent logic unchanged, but read a wider
        # source window first.  This gives the rotated/curvilinear SRTM grid
        # enough source points near the outer edge and avoids an artificial
        # blank strip in the last column after regridding.
        j0, j1, i0, i1 = subset_bounds(
            lat_full, lon_full,
            ymin - 0.08, ymax + 0.08,
            xmin - 0.08, xmax + 0.08,
            pad=8,
        )
        lat = lat_full[j0:j1, i0:i1]
        lon = lon_full[j0:j1, i0:i1]
        u3, v3, z_msl, ter, _ = read_wrf_mass_fields_subset(
            nc, ref.timeidx, j0, j1, i0, i1, need_w=False
        )
        z_agl = z_msl - ter[None, :, :]
        u100 = vertical_interp_3d(u3, z_agl, TARGET_AGL_M)
        v100 = vertical_interp_3d(v3, z_agl, TARGET_AGL_M)
        ws100 = np.hypot(u100, v100)
        return HField(lat, lon, ter, ws100, u100, v100, ref.file, ref.timeidx)

def regrid_2d(src: HField, src_arr: np.ndarray, target_lat: np.ndarray, target_lon: np.ndarray) -> np.ndarray:
    return idw_sample_2d(src_arr, src.lat, src.lon, target_lat, target_lon, use_cache=True)


# =============================================================================
# 4. REPRESENTATIVE TIME SELECTION
# =============================================================================


def select_representative_time(
    indexes: Dict[str, Dict[pd.Timestamp, TimeRef]],
    obs: Optional[pd.DataFrame],
) -> Tuple[pd.Timestamp, pd.DataFrame, str]:

    common_utc = sorted(set.intersection(*[set(indexes[c].keys()) for c in CASE_ORDER]))
    common_utc = [t for t in common_utc if EVAL_START_LOCAL <= local_from_utc(t) < EVAL_END_LOCAL]
    if not common_utc:
        raise RuntimeError("No common WRF timestamps within the Site-2 evaluation window.")

    if MANUAL_TIME_LOCAL is not None:
        tloc = pd.Timestamp(MANUAL_TIME_LOCAL)
        tutc = utc_from_local(tloc)
        nearest = min(common_utc, key=lambda x: abs((x - tutc).total_seconds()))
        print(f"Manual time requested: {tloc}; nearest common WRF time: {local_from_utc(nearest)} local")
        return nearest, pd.DataFrame(), "manual"

    rows = []
    print_header(f"Scanning {len(common_utc)} common timestamps for representative time")
    for i, tutc in enumerate(common_utc, 1):
        tloc = local_from_utc(tutc)
        rec = {"time_utc": tutc, "time_local_UTC8": tloc}
        ok = True
        for case in CASE_ORDER:
            try:
                ws, wd, u, v = point_100m(indexes[case][tutc])
                rec[f"{case}_WS"] = ws
                rec[f"{case}_WD"] = wd
                rec[f"{case}_U"] = u
                rec[f"{case}_V"] = v
            except Exception as exc:
                warnings.warn(f"Point extraction failed: {case} {tutc}: {exc}")
                ok = False
                break
        if not ok:
            continue

        if obs is not None and not obs.empty:
            j = obs.index.get_indexer([tloc], method="nearest", tolerance=pd.Timedelta("10min"))[0]
            if j >= 0:
                rec["OBS_WS"] = float(obs.iloc[j]["WS"])
                rec["OBS_WD"] = float(obs.iloc[j]["WD"]) if "WD" in obs else np.nan
            else:
                rec["OBS_WS"] = np.nan
                rec["OBS_WD"] = np.nan

        rows.append(rec)
        print(f"  [{i:03d}/{len(common_utc):03d}] {tloc}")

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No timestamp could be sampled at 100 m AGL.")

    if obs is not None and "OBS_WS" in df and df["OBS_WS"].notna().any():
        o = df["OBS_WS"]
        df["err_WRF"] = (df["WRF_WS"] - o).abs()
        df["err_WRF_DA"] = (df["WRF_DA_WS"] - o).abs()
        df["err_SRTM_WRF"] = (df["SRTM_WRF_WS"] - o).abs()
        df["err_SRTM_WRF_DA"] = (df["SRTM_WRF_DA_WS"] - o).abs()
        df["improve_USGS1km"] = df["err_WRF"] - df["err_WRF_DA"]
        df["improve_SRTM200m"] = df["err_SRTM_WRF"] - df["err_SRTM_WRF_DA"]
        df["mean_DA_improvement"] = 0.5 * (df["improve_USGS1km"] + df["improve_SRTM200m"])

        # Avoid weak-wind directional ambiguity and prefer times when BOTH DA pairs improve.
        good = df[(df["OBS_WS"] >= 2.0) & (df["improve_USGS1km"] > 0.0) & (df["improve_SRTM200m"] > 0.0)].copy()
        if not good.empty:
            chosen = good.sort_values(
                ["mean_DA_improvement", "OBS_WS"], ascending=[False, False]
            ).iloc[0]
            mode = "obs-verified: both DA pairs improve"
        else:
            warnings.warn(
                "No common time had positive WS-error improvement in BOTH DA pairs. "
                "Falling back to maximum mean DA improvement."
            )
            good = df[df["OBS_WS"] >= 2.0].copy()
            if good.empty:
                good = df.copy()
            chosen = good.sort_values("mean_DA_improvement", ascending=False).iloc[0]
            mode = "obs-verified fallback: maximum mean DA improvement"
    else:
        # Fallback: DA-response magnitude only; do not call this an accuracy improvement.
        df["resp_USGS1km"] = (df["WRF_DA_WS"] - df["WRF_WS"]).abs()
        df["resp_SRTM200m"] = (df["SRTM_WRF_DA_WS"] - df["SRTM_WRF_WS"]).abs()
        df["mean_DA_response"] = 0.5 * (df["resp_USGS1km"] + df["resp_SRTM200m"])
        mean_ws = df[[f"{c}_WS" for c in CASE_ORDER]].mean(axis=1)
        good = df[mean_ws >= 2.0].copy()
        if good.empty:
            good = df.copy()
        chosen = good.sort_values("mean_DA_response", ascending=False).iloc[0]
        mode = "fallback: maximum DA-response magnitude (no OBS accuracy claim)"
        warnings.warn(
            "OBS_FILE is not set or has no matching data. The chosen time maximizes DA-response magnitude, "
            "not verified DA accuracy improvement."
        )

    selected_utc = pd.Timestamp(chosen["time_utc"])
    print_header("Selected representative time")
    print("Selection mode:", mode)
    print("UTC :", selected_utc)
    print("UTC+8:", local_from_utc(selected_utc))
    print(chosen.to_string())
    return selected_utc, df, mode


def choose_section_wd(selected_utc: pd.Timestamp, indexes, obs: Optional[pd.DataFrame]) -> Tuple[float, str]:
    tloc = local_from_utc(selected_utc)
    if obs is not None and not obs.empty and "WD" in obs:
        w = obs.loc[(obs.index >= tloc - pd.Timedelta("30min")) & (obs.index <= tloc + pd.Timedelta("30min")), "WD"]
        wd = circular_mean_deg(w.to_numpy())
        if np.isfinite(wd):
            return wd, "OBS 100-m circular mean (±30 min)"

    # Fallback to the fine-grid DA case at the LiDAR.
    _, wd, _, _ = point_100m(indexes["SRTM_WRF_DA"][selected_utc])
    return wd, "SRTM-WRF-DA 100-m wind direction at LiDAR"


# =============================================================================
# 5. HORIZONTAL 2x4 FIGURE
# =============================================================================


def terrain_levels(ter: np.ndarray) -> np.ndarray:
    lo = math.floor(np.nanmin(ter) / TERRAIN_CONTOUR_INTERVAL_M) * TERRAIN_CONTOUR_INTERVAL_M
    hi = math.ceil(np.nanmax(ter) / TERRAIN_CONTOUR_INTERVAL_M) * TERRAIN_CONTOUR_INTERVAL_M
    return np.arange(lo, hi + TERRAIN_CONTOUR_INTERVAL_M, TERRAIN_CONTOUR_INTERVAL_M)


def quiver_stride(shape: Tuple[int, int]) -> int:
    ny, nx = shape
    return max(1, int(round(nx / HORIZONTAL_QUIVER_TARGET)))


def plot_horizontal_2x5(fields: Dict[str, HField], selected_local: pd.Timestamp,
                        wd_from: float, section_lat: np.ndarray, section_lon: np.ndarray) -> None:
    """Horizontal figure: 2x5.

    First column:
      top: WRF/USGS terrain
      bottom: SRTM-WRF terrain

    Columns 2-5:
      top: four absolute 100-m wind fields
      bottom: four difference fields

    Difference panels intentionally contain NO wind vectors.
    """
    extent = common_square_overlap_extent(fields)
    latg, long, extent = common_plot_grid(extent)

    # Report the actual map window used in the figure.
    lon_width_km = (extent[1] - extent[0]) * 111.32 * np.cos(np.deg2rad(LIDAR_LAT))
    lat_height_km = (extent[3] - extent[2]) * 111.32
    print_header("Horizontal plotting extent")
    print(f"Longitude: {extent[0]:.5f} .. {extent[1]:.5f} E")
    print(f"Latitude : {extent[2]:.5f} .. {extent[3]:.5f} N")
    print(f"Physical size: {lon_width_km:.2f} km × {lat_height_km:.2f} km")

    plot_fields = {}
    for case in CASE_ORDER:
        src = fields[case]
        plot_fields[case] = {
            "ws":  regrid_2d(src, src.ws100, latg, long),
            "u":   regrid_2d(src, src.u100,  latg, long),
            "v":   regrid_2d(src, src.v100,  latg, long),
            "ter": regrid_2d(src, src.ter,    latg, long),
        }

        valid_ws = np.isfinite(plot_fields[case]["ws"])
        valid_ter = np.isfinite(plot_fields[case]["ter"])
        print(f"{case:16s} valid coverage: "
              f"WS={100.0*valid_ws.mean():6.2f}%  "
              f"terrain={100.0*valid_ter.mean():6.2f}%")

    diffs = [
        (plot_fields["WRF_DA"]["ws"] - plot_fields["WRF"]["ws"],
         plot_fields["WRF_DA"]["ter"]),
        (plot_fields["SRTM_WRF_DA"]["ws"] - plot_fields["SRTM_WRF"]["ws"],
         plot_fields["SRTM_WRF_DA"]["ter"]),
        (plot_fields["SRTM_WRF"]["ws"] - plot_fields["WRF"]["ws"],
         plot_fields["SRTM_WRF"]["ter"]),
        (plot_fields["SRTM_WRF_DA"]["ws"] - plot_fields["WRF_DA"]["ws"],
         plot_fields["SRTM_WRF_DA"]["ter"]),
    ]

    abs_arrays = [plot_fields[c]["ws"] for c in CASE_ORDER]
    vmax_abs = ABS_WS_VMAX if ABS_WS_VMAX is not None else robust_percentile(abs_arrays, 98.5)
    vmax_abs = max(6.0, float(vmax_abs))
    abs_levels = np.linspace(ABS_WS_VMIN, vmax_abs, 24)

    diff_arrays = [x[0] for x in diffs]
    vmax_delta = DELTA_WS_VMAX if DELTA_WS_VMAX is not None else robust_percentile(
        [np.abs(x) for x in diff_arrays], 98.0
    )
    vmax_delta = max(1.0, float(vmax_delta))
    diff_levels = np.linspace(-vmax_delta, vmax_delta, 25)

    # Common terrain color range for USGS/WRF and SRTM terrain panels.
    terrain_arrays = [plot_fields["WRF"]["ter"], plot_fields["SRTM_WRF"]["ter"]]
    ter_min = float(np.nanpercentile(np.concatenate([a[np.isfinite(a)] for a in terrain_arrays]), 1.0))
    ter_max = float(np.nanpercentile(np.concatenate([a[np.isfinite(a)] for a in terrain_arrays]), 99.0))
    ter_fill_levels = np.linspace(ter_min, ter_max, 24)

    fig, axes = plt.subplots(2, 5, figsize=(21.8, 12.8), constrained_layout=False)
    top_mappable = None
    bot_mappable = None
    terrain_mappable = None
    st = quiver_stride(latg.shape)

    # ---------------- Terrain: first column ----------------
    # No contour/isoline overlays are drawn anywhere in the horizontal figure.
    terrain_specs = [
        ("WRF", "WRF terrain (USGS 1 km)"),
        ("SRTM_WRF", "SRTM-WRF terrain (200 m)"),
    ]
    for row, (case, title) in enumerate(terrain_specs):
        ax = axes[row, 0]
        ter = plot_fields[case]["ter"]
        terrain_mappable = ax.pcolormesh(
            long, latg, ter,
            shading="auto", cmap="terrain",
            vmin=ter_min, vmax=ter_max
        )

        draw_transect_and_lidar_on_map(
            ax, section_lon, section_lat, bottom_row=(row == 1)
        )
        ax.set_title(title, fontsize=12.4, pad=8)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        set_local_map_aspect(ax)
        ax.grid(alpha=0.10, linewidth=0.35)
        format_horizontal_axes(
            ax,
            show_xlabel=(row == 1),
            show_ylabel=True
        )
        if row == 0:
            ax.set_xticklabels([])
        ax.tick_params(labelsize=9.7)

    # ---------------- Top row: four absolute wind cases ----------------
    for j, case in enumerate(CASE_ORDER, start=1):
        ax = axes[0, j]
        pf = plot_fields[case]

        top_mappable = ax.pcolormesh(
            long, latg, pf["ws"],
            shading="auto", cmap="viridis",
            vmin=abs_levels[0], vmax=abs_levels[-1]
        )

        # Use the SAME quiver helper as the vertical figure:
        # clear shaft + large arrowhead, but no white underlay.
        draw_visible_quiver(
            ax,
            long[::st, ::st], latg[::st, ::st],
            pf["u"][::st, ::st], pf["v"][::st, ::st],
            scale=85, pivot="middle",
        )

        draw_transect_and_lidar_on_map(
            ax, section_lon, section_lat, bottom_row=False
        )
        ax.set_title(ABS_TITLES[j - 1], fontsize=12.4, pad=8)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        set_local_map_aspect(ax)
        ax.grid(alpha=0.10, linewidth=0.35)
        format_horizontal_axes(ax, show_xlabel=False, show_ylabel=False)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(labelsize=9.7)

    # ---------------- Bottom row: four differences, NO arrows ----------------
    for j, (dws, ter) in enumerate(diffs, start=1):
        ax = axes[1, j]
        bot_mappable = ax.pcolormesh(
            long, latg, dws,
            shading="auto", cmap="RdBu_r",
            vmin=diff_levels[0], vmax=diff_levels[-1]
        )

        # Deliberately NO quiver in the second row.
        draw_transect_and_lidar_on_map(
            ax, section_lon, section_lat, bottom_row=True
        )
        ax.set_title(DIFF_TITLES[j - 1], fontsize=11.2, pad=8)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        set_local_map_aspect(ax)
        ax.grid(alpha=0.10, linewidth=0.35)
        format_horizontal_axes(ax, show_xlabel=True, show_ylabel=False)
        ax.set_yticklabels([])
        ax.tick_params(labelsize=9.7)

    fig.suptitle(
        f"Site 2 — terrain and 100-m AGL wind field | "
        f"{selected_local:%Y-%m-%d %H:%M} UTC+8",
        y=0.967, fontsize=15.8,
    )

    # Compact 5-column layout. Panels remain close to square because the
    # geographic extent itself is square in physical distance.
    # Larger inter-row spacing is intentional.  It creates a clean middle band
    # for the upper-row colorbar and prevents any overlap with the lower titles.
    fig.subplots_adjust(
        left=0.050, right=0.985,
        bottom=0.165, top=0.855,
        wspace=0.105, hspace=0.88
    )

    # Terrain colorbar: dedicated to the first column and separated from the map.
    cax_ter = fig.add_axes([0.055, 0.038, 0.150, 0.015])
    cbter = fig.colorbar(terrain_mappable, cax=cax_ter, orientation="horizontal")
    cbter.set_label("Terrain elevation (m MSL)", fontsize=10.3, labelpad=5)
    # Keep only four elevation labels so they do not crowd each other.
    terrain_ticks = np.linspace(ter_min, ter_max, 4)
    cbter.set_ticks(terrain_ticks)
    cbter.ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    cbter.ax.tick_params(labelsize=9.0, pad=3)

    # Absolute-wind colorbar: only for columns 2-5.
    cax1 = fig.add_axes([0.265, 0.522, 0.595, 0.015])
    cb1 = fig.colorbar(top_mappable, cax=cax1, orientation="horizontal")
    cb1.set_label("100-m AGL wind speed (m s$^{-1}$)", fontsize=10.6)
    cb1.ax.tick_params(labelsize=9.2)

    fig.text(
        0.565, 0.478,
        f"Magenta dashed line/star: LiDAR; transect aligned with "
        f"WD={wd_from:.1f}° FROM",
        ha="center", va="center", fontsize=9.7
    )

    # Difference colorbar: only for the four difference panels.
    cax2 = fig.add_axes([0.265, 0.038, 0.595, 0.015])
    cb2 = fig.colorbar(bot_mappable, cax=cax2, orientation="horizontal")
    cb2.set_label("Wind-speed difference, ΔWS (m s$^{-1}$)", fontsize=10.6)
    cb2.ax.tick_params(labelsize=9.2)

    save_figure(fig, "Fig_Site2_horizontal_terrain_100m_2x5")


# =============================================================================
# 6. WIND-ALIGNED VERTICAL SECTION
# =============================================================================


def load_section(ref: TimeRef, dist_km: np.ndarray, line_lat: np.ndarray, line_lon: np.ndarray,
                 flow_to_bearing_deg: float, z_common: np.ndarray) -> SectionField:
    th = np.deg2rad(flow_to_bearing_deg)
    east_unit = np.sin(th)
    north_unit = np.cos(th)

    with Dataset(ref.file) as nc:
        lat_full, lon_full = get_latlon(nc, ref.timeidx)
        j0, j1, i0, i1 = subset_bounds(
            lat_full, lon_full,
            float(np.nanmin(line_lat)) - 0.03, float(np.nanmax(line_lat)) + 0.03,
            float(np.nanmin(line_lon)) - 0.03, float(np.nanmax(line_lon)) + 0.03,
            pad=3,
        )
        lat2d = lat_full[j0:j1, i0:i1]
        lon2d = lon_full[j0:j1, i0:i1]
        u3, v3, z3, ter2, w3 = read_wrf_mass_fields_subset(
            nc, ref.timeidx, j0, j1, i0, i1, need_w=True
        )
        if w3 is None:
            w3 = np.zeros_like(u3)

        along3 = u3 * east_unit + v3 * north_unit
        ws3 = np.hypot(u3, v3)

        z_line = idw_sample_3d(z3, lat2d, lon2d, line_lat, line_lon)
        ws_line_native = idw_sample_3d(ws3, lat2d, lon2d, line_lat, line_lon)
        al_line_native = idw_sample_3d(along3, lat2d, lon2d, line_lat, line_lon)
        w_line_native = idw_sample_3d(w3, lat2d, lon2d, line_lat, line_lon)
        ter_line = idw_sample_2d(ter2, lat2d, lon2d, line_lat, line_lon)

    nzout = z_common.size
    npnt = dist_km.size
    ws_out = np.full((nzout, npnt), np.nan)
    al_out = np.full_like(ws_out, np.nan)
    w_out = np.full_like(ws_out, np.nan)

    for j in range(npnt):
        zc = z_line[:, j]
        order = np.argsort(zc)
        zc = zc[order]
        goodz = np.isfinite(zc)
        if goodz.sum() < 2:
            continue
        zc = zc[goodz]

        for native, out in [(ws_line_native[:, j], ws_out),
                            (al_line_native[:, j], al_out),
                            (w_line_native[:, j], w_out)]:
            vv = native[order][goodz]
            good = np.isfinite(zc) & np.isfinite(vv)
            if good.sum() < 2:
                continue
            out[:, j] = np.interp(z_common, zc[good], vv[good], left=np.nan, right=np.nan)

        below = z_common < ter_line[j]
        ws_out[below, j] = np.nan
        al_out[below, j] = np.nan
        w_out[below, j] = np.nan

    return SectionField(dist_km, z_common, ter_line, ws_out, al_out, w_out)


def plot_vertical_2x4(sections: Dict[str, SectionField], selected_local: pd.Timestamp,
                      wd_from: float, wd_source: str) -> None:
    abs_arrays = [sections[c].ws for c in CASE_ORDER]
    vmax_abs = ABS_WS_VMAX if ABS_WS_VMAX is not None else robust_percentile(abs_arrays, 98.5)
    vmax_abs = max(6.0, float(vmax_abs))
    abs_levels = np.linspace(ABS_WS_VMIN, vmax_abs, 24)

    # Common-grid differences: all sections already sampled to identical x-z grid.
    s10 = sections["WRF"]
    s1d = sections["WRF_DA"]
    s30 = sections["SRTM_WRF"]
    s3d = sections["SRTM_WRF_DA"]

    diffs = [
        (s1d.ws - s10.ws, s1d.along - s10.along, s1d.w - s10.w, s1d.terrain_msl, None),
        (s3d.ws - s30.ws, s3d.along - s30.along, s3d.w - s30.w, s3d.terrain_msl, None),
        (s30.ws - s10.ws, s30.along - s10.along, s30.w - s10.w, s30.terrain_msl, s10.terrain_msl),
        (s3d.ws - s1d.ws, s3d.along - s1d.along, s3d.w - s1d.w, s3d.terrain_msl, s1d.terrain_msl),
    ]
    vmax_delta = DELTA_WS_VMAX if DELTA_WS_VMAX is not None else robust_percentile([np.abs(x[0]) for x in diffs], 98.0)
    vmax_delta = max(1.0, float(vmax_delta))
    diff_levels = np.linspace(-vmax_delta, vmax_delta, 25)

    z_common = s10.z_msl
    x = s10.dist_km
    zmin = float(np.nanmin([np.nanmin(sections[c].terrain_msl) for c in CASE_ORDER])) - 30.0
    zmax = float(np.nanmax([np.nanmax(sections[c].terrain_msl) for c in CASE_ORDER])) + SECTION_TOP_AGL_M

    fig, axes = plt.subplots(2, 4, figsize=(18.8, 12.2), constrained_layout=False)
    top_mappable = None
    bot_mappable = None

    for j, case in enumerate(CASE_ORDER):
        ax = axes[0, j]
        s = sections[case]
        top_mappable = ax.pcolormesh(x, z_common, s.ws, shading="auto", cmap="viridis", vmin=abs_levels[0], vmax=abs_levels[-1])
        ax.fill_between(x, zmin, s.terrain_msl, color="0.38", zorder=5)
        ax.plot(x, s.terrain_msl, color="k", lw=1.0, zorder=6)
        xx = x[::SECTION_QUIVER_X_STEP]
        zz = z_common[::SECTION_QUIVER_Z_STEP]
        uu = s.along[::SECTION_QUIVER_Z_STEP, ::SECTION_QUIVER_X_STEP]
        ww = s.w[::SECTION_QUIVER_Z_STEP, ::SECTION_QUIVER_X_STEP] * W_DISPLAY_EXAGGERATION
        draw_visible_quiver(ax, xx, zz, uu, ww, scale=105, pivot="middle")
        ic = np.argmin(np.abs(x))
        draw_lidar_reference_on_section(ax, 0.0, s.terrain_msl[ic] + TARGET_AGL_M)
        ax.set_title(ABS_TITLES[j], fontsize=13.2, pad=8)
        ax.set_xlim(x.min(), x.max()); ax.set_ylim(zmin, zmax)
        format_vertical_axes(ax, show_xlabel=False, show_ylabel=(j == 0))
        if j != 0:
            ax.set_yticklabels([])
        ax.set_xticklabels([])
        ax.tick_params(labelsize=10.2)
        ax.grid(alpha=0.11, linewidth=0.35)

    for j, (dws, dal, dw, ter_main, ter_other) in enumerate(diffs):
        ax = axes[1, j]
        bot_mappable = ax.pcolormesh(x, z_common, dws, shading="auto", cmap="RdBu_r", vmin=diff_levels[0], vmax=diff_levels[-1])
        ax.fill_between(x, zmin, ter_main, color="0.38", zorder=5)
        ax.plot(x, ter_main, color="k", lw=1.0, zorder=6)
        if ter_other is not None:
            ax.plot(x, ter_other, color="0.88", ls="--", lw=1.0, zorder=7)
        # No wind vectors in the second-row difference panels.
        ic = np.argmin(np.abs(x))
        draw_lidar_reference_on_section(ax, 0.0, ter_main[ic] + TARGET_AGL_M)
        ax.set_title(DIFF_TITLES[j], fontsize=11.9, pad=8)
        ax.set_xlim(x.min(), x.max()); ax.set_ylim(zmin, zmax)
        format_vertical_axes(ax, show_xlabel=True, show_ylabel=(j == 0))
        if j != 0:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=10.1)
        ax.grid(alpha=0.11, linewidth=0.35)

    fig.suptitle(
        f"Site 2 — wind-aligned vertical section through LiDAR | {selected_local:%Y-%m-%d %H:%M} UTC+8",
        y=0.962, fontsize=15.8,
    )

    # Harmonize with the horizontal figure: tighter horizontal spacing and a
    # dedicated middle band for the top colorbar and short explanatory note.
    fig.subplots_adjust(
        left=0.060, right=0.985,
        bottom=0.155, top=0.855,
        wspace=0.085, hspace=0.76
    )

    cax1 = fig.add_axes([0.18, 0.515, 0.64, 0.016])
    cb1 = fig.colorbar(top_mappable, cax=cax1, orientation="horizontal")
    cb1.set_label("Horizontal wind speed (m s$^{-1}$)", fontsize=11.0)
    cb1.ax.tick_params(labelsize=9.8)

    fig.text(0.5, 0.474,
             f"Magenta dashed line/star: LiDAR; vectors: along-section wind + W × {W_DISPLAY_EXAGGERATION:g}",
             ha="center", va="center", fontsize=10.0)

    cax2 = fig.add_axes([0.18, 0.038, 0.64, 0.016])
    cb2 = fig.colorbar(bot_mappable, cax=cax2, orientation="horizontal")
    cb2.set_label("Wind-speed difference, ΔWS (m s$^{-1}$)", fontsize=11.0)
    cb2.ax.tick_params(labelsize=9.8)

    save_figure(fig, "Fig_Site2_vertical_wind_aligned_2x4")


# =============================================================================
# 7. OUTPUT HELPERS
# =============================================================================


def save_figure(fig, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Force an opaque white canvas.  Do not alter the v15 layout/cropping.
    fig.patch.set_facecolor("white")
    fig.patch.set_alpha(1.0)

    if SAVE_PNG:
        # The figure itself is correct (confirmed by the PDF).  At 1800 dpi the
        # PNG can exceed ~30,000 pixels per side, and some PNG encoders/viewers
        # render large tiles as transparent/blank.  Save a publication-quality
        # raster at 600 dpi instead; keep PDF as the lossless/vector master.
        fig.savefig(
            OUT_DIR / f"{stem}.png",
            dpi=PNG_SAVE_DPI,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="white",
            transparent=False,
        )
    if SAVE_PDF:
        fig.savefig(
            OUT_DIR / f"{stem}.pdf",
            bbox_inches="tight",
            facecolor="white",
            edgecolor="white",
            transparent=False,
        )
    plt.close(fig)


# =============================================================================
# 8. MAIN
# =============================================================================


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print_header("1) Checking Site-2 case directories")
    for c in CASE_ORDER:
        p = Path(CASE_DIRS[c])
        print(f"{c:10s} | exists={p.exists()} | {p}")
        if not p.exists():
            raise FileNotFoundError(p)

    print_header("2) Building WRF timestamp index")
    indexes = {}
    for c in CASE_ORDER:
        indexes[c] = build_time_index(CASE_DIRS[c])
        times = sorted(indexes[c])
        print(f"{c:10s}: N={len(times)} | UTC {times[0]} .. {times[-1]} | local {local_from_utc(times[0])} .. {local_from_utc(times[-1])}")

    obs = None
    if OBS_FILE:
        print_header("3) Reading Site-2 LiDAR observations")
        obs = read_site2_obs(OBS_FILE)
        print(f"OBS N={len(obs)} | {obs.index.min()} .. {obs.index.max()}")
    else:
        print_header("3) OBS_FILE is None")
        print("Time selection will use the DA-response fallback, not an observation-verified accuracy criterion.")

    print_header("4) Selecting representative time")
    selected_utc, scan_df, selection_mode = select_representative_time(indexes, obs)
    selected_local = local_from_utc(selected_utc)
    if not scan_df.empty:
        scan_df.to_csv(OUT_DIR / "Site2_representative_time_scan.csv", index=False, encoding="utf-8-sig")

    # Wind direction used for transect orientation.
    wd_from, wd_source = choose_section_wd(selected_utc, indexes, obs)
    flow_to = (wd_from + 180.0) % 360.0
    print(f"Transect WD(FROM)={wd_from:.2f} deg; flow TO bearing={flow_to:.2f} deg; source={wd_source}")

    # Geographic line with negative distance upstream and positive downstream.
    dist_km = np.linspace(-SECTION_HALF_LENGTH_KM, SECTION_HALF_LENGTH_KM, SECTION_NPOINTS)
    line_lat, line_lon = destination_local(LIDAR_LAT, LIDAR_LON, flow_to, dist_km)

    print_header("5) Loading 100-m AGL horizontal fields")
    hfields: Dict[str, HField] = {}
    for c in CASE_ORDER:
        print("Loading", c)
        hfields[c] = load_horizontal(indexes[c][selected_utc])

    print_header("6) Plotting horizontal 2x4")
    plot_horizontal_2x5(hfields, selected_local, wd_from, line_lat, line_lon)

    # Build one common MSL vertical grid using terrain from the horizontal fields.
    ter_min = min(float(np.nanmin(hfields[c].ter)) for c in CASE_ORDER)
    ter_max = max(float(np.nanmax(hfields[c].ter)) for c in CASE_ORDER)
    z0 = math.floor(ter_min / SECTION_DZ_M) * SECTION_DZ_M
    z1 = math.ceil((ter_max + SECTION_TOP_AGL_M) / SECTION_DZ_M) * SECTION_DZ_M
    z_common = np.arange(z0, z1 + SECTION_DZ_M, SECTION_DZ_M)

    print_header("7) Loading wind-aligned vertical sections")
    sections: Dict[str, SectionField] = {}
    for c in CASE_ORDER:
        print("Loading section", c)
        sections[c] = load_section(indexes[c][selected_utc], dist_km, line_lat, line_lon, flow_to, z_common)

    print_header("8) Plotting vertical 2x4")
    plot_vertical_2x4(sections, selected_local, wd_from, wd_source)

    # Summary text for manuscript bookkeeping.
    summary = [
        f"selected_time_UTC={selected_utc}",
        f"selected_time_UTC+8={selected_local}",
        f"selection_mode={selection_mode}",
        f"section_wind_direction_FROM_deg={wd_from:.3f}",
        f"section_flow_bearing_TO_deg={flow_to:.3f}",
        f"section_direction_source={wd_source}",
        f"horizontal_height_AGL_m={TARGET_AGL_M}",
        f"section_half_length_km={SECTION_HALF_LENGTH_KM}",
        "main_cases=" + ", ".join(f"{k}:{v}" for k, v in CASE_DIRS.items()),
    ]
    (OUT_DIR / "Site2_figure_selection_summary.txt").write_text("\n".join(summary), encoding="utf-8")

    print_header("DONE")
    print("Selected local time:", selected_local)
    print("Selection mode:", selection_mode)
    print("Output directory:", OUT_DIR.resolve())
    print("  Fig_Site2_horizontal_100m_2x4.[png/pdf]")
    print("  Fig_Site2_vertical_wind_aligned_2x4.[png/pdf]")
    print("  Site2_representative_time_scan.csv")
    print("  Site2_figure_selection_summary.txt")


if __name__ == "__main__":
    main()
