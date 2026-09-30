#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper 1 - Section 3.5
HPC extractor for terrain and boundary-layer diagnostics
========================================================

Purpose
-------
This script does ONLY lightweight extraction on the supercomputer. It does not
produce the final Section 3.5 paper figures. The small outputs are copied back to
the local workstation and are then consumed by the local 3.5 analysis script.

It extracts:
  1) terrain/grid information around each LiDAR site
     - XLAT / XLONG / HGT from WRF wrfout
     - or XLAT_M / XLONG_M / HGT_M from geo_em.d04.nc when supplied
     - saves a LiDAR-centred terrain patch as NPZ + metadata CSV

  2) local boundary-layer diagnostics from wrfout
     - HFX, PBLH, UST
     - optional T2, Q2, PSFC (extracted when present)
     - nearest grid-cell value AND 3x3 neighbourhood mean/std
     - UTC and UTC+8 timestamps

Scientific use in Section 3.5
-----------------------------
- Wind-speed / terrain-relative inflow / vertical-shear regimes are defined from
  OBS in the local analysis.
- HFX/PBLH/UST are auxiliary mechanism diagnostics, not the primary regime axes.
- For regime classification, use the BASELINE WRF diagnostics so that the regime
  label is not itself changed by DA. Other cases are extracted only for optional
  diagnostic comparison.
- Terrain patches are used locally to determine a physically defensible terrain
  axis / valley-ridge orientation. This HPC script deliberately does NOT invent a
  terrain axis from a single gradient statistic.

Dependencies
------------
Python 3 + numpy + pandas + netCDF4
No wrf-python and no cartopy are required.

Default command (recommended)
-----------------------------
Run ONCE with no arguments:

  python paper1_3_5_HPC_extract_ALL_IN_ONE.py

The default now extracts ALL currently configured information for BOTH Site 1
and Site 2: terrain + boundary-layer diagnostics + coverage/inventory audits.

Optional debugging commands are still available:
  python paper1_3_5_HPC_extract_ALL_IN_ONE.py --site site1 --mode terrain
  python paper1_3_5_HPC_extract_ALL_IN_ONE.py --site site2 --mode bl

Outputs are written under:
  ./paper1_3_5_HPC_extract/site1/
  ./paper1_3_5_HPC_extract/site2/
plus cross-site summary CSV files in ./paper1_3_5_HPC_extract/
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from netCDF4 import Dataset


# =============================================================================
# 0. USER SETTINGS
# =============================================================================

UTC_OFFSET_H = 8
WRF_GLOB = "wrfout_d04_*"
TERRAIN_PATCH_RADIUS_KM = 20.0
NEIGHBOUR_HALF_WIDTH = 1       # 1 => 3x3 neighbourhood
EXPECTED_CADENCE_MIN = 10.0      # paper comparison cadence; used only for coverage audit

# Optional static fields worth carrying back when they are available. They are
# NOT required by Section 3.5, but cost almost nothing to preserve once terrain
# is being read.
OPTIONAL_STATIC_VARS = ["LANDMASK", "LU_INDEX"]

# Main variables needed for the Section 3.5 mechanism discussion.
BL_VARIABLES = ["HFX", "PBLH", "UST", "T2", "Q2", "PSFC"]
PRIMARY_BL_VARIABLES = ["HFX", "PBLH", "UST"]

# Output root. By default it is created where this script is run.
OUT_ROOT = Path.cwd() / "paper1_3_5_HPC_extract"


@dataclass
class SiteConfig:
    name: str
    label: str
    lidar_lat: float
    lidar_lon: float
    eval_start_local: pd.Timestamp
    eval_end_local: pd.Timestamp
    wrf_case_dirs: Dict[str, Optional[Path]] = field(default_factory=dict)
    # Optional geo_em paths. If absent, terrain is read from wrfout HGT.
    geo_em_paths: Dict[str, Optional[Path]] = field(default_factory=dict)
    terrain_cases: Sequence[str] = field(default_factory=tuple)


# -----------------------------------------------------------------------------
# Site 1 / YuShe
# -----------------------------------------------------------------------------
# The two paths below are read from the user's screenshots. If the absolute HPC
# prefix on your machine is different, edit ONLY these path strings.
SITE1_WRF_DIR = Path(
    "/data/home/maguolin/ask/goldwind/"
    "yushe_2022_12_22_15_without_nudging_k_les/MMC/wrfout"
)
SITE1_SRTM_WRF_DA_DIR = Path(
    "/data/home/maguolin/ask/goldwind/"
    "yushe_2022_12_22_15_with_nudging_new_k_les/MMC/wrfout"
)

# YuShe LiDAR coordinates already used in the user's study-area files.
SITE1 = SiteConfig(
    name="site1",
    label="Site 1 (YuShe)",
    lidar_lat=37.22866700,
    lidar_lon=112.70750004,
    eval_start_local=pd.Timestamp("2022-12-21 00:00:00"),
    eval_end_local=pd.Timestamp("2022-12-23 00:00:00"),
    wrf_case_dirs={
        "WRF": SITE1_WRF_DIR,
        # Only the two wrfout directories explicitly supplied in the screenshots
        # are configured here. Add the other two only if you later want their BL
        # diagnostics; they are NOT required for the terrain extraction requested now.
        "SRTM-WRF-DA": SITE1_SRTM_WRF_DA_DIR,
    },
    geo_em_paths={
        "WRF": None,
        "SRTM-WRF-DA": None,
    },
    terrain_cases=("WRF", "SRTM-WRF-DA"),
)


# -----------------------------------------------------------------------------
# Site 2 / MiLe
# -----------------------------------------------------------------------------
SITE2_ROOT = Path("/data/home/maguolin/ask/nudging/mile")
SITE2 = SiteConfig(
    name="site2",
    label="Site 2 (MiLe)",
    lidar_lat=23.869833,
    lidar_lon=103.230806,
    eval_start_local=pd.Timestamp("2023-09-17 00:00:00"),
    eval_end_local=pd.Timestamp("2023-09-18 00:00:00"),
    wrf_case_dirs={
        "WRF": SITE2_ROOT / "mile2_USGS_1km_without_nudging",
        "WRF-DA": SITE2_ROOT / "mile2_USGS_1km_with_nudging",
        "SRTM-WRF": SITE2_ROOT / "mile2_SRTM_200m_without_nudging_test1",
        "SRTM-WRF-DA": SITE2_ROOT / "mile2_SRTM_200m_with_nudging",
    },
    # Fill these two paths later if you want to force extraction from geo_em.
    # If left as None, the script automatically reads HGT from the first wrfout.
    geo_em_paths={
        "WRF": None,          # e.g. Path("/path/to/USGS/geo_em.d04.nc")
        "SRTM-WRF": None,     # e.g. Path("/path/to/SRTM/geo_em.d04.nc")
    },
    terrain_cases=("WRF", "SRTM-WRF"),
)

SITE_CONFIGS = {"site1": SITE1, "site2": SITE2}


# =============================================================================
# 1. BASIC UTILITIES
# =============================================================================

def print_header(text: str) -> None:
    print("\n" + "=" * 92)
    print(text)
    print("=" * 92)


def parse_time_from_filename(path: str) -> Optional[pd.Timestamp]:
    m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2})", os.path.basename(path))
    if not m:
        return None
    try:
        return pd.Timestamp(datetime.strptime(m.group(1), "%Y-%m-%d_%H:%M:%S"))
    except Exception:
        return None


def decode_wrf_times(nc: Dataset, file_path: str) -> List[pd.Timestamp]:
    """Return WRF times as naive UTC timestamps.

    The existing Paper-1 workflow treats WRF model times as UTC and converts to
    local UTC+8 for comparison with observations.
    """
    if "Times" in nc.variables:
        arr = nc.variables["Times"][:]
        out: List[pd.Timestamp] = []
        for row in arr:
            if getattr(row, "dtype", None) is not None and row.dtype.kind == "S":
                s = b"".join(row.tolist()).decode("ascii", errors="ignore")
            else:
                chars = []
                for x in row:
                    chars.append(x.decode("ascii", errors="ignore") if isinstance(x, bytes) else str(x))
                s = "".join(chars)
            s = s.strip().replace("\x00", "")
            out.append(pd.Timestamp(datetime.strptime(s, "%Y-%m-%d_%H:%M:%S")))
        return out

    t = parse_time_from_filename(file_path)
    if t is not None:
        return [t]
    raise ValueError(f"Cannot determine WRF time for {file_path}")


def local_from_utc(t: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(t) + pd.Timedelta(hours=UTC_OFFSET_H)


def list_wrf_files(case_dir: Path) -> List[str]:
    """List d04 wrfout files ONLY from the explicitly configured case directory.

    IMPORTANT:
    - No recursive search is performed.
    - This avoids expensive scans of the large /data/home/maguolin/ask/nudging/mile tree.
    - Site 1 paths already point to the exact ``.../MMC/wrfout`` folders.
    - Site 2 paths point directly to the four known case folders, where the
      existing Site-2 plotting script already reads ``wrfout_d04_*`` directly.

    If a configured directory contains no matching file, the script reports it
    immediately instead of trying to discover another directory silently.
    """
    if case_dir is None:
        return []
    case_dir = Path(case_dir)
    if not case_dir.exists():
        return []
    return sorted(glob.glob(str(case_dir / WRF_GLOB)))


def print_case_directory_inventory(cfg: SiteConfig) -> pd.DataFrame:
    """Fast, non-recursive inventory of the explicitly configured WRF folders."""
    rows = []
    print("Configured case directories (non-recursive):")
    for case, case_dir in cfg.wrf_case_dirs.items():
        p = Path(case_dir) if case_dir is not None else None
        exists = bool(p is not None and p.exists())
        files = list_wrf_files(p) if exists else []
        print(f"  {case:16s}: exists={str(exists):5s}  wrfout_d04 files={len(files):4d}  {p}")
        rows.append({
            "site": cfg.name,
            "case": case,
            "case_dir": str(p) if p is not None else "",
            "directory_exists": exists,
            "n_direct_wrfout_d04_files": len(files),
            "first_file": files[0] if files else "",
            "last_file": files[-1] if files else "",
        })
    return pd.DataFrame(rows)


def _time_slice(var, timeidx: int) -> np.ndarray:
    """Read a variable, removing a leading Time dimension when present."""
    dims = [str(x).lower() for x in getattr(var, "dimensions", ())]
    if var.ndim >= 3 and dims and dims[0] == "time":
        return np.asarray(var[timeidx], dtype=float)
    return np.asarray(var[:], dtype=float)


def _first_time_slice(var) -> np.ndarray:
    dims = [str(x).lower() for x in getattr(var, "dimensions", ())]
    if var.ndim >= 3 and dims and dims[0] == "time":
        return np.asarray(var[0], dtype=float)
    return np.asarray(var[:], dtype=float)


def _squeeze_2d(a: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(a, dtype=float)
    x = np.squeeze(x)
    if x.ndim != 2:
        raise ValueError(f"{name} did not reduce to 2-D; shape={x.shape}")
    return x


def read_latlon_hgt_from_wrfout(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    with Dataset(path) as nc:
        lat_name = "XLAT" if "XLAT" in nc.variables else "XLAT_M"
        lon_name = "XLONG" if "XLONG" in nc.variables else "XLONG_M"
        hgt_name = "HGT" if "HGT" in nc.variables else "HGT_M"
        missing = [n for n in (lat_name, lon_name, hgt_name) if n not in nc.variables]
        if missing:
            raise KeyError(f"Missing terrain variables in {path}: {missing}")
        lat = _squeeze_2d(_first_time_slice(nc.variables[lat_name]), lat_name)
        lon = _squeeze_2d(_first_time_slice(nc.variables[lon_name]), lon_name)
        hgt = _squeeze_2d(_first_time_slice(nc.variables[hgt_name]), hgt_name)
    return lat, lon, hgt, f"wrfout:{hgt_name}"


def read_latlon_hgt_from_geo_em(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    with Dataset(str(path)) as nc:
        lat_candidates = ["XLAT_M", "XLAT"]
        lon_candidates = ["XLONG_M", "XLONG"]
        hgt_candidates = ["HGT_M", "HGT"]
        lat_name = next((n for n in lat_candidates if n in nc.variables), None)
        lon_name = next((n for n in lon_candidates if n in nc.variables), None)
        hgt_name = next((n for n in hgt_candidates if n in nc.variables), None)
        if lat_name is None or lon_name is None or hgt_name is None:
            raise KeyError(
                f"geo_em {path} must contain XLAT_M/XLAT, XLONG_M/XLONG and HGT_M/HGT"
            )
        lat = _squeeze_2d(_first_time_slice(nc.variables[lat_name]), lat_name)
        lon = _squeeze_2d(_first_time_slice(nc.variables[lon_name]), lon_name)
        hgt = _squeeze_2d(_first_time_slice(nc.variables[hgt_name]), hgt_name)
    return lat, lon, hgt, f"geo_em:{hgt_name}"


def local_xy_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> Tuple[np.ndarray, np.ndarray]:
    y = (np.asarray(lat, dtype=float) - lat0) * 111.32
    x = (np.asarray(lon, dtype=float) - lon0) * 111.32 * np.cos(np.deg2rad(lat0))
    return x, y


def nearest_ij(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> Tuple[int, int, float]:
    x, y = local_xy_km(lat, lon, lat0, lon0)
    d2 = x * x + y * y
    j, i = np.unravel_index(np.nanargmin(d2), d2.shape)
    return int(j), int(i), float(np.sqrt(d2[j, i]))


def patch_slices(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float, radius_km: float) -> Tuple[slice, slice, np.ndarray]:
    x, y = local_xy_km(lat, lon, lat0, lon0)
    dist = np.hypot(x, y)
    m = np.isfinite(dist) & (dist <= radius_km)
    if not np.any(m):
        raise ValueError("No grid cells fall inside the requested terrain patch radius")
    jj, ii = np.where(m)
    j0, j1 = int(jj.min()), int(jj.max()) + 1
    i0, i1 = int(ii.min()), int(ii.max()) + 1
    return slice(j0, j1), slice(i0, i1), dist[j0:j1, i0:i1]


def safe_stats_2d(field: np.ndarray, j: int, i: int, half_width: int = 1) -> Dict[str, float]:
    f = np.asarray(field, dtype=float)
    ny, nx = f.shape
    j0, j1 = max(0, j-half_width), min(ny, j+half_width+1)
    i0, i1 = max(0, i-half_width), min(nx, i+half_width+1)
    box = f[j0:j1, i0:i1]
    valid = box[np.isfinite(box)]
    center = float(f[j, i]) if np.isfinite(f[j, i]) else np.nan
    if valid.size == 0:
        return {"point": center, "mean3x3": np.nan, "std3x3": np.nan, "min3x3": np.nan, "max3x3": np.nan, "n3x3": 0}
    return {
        "point": center,
        "mean3x3": float(np.mean(valid)),
        "std3x3": float(np.std(valid, ddof=0)),
        "min3x3": float(np.min(valid)),
        "max3x3": float(np.max(valid)),
        "n3x3": int(valid.size),
    }


def discover_geo_em_candidates(cfg: SiteConfig) -> pd.DataFrame:
    """Inventory nearby geo_em.d04 files without silently assigning them to a case.

    The actual model terrain can always be read from wrfout HGT, so an ambiguous
    geo_em file is never auto-used. This inventory is only for traceability.
    """
    roots = []
    for p in cfg.wrf_case_dirs.values():
        if p is None:
            continue
        q = Path(p)
        for r in [q, q.parent, q.parent.parent]:
            if r.exists() and r not in roots:
                roots.append(r)
    # Site-2 common root is useful and still bounded.
    if cfg.name == "site2" and SITE2_ROOT.exists() and SITE2_ROOT not in roots:
        roots.append(SITE2_ROOT)

    seen = set()
    rows = []
    for root in roots:
        try:
            for pat in ("geo_em.d04.nc", "geo_em.d04*", "geo_em_d04*"):
                for fp in root.rglob(pat):
                    if not fp.is_file():
                        continue
                    key = str(fp.resolve())
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append({"site": cfg.name, "search_root": str(root), "geo_em_candidate": str(fp)})
        except Exception as exc:
            rows.append({"site": cfg.name, "search_root": str(root), "geo_em_candidate": "", "error": str(exc)})
    return pd.DataFrame(rows)


def coverage_audit_from_times(times: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> Dict[str, object]:
    """Return cadence/coverage diagnostics for one extracted case."""
    t = pd.to_datetime(times, errors="coerce").dropna().sort_values().drop_duplicates()
    eval_minutes = (end - start).total_seconds() / 60.0
    expected_n = int(round(eval_minutes / EXPECTED_CADENCE_MIN))
    out = {
        "expected_cadence_min": EXPECTED_CADENCE_MIN,
        "nominal_expected_rows": expected_n,
        "coverage_fraction_of_nominal": np.nan,
        "inferred_median_cadence_min": np.nan,
        "max_time_gap_min": np.nan,
        "n_gaps_gt_1p5_expected_cadence": 0,
        "coverage_duration_h_from_first_to_last": 0.0,
    }
    if len(t) == 0:
        return out
    out["coverage_fraction_of_nominal"] = float(len(t) / expected_n) if expected_n > 0 else np.nan
    if len(t) >= 2:
        dt = np.diff(t.astype("int64").to_numpy()) / 60e9
        out["inferred_median_cadence_min"] = float(np.nanmedian(dt))
        out["max_time_gap_min"] = float(np.nanmax(dt))
        out["n_gaps_gt_1p5_expected_cadence"] = int(np.sum(dt > 1.5 * EXPECTED_CADENCE_MIN))
        out["coverage_duration_h_from_first_to_last"] = float((t.iloc[-1] - t.iloc[0]).total_seconds() / 3600.0)
    return out


# =============================================================================
# 2. TERRAIN EXTRACTION
# =============================================================================

def terrain_source_for_case(cfg: SiteConfig, case: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    geo = cfg.geo_em_paths.get(case)
    if geo is not None and Path(geo).exists():
        lat, lon, hgt, source_kind = read_latlon_hgt_from_geo_em(Path(geo))
        return lat, lon, hgt, source_kind, str(geo)

    case_dir = cfg.wrf_case_dirs.get(case)
    if case_dir is None:
        raise FileNotFoundError(f"No wrfout directory configured for {cfg.name} {case}")
    files = list_wrf_files(case_dir)
    if not files:
        raise FileNotFoundError(f"No {WRF_GLOB} files found under {case_dir}")
    fp = files[0]
    lat, lon, hgt, source_kind = read_latlon_hgt_from_wrfout(fp)
    return lat, lon, hgt, source_kind, fp


def extract_terrain(cfg: SiteConfig, out_dir: Path) -> pd.DataFrame:
    print_header(f"{cfg.label}: TERRAIN EXTRACTION")
    rows: List[Dict[str, object]] = []

    for case in cfg.terrain_cases:
        try:
            lat, lon, hgt, source_kind, source_file = terrain_source_for_case(cfg, case)
            js, is_, dist_patch = patch_slices(
                lat, lon, cfg.lidar_lat, cfg.lidar_lon, TERRAIN_PATCH_RADIUS_KM
            )
            latp = lat[js, is_]
            lonp = lon[js, is_]
            hgtp = hgt[js, is_]
            xp, yp = local_xy_km(latp, lonp, cfg.lidar_lat, cfg.lidar_lon)
            mask = dist_patch <= TERRAIN_PATCH_RADIUS_KM

            # Preserve the rectangular patch plus a circular mask; local analysis can
            # choose either representation without having to return to the HPC files.
            npz_path = out_dir / f"{cfg.name}_{case.replace('-', '_')}_terrain_patch_{int(TERRAIN_PATCH_RADIUS_KM)}km.npz"
            np.savez_compressed(
                npz_path,
                lat=latp,
                lon=lonp,
                hgt_m=hgtp,
                x_km=xp,
                y_km=yp,
                dist_km=dist_patch,
                inside_radius=mask,
                lidar_lat=np.array(cfg.lidar_lat),
                lidar_lon=np.array(cfg.lidar_lon),
                radius_km=np.array(TERRAIN_PATCH_RADIUS_KM),
            )

            jn, in_, dn = nearest_ij(lat, lon, cfg.lidar_lat, cfg.lidar_lon)
            vals = hgtp[mask & np.isfinite(hgtp)]
            row = {
                "site": cfg.name,
                "case": case,
                "source_kind": source_kind,
                "source_file": source_file,
                "grid_shape_y": int(lat.shape[0]),
                "grid_shape_x": int(lat.shape[1]),
                "lidar_lat": cfg.lidar_lat,
                "lidar_lon": cfg.lidar_lon,
                "nearest_j": jn,
                "nearest_i": in_,
                "nearest_grid_distance_km": dn,
                "nearest_grid_lat": float(lat[jn, in_]),
                "nearest_grid_lon": float(lon[jn, in_]),
                "nearest_HGT_m": float(hgt[jn, in_]),
                "terrain_patch_radius_km": TERRAIN_PATCH_RADIUS_KM,
                "patch_n_inside_radius": int(vals.size),
                "patch_HGT_mean_m": float(np.mean(vals)) if vals.size else np.nan,
                "patch_HGT_std_m": float(np.std(vals, ddof=0)) if vals.size else np.nan,
                "patch_HGT_min_m": float(np.min(vals)) if vals.size else np.nan,
                "patch_HGT_max_m": float(np.max(vals)) if vals.size else np.nan,
                "patch_relief_m": float(np.max(vals)-np.min(vals)) if vals.size else np.nan,
                "npz_output": str(npz_path),
            }
            rows.append(row)
            print(f"[OK] {case}: {source_file}")
            print(f"     nearest HGT={row['nearest_HGT_m']:.2f} m; grid distance={dn:.3f} km")
            print(f"     20-km relief={row['patch_relief_m']:.2f} m; saved {npz_path.name}")
        except Exception as exc:
            warnings.warn(f"Terrain extraction failed for {cfg.name} {case}: {exc}")
            rows.append({
                "site": cfg.name,
                "case": case,
                "source_kind": "FAILED",
                "source_file": "",
                "error": str(exc),
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{cfg.name}_terrain_metadata.csv", index=False, encoding="utf-8-sig")
    return df


# =============================================================================
# 3. BOUNDARY-LAYER DIAGNOSTIC EXTRACTION
# =============================================================================

def get_wrf_latlon(nc: Dataset, timeidx: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    lat_name = "XLAT" if "XLAT" in nc.variables else "XLAT_M"
    lon_name = "XLONG" if "XLONG" in nc.variables else "XLONG_M"
    if lat_name not in nc.variables or lon_name not in nc.variables:
        raise KeyError("WRF file does not contain XLAT/XLONG")
    lat = _squeeze_2d(_time_slice(nc.variables[lat_name], timeidx), lat_name)
    lon = _squeeze_2d(_time_slice(nc.variables[lon_name], timeidx), lon_name)
    return lat, lon


def get_surface_2d(nc: Dataset, var_name: str, timeidx: int) -> np.ndarray:
    if var_name not in nc.variables:
        raise KeyError(var_name)
    a = _time_slice(nc.variables[var_name], timeidx)
    a = np.squeeze(a)
    if a.ndim != 2:
        raise ValueError(f"{var_name} expected 2-D after time slicing; got {a.shape}")
    return np.asarray(a, dtype=float)


def extract_case_bl(cfg: SiteConfig, case: str, case_dir: Path, out_dir: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    files = list_wrf_files(case_dir)
    if not files:
        raise FileNotFoundError(f"No {WRF_GLOB} files under {case_dir}")

    rows: List[Dict[str, object]] = []
    inventory_seen: Dict[str, Dict[str, str]] = {}
    nearest_cache: Optional[Tuple[int, int, float, float, float]] = None
    n_file_errors = 0

    print(f"\n[{cfg.name}] {case}: scanning {len(files)} wrfout files")

    for ifile, fp in enumerate(files, 1):
        try:
            with Dataset(fp) as nc:
                times_utc = decode_wrf_times(nc, fp)
                for timeidx, tutc in enumerate(times_utc):
                    tlocal = local_from_utc(tutc)
                    # Keep only the paper's evaluation window. Terrain is extracted separately.
                    if not (cfg.eval_start_local <= tlocal < cfg.eval_end_local):
                        continue

                    lat, lon = get_wrf_latlon(nc, timeidx)
                    if nearest_cache is None:
                        j, i, dkm = nearest_ij(lat, lon, cfg.lidar_lat, cfg.lidar_lon)
                        nearest_cache = (j, i, dkm, float(lat[j, i]), float(lon[j, i]))
                    else:
                        j, i, dkm, _, _ = nearest_cache

                    rec: Dict[str, object] = {
                        "site": cfg.name,
                        "case": case,
                        "time_utc": tutc,
                        "time_local_UTC8": tlocal,
                        "source_file": fp,
                        "timeidx": timeidx,
                        "nearest_j": j,
                        "nearest_i": i,
                        "nearest_grid_distance_km": dkm,
                        "nearest_grid_lat": float(lat[j, i]),
                        "nearest_grid_lon": float(lon[j, i]),
                    }

                    for var_name in BL_VARIABLES:
                        if var_name not in nc.variables:
                            rec[f"{var_name}_point"] = np.nan
                            rec[f"{var_name}_mean3x3"] = np.nan
                            rec[f"{var_name}_std3x3"] = np.nan
                            continue

                        var = nc.variables[var_name]
                        inventory_seen[var_name] = {
                            "units": str(getattr(var, "units", "")),
                            "description": str(getattr(var, "description", getattr(var, "long_name", ""))),
                        }
                        f2d = get_surface_2d(nc, var_name, timeidx)
                        s = safe_stats_2d(f2d, j, i, NEIGHBOUR_HALF_WIDTH)
                        rec[f"{var_name}_point"] = s["point"]
                        rec[f"{var_name}_mean3x3"] = s["mean3x3"]
                        rec[f"{var_name}_std3x3"] = s["std3x3"]

                    rows.append(rec)
        except Exception as exc:
            n_file_errors += 1
            warnings.warn(f"Skip unreadable/problematic file {fp}: {exc}")

        if ifile == 1 or ifile % 25 == 0 or ifile == len(files):
            print(f"  processed {ifile:4d}/{len(files):4d} files; extracted rows={len(rows)}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("time_local_UTC8").drop_duplicates(
            subset=["case", "time_local_UTC8"], keep="first"
        )

    out_csv = out_dir / f"{cfg.name}_{case.replace('-', '_')}_BL_diagnostics.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    inv_rows = []
    for name in BL_VARIABLES:
        meta = inventory_seen.get(name, {})
        inv_rows.append({
            "site": cfg.name,
            "case": case,
            "variable": name,
            "found": name in inventory_seen,
            "units": meta.get("units", ""),
            "description": meta.get("description", ""),
        })
    pd.DataFrame(inv_rows).to_csv(
        out_dir / f"{cfg.name}_{case.replace('-', '_')}_BL_variable_inventory.csv",
        index=False, encoding="utf-8-sig"
    )

    cov = coverage_audit_from_times(
        df["time_local_UTC8"] if not df.empty else pd.Series(dtype="datetime64[ns]"),
        cfg.eval_start_local, cfg.eval_end_local
    )
    summary: Dict[str, object] = {
        "site": cfg.name,
        "case": case,
        "case_dir": str(case_dir),
        "n_wrf_files_found": len(files),
        "n_file_errors": n_file_errors,
        "n_rows_extracted": int(len(df)),
        "local_time_start": pd.NaT if df.empty else df["time_local_UTC8"].min(),
        "local_time_end": pd.NaT if df.empty else df["time_local_UTC8"].max(),
        "evaluation_start_local": cfg.eval_start_local,
        "evaluation_end_exclusive_local": cfg.eval_end_local,
        "baseline_authoritative_for_regime_labels": case == "WRF",
        "all_primary_BL_variables_found": all(v in inventory_seen for v in PRIMARY_BL_VARIABLES),
        "variables_found": ";".join([v for v in BL_VARIABLES if v in inventory_seen]),
        "variables_missing": ";".join([v for v in BL_VARIABLES if v not in inventory_seen]),
        "output_csv": str(out_csv),
        **cov,
    }

    if not df.empty:
        print(f"  [OK] rows={len(df)}, local coverage={summary['local_time_start']} .. {summary['local_time_end']}")
        print(f"       variables found: {summary['variables_found']}")
        if summary["variables_missing"]:
            print(f"       variables missing: {summary['variables_missing']}")
        frac = summary.get("coverage_fraction_of_nominal", np.nan)
        if np.isfinite(frac):
            print(f"       nominal 10-min coverage fraction: {100.0*frac:.1f}%")
            if frac < 0.80:
                print("       [CHECK] This case does NOT cover most of the configured evaluation window.")
    else:
        print("  [WARNING] No records inside the configured evaluation window.")

    return df, summary


def extract_bl(cfg: SiteConfig, out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print_header(f"{cfg.label}: BOUNDARY-LAYER DIAGNOSTICS")
    frames: List[pd.DataFrame] = []
    summaries: List[Dict[str, object]] = []

    for case, case_dir in cfg.wrf_case_dirs.items():
        if case_dir is None:
            continue
        if not case_dir.exists():
            warnings.warn(f"Configured directory does not exist: {case} -> {case_dir}")
            summaries.append({
                "site": cfg.name,
                "case": case,
                "case_dir": str(case_dir),
                "n_wrf_files_found": 0,
                "n_rows_extracted": 0,
                "error": "directory does not exist",
            })
            continue
        try:
            d, s = extract_case_bl(cfg, case, case_dir, out_dir)
            frames.append(d)
            summaries.append(s)
        except Exception as exc:
            warnings.warn(f"BL extraction failed for {cfg.name} {case}: {exc}")
            summaries.append({
                "site": cfg.name,
                "case": case,
                "case_dir": str(case_dir),
                "n_wrf_files_found": 0,
                "n_rows_extracted": 0,
                "error": str(exc),
            })

    all_df = pd.concat([d for d in frames if not d.empty], ignore_index=True) if any(not d.empty for d in frames) else pd.DataFrame()
    if not all_df.empty:
        all_df = all_df.sort_values(["case", "time_local_UTC8"])
    all_df.to_csv(out_dir / f"{cfg.name}_BL_diagnostics_all_cases.csv", index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / f"{cfg.name}_BL_extraction_summary.csv", index=False, encoding="utf-8-sig")
    return all_df, summary_df


# =============================================================================
# 4. OVERALL AUDIT / README
# =============================================================================

def write_readme(cfg: SiteConfig, out_dir: Path, mode: str) -> None:
    txt = "Paper 1 - Section 3.5 HPC extraction\n\n"
    txt += f"Site: {cfg.label}\n"
    txt += f"LiDAR: {cfg.lidar_lat:.8f} N, {cfg.lidar_lon:.8f} E\n"
    txt += f"Evaluation window (local UTC+8): {cfg.eval_start_local} to {cfg.eval_end_local} (end exclusive)\n"
    txt += f"Mode: {mode}\n\n"
    txt += "Scientific-use rules:\n"
    txt += "1. Use OBS to define wind-speed, terrain-relative inflow and vertical-shear regimes.\n"
    txt += "2. Use BASELINE WRF HFX/PBLH/UST as the common mechanism labels if stability/PBL context is needed.\n"
    txt += "3. Other-case BL diagnostics are supplementary only; do not let DA define its own regime labels.\n"
    txt += "4. Terrain NPZ files are for local DEM/terrain-axis analysis. The extractor does not assign a valley/ridge axis automatically.\n"
    txt += "5. Site 1 screenshot wrfout folders may cover only a short selected period. If so, they are sufficient for terrain extraction but NOT for full-period BL-regime statistics.\n"
    txt += "6. Check BL_extraction_summary.csv: coverage_fraction_of_nominal should be interpreted before any full-period mechanism claim.\n"
    txt += "7. No recursive geo_em/wrfout discovery is performed. Exact configured case directories are used directly; wrfout HGT is the terrain actually used by each run unless an exact geo_em path is explicitly configured.\n\n"
    txt += "Configured wrfout directories:\n"
    for case, p in cfg.wrf_case_dirs.items():
        txt += f"  {case}: {p}\n"
    txt += "\nConfigured geo_em paths:\n"
    for case, p in cfg.geo_em_paths.items():
        txt += f"  {case}: {p}\n"
    (out_dir / "README_3_5_HPC_extract.txt").write_text(txt, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract terrain and BL diagnostics for Paper 1 Section 3.5")
    parser.add_argument("--site", choices=["site1", "site2", "all"], default="all")
    parser.add_argument("--mode", choices=["all", "terrain", "bl"], default="all")
    args = parser.parse_args()

    sites = [SITE_CONFIGS[args.site]] if args.site != "all" else [SITE1, SITE2]

    for cfg in sites:
        out_dir = OUT_ROOT / cfg.name
        out_dir.mkdir(parents=True, exist_ok=True)
        print_header(f"START {cfg.label}")
        print(f"LiDAR: lat={cfg.lidar_lat:.8f}, lon={cfg.lidar_lon:.8f}")
        print(f"Output: {out_dir}")
        write_readme(cfg, out_dir, args.mode)

        # Fast directory check only.  Do NOT recursively search for geo_em or wrfout.
        # Terrain defaults to HGT from the explicitly configured wrfout case.  If an
        # exact geo_em path is supplied later in cfg.geo_em_paths, extract_terrain()
        # will use that exact file directly.
        dir_inventory = print_case_directory_inventory(cfg)
        dir_inventory.to_csv(
            out_dir / f"{cfg.name}_configured_case_directory_inventory.csv",
            index=False, encoding="utf-8-sig"
        )

        terrain_df = pd.DataFrame()
        bl_df = pd.DataFrame()
        bl_summary = pd.DataFrame()

        if args.mode in ("all", "terrain"):
            terrain_df = extract_terrain(cfg, out_dir)

        if args.mode in ("all", "bl"):
            bl_df, bl_summary = extract_bl(cfg, out_dir)

        # One compact status file for easy checking after the run.
        status_rows = []
        if not terrain_df.empty:
            for _, r in terrain_df.iterrows():
                status_rows.append({
                    "component": "terrain",
                    "site": cfg.name,
                    "case": r.get("case", ""),
                    "status": "OK" if r.get("source_kind", "") != "FAILED" else "FAILED",
                    "detail": r.get("source_file", r.get("error", "")),
                })
        if not bl_summary.empty:
            for _, r in bl_summary.iterrows():
                status_rows.append({
                    "component": "BL",
                    "site": cfg.name,
                    "case": r.get("case", ""),
                    "status": "OK" if int(r.get("n_rows_extracted", 0) or 0) > 0 else "CHECK",
                    "detail": f"N={r.get('n_rows_extracted', 0)}; {r.get('local_time_start', '')} .. {r.get('local_time_end', '')}",
                })
        pd.DataFrame(status_rows).to_csv(
            out_dir / f"{cfg.name}_HPC_extract_status.csv", index=False, encoding="utf-8-sig"
        )

        print_header(f"DONE {cfg.label}")
        print(f"Copy this whole directory back to your workstation:\n  {out_dir}")

    # ------------------------------------------------------------------
    # Cross-site one-shot summaries. These make it easy to check the run
    # before copying the folder back to the workstation.
    # ------------------------------------------------------------------
    terrain_parts = []
    bl_summary_parts = []
    status_parts = []
    for cfg in sites:
        od = OUT_ROOT / cfg.name
        p = od / f"{cfg.name}_terrain_metadata.csv"
        if p.exists():
            try:
                terrain_parts.append(pd.read_csv(p))
            except Exception:
                pass
        p = od / f"{cfg.name}_BL_extraction_summary.csv"
        if p.exists():
            try:
                bl_summary_parts.append(pd.read_csv(p))
            except Exception:
                pass
        p = od / f"{cfg.name}_HPC_extract_status.csv"
        if p.exists():
            try:
                status_parts.append(pd.read_csv(p))
            except Exception:
                pass

    if terrain_parts:
        pd.concat(terrain_parts, ignore_index=True).to_csv(
            OUT_ROOT / "ALL_sites_terrain_metadata.csv", index=False, encoding="utf-8-sig"
        )
    if bl_summary_parts:
        pd.concat(bl_summary_parts, ignore_index=True).to_csv(
            OUT_ROOT / "ALL_sites_BL_extraction_summary.csv", index=False, encoding="utf-8-sig"
        )
    if status_parts:
        pd.concat(status_parts, ignore_index=True).to_csv(
            OUT_ROOT / "ALL_sites_HPC_extract_status.csv", index=False, encoding="utf-8-sig"
        )

    print_header("ALL REQUESTED EXTRACTION FINISHED")
    print("Default run processed:", ", ".join(c.label for c in sites))
    print(f"Copy this WHOLE directory back to the workstation:\n  {OUT_ROOT}")
    print("Important: inspect ALL_sites_BL_extraction_summary.csv for time coverage before using HFX/PBLH/UST in the paper.")


if __name__ == "__main__":
    main()
