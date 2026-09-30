#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Xilinhaote wind-farm terrain + ESA WorldCover z0 + GWA roughness-index z0 workflow.

This standalone script merges three earlier workflows:
  1) SRTM-style DEM/HGT location map and local terrain diagnostics;
  2) ESA WorldCover 10 m 2021 v200 land-cover index -> lookup-derived z0;
  3) GWA4 ESA WorldCover 2021 50 m roughness-index code -> lookup-derived z0.

Scientific note
---------------
ESA WorldCover is a land-cover product, not a direct roughness-length product.
GWA COG pixel values are treated as roughness-index/class codes, not metres.
In the default strict mode, tree-cover/shrub/mangrove/tree-height-derived
classes are NOT assigned fixed z0 unless explicit height information is provided.

Main outputs
------------
  data/*_subset_index.tif
  data/*_subset_estimated_z0_m.tif
  *_site_locations.csv
  *_srtm30_station_terrain_diagnostics.csv
  *_esa_worldcover_estimated_z0_extraction.csv
  *_gwa_index_estimated_z0_extraction.csv
  PNG/PDF maps for DEM, ESA index/z0, GWA index/z0, and local zooms.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.merge import merge
    from rasterio.windows import from_bounds
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "This script requires rasterio. Please install it first, e.g.\n"
        "  pip install rasterio\n\n"
        f"Original import error: {exc}"
    )

try:
    from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize
    from matplotlib.patches import Patch
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"matplotlib color tools could not be imported: {exc}")


# =============================================================================
# 1. Case settings
# =============================================================================

SCRIPT_VERSION = "yushe_mile_merged_dem_esa_gwa_z0_3d_v33_2026_07_08"

# Two wind-farm study areas.  Keep site names as YuShe/MiLe in figures, or
# change title/name fields to anonymised "Wind Farm 1 / Wind Farm 2" for submission.
CASE_CONFIGS = {
    "yushe": {
        "case_name": "yushe",
        "title": "YuShe / Wind Farm 1",
        # Global 2-D map extent: includes the LiDAR site plus supplementary
        # surface/radiosonde stations used for validation away from the LiDAR.
        "min_lon": 112.50,
        "max_lon": 113.05,
        "min_lat": 36.98,
        "max_lat": 37.67,
        "local_half_lon": 0.035,
        "local_half_lat": 0.030,
        "lidar_cfd_half_extent_m": 3000.0,
        "outdir": r"H:\2022.3\paper\中微尺度耦合_资料同化——中尺度\wenzhang2\figure\tu1\location\yushe_terrain_esa_gwa_z0_3d",
        "study_area_note": (
            "Site 1 is a complex-terrain wind-farm site in YuShe. The local wind field is expected "
            "to be affected by ridge/valley terrain, slope-flow adjustment, wind-direction turning, "
            "and vertical wind shear."
        ),
        "surface_note": "The LiDAR is installed within the wind farm; supplementary surface and sounding data are used for off-site validation.",
        "sites": [
            {
                "kind": "LiDAR",
                "station": "YUSHE_LIDAR",
                "name": "YuShe LiDAR",
                "short": "LiDAR",
                "lat": 37.22866700,
                "lon": 112.70750004,
                "elevation_m": 1670.0,
                "sampling_frequency_hz": 1.0,
                "heights_m": [40, 44, 47, 58, 61, 73, 91, 101, 113, 121, 135, 143],
                "data_period": "2022-12-21 00:00 to 2022-12-23 00:00 (local time, UTC+8)",
                "observation_variables": "temperature; pressure; humidity; wind speed; wind direction",
                "role": "main vertical-profile observation and CFD-domain validation site",
                "text_offset": (6, 6),
            },
            {
                "kind": "Surface",
                "station": "YUSHE",
                "name": "YUSHE surface station",
                "short": "YUSHE",
                "lat": 37.07,
                "lon": 112.98,
                "distance_from_lidar_km": 35.0,
                "role": "supplementary off-site validation station",
                "text_offset": (6, -12),
            },
            {
                "kind": "Surface",
                "station": "TAIYUAN_SFC",
                "name": "TAIYUAN surface station",
                "short": "TAIYUAN_SFC",
                "lat": 37.62,
                "lon": 112.58,
                "distance_from_lidar_km": 45.0,
                "role": "supplementary off-site validation station",
                "text_offset": (6, 6),
            },
            {
                "kind": "Radiosonde",
                "station": "TAIYUAN_RS",
                "name": "TAIYUAN sounding station",
                "short": "TAIYUAN_RS",
                "lat": 37.62,
                "lon": 112.58,
                "distance_from_lidar_km": 45.0,
                "role": "supplementary vertical atmospheric-structure validation station",
                "text_offset": (6, 18),
            },
        ],
    },
    "mile": {
        "case_name": "mile",
        "title": "MiLe / Wind Farm 2",
        # Global 2-D map extent: includes the LiDAR site and the visible
        # meteorological/sounding stations from the supplied station table.
        "min_lon": 102.55,
        "max_lon": 103.82,
        "min_lat": 23.30,
        "max_lat": 25.06,
        "local_half_lon": 0.030,
        "local_half_lat": 0.027,
        "lidar_cfd_half_extent_m": 3000.0,
        "outdir": r"H:\2022.3\paper\中微尺度耦合_资料同化——中尺度\wenzhang2\figure\tu1\location\mile_terrain_esa_gwa_z0_3d",
        "study_area_note": (
            "Site 2 is a complex-terrain wind-farm site in MiLe, Yunnan Province. The wind farm is located "
            "in hilly terrain with several isolated hills. The reported elevation range within the wind farm is "
            "approximately 1215--1794 m, and the surface is mainly cropland, grassland, and shrubland."
        ),
        "surface_note": "The reported mean roughness length for the wind-farm surface is approximately 0.034 m.",
        "sites": [
            {
                "kind": "LiDAR",
                "station": "MILE_LIDAR",
                "name": "MiLe LiDAR",
                "short": "LiDAR",
                "lat": 23.869833,
                "lon": 103.230806,
                "elevation_m": 1732.0,
                "heights_m": [40, 60, 80, 90, 100, 110, 120, 140, 160, 180, 200, 210],
                "observation_variables": "wind speed; wind direction",
                "role": "main vertical-profile observation and CFD-domain validation site",
                "text_offset": (6, 6),
            },
            {
                "kind": "Surface",
                "station": "56886",
                "name": "Luxi surface station",
                "short": "Luxi_56886",
                "lat": 24.533333,
                "lon": 103.766667,
                "elevation_m": 1705.5,
                "role": "supplementary off-site validation station read from the supplied station table",
                "text_offset": (6, 6),
            },
            {
                "kind": "Radiosonde",
                "station": "56778",
                "name": "Kunming sounding station",
                "short": "Kunming_56778",
                "lat": 25.000000,
                "lon": 102.650000,
                "elevation_m": 1888.1,
                "role": "supplementary sounding station read from the supplied station table",
                "text_offset": (6, 6),
            },
            {
                "kind": "Radiosonde",
                "station": "56985",
                "name": "Mengzi sounding station",
                "short": "Mengzi_56985",
                "lat": 23.380000,
                "lon": 103.380000,
                "elevation_m": 1300.7,
                "role": "supplementary sounding station read from the supplied station table",
                "text_offset": (6, -12),
            },
            # Optional: add the partly cropped MiLe surface-station row from the screenshot here
            # after confirming its exact station ID, latitude, longitude, and elevation.
        ],
    },
}

DEFAULT_CASE_KEY = "yushe"
FARM_CONFIG = CASE_CONFIGS[DEFAULT_CASE_KEY]

CASE_NAME = FARM_CONFIG["case_name"]
CASE_TITLE = FARM_CONFIG["title"]
SITES = FARM_CONFIG["sites"]

DEFAULT_MIN_LON = FARM_CONFIG["min_lon"]
DEFAULT_MAX_LON = FARM_CONFIG["max_lon"]
DEFAULT_MIN_LAT = FARM_CONFIG["min_lat"]
DEFAULT_MAX_LAT = FARM_CONFIG["max_lat"]
DEFAULT_LOCAL_HALF_LON = FARM_CONFIG["local_half_lon"]
DEFAULT_LOCAL_HALF_LAT = FARM_CONFIG["local_half_lat"]
DEFAULT_LOCAL_CFD_HALF_EXTENT_M = FARM_CONFIG.get("lidar_cfd_half_extent_m", 3000.0)
DEFAULT_OUTDIR = FARM_CONFIG["outdir"]

DEFAULT_FORMATS = ["png"]
SCI_OUTPUT_FORMATS = ["png", "pdf"]
DEFAULT_BUFFER_DEG = 0.02
DEFAULT_SAMPLE_WINDOW_PIXELS = 3
DEFAULT_RADIUS_STATS_M = [100.0, 500.0, 1000.0, 3000.0, 6000.0]
MAKE_LOCAL_ZOOM = True
LOCAL_ZOOM_SUBDIR = "local_zoom"
CACHE_SUBDIR = "dem_hgt_tiles"
USE_CACHE = True
TERRAIN_CMAP = "terrain"
ELEVATION_MIN = None
ELEVATION_MAX = None

# Default settings for ordinary diagnostic figures. Only selected main paper figures use SCI settings.
DEFAULT_DPI = 600
SCI_DPI = 1800
FIG_FONT_SIZE = 11
FIG_TITLE_SIZE = 13
FIG_LABEL_SIZE = 12
FIG_TICK_SIZE = 10
FIG_LEGEND_SIZE = 10
FIG_ANNOTATION_SIZE = 10
SCI_FONT_SIZE = 16
SCI_TITLE_SIZE = 18
SCI_LABEL_SIZE = 17
SCI_TICK_SIZE = 15
SCI_LEGEND_SIZE = 14
SCI_ANNOTATION_SIZE = 14
SCI_FONT_FAMILY = "Times New Roman"
VERTICAL_EXAGGERATION_3D = 1.6
PLOT_TARGET_RESOLUTION_M_3D = 10.0
SURFACE_SMOOTH_ITERATIONS_3D = 0
# 3-D LiDAR marker is an annotation symbol; the height is chosen by local relief
# so it stays visible without changing the terrain x/y/z box aspect too much.
LIDAR_MARKER_HEIGHT_RELIEF_FRACTION_3D = 0.35
LIDAR_MARKER_HEIGHT_MIN_M_3D = 180.0
LIDAR_MARKER_HEIGHT_MAX_M_3D = 260.0
LIDAR_MARKER_LINEWIDTH_OUTER_3D = 6.0
LIDAR_MARKER_LINEWIDTH_INNER_3D = 3.0
LIDAR_MARKER_SIZE_3D = 280

plt.rcParams.update({
    "font.size": FIG_FONT_SIZE,
    "axes.titlesize": FIG_TITLE_SIZE,
    "axes.labelsize": FIG_LABEL_SIZE,
    "xtick.labelsize": FIG_TICK_SIZE,
    "ytick.labelsize": FIG_TICK_SIZE,
    "legend.fontsize": FIG_LEGEND_SIZE,
})


def configure_case(case_key: str) -> Dict:
    """Update module-level case globals so the original workflow can run one case at a time."""
    global FARM_CONFIG, CASE_NAME, CASE_TITLE, SITES
    global DEFAULT_MIN_LON, DEFAULT_MAX_LON, DEFAULT_MIN_LAT, DEFAULT_MAX_LAT
    global DEFAULT_LOCAL_HALF_LON, DEFAULT_LOCAL_HALF_LAT, DEFAULT_LOCAL_CFD_HALF_EXTENT_M, DEFAULT_OUTDIR

    if case_key not in CASE_CONFIGS:
        raise ValueError(f"Unknown case: {case_key}. Choose from {sorted(CASE_CONFIGS)}")
    FARM_CONFIG = CASE_CONFIGS[case_key]
    CASE_NAME = FARM_CONFIG["case_name"]
    CASE_TITLE = FARM_CONFIG["title"]
    SITES = FARM_CONFIG["sites"]
    DEFAULT_MIN_LON = FARM_CONFIG["min_lon"]
    DEFAULT_MAX_LON = FARM_CONFIG["max_lon"]
    DEFAULT_MIN_LAT = FARM_CONFIG["min_lat"]
    DEFAULT_MAX_LAT = FARM_CONFIG["max_lat"]
    DEFAULT_LOCAL_HALF_LON = FARM_CONFIG["local_half_lon"]
    DEFAULT_LOCAL_HALF_LAT = FARM_CONFIG["local_half_lat"]
    DEFAULT_LOCAL_CFD_HALF_EXTENT_M = FARM_CONFIG.get("lidar_cfd_half_extent_m", 3000.0)
    DEFAULT_OUTDIR = FARM_CONFIG["outdir"]
    return FARM_CONFIG

# Remote sources.
ESA_WORLDCOVER_BASE_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
ESA_TILE_URL_TEMPLATE = ESA_WORLDCOVER_BASE_URL + "/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
GWA_REMOTE_COG_URL = "https://api.globalwindatlas.info/cogs/GWA4_ESA_WorldCover_2021_50m.tif"

# Plot settings for z0 on log scale. CSV/GeoTIFF values are kept unchanged.
Z0_LOG_PLOT_MIN = 2.0e-4
Z0_LOG_PLOT_MAX = 2.0
GWA_Z0_LOG_PLOT_FLOOR = 1.0e-4

LC_COLORS = {
    0: "#000000",     # no data
    10: "#006400",    # tree cover
    20: "#ffbb22",    # shrubland
    30: "#ffff4c",    # grassland
    40: "#f096ff",    # cropland
    50: "#fa0000",    # built-up
    60: "#b4b4b4",    # bare/sparse
    70: "#f0f0f0",    # snow/ice
    80: "#0064c8",    # water
    90: "#0096a0",    # wetland
    95: "#00cf75",    # mangroves
    100: "#fae6a0",   # moss/lichen
}

# ESA strict lookup. Tree/shrub/mangrove are NaN by default because ESA has no canopy height.
ESA_LC_LOOKUP_STRICT: Dict[int, Dict[str, object]] = {
    0: {"description": "No data", "z0_m": np.nan, "note": "No valid land-cover class. Not used in z0 statistics."},
    10: {"description": "Tree cover", "z0_m": np.nan, "note": "Strict mode: not converted because ESA WorldCover has no canopy height; use a canopy-height layer before assigning z0."},
    20: {"description": "Shrubland", "z0_m": np.nan, "note": "Strict mode: not converted because ESA WorldCover has no shrub/tree height."},
    30: {"description": "Grassland", "z0_m": 0.03, "note": "Lookup value from GWA roughness table for grassland."},
    40: {"description": "Cropland", "z0_m": 0.10, "note": "Lookup value from GWA roughness table for cropland."},
    50: {"description": "Built-up", "z0_m": 0.50, "note": "Lookup value from GWA roughness table for built-up land."},
    60: {"description": "Bare / sparse vegetation", "z0_m": 0.005, "note": "Lookup value from GWA roughness table for bare/sparse vegetation."},
    70: {"description": "Snow and ice", "z0_m": 0.003, "note": "Lookup value from GWA roughness table for snow and ice."},
    80: {"description": "Permanent water bodies", "z0_m": 0.0, "note": "Lookup value from GWA roughness table for water. Plotted with positive floor on log maps only."},
    90: {"description": "Herbaceous wetland", "z0_m": 0.10, "note": "Lookup value from GWA roughness table for herbaceous wetland."},
    95: {"description": "Mangroves", "z0_m": np.nan, "note": "Strict mode: not converted because ESA WorldCover has no canopy height."},
    100: {"description": "Moss and lichen", "z0_m": 0.01, "note": "Lookup value from GWA roughness table for moss and lichen."},
}

# Optional ESA assumed lookup, retained for sensitivity tests only.
ESA_ASSUMED_VEGETATION_Z0 = {10: 1.0, 20: 0.3, 95: 1.0}

GWA_TREE_CODE_MIN = 101
GWA_TREE_CODE_MAX = 116
GWA_TREE_HEIGHT_CODE_OFFSET = 100
GWA_TREE_HEIGHT_TO_Z0_FACTOR = 0.10
GWA_FIXED_INDEX_TO_Z0: Dict[int, Tuple[str, Optional[float], str]] = {
    0:   ("No data / fallback", 0.0002, "GWA dataset-page lookup table"),
    10:  ("Open forest, unknown type", None, "based on tree height; no fixed z0"),
    20:  ("Shrubland", None, "based on tree height; no fixed z0"),
    30:  ("Grassland", 0.03, "GWA dataset-page lookup table"),
    40:  ("Cropland", 0.10, "GWA dataset-page lookup table"),
    50:  ("Built-up", 0.50, "GWA dataset-page lookup table"),
    60:  ("Bare / sparse vegetation", 0.005, "GWA dataset-page lookup table"),
    70:  ("Snow and ice", 0.003, "GWA dataset-page lookup table"),
    80:  ("Permanent water bodies", 0.0, "GWA dataset-page lookup table"),
    90:  ("Herbaceous wetland", 0.10, "GWA dataset-page lookup table"),
    95:  ("Mangroves", None, "based on tree height; no fixed z0"),
    100: ("Moss and lichen", 0.01, "GWA dataset-page lookup table"),
}


# =============================================================================
# 2. General utilities
# =============================================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_filename(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-.]+", "_", str(text)).strip("_")
    return s or "unknown"


def style_for_kind(kind: str) -> Dict:
    if kind in ["Mast", "Tower"]:
        return dict(marker="o", s=76, facecolors="none", edgecolors="black", linewidths=1.5)
    if kind == "LiDAR":
        return dict(marker="o", s=68, facecolors="none", edgecolors="black", linewidths=1.3)
    if kind == "Radiosonde":
        return dict(marker="^", s=75, facecolors="none", edgecolors="black", linewidths=1.3)
    if kind == "RS/SFC":
        return dict(marker="D", s=75, facecolors="none", edgecolors="black", linewidths=1.3)
    if kind == "Surface":
        return dict(marker="s", s=60, facecolors="none", edgecolors="black", linewidths=1.3)
    return dict(marker="o", s=65, facecolors="none", edgecolors="black", linewidths=1.3)


def nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.nanargmin(np.abs(values - target)))


def sample_window(arr: np.ndarray, i: int, j: int, n: int) -> np.ndarray:
    half = max(0, int(n) // 2)
    i0 = max(0, i - half)
    i1 = min(arr.shape[0], i + half + 1)
    j0 = max(0, j - half)
    j1 = min(arr.shape[1], j + half + 1)
    return arr[i0:i1, j0:j1]


def mode_int(values: np.ndarray, ignore_zero: bool = False) -> Optional[int]:
    vals = values[np.isfinite(values)].astype(int)
    if vals.size == 0:
        return None
    if ignore_zero:
        nonzero = vals[vals != 0]
        if nonzero.size:
            vals = nonzero
    return int(Counter(vals.tolist()).most_common(1)[0][0])




def parse_radius_stats_m(text: str) -> List[float]:
    """Parse comma-separated radius values in metres, e.g. '100,500,1000,3000,6000'."""
    if text is None:
        return list(DEFAULT_RADIUS_STATS_M)
    if isinstance(text, (list, tuple)):
        values = text
    else:
        values = re.split(r"[,;\s]+", str(text).strip())
    out: List[float] = []
    for v in values:
        if v in ["", None]:
            continue
        radius = float(v)
        if radius <= 0:
            raise ValueError(f"Radius must be positive, got: {radius}")
        if radius not in out:
            out.append(radius)
    return out or list(DEFAULT_RADIUS_STATS_M)


def radius_mask_indices(lons: np.ndarray, lats: np.ndarray, lat0: float, lon0: float, radius_m: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return row indices, column indices and a distance mask for pixels within radius_m of one site.

    The input lons/lats are 1-D pixel-centre arrays. Distance is computed with a
    local equirectangular approximation, which is sufficiently accurate for the
    requested radii (100 m to 6 km).
    """
    radius_m = float(radius_m)
    coslat = max(abs(math.cos(math.radians(float(lat0)))), 1e-6)
    dlat = radius_m / 111320.0
    dlon = radius_m / (111320.0 * coslat)
    row_idx = np.where((lats >= lat0 - dlat) & (lats <= lat0 + dlat))[0]
    col_idx = np.where((lons >= lon0 - dlon) & (lons <= lon0 + dlon))[0]
    if row_idx.size == 0 or col_idx.size == 0:
        return row_idx, col_idx, np.zeros((row_idx.size, col_idx.size), dtype=bool)
    sub_lats = lats[row_idx]
    sub_lons = lons[col_idx]
    lon_grid, lat_grid = np.meshgrid(sub_lons, sub_lats)
    dx = (lon_grid - lon0) * 111320.0 * coslat
    dy = (lat_grid - lat0) * 111320.0
    mask = (dx * dx + dy * dy) <= radius_m * radius_m
    return row_idx, col_idx, mask


def radius_values(arr: np.ndarray, lons: np.ndarray, lats: np.ndarray, lat0: float, lon0: float, radius_m: float) -> np.ndarray:
    rows, cols, mask = radius_mask_indices(lons, lats, lat0, lon0, radius_m)
    if rows.size == 0 or cols.size == 0 or mask.size == 0 or not np.any(mask):
        return np.array([], dtype=float)
    sub = arr[np.ix_(rows, cols)]
    return sub[mask]


def format_radius_m(radius_m: float) -> str:
    r = float(radius_m)
    return str(int(round(r))) if abs(r - round(r)) < 1e-9 else f"{r:g}"


def finite_stats(values: np.ndarray) -> Dict[str, object]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {
            "valid_z0_pixels": 0,
            "z0_mean_m": np.nan,
            "z0_median_m": np.nan,
            "z0_std_m": np.nan,
            "z0_min_m": np.nan,
            "z0_max_m": np.nan,
        }
    return {
        "valid_z0_pixels": int(vals.size),
        "z0_mean_m": float(np.nanmean(vals)),
        "z0_median_m": float(np.nanmedian(vals)),
        "z0_std_m": float(np.nanstd(vals)),
        "z0_min_m": float(np.nanmin(vals)),
        "z0_max_m": float(np.nanmax(vals)),
    }


def save_figure(fig, outdir: Path, stem: str, formats: Iterable[str], dpi: int) -> None:
    ensure_dir(outdir)
    for fmt in formats:
        out = outdir / f"{stem}.{fmt.lower()}"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        print(f"Saved: {out}")


def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    r_earth_km = 6371.0
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    dphi = math.radians(float(lat2) - float(lat1))
    dlambda = math.radians(float(lon2) - float(lon1))
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r_earth_km * math.asin(math.sqrt(a))


def add_lidar_distances_to_sites(sites: List[Dict]) -> List[Dict]:
    """Return a shallow-copied site list with distance_from_lidar_km computed for all non-LiDAR sites."""
    lidar = get_lidar_site(sites)
    out = []
    for s in sites:
        s2 = dict(s)
        if lidar is None or s is lidar:
            s2["distance_from_lidar_km"] = 0.0 if lidar is not None and s is lidar else s.get("distance_from_lidar_km", "")
        else:
            s2["distance_from_lidar_km"] = haversine_distance_km(lidar["lat"], lidar["lon"], s["lat"], s["lon"])
        out.append(s2)
    return out


def write_lidar_station_distances(sites: List[Dict], outdir: Path) -> Path:
    ensure_dir(outdir)
    lidar = get_lidar_site(sites)
    path = outdir / f"{CASE_NAME}_lidar_to_other_sites_distance.csv"
    rows = []
    if lidar is not None:
        for site in add_lidar_distances_to_sites(sites):
            if site.get("short") == lidar.get("short") and site.get("station") == lidar.get("station"):
                continue
            rows.append({
                "lidar_name": lidar.get("name", lidar.get("short", "LiDAR")),
                "site_name": site.get("name", site.get("short", "site")),
                "site_short": site.get("short", ""),
                "site_type": site.get("kind", ""),
                "lidar_latitude_deg": f"{float(lidar['lat']):.6f}",
                "lidar_longitude_deg": f"{float(lidar['lon']):.6f}",
                "site_latitude_deg": f"{float(site['lat']):.6f}",
                "site_longitude_deg": f"{float(site['lon']):.6f}",
                "distance_km": f"{float(site.get('distance_from_lidar_km', float('nan'))):.3f}",
            })
    fields = list(rows[0].keys()) if rows else [
        "lidar_name", "site_name", "site_short", "site_type", "lidar_latitude_deg", "lidar_longitude_deg",
        "site_latitude_deg", "site_longitude_deg", "distance_km"
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Saved: {path}")
    return path


def write_site_table(sites: List[Dict], outdir: Path) -> Path:
    ensure_dir(outdir)
    path = outdir / f"{CASE_NAME}_site_locations.csv"
    fields = [
        "station", "site_name", "site_short", "site_type", "latitude_deg", "longitude_deg",
        "elevation_m", "distance_from_lidar_km", "sampling_frequency_hz", "heights_m",
        "observation_variables", "data_period", "role",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in add_lidar_distances_to_sites(sites):
            writer.writerow({
                "station": s.get("station", s.get("short", "")),
                "site_name": s.get("name", ""),
                "site_short": s.get("short", ""),
                "site_type": s.get("kind", ""),
                "latitude_deg": f"{float(s['lat']):.6f}",
                "longitude_deg": f"{float(s['lon']):.6f}",
                "elevation_m": s.get("elevation_m", ""),
                "distance_from_lidar_km": s.get("distance_from_lidar_km", ""),
                "sampling_frequency_hz": s.get("sampling_frequency_hz", ""),
                "heights_m": ";".join(str(x) for x in s.get("heights_m", [])),
                "observation_variables": s.get("observation_variables", ""),
                "data_period": s.get("data_period", ""),
                "role": s.get("role", ""),
            })
    print(f"Saved: {path}")
    return path


# =============================================================================
# 3. SRTM-style DEM/HGT workflow
# =============================================================================

def hgt_tile_prefix(lat_deg: int, lon_deg: int) -> str:
    ns = "N" if lat_deg >= 0 else "S"
    ew = "E" if lon_deg >= 0 else "W"
    return f"{ns}{abs(lat_deg):02d}{ew}{abs(lon_deg):03d}"


def skadi_url(tile: str) -> str:
    lat_band = tile[:3]
    return f"https://s3.amazonaws.com/elevation-tiles-prod/skadi/{lat_band}/{tile}.hgt.gz"


def needed_hgt_tiles(min_lon: float, max_lon: float, min_lat: float, max_lat: float) -> List[str]:
    lon0 = math.floor(min_lon)
    lon1 = math.floor(max_lon)
    lat0 = math.floor(min_lat)
    lat1 = math.floor(max_lat)
    return [hgt_tile_prefix(lat, lon) for lat in range(lat0, lat1 + 1) for lon in range(lon0, lon1 + 1)]


def download_file(url: str, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    print(f"Downloading: {url}")
    try:
        urllib.request.urlretrieve(url, tmp)
        if (not tmp.exists()) or tmp.stat().st_size == 0:
            raise RuntimeError("downloaded temporary file is missing or empty")
        tmp.replace(out_path)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(
            f"Failed to download DEM tile: {url}\nReason: {exc}\n"
            "Check internet/proxy/AWS S3 access, or run with --skip-dem."
        ) from exc


def is_valid_hgt_gz(gz_path: Path) -> Tuple[bool, str]:
    if not gz_path.exists():
        return False, "file does not exist"
    if gz_path.stat().st_size == 0:
        return False, "file is empty"
    try:
        with gzip.open(gz_path, "rb") as f:
            raw = f.read()
    except Exception as exc:
        return False, f"gzip read failed: {exc}"
    if len(raw) == 0 or len(raw) % 2 != 0:
        return False, "unexpected HGT byte count"
    n_values = len(raw) // 2
    n = int(math.sqrt(n_values))
    if n * n != n_values:
        return False, f"unexpected HGT grid size: {n_values} values"
    return True, f"valid HGT grid {n} x {n}"


def ensure_hgt_tiles_available(tiles: List[str], cache_dir: Path, use_cache: bool = True) -> List[Path]:
    ensure_dir(cache_dir)
    paths = []
    print("Checking DEM tiles...")
    for tile in tiles:
        gz = cache_dir / f"{tile}.hgt.gz"
        valid, msg = is_valid_hgt_gz(gz) if use_cache else (False, "cache disabled")
        if valid:
            print(f"  [OK] {gz.name} ({msg})")
        else:
            if gz.exists():
                print(f"  [BAD] {gz.name} ({msg}); delete and re-download")
                try:
                    gz.unlink()
                except Exception:
                    pass
            else:
                print(f"  [MISSING] {gz.name}")
            download_file(skadi_url(tile), gz)
            valid_after, msg_after = is_valid_hgt_gz(gz)
            if not valid_after:
                raise RuntimeError(f"Downloaded file is still invalid: {gz} ({msg_after})")
            print(f"  [OK] Downloaded and verified: {gz.name} ({msg_after})")
        paths.append(gz)
    return paths


def read_hgt_gz(gz_path: Path) -> np.ndarray:
    with gzip.open(gz_path, "rb") as f:
        raw = f.read()
    data = np.frombuffer(raw, dtype=">i2")
    n = int(math.sqrt(data.size))
    if n * n != data.size:
        raise ValueError(f"Unexpected HGT size in {gz_path}: {data.size} values")
    arr = data.reshape((n, n)).astype(float)
    arr[arr <= -32768] = np.nan
    return arr


def hgt_tile_latlon_arrays(tile: str, n: int) -> Tuple[np.ndarray, np.ndarray]:
    lat_sign = 1 if tile[0] == "N" else -1
    lon_sign = 1 if tile[3] == "E" else -1
    lat0 = lat_sign * int(tile[1:3])
    lon0 = lon_sign * int(tile[4:7])
    lats = np.linspace(lat0 + 1.0, lat0, n)
    lons = np.linspace(lon0, lon0 + 1.0, n)
    return lats, lons


def assemble_dem(min_lon: float, max_lon: float, min_lat: float, max_lat: float,
                 cache_dir: Path, use_cache: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tiles = needed_hgt_tiles(min_lon, max_lon, min_lat, max_lat)
    print("DEM tiles needed:", ", ".join(tiles))
    local_paths = ensure_hgt_tiles_available(tiles, cache_dir, use_cache=use_cache)

    lat_arrays: List[np.ndarray] = []
    lon_arrays: List[np.ndarray] = []
    tile_parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for tile, local_path in zip(tiles, local_paths):
        arr = read_hgt_gz(local_path)
        lats, lons = hgt_tile_latlon_arrays(tile, arr.shape[0])
        lat_mask = (lats >= min_lat) & (lats <= max_lat)
        lon_mask = (lons >= min_lon) & (lons <= max_lon)
        if not np.any(lat_mask) or not np.any(lon_mask):
            continue
        tile_parts.append((lats[lat_mask], lons[lon_mask], arr[np.ix_(lat_mask, lon_mask)]))
        lat_arrays.append(lats[lat_mask])
        lon_arrays.append(lons[lon_mask])

    if not tile_parts:
        raise RuntimeError("No DEM data were loaded. Please check the lon/lat range.")

    all_lats = np.sort(np.unique(np.concatenate(lat_arrays)))[::-1]
    all_lons = np.sort(np.unique(np.concatenate(lon_arrays)))
    dem = np.full((all_lats.size, all_lons.size), np.nan, dtype=float)
    lat_index = {round(v, 10): i for i, v in enumerate(all_lats)}
    lon_index = {round(v, 10): j for j, v in enumerate(all_lons)}

    for sub_lats, sub_lons, sub_arr in tile_parts:
        for ii, lat in enumerate(sub_lats):
            gi = lat_index[round(float(lat), 10)]
            for jj, lon in enumerate(sub_lons):
                gj = lon_index[round(float(lon), 10)]
                dem[gi, gj] = sub_arr[ii, jj]

    return all_lons, all_lats, dem


def paper_style_for_site(site: Dict) -> Dict:
    """Filled, publication-style site markers for the main study-area map."""
    kind = site.get("kind", "")
    if kind == "LiDAR":
        return dict(marker="o", s=84, facecolors="#d62728", edgecolors="none", linewidths=0.0)
    if kind == "Surface":
        return dict(marker="s", s=76, facecolors="#ff7f0e", edgecolors="none", linewidths=0.0)
    if kind == "Radiosonde":
        return dict(marker="^", s=86, facecolors="#ff00aa", edgecolors="none", linewidths=0.0)
    if kind == "RS/SFC":
        return dict(marker="D", s=78, facecolors="#00bfff", edgecolors="none", linewidths=0.0)
    return dict(marker="o", s=72, facecolors="#00bfff", edgecolors="none", linewidths=0.0)


def set_axes_font_family(ax, family: str = SCI_FONT_FAMILY) -> None:
    items = [ax.title, ax.xaxis.label, ax.yaxis.label]
    items += list(ax.get_xticklabels()) + list(ax.get_yticklabels())
    for item in items:
        try:
            item.set_fontfamily(family)
        except Exception:
            pass


def set_colorbar_font_family(cbar, family: str = SCI_FONT_FAMILY) -> None:
    """Apply the same font family to vertical or horizontal colorbars."""
    for label in [cbar.ax.xaxis.label, cbar.ax.yaxis.label]:
        try:
            label.set_fontfamily(family)
        except Exception:
            pass
    for item in list(cbar.ax.get_xticklabels()) + list(cbar.ax.get_yticklabels()):
        try:
            item.set_fontfamily(family)
        except Exception:
            pass


def add_sites_paper_map(ax, sites: List[Dict], with_names: bool, annotation_size: int = SCI_ANNOTATION_SIZE) -> None:
    for site in sites:
        ax.scatter(site["lon"], site["lat"], zorder=6, **paper_style_for_site(site))
        if with_names:
            dx, dy = site.get("text_offset", (6, 6))
            ax.annotate(
                site.get("name", site.get("short", "site")),
                xy=(site["lon"], site["lat"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left",
                va="bottom" if dy >= 0 else "top",
                fontsize=annotation_size,
                fontfamily=SCI_FONT_FAMILY,
                zorder=7,
            )


def add_sites(ax, sites: List[Dict], with_names: bool, annotation_size: int = FIG_ANNOTATION_SIZE) -> None:
    for site in sites:
        ax.scatter(site["lon"], site["lat"], zorder=5, **style_for_kind(site.get("kind", "Tower")))
        if with_names:
            dx, dy = site.get("text_offset", (6, 6))
            ax.annotate(
                site.get("name", site.get("short", "site")),
                xy=(site["lon"], site["lat"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left",
                va="bottom" if dy >= 0 else "top",
                fontsize=annotation_size,
                zorder=6,
            )


def plot_dem_map(lons: np.ndarray, lats: np.ndarray, dem: np.ndarray, sites: List[Dict],
                 outdir: Path, stem: str, with_names: bool, dpi: int, formats: Iterable[str],
                 min_lon: float, max_lon: float, min_lat: float, max_lat: float) -> None:
    is_sci_main_map = stem in {f"{CASE_NAME}_srtm30_sites_points_only", f"{CASE_NAME}_srtm30_sites_points_names"}
    title_size = SCI_TITLE_SIZE if is_sci_main_map else FIG_TITLE_SIZE
    label_size = SCI_LABEL_SIZE if is_sci_main_map else FIG_LABEL_SIZE
    tick_size = SCI_TICK_SIZE if is_sci_main_map else FIG_TICK_SIZE
    ann_size = SCI_ANNOTATION_SIZE if is_sci_main_map else FIG_ANNOTATION_SIZE
    export_dpi = SCI_DPI if is_sci_main_map else dpi

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    extent = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]
    vmin = ELEVATION_MIN if ELEVATION_MIN is not None else float(np.nanmin(dem))
    vmax = ELEVATION_MAX if ELEVATION_MAX is not None else float(np.nanmax(dem))
    im = ax.imshow(dem, extent=extent, origin="upper", cmap=TERRAIN_CMAP, vmin=vmin, vmax=vmax, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.025)
    cbar.set_label("Elevation (m)", fontsize=label_size)
    cbar.ax.tick_params(labelsize=tick_size)
    if is_sci_main_map:
        add_sites_paper_map(ax, sites, with_names=with_names, annotation_size=ann_size)
    else:
        add_sites(ax, sites, with_names=with_names, annotation_size=ann_size)
    ax.set_xlim(min_lon, max_lon)
    ax.set_ylim(min_lat, max_lat)
    ax.set_xlabel("Longitude (°E)", fontsize=label_size)
    ax.set_ylabel("Latitude (°N)", fontsize=label_size)
    ax.set_title(f"{CASE_TITLE}: SRTM-style terrain and mast locations", fontsize=title_size, pad=18 if is_sci_main_map else 8)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    ax.tick_params(labelsize=tick_size)
    if is_sci_main_map:
        set_axes_font_family(ax, SCI_FONT_FAMILY)
        set_colorbar_font_family(cbar, SCI_FONT_FAMILY)
        fig.subplots_adjust(top=0.955)
    else:
        fig.tight_layout()
    if is_sci_main_map:
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    save_figure(fig, outdir, stem, formats, export_dpi)
    plt.close(fig)

def crop_arrays_for_extent(lons: np.ndarray, lats: np.ndarray, arr: np.ndarray,
                           min_lon: float, max_lon: float, min_lat: float, max_lat: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lon_mask = (lons >= min_lon) & (lons <= max_lon)
    lat_mask = (lats >= min_lat) & (lats <= max_lat)
    if not np.any(lon_mask) or not np.any(lat_mask):
        raise RuntimeError(f"No pixels found for extent lon {min_lon}-{max_lon}, lat {min_lat}-{max_lat}")
    return lons[lon_mask], lats[lat_mask], arr[np.ix_(lat_mask, lon_mask)]


def terrain_diagnostics(sites: List[Dict], lons: np.ndarray, lats: np.ndarray, dem: np.ndarray,
                        outdir: Path, half_lon: float, half_lat: float) -> Path:
    rows = []
    for site in sites:
        local_lons, local_lats, local_dem = crop_arrays_for_extent(
            lons, lats, dem,
            site["lon"] - half_lon, site["lon"] + half_lon,
            site["lat"] - half_lat, site["lat"] + half_lat,
        )
        i = nearest_index(lats, site["lat"])
        j = nearest_index(lons, site["lon"])
        vals = local_dem[np.isfinite(local_dem)]
        rows.append({
            "site_name": site.get("name", ""),
            "site_short": site.get("short", ""),
            "latitude_deg": site["lat"],
            "longitude_deg": site["lon"],
            "nearest_dem_latitude_deg": float(lats[i]),
            "nearest_dem_longitude_deg": float(lons[j]),
            "nearest_elevation_m": float(dem[i, j]) if np.isfinite(dem[i, j]) else np.nan,
            "local_window_half_lon_deg": half_lon,
            "local_window_half_lat_deg": half_lat,
            "local_elevation_min_m": float(np.nanmin(vals)) if vals.size else np.nan,
            "local_elevation_mean_m": float(np.nanmean(vals)) if vals.size else np.nan,
            "local_elevation_median_m": float(np.nanmedian(vals)) if vals.size else np.nan,
            "local_elevation_max_m": float(np.nanmax(vals)) if vals.size else np.nan,
            "local_elevation_std_m": float(np.nanstd(vals)) if vals.size else np.nan,
            "valid_dem_pixels": int(vals.size),
        })
    path = outdir / f"{CASE_NAME}_srtm30_station_terrain_diagnostics.csv"
    ensure_dir(outdir)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            out = {k: (f"{v:.8g}" if isinstance(v, float) and np.isfinite(v) else "" if isinstance(v, float) else v) for k, v in row.items()}
            writer.writerow(out)
    print(f"Saved: {path}")
    return path



def get_lidar_site(sites: List[Dict]) -> Optional[Dict]:
    for site in sites:
        if str(site.get("kind", "")).lower() == "lidar":
            return site
    return sites[0] if sites else None


def local_lonlat_extent_m(lat0: float, lon0: float, half_extent_m: float) -> Tuple[float, float, float, float]:
    """Return lon/lat bounds for a square local domain extending half_extent_m in E/W/N/S."""
    coslat = max(abs(math.cos(math.radians(float(lat0)))), 1e-6)
    dlat = float(half_extent_m) / 111320.0
    dlon = float(half_extent_m) / (111320.0 * coslat)
    return lon0 - dlon, lon0 + dlon, lat0 - dlat, lat0 + dlat


def lonlat_mesh_to_km(lons: np.ndarray, lats: np.ndarray, lat0: float, lon0: float) -> Tuple[np.ndarray, np.ndarray]:
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    coslat = max(abs(math.cos(math.radians(float(lat0)))), 1e-6)
    x_km = (lon_grid - lon0) * 111.320 * coslat
    y_km = (lat_grid - lat0) * 111.320
    return x_km, y_km


def estimate_slope_deg(local_lons: np.ndarray, local_lats: np.ndarray, local_dem: np.ndarray, lat0: float) -> np.ndarray:
    """Approximate terrain slope angle from a lon/lat DEM subset."""
    if local_dem.shape[0] < 2 or local_dem.shape[1] < 2:
        return np.full_like(local_dem, np.nan, dtype=float)
    coslat = max(abs(math.cos(math.radians(float(lat0)))), 1e-6)
    dx = abs(float(np.nanmedian(np.diff(local_lons)))) * 111320.0 * coslat
    dy = abs(float(np.nanmedian(np.diff(local_lats)))) * 111320.0
    if dx <= 0 or dy <= 0:
        return np.full_like(local_dem, np.nan, dtype=float)
    dz_dy, dz_dx = np.gradient(local_dem.astype(float), dy, dx)
    return np.degrees(np.arctan(np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy)))


def write_case_metadata_summary(outdir: Path) -> Path:
    """Write a small text summary for the study-area / observation-data section."""
    ensure_dir(outdir)
    path = outdir / f"{CASE_NAME}_study_area_observation_summary.txt"
    sites_with_distance = add_lidar_distances_to_sites(SITES)
    lidar = get_lidar_site(sites_with_distance)
    lines = [
        f"Case: {CASE_TITLE}",
        f"Case name: {CASE_NAME}",
        "",
        "Study-area note:",
        FARM_CONFIG.get("study_area_note", ""),
        FARM_CONFIG.get("surface_note", ""),
        "",
    ]
    if lidar:
        lines += [
            "Main LiDAR site:",
            f"  Name: {lidar.get('name', lidar.get('short', 'LiDAR'))}",
            f"  Location: {float(lidar['lon']):.8f}°E, {float(lidar['lat']):.8f}°N",
            f"  Elevation: {lidar.get('elevation_m', '')} m",
            f"  Sampling frequency: {lidar.get('sampling_frequency_hz', '')} Hz",
            f"  Measurement heights: {', '.join(str(x) for x in lidar.get('heights_m', []))} m",
            f"  Variables: {lidar.get('observation_variables', '')}",
            f"  Period: {lidar.get('data_period', '')}",
            "",
        ]
    lines += ["Supplementary observation sites:"]
    for site in sites_with_distance:
        if site is lidar:
            continue
        lines.append(
            f"  {site.get('name', site.get('short', 'site'))}: "
            f"{float(site['lon']):.6f}°E, {float(site['lat']):.6f}°N; "
            f"type={site.get('kind', '')}; elevation={site.get('elevation_m', '')}; "
            f"distance_from_lidar_km={site.get('distance_from_lidar_km', '')}; role={site.get('role', '')}"
        )
    lines += [
        "",
        "Figure-writing reminder:",
        "  Use the 2-D terrain map to introduce the two complex-terrain wind-farm sites and off-site stations.",
        "  Use the LiDAR-centred 3-D terrain map to describe the CFD local domain and the LiDAR position relative to it.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {path}")
    return path


def smooth_2d_array(arr: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Lightly smooth a 2-D array for cleaner 3-D rendering only.

    This does not affect the exported statistics; it is used only to reduce the
    faceted/blocky appearance of the plotted 3-D terrain surface.
    """
    out = np.asarray(arr, dtype=float).copy()
    for _ in range(max(0, int(iterations))):
        pad = np.pad(out, ((1, 1), (1, 1)), mode="edge")
        out = (
            4.0 * pad[1:-1, 1:-1]
            + 2.0 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
            + (pad[:-2, :-2] + pad[:-2, 2:] + pad[2:, :-2] + pad[2:, 2:])
        ) / 16.0
    return out


def resample_surface_to_target_resolution(x_grid_km: np.ndarray, y_grid_km: np.ndarray, z_grid: np.ndarray,
                                          target_resolution_m: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample a terrain surface to a target plotting resolution using bilinear-style 1-D interpolations.

    Important: this improves only the visual rendering grid. It does NOT create a new true-resolution DEM.
    """
    target_resolution_km = float(target_resolution_m) / 1000.0
    if target_resolution_km <= 0:
        raise ValueError(f"target_resolution_m must be positive, got {target_resolution_m}")

    x1 = np.asarray(x_grid_km[0, :], dtype=float)
    y1 = np.asarray(y_grid_km[:, 0], dtype=float)
    z = np.asarray(z_grid, dtype=float)

    if x1[0] > x1[-1]:
        x1 = x1[::-1]
        z = z[:, ::-1]
    if y1[0] > y1[-1]:
        y1 = y1[::-1]
        z = z[::-1, :]

    x_new = np.arange(float(x1.min()), float(x1.max()) + 0.5 * target_resolution_km, target_resolution_km)
    y_new = np.arange(float(y1.min()), float(y1.max()) + 0.5 * target_resolution_km, target_resolution_km)

    z_interp_x = np.vstack([np.interp(x_new, x1, row) for row in z])
    z_interp_xy = np.vstack([np.interp(y_new, y1, z_interp_x[:, j]) for j in range(z_interp_x.shape[1])]).T
    xx, yy = np.meshgrid(x_new, y_new)
    return xx, yy, z_interp_xy


def plot_lidar_cfd_domain_dem_2d(lons: np.ndarray, lats: np.ndarray, dem: np.ndarray, sites: List[Dict],
                                  outdir: Path, args, formats: Iterable[str]) -> None:
    lidar = get_lidar_site(sites)
    if lidar is None:
        return
    half_m = float(args.lidar_cfd_half_extent_m)
    lon0, lat0 = float(lidar["lon"]), float(lidar["lat"])
    min_lon, max_lon, min_lat, max_lat = local_lonlat_extent_m(lat0, lon0, half_m)
    local_lons, local_lats, local_dem = crop_arrays_for_extent(lons, lats, dem, min_lon, max_lon, min_lat, max_lat)
    x_km, y_km = lonlat_mesh_to_km(local_lons, local_lats, lat0, lon0)

    for with_name in [False, True]:
        fig, ax = plt.subplots(figsize=(7.0, 6.4))
        im = ax.imshow(local_dem, extent=[x_km.min(), x_km.max(), y_km.min(), y_km.max()],
                       origin="upper", cmap=TERRAIN_CMAP, aspect="equal")
        cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.025)
        cbar.set_label("Elevation (m)", fontsize=FIG_LABEL_SIZE)
        cbar.ax.tick_params(labelsize=FIG_TICK_SIZE)

        ax.scatter(0, 0, marker="o", s=95, facecolors="none", edgecolors="black", linewidths=1.5, zorder=5)
        if with_name:
            ax.annotate(lidar.get("name", "LiDAR"), xy=(0, 0), xytext=(8, 8), textcoords="offset points", fontsize=FIG_ANNOTATION_SIZE)

        ax.plot([-half_m/1000, half_m/1000, half_m/1000, -half_m/1000, -half_m/1000],
                [-half_m/1000, -half_m/1000, half_m/1000, half_m/1000, -half_m/1000],
                linestyle="--", linewidth=1.1, color="black")
        ax.set_xlabel("East-west distance from LiDAR (km)", fontsize=FIG_LABEL_SIZE)
        ax.set_ylabel("North-south distance from LiDAR (km)", fontsize=FIG_LABEL_SIZE)
        ax.set_title(f"{CASE_TITLE}: LiDAR-centred local CFD terrain domain (±{half_m/1000:.1f} km)", fontsize=FIG_TITLE_SIZE)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
        ax.tick_params(labelsize=FIG_TICK_SIZE)
        fig.tight_layout()
        suffix = "points_names" if with_name else "points_only"
        save_figure(fig, outdir, f"{CASE_NAME}_lidar_centered_cfd_domain_terrain_2d_{suffix}", formats, args.dpi)
        plt.close(fig)



def lidar_marker_z_values(lidar_surface_elev: float, z_min: float, z_max: float) -> Tuple[float, float, float]:
    """Return base, top, and plot-zmax for a visible but proportion-aware 3-D LiDAR marker."""
    relief = max(float(z_max) - float(z_min), 1.0)
    height = max(LIDAR_MARKER_HEIGHT_MIN_M_3D, relief * LIDAR_MARKER_HEIGHT_RELIEF_FRACTION_3D)
    height = min(height, LIDAR_MARKER_HEIGHT_MAX_M_3D)
    base = float(lidar_surface_elev) + 8.0
    top = max(base + height, float(z_max) + 0.08 * relief)
    plot_zmax = max(float(z_max), top + 0.04 * relief)
    return base, top, plot_zmax


def add_lidar_3d_marker(ax, lidar: Dict, lidar_surface_elev: float, z_min: float, z_max: float,
                        with_name: bool, text_offset_m: float = 18.0) -> float:
    """Draw a high-contrast vertical LiDAR marker for an axis-free 3-D terrain map.

    The white outer line is a halo. The black inner line and white-filled point
    keep the marker visible against both bright and dark terrain colours.
    """
    base, top, plot_zmax = lidar_marker_z_values(lidar_surface_elev, z_min, z_max)

    ax.plot([0, 0], [0, 0], [base, top],
            color="white", linewidth=LIDAR_MARKER_LINEWIDTH_OUTER_3D,
            solid_capstyle="round", zorder=100)
    ax.plot([0, 0], [0, 0], [base, top],
            color="black", linewidth=LIDAR_MARKER_LINEWIDTH_INNER_3D,
            solid_capstyle="round", zorder=101)
    ax.scatter([0], [0], [top],
               marker="o", s=LIDAR_MARKER_SIZE_3D,
               edgecolors="black", facecolors="white",
               linewidths=2.4, depthshade=False, zorder=102)
    if with_name:
        ax.text(0, 0, top + text_offset_m, lidar.get("name", "LiDAR"),
                fontsize=SCI_ANNOTATION_SIZE, zorder=103)
    return plot_zmax



def plot_lidar_cfd_domain_dem_3d(lons: np.ndarray, lats: np.ndarray, dem: np.ndarray, sites: List[Dict],
                                  outdir: Path, args, formats: Iterable[str]) -> None:
    lidar = get_lidar_site(sites)
    if lidar is None:
        return
    half_m = float(args.lidar_cfd_half_extent_m)
    lon0, lat0 = float(lidar["lon"]), float(lidar["lat"])
    min_lon, max_lon, min_lat, max_lat = local_lonlat_extent_m(lat0, lon0, half_m)
    local_lons, local_lats, local_dem = crop_arrays_for_extent(lons, lats, dem, min_lon, max_lon, min_lat, max_lat)
    x_km, y_km = lonlat_mesh_to_km(local_lons, local_lats, lat0, lon0)

    coslat = max(abs(math.cos(math.radians(float(lat0)))), 1e-6)
    native_dx_m = abs(float(np.nanmedian(np.diff(local_lons)))) * 111320.0 * coslat
    native_dy_m = abs(float(np.nanmedian(np.diff(local_lats)))) * 111320.0

    xs, ys, zs = resample_surface_to_target_resolution(x_km, y_km, local_dem, PLOT_TARGET_RESOLUTION_M_3D)
    zs_plot = smooth_2d_array(zs, iterations=SURFACE_SMOOTH_ITERATIONS_3D)

    print(f"3-D plot terrain grid ({CASE_NAME}): native DEM spacing ≈ {native_dx_m:.1f} m × {native_dy_m:.1f} m; rendered plotting grid = {PLOT_TARGET_RESOLUTION_M_3D:.1f} m")

    lidar_surface_elev = dem[nearest_index(lats, lat0), nearest_index(lons, lon0)]

    for with_name in [False, True]:
        fig = plt.figure(figsize=(8.2, 6.8))
        ax = fig.add_subplot(111, projection="3d")
        surf = ax.plot_surface(xs, ys, zs_plot, cmap=TERRAIN_CMAP, linewidth=0, edgecolor="none", antialiased=True, shade=True, rcount=zs_plot.shape[0], ccount=zs_plot.shape[1])
        cbar = fig.colorbar(surf, ax=ax, orientation="horizontal", shrink=0.58, pad=0.08, aspect=34)
        cbar.set_label("Elevation (m)", fontsize=FIG_LABEL_SIZE)
        cbar.ax.tick_params(labelsize=FIG_TICK_SIZE, pad=2)

        edge_kw = dict(color="black", linewidth=1.0, alpha=0.95)
        ax.plot(xs[0, :], ys[0, :], zs_plot[0, :], **edge_kw)
        ax.plot(xs[-1, :], ys[-1, :], zs_plot[-1, :], **edge_kw)
        ax.plot(xs[:, 0], ys[:, 0], zs_plot[:, 0], **edge_kw)
        ax.plot(xs[:, -1], ys[:, -1], zs_plot[:, -1], **edge_kw)

        marker_plot_zmax = add_lidar_3d_marker(
            ax, lidar, float(lidar_surface_elev), float(np.nanmin(zs_plot)), float(np.nanmax(zs_plot)),
            with_name=with_name, text_offset_m=18.0
        )

        ax.set_title(f"{CASE_TITLE}: 3-D local terrain around the LiDAR / CFD domain", fontsize=FIG_TITLE_SIZE, pad=10)
        x_span = float(np.nanmax(xs) - np.nanmin(xs))
        y_span = float(np.nanmax(ys) - np.nanmin(ys))
        z_min = float(np.nanmin(zs_plot))
        z_max = float(np.nanmax(zs_plot))
        z_span_km = max((z_max - z_min) / 1000.0, 1.0e-6)
        ax.set_xlim(float(np.nanmin(xs)), float(np.nanmax(xs)))
        ax.set_ylim(float(np.nanmin(ys)), float(np.nanmax(ys)))
        ax.set_zlim(z_min, max(z_max, marker_plot_zmax))
        ax.view_init(elev=28, azim=-128)
        try:
            ax.set_proj_type('ortho')
        except Exception:
            pass
        try:
            ax.set_box_aspect((x_span, y_span, z_span_km * 0.90))
        except Exception:
            pass
        ax.set_axis_off()
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.15, top=0.92)
        suffix = "points_names" if with_name else "points_only"
        save_figure(fig, outdir, f"{CASE_NAME}_lidar_centered_cfd_domain_terrain_3d_{suffix}", formats, args.dpi)
        plt.close(fig)



def plot_lidar_cfd_domain_3d_xy_projection(lons: np.ndarray, lats: np.ndarray, dem: np.ndarray, sites: List[Dict],
                                           outdir: Path, args, formats: Iterable[str]) -> None:
    """Create one SCI figure: 3-D terrain plus a lowered xy-plane colour projection."""
    lidar = get_lidar_site(sites)
    if lidar is None:
        return
    half_m = float(args.lidar_cfd_half_extent_m)
    lon0, lat0 = float(lidar["lon"]), float(lidar["lat"])
    min_lon, max_lon, min_lat, max_lat = local_lonlat_extent_m(lat0, lon0, half_m)
    local_lons, local_lats, local_dem = crop_arrays_for_extent(lons, lats, dem, min_lon, max_lon, min_lat, max_lat)
    x_km, y_km = lonlat_mesh_to_km(local_lons, local_lats, lat0, lon0)
    xs, ys, zs = resample_surface_to_target_resolution(x_km, y_km, local_dem, PLOT_TARGET_RESOLUTION_M_3D)
    zs_plot = smooth_2d_array(zs, iterations=SURFACE_SMOOTH_ITERATIONS_3D)

    vmin = float(np.nanmin(zs_plot))
    vmax = float(np.nanmax(zs_plot))
    relief = max(vmax - vmin, 1.0)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(TERRAIN_CMAP)

    # Lower the projected plane enough so the whole projection is visible, while keeping
    # the 3-D terrain block visually connected to it. Increase these two numbers if
    # you want to move the projection further downward.
    projection_z = vmin - max(1.35 * relief, 520.0)
    plane_z = np.full_like(zs_plot, projection_z, dtype=float)
    facecolors = cmap(norm(zs_plot))

    # Use the exact rendered grid cell nearest to the LiDAR location so that the black
    # line intersects the 3-D terrain at the displayed LiDAR point, not at an arbitrary place.
    ij0 = np.unravel_index(np.argmin(xs**2 + ys**2), xs.shape)
    x_lidar_plot = float(xs[ij0])
    y_lidar_plot = float(ys[ij0])
    lidar_surface_elev = float(zs_plot[ij0])

    x_span = float(np.nanmax(xs) - np.nanmin(xs))
    y_span = float(np.nanmax(ys) - np.nanmin(ys))
    z_span_km = max((vmax - projection_z) / 1000.0, 1.0e-6)

    for with_name in [False, True]:
        fig = plt.figure(figsize=(8.9, 7.4))
        ax = fig.add_subplot(111, projection="3d")

        surf = ax.plot_surface(xs, ys, zs_plot, cmap=TERRAIN_CMAP, norm=norm,
                               linewidth=0, edgecolor="none", antialiased=True,
                               shade=True, rcount=zs_plot.shape[0], ccount=zs_plot.shape[1])

        ax.plot_surface(xs, ys, plane_z, facecolors=facecolors,
                        linewidth=0, edgecolor="none", antialiased=False,
                        shade=False, rcount=plane_z.shape[0], ccount=plane_z.shape[1], alpha=0.98)

        upper_kw = dict(color="black", linewidth=1.0, alpha=0.90)
        lower_kw = dict(color="black", linewidth=0.9, alpha=0.85)
        for arr_z, kw in [(zs_plot, upper_kw), (plane_z, lower_kw)]:
            ax.plot(xs[0, :], ys[0, :], arr_z[0, :], **kw)
            ax.plot(xs[-1, :], ys[-1, :], arr_z[-1, :], **kw)
            ax.plot(xs[:, 0], ys[:, 0], arr_z[:, 0], **kw)
            ax.plot(xs[:, -1], ys[:, -1], arr_z[:, -1], **kw)

        corner_idx = [(0, 0), (0, -1), (-1, 0), (-1, -1)]
        for ii, jj in corner_idx:
            ax.plot([xs[ii, jj], xs[ii, jj]], [ys[ii, jj], ys[ii, jj]],
                    [projection_z, zs_plot[ii, jj]], color="black", linewidth=0.55, alpha=0.40)

        # Mark LiDAR on the lower projected plane with a larger solid red point and no border.
        ax.scatter([x_lidar_plot], [y_lidar_plot], [projection_z], marker="o", s=110,
                   edgecolors="none", facecolors="#d62728", linewidths=0.0,
                   depthshade=False, zorder=102)

        # Draw a longer black vertical line through the LiDAR point on the 3-D terrain itself.
        # The LOWER end of the line is the LiDAR location on the terrain surface, not on the projection plane.
        marker_height = max(0.34 * relief, 240.0)
        marker_top = lidar_surface_elev + marker_height
        ax.plot([x_lidar_plot, x_lidar_plot], [y_lidar_plot, y_lidar_plot], [lidar_surface_elev, marker_top],
                color="black", linewidth=4.2, solid_capstyle="round", zorder=101)
        if with_name:
            ax.text(x_lidar_plot, y_lidar_plot, marker_top + max(0.06 * relief, 28.0), lidar.get("name", "LiDAR"),
                    fontsize=FIG_ANNOTATION_SIZE, zorder=103)

        cbar = fig.colorbar(surf, ax=ax, orientation="horizontal", shrink=0.58, pad=0.08, aspect=34)
        cbar.set_label("Elevation (m)", fontsize=SCI_LABEL_SIZE, fontfamily=SCI_FONT_FAMILY)
        cbar.ax.tick_params(labelsize=SCI_TICK_SIZE, pad=2)

        ax.set_title(f"{CASE_TITLE}: 3-D local terrain with xy-plane projection", fontsize=SCI_TITLE_SIZE, pad=18, fontfamily=SCI_FONT_FAMILY)
        ax.set_xlim(float(np.nanmin(xs)), float(np.nanmax(xs)))
        ax.set_ylim(float(np.nanmin(ys)), float(np.nanmax(ys)))
        ax.set_zlim(projection_z, max(vmax, marker_top + 0.12 * relief))
        ax.view_init(elev=26, azim=-128)
        try:
            ax.set_proj_type('ortho')
        except Exception:
            pass
        try:
            ax.set_box_aspect((x_span, y_span, z_span_km * 0.88))
        except Exception:
            pass

        # Show coordinates for the 3-D figure: x/y in km relative to the LiDAR origin,
        # and z in metres, while keeping the projection plane boundary visible.
        tick_half = int(round(half_m / 1000.0))
        xy_ticks = np.arange(-tick_half, tick_half + 1, 1, dtype=float)
        ax.set_xticks(xy_ticks)
        ax.set_yticks(xy_ticks)
        z_ticks = np.linspace(projection_z, vmax, 5)
        ax.set_zticks(np.round(z_ticks, 0))
        ax.set_xlabel("x (km)", labelpad=10, fontsize=SCI_LABEL_SIZE, fontfamily=SCI_FONT_FAMILY)
        ax.set_ylabel("y (km)", labelpad=10, fontsize=SCI_LABEL_SIZE, fontfamily=SCI_FONT_FAMILY)
        ax.set_zlabel("z (m)", labelpad=10, fontsize=SCI_LABEL_SIZE, fontfamily=SCI_FONT_FAMILY)
        ax.tick_params(axis='both', which='major', labelsize=SCI_TICK_SIZE, pad=2)
        ax.tick_params(axis='z', which='major', labelsize=SCI_TICK_SIZE, pad=4)
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            try:
                axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            except Exception:
                pass
        try:
            ax.xaxis._axinfo["grid"]["linewidth"] = 0.6
            ax.yaxis._axinfo["grid"]["linewidth"] = 0.6
            ax.zaxis._axinfo["grid"]["linewidth"] = 0.6
            ax.xaxis._axinfo["grid"]["color"] = (0.4, 0.4, 0.4, 0.45)
            ax.yaxis._axinfo["grid"]["color"] = (0.4, 0.4, 0.4, 0.45)
            ax.zaxis._axinfo["grid"]["color"] = (0.4, 0.4, 0.4, 0.45)
            ax.xaxis._axinfo["axisline"]["linewidth"] = 1.0
            ax.yaxis._axinfo["axisline"]["linewidth"] = 1.0
            ax.zaxis._axinfo["axisline"]["linewidth"] = 1.0
        except Exception:
            pass
        for item in list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + list(ax.get_zticklabels()):
            try:
                item.set_fontfamily(SCI_FONT_FAMILY)
            except Exception:
                pass

        set_colorbar_font_family(cbar, SCI_FONT_FAMILY)
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.16, top=0.955)
        suffix = "points_names" if with_name else "points_only"
        xy_formats = ["png"] if with_name else SCI_OUTPUT_FORMATS
        xy_dpi = args.dpi if with_name else SCI_DPI
        save_figure(fig, outdir, f"{CASE_NAME}_lidar_centered_cfd_domain_terrain_3d_xy_projection_{suffix}", xy_formats, xy_dpi)
        plt.close(fig)


def write_lidar_cfd_terrain_statistics(lons: np.ndarray, lats: np.ndarray, dem: np.ndarray,
                                        sites: List[Dict], outdir: Path, args) -> Path:
    lidar = get_lidar_site(sites)
    if lidar is None:
        return outdir / f"{CASE_NAME}_lidar_cfd_domain_terrain_statistics.csv"
    half_m = float(args.lidar_cfd_half_extent_m)
    lon0, lat0 = float(lidar["lon"]), float(lidar["lat"])
    min_lon, max_lon, min_lat, max_lat = local_lonlat_extent_m(lat0, lon0, half_m)
    local_lons, local_lats, local_dem = crop_arrays_for_extent(lons, lats, dem, min_lon, max_lon, min_lat, max_lat)
    vals = local_dem[np.isfinite(local_dem)]
    slope = estimate_slope_deg(local_lons, local_lats, local_dem, lat0)
    slope_vals = slope[np.isfinite(slope)]
    i = nearest_index(lats, lat0)
    j = nearest_index(lons, lon0)
    rows = [{
        "case_name": CASE_NAME,
        "case_title": CASE_TITLE,
        "lidar_name": lidar.get("name", "LiDAR"),
        "lidar_latitude_deg": lat0,
        "lidar_longitude_deg": lon0,
        "lidar_reported_elevation_m": lidar.get("elevation_m", ""),
        "lidar_nearest_dem_elevation_m": float(dem[i, j]) if np.isfinite(dem[i, j]) else np.nan,
        "cfd_domain_half_extent_m": half_m,
        "cfd_domain_width_km": 2.0 * half_m / 1000.0,
        "cfd_domain_south_lat": min_lat,
        "cfd_domain_north_lat": max_lat,
        "cfd_domain_west_lon": min_lon,
        "cfd_domain_east_lon": max_lon,
        "elevation_min_m": float(np.nanmin(vals)) if vals.size else np.nan,
        "elevation_mean_m": float(np.nanmean(vals)) if vals.size else np.nan,
        "elevation_median_m": float(np.nanmedian(vals)) if vals.size else np.nan,
        "elevation_max_m": float(np.nanmax(vals)) if vals.size else np.nan,
        "elevation_relief_m": (float(np.nanmax(vals)) - float(np.nanmin(vals))) if vals.size else np.nan,
        "elevation_std_m": float(np.nanstd(vals)) if vals.size else np.nan,
        "slope_mean_deg": float(np.nanmean(slope_vals)) if slope_vals.size else np.nan,
        "slope_median_deg": float(np.nanmedian(slope_vals)) if slope_vals.size else np.nan,
        "slope_max_deg": float(np.nanmax(slope_vals)) if slope_vals.size else np.nan,
        "valid_dem_pixels": int(vals.size),
        "note": "Statistics are computed for a LiDAR-centred square extending 3 km east/west/north/south by default.",
    }]
    path = outdir / f"{CASE_NAME}_lidar_cfd_domain_terrain_statistics.csv"
    write_rows_csv(rows, path)
    return path


def write_index_class_fraction_statistics(lons: np.ndarray, lats: np.ndarray, index_arr: np.ndarray,
                                          outdir: Path, source_name: str, label_source: str,
                                          args, esa_lookup: Optional[Dict[int, Dict[str, object]]] = None,
                                          tree_mode: str = "height_code") -> Path:
    """Write land-cover / roughness-index class fractions for the LiDAR-centred CFD domain."""
    lidar = get_lidar_site(SITES)
    if lidar is None:
        return outdir / f"{CASE_NAME}_{source_name}_class_fractions.csv"
    half_m = float(args.lidar_cfd_half_extent_m)
    lon0, lat0 = float(lidar["lon"]), float(lidar["lat"])
    min_lon, max_lon, min_lat, max_lat = local_lonlat_extent_m(lat0, lon0, half_m)
    local_lons, local_lats, local_index = crop_arrays_for_extent(lons, lats, index_arr, min_lon, max_lon, min_lat, max_lat)
    vals = local_index[np.isfinite(local_index)].astype(int)
    if label_source == "esa":
        vals = vals[vals != 0]
    total = int(vals.size)
    rows = []
    for code, count in sorted(Counter(vals.tolist()).items(), key=lambda kv: (-kv[1], kv[0])):
        if label_source == "esa":
            desc = esa_code_description(code, esa_lookup or {})
            z0 = esa_code_to_z0(code, esa_lookup or {})
        else:
            desc, z0, _ = gwa_code_to_description_and_z0(code, tree_mode=tree_mode)
        rows.append({
            "case_name": CASE_NAME,
            "case_title": CASE_TITLE,
            "lidar_name": lidar.get("name", "LiDAR"),
            "domain_half_extent_m": half_m,
            "data_source": source_name,
            "class_code": int(code),
            "class_description": desc,
            "pixel_count": int(count),
            "pixel_fraction": (int(count) / total) if total else np.nan,
            "estimated_z0_m": z0,
        })
    path = outdir / f"{CASE_NAME}_lidar_cfd_domain_{source_name}_class_fractions.csv"
    write_rows_csv(rows, path)
    return path

def plot_lidar_cfd_domain_3d_floor_boundary(lons: np.ndarray, lats: np.ndarray, dem: np.ndarray, sites: List[Dict],
                                            outdir: Path, args, formats: Iterable[str]) -> None:
    """Create a 3-D terrain figure with only a floor boundary at zmin (renamed from the previous xy-projection variant)."""
    lidar = get_lidar_site(sites)
    if lidar is None:
        return
    half_m = float(args.lidar_cfd_half_extent_m)
    lon0, lat0 = float(lidar["lon"]), float(lidar["lat"])
    min_lon, max_lon, min_lat, max_lat = local_lonlat_extent_m(lat0, lon0, half_m)
    local_lons, local_lats, local_dem = crop_arrays_for_extent(lons, lats, dem, min_lon, max_lon, min_lat, max_lat)
    x_km, y_km = lonlat_mesh_to_km(local_lons, local_lats, lat0, lon0)
    xs, ys, zs = resample_surface_to_target_resolution(x_km, y_km, local_dem, PLOT_TARGET_RESOLUTION_M_3D)
    zs_plot = smooth_2d_array(zs, iterations=SURFACE_SMOOTH_ITERATIONS_3D)

    vmin = float(np.nanmin(zs_plot))
    vmax = float(np.nanmax(zs_plot))
    relief = max(vmax - vmin, 1.0)
    z_floor = vmin

    ij0 = np.unravel_index(np.argmin(xs**2 + ys**2), xs.shape)
    x_lidar_plot = float(xs[ij0])
    y_lidar_plot = float(ys[ij0])
    lidar_surface_elev = float(zs_plot[ij0])

    x_span = float(np.nanmax(xs) - np.nanmin(xs))
    y_span = float(np.nanmax(ys) - np.nanmin(ys))

    for with_name in [False, True]:
        fig = plt.figure(figsize=(8.9, 7.4))
        ax = fig.add_subplot(111, projection="3d")

        surf = ax.plot_surface(xs, ys, zs_plot, cmap=TERRAIN_CMAP,
                               linewidth=0, edgecolor="none", antialiased=True,
                               shade=True, rcount=zs_plot.shape[0], ccount=zs_plot.shape[1])

        upper_kw = dict(color="black", linewidth=1.0, alpha=0.90)
        ax.plot(xs[0, :], ys[0, :], zs_plot[0, :], **upper_kw)
        ax.plot(xs[-1, :], ys[-1, :], zs_plot[-1, :], **upper_kw)
        ax.plot(xs[:, 0], ys[:, 0], zs_plot[:, 0], **upper_kw)
        ax.plot(xs[:, -1], ys[:, -1], zs_plot[:, -1], **upper_kw)

        floor_main_kw = dict(color="black", linewidth=0.95, alpha=0.78)
        floor_fade_kw = dict(color="black", linewidth=0.65, alpha=0.28)
        x_min, x_max = float(np.nanmin(xs)), float(np.nanmax(xs))
        y_min, y_max = float(np.nanmin(ys)), float(np.nanmax(ys))
        ax.plot([x_min, x_max], [y_min, y_min], [z_floor, z_floor], **floor_main_kw)
        ax.plot([x_min, x_min], [y_min, y_max], [z_floor, z_floor], **floor_main_kw)
        ax.plot([x_max, x_max], [y_min, y_max], [z_floor, z_floor], **floor_fade_kw)
        ax.plot([x_min, x_max], [y_max, y_max], [z_floor, z_floor], **floor_fade_kw)
        for ii, jj in [(0,0), (0,-1), (-1,0), (-1,-1)]:
            ax.plot([xs[ii, jj], xs[ii, jj]], [ys[ii, jj], ys[ii, jj]],
                    [z_floor, zs_plot[ii, jj]], color="black", linewidth=0.50, alpha=0.32)

        marker_height = max(0.34 * relief, 240.0)
        marker_top = lidar_surface_elev + marker_height
        ax.plot([x_lidar_plot, x_lidar_plot], [y_lidar_plot, y_lidar_plot], [lidar_surface_elev, marker_top],
                color="black", linewidth=4.2, solid_capstyle="round", zorder=101)
        if with_name:
            ax.text(x_lidar_plot, y_lidar_plot, marker_top + max(0.06 * relief, 28.0), lidar.get("name", "LiDAR"),
                    fontsize=FIG_ANNOTATION_SIZE, zorder=103)

        cbar = fig.colorbar(surf, ax=ax, orientation="horizontal", shrink=0.58, pad=0.08, aspect=34)
        cbar.set_label("Elevation (m)", fontsize=SCI_LABEL_SIZE, fontfamily=SCI_FONT_FAMILY)
        cbar.ax.tick_params(labelsize=SCI_TICK_SIZE, pad=2)

        ax.set_title(f"{CASE_TITLE}: 3-D local terrain with floor boundary at zmin", fontsize=SCI_TITLE_SIZE, pad=18, fontfamily=SCI_FONT_FAMILY)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(z_floor, max(vmax, marker_top + 0.12 * relief))
        ax.view_init(elev=26, azim=-128)
        try:
            ax.set_proj_type('ortho')
        except Exception:
            pass
        z_span_km = max((max(vmax, marker_top + 0.12 * relief) - z_floor) / 1000.0, 1.0e-6)
        try:
            ax.set_box_aspect((x_span, y_span, z_span_km * 0.88))
        except Exception:
            pass

        tick_half = int(round(half_m / 1000.0))
        xy_ticks = np.arange(-tick_half, tick_half + 1, 1, dtype=float)
        ax.set_xticks(xy_ticks)
        ax.set_yticks(xy_ticks)
        ax.set_zticks([round(z_floor, 0), round(vmax, 0)])
        ax.set_xlabel("x (km)", labelpad=10, fontsize=SCI_LABEL_SIZE, fontfamily=SCI_FONT_FAMILY)
        ax.set_ylabel("y (km)", labelpad=10, fontsize=SCI_LABEL_SIZE, fontfamily=SCI_FONT_FAMILY)
        ax.set_zlabel("z (m)", labelpad=10, fontsize=SCI_LABEL_SIZE, fontfamily=SCI_FONT_FAMILY)
        ax.tick_params(axis='both', which='major', labelsize=SCI_TICK_SIZE, pad=2)
        ax.tick_params(axis='z', which='major', labelsize=SCI_TICK_SIZE, pad=4)
        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            try:
                axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            except Exception:
                pass
        try:
            ax.xaxis._axinfo["grid"]["linewidth"] = 0.55
            ax.yaxis._axinfo["grid"]["linewidth"] = 0.55
            ax.zaxis._axinfo["grid"]["linewidth"] = 0.55
            ax.xaxis._axinfo["grid"]["color"] = (0.4, 0.4, 0.4, 0.35)
            ax.yaxis._axinfo["grid"]["color"] = (0.4, 0.4, 0.4, 0.35)
            ax.zaxis._axinfo["grid"]["color"] = (0.4, 0.4, 0.4, 0.35)
            ax.xaxis._axinfo["axisline"]["linewidth"] = 1.0
            ax.yaxis._axinfo["axisline"]["linewidth"] = 1.0
            ax.zaxis._axinfo["axisline"]["linewidth"] = 1.0
        except Exception:
            pass
        for item in list(ax.get_xticklabels()) + list(ax.get_yticklabels()) + list(ax.get_zticklabels()):
            try:
                item.set_fontfamily(SCI_FONT_FAMILY)
            except Exception:
                pass

        set_colorbar_font_family(cbar, SCI_FONT_FAMILY)
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.16, top=0.955)
        suffix = "points_names" if with_name else "points_only"
        out_formats = ["png"] if with_name else SCI_OUTPUT_FORMATS
        out_dpi = args.dpi if with_name else SCI_DPI
        save_figure(fig, outdir, f"{CASE_NAME}_lidar_centered_cfd_domain_terrain_3d_floor_boundary_{suffix}", out_formats, out_dpi)
        plt.close(fig)


def run_dem_workflow(args, outdir: Path) -> None:
    if args.skip_dem:
        print("Skip DEM workflow (--skip-dem).")
        return
    cache_dir = outdir / CACHE_SUBDIR
    lons, lats, dem = assemble_dem(args.min_lon, args.max_lon, args.min_lat, args.max_lat, cache_dir, use_cache=not args.no_cache)
    # SCI paper figure 1: study-area terrain and observation-site locations (no names).
    plot_dem_map(lons, lats, dem, SITES, outdir, f"{CASE_NAME}_srtm30_sites_points_only", False, args.dpi, SCI_OUTPUT_FORMATS, args.min_lon, args.max_lon, args.min_lat, args.max_lat)
    terrain_diagnostics(SITES, lons, lats, dem, outdir, args.local_half_lon, args.local_half_lat)
    write_lidar_cfd_terrain_statistics(lons, lats, dem, SITES, outdir, args)
    plot_lidar_cfd_domain_dem_2d(lons, lats, dem, SITES, outdir, args, ["png"])
    # Plain 3-D terrain figure (no coordinates/ticks), kept as an ordinary figure.
    plot_lidar_cfd_domain_dem_3d(lons, lats, dem, SITES, outdir, args, ["png"])
    # Keep the original coloured xy-projection figure.
    plot_lidar_cfd_domain_3d_xy_projection(lons, lats, dem, SITES, outdir, args, SCI_OUTPUT_FORMATS)
    # Additional renamed figure: no coloured lower projection, only the floor boundary at zmin.
    plot_lidar_cfd_domain_3d_floor_boundary(lons, lats, dem, SITES, outdir, args, SCI_OUTPUT_FORMATS)
    if args.no_local_zoom:
        return
    local_outdir = outdir / LOCAL_ZOOM_SUBDIR / "srtm30"
    for site in SITES:
        min_lon = max(args.min_lon, site["lon"] - args.local_half_lon)
        max_lon = min(args.max_lon, site["lon"] + args.local_half_lon)
        min_lat = max(args.min_lat, site["lat"] - args.local_half_lat)
        max_lat = min(args.max_lat, site["lat"] + args.local_half_lat)
        local_lons, local_lats, local_dem = crop_arrays_for_extent(lons, lats, dem, min_lon, max_lon, min_lat, max_lat)
        label = safe_filename(site.get("short", site.get("name", "site")))
        for with_names in [False, True]:
            suffix = "points_names" if with_names else "points_only"
            plot_dem_map(local_lons, local_lats, local_dem, [site], local_outdir,
                         f"local_{label}_srtm30_{suffix}", with_names, args.dpi, args.formats,
                         min_lon, max_lon, min_lat, max_lat)


# =============================================================================
# 4. ESA WorldCover 10 m workflow
# =============================================================================

def worldcover_tile_name_from_origin(lat_origin: int, lon_origin: int) -> str:
    ns = "N" if lat_origin >= 0 else "S"
    ew = "E" if lon_origin >= 0 else "W"
    return f"{ns}{abs(lat_origin):02d}{ew}{abs(lon_origin):03d}"


def needed_worldcover_tiles(min_lon: float, max_lon: float, min_lat: float, max_lat: float) -> List[str]:
    lon0 = int(math.floor(min_lon / 3.0) * 3)
    lon1 = int(math.floor(max_lon / 3.0) * 3)
    lat0 = int(math.floor(min_lat / 3.0) * 3)
    lat1 = int(math.floor(max_lat / 3.0) * 3)
    return [worldcover_tile_name_from_origin(lat, lon) for lat in range(lat0, lat1 + 1, 3) for lon in range(lon0, lon1 + 1, 3)]


def bbox_intersection(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Optional[Tuple[float, float, float, float]]:
    left = max(a[0], b[0])
    bottom = max(a[1], b[1])
    right = min(a[2], b[2])
    top = min(a[3], b[3])
    if left >= right or bottom >= top:
        return None
    return left, bottom, right, top


def read_remote_worldcover_subset(min_lon: float, max_lon: float, min_lat: float, max_lat: float,
                                  out_tif: Path, force: bool = False) -> Path:
    if out_tif.exists() and not force:
        print(f"Using existing ESA WorldCover subset: {out_tif}")
        return out_tif
    ensure_dir(out_tif.parent)
    requested_bounds = (min_lon, min_lat, max_lon, max_lat)
    tiles = needed_worldcover_tiles(min_lon, max_lon, min_lat, max_lat)
    print("Creating ESA WorldCover subset by remote COG window read")
    print("Tiles needed:", ", ".join(tiles))

    memfiles: List[MemoryFile] = []
    datasets = []
    try:
        for tile in tiles:
            url = ESA_TILE_URL_TEMPLATE.format(tile=tile)
            print(f"Opening ESA tile: {tile} -> {url}")
            with rasterio.open(url) as src:
                src_bounds = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
                inter = bbox_intersection(requested_bounds, src_bounds)
                if inter is None:
                    print("  No overlap, skip.")
                    continue
                window = from_bounds(*inter, transform=src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=window)
                profile = src.profile.copy()
                profile.update(
                    driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                    transform=src.window_transform(window), count=1, dtype=arr.dtype,
                    compress="deflate", predictor=2, tiled=True, blockxsize=512,
                    blockysize=512, nodata=0,
                )
                mf = MemoryFile()
                with mf.open(**profile) as tmp:
                    tmp.write(arr, 1)
                memfiles.append(mf)
                datasets.append(mf.open())
        if not datasets:
            raise RuntimeError("No overlapping ESA WorldCover tiles were read.")
        mosaic, out_transform = merge(datasets, bounds=requested_bounds, nodata=0, dtype="uint8")
        mosaic = mosaic[0]
        out_profile = datasets[0].profile.copy()
        out_profile.update(
            driver="GTiff", height=mosaic.shape[0], width=mosaic.shape[1],
            transform=out_transform, count=1, dtype="uint8", compress="deflate",
            predictor=2, tiled=True, blockxsize=512, blockysize=512, nodata=0,
        )
        with rasterio.open(out_tif, "w", **out_profile) as dst:
            dst.write(mosaic, 1)
            dst.update_tags(
                SCRIPT_VERSION=SCRIPT_VERSION,
                SOURCE="ESA WorldCover 10 m 2021 v200",
                SUBSET_NOTE="Remote COG window subset only. Raw values are ESA WorldCover land-cover codes.",
                TILE_URL_TEMPLATE=ESA_TILE_URL_TEMPLATE,
                CASE_NAME=CASE_NAME,
            )
        print(f"Saved ESA WorldCover subset: {out_tif}")
        return out_tif
    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass
        for mf in memfiles:
            try:
                mf.close()
            except Exception:
                pass


def read_raster_as_arrays(path: Path, convert_nodata_to_nan: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, object]:
    with rasterio.open(path) as src:
        arr = src.read(1)
        if convert_nodata_to_nan:
            arr = arr.astype(float)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
        transform = src.transform
        width = src.width
        height = src.height
        lons = np.array([transform.c + (j + 0.5) * transform.a for j in range(width)], dtype=float)
        lats = np.array([transform.f + (i + 0.5) * transform.e for i in range(height)], dtype=float)
        print(f"Raster check: {path}")
        print(f"  CRS={src.crs}, size={src.width}x{src.height}, res={src.res}, nodata={src.nodata}")
    return lons, lats, arr, transform


def build_esa_lookup(veg_mode: str) -> Dict[int, Dict[str, object]]:
    lookup = {k: dict(v) for k, v in ESA_LC_LOOKUP_STRICT.items()}
    if veg_mode == "assumed":
        for code, val in ESA_ASSUMED_VEGETATION_Z0.items():
            if code in lookup:
                lookup[code]["z0_m"] = float(val)
                lookup[code]["note"] = "Assumed fixed vegetation z0 for sensitivity test; not direct ESA measurement."
    return lookup


def esa_code_to_z0(code: int, lookup: Dict[int, Dict[str, object]]) -> float:
    item = lookup.get(int(code))
    if item is None:
        return float("nan")
    z0 = item["z0_m"]
    return float(z0) if np.isfinite(z0) else float("nan")


def esa_code_description(code: int, lookup: Dict[int, Dict[str, object]]) -> str:
    item = lookup.get(int(code))
    return str(item["description"]) if item else "Unknown / not in lookup"


def esa_code_note(code: int, lookup: Dict[int, Dict[str, object]]) -> str:
    item = lookup.get(int(code))
    return str(item["note"]) if item else "Code not in lookup; z0 set to NaN."


def convert_esa_index_to_z0(index_arr: np.ndarray, lookup: Dict[int, Dict[str, object]]) -> np.ndarray:
    z0 = np.full(index_arr.shape, np.nan, dtype="float32")
    for code, item in lookup.items():
        val = item["z0_m"]
        if isinstance(val, float) and not np.isfinite(val):
            continue
        z0[index_arr == code] = float(val)
    return z0


def save_z0_geotiff(z0: np.ndarray, reference_tif: Path, out_tif: Path, source_note: str) -> Path:
    ensure_dir(out_tif.parent)
    with rasterio.open(reference_tif) as ref:
        profile = ref.profile.copy()
        profile.update(dtype="float32", nodata=np.nan, compress="deflate", predictor=3)
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(z0.astype("float32"), 1)
            dst.update_tags(SCRIPT_VERSION=SCRIPT_VERSION, CASE_NAME=CASE_NAME, SOURCE=source_note, UNIT="m")
    print(f"Saved estimated z0 subset: {out_tif}")
    return out_tif


def write_esa_lookup_csv(lookup: Dict[int, Dict[str, object]], outdir: Path, veg_mode: str) -> Path:
    ensure_dir(outdir)
    path = outdir / f"{CASE_NAME}_esa_worldcover_index_to_z0_lookup_used_{veg_mode}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["code", "description", "estimated_z0_m", "note"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for code in sorted(lookup):
            row = lookup[code]
            z0 = row["z0_m"]
            writer.writerow({
                "code": code,
                "description": row["description"],
                "estimated_z0_m": "" if (isinstance(z0, float) and not np.isfinite(z0)) else z0,
                "note": row["note"],
            })
    print(f"Saved ESA lookup table: {path}")
    return path


# =============================================================================
# 5. GWA roughness-index workflow
# =============================================================================

def gwa_code_to_description_and_z0(code: int, tree_mode: str = "height_code") -> Tuple[str, float, str]:
    code = int(code)
    if code in GWA_FIXED_INDEX_TO_Z0:
        desc, z0, note = GWA_FIXED_INDEX_TO_Z0[code]
        if z0 is None:
            return desc, np.nan, note
        return desc, float(z0), note
    if GWA_TREE_CODE_MIN <= code <= GWA_TREE_CODE_MAX:
        height_m = code - GWA_TREE_HEIGHT_CODE_OFFSET
        desc = f"Tree-height-derived class; estimated tree height {height_m} m"
        if tree_mode == "height_code":
            z0 = GWA_TREE_HEIGHT_TO_Z0_FACTOR * height_m
            note = "Converted using GWA tree-height code assumption: z0 = 0.1 * (raw_index - 100). Use as an estimated/sensitivity value."
            return desc, float(z0), note
        note = "Strict mode: tree-height-derived class not converted to z0."
        return desc, np.nan, note
    if code > GWA_TREE_CODE_MAX:
        desc = "Tree-height-derived or unknown high roughness-index class"
        note = "Code is above the configured tree-height range; not converted."
        return desc, np.nan, note
    return "Unknown / unmapped index", np.nan, "no lookup rule"


def convert_gwa_index_array_to_z0(raw: np.ndarray, tree_mode: str = "height_code") -> Tuple[np.ndarray, Dict[int, Tuple[str, float, str]]]:
    z0 = np.full(raw.shape, np.nan, dtype=np.float32)
    lookup_used: Dict[int, Tuple[str, float, str]] = {}
    finite = np.isfinite(raw)
    unique_codes = np.unique(raw[finite]).astype(int) if np.any(finite) else []
    for code in unique_codes:
        desc, val, note = gwa_code_to_description_and_z0(int(code), tree_mode=tree_mode)
        lookup_used[int(code)] = (desc, val, note)
        if np.isfinite(val):
            z0[raw == code] = np.float32(val)
    return z0, lookup_used


def create_gwa_subset_from_remote(remote_url: str, raw_subset_path: Path,
                                  min_lon: float, max_lon: float, min_lat: float, max_lat: float,
                                  force: bool = False) -> Path:
    if raw_subset_path.exists() and not force:
        print(f"Using existing GWA raw subset: {raw_subset_path}")
        return raw_subset_path
    ensure_dir(raw_subset_path.parent)
    print("Creating GWA raw-index subset by remote COG window read")
    print(f"Remote COG: {remote_url}")
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.TIF,.TIFF"):
        with rasterio.open(remote_url) as src:
            if src.crs is None or str(src.crs).upper() not in ["EPSG:4326", "OGC:CRS84"]:
                raise RuntimeError(f"Expected EPSG:4326 lon/lat COG, got: {src.crs}")
            left = max(min_lon, src.bounds.left)
            right = min(max_lon, src.bounds.right)
            bottom = max(min_lat, src.bounds.bottom)
            top = min(max_lat, src.bounds.top)
            if not (left < right and bottom < top):
                raise RuntimeError("Requested subset does not overlap GWA remote raster bounds.")
            window = from_bounds(left, bottom, right, top, transform=src.transform).round_offsets().round_lengths()
            data = src.read(1, window=window)
            profile = src.profile.copy()
            profile.update(
                driver="GTiff", height=data.shape[0], width=data.shape[1],
                transform=src.window_transform(window), compress="lzw", tiled=True,
                blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER",
            )
            tmp_path = raw_subset_path.with_suffix(raw_subset_path.suffix + ".part")
            if tmp_path.exists():
                tmp_path.unlink()
            with rasterio.open(tmp_path, "w", **profile) as dst:
                dst.write(data, 1)
                dst.update_tags(
                    SOURCE_URL=remote_url,
                    SCRIPT_VERSION=SCRIPT_VERSION,
                    CASE_NAME=CASE_NAME,
                    SUBSET_NOTE="Window subset only. Values are GWA roughness-index / ESA-WorldCover-derived codes, not z0 metres directly.",
                )
            tmp_path.replace(raw_subset_path)
    print(f"Saved GWA raw-index subset: {raw_subset_path}")
    return raw_subset_path


def write_gwa_lookup_csv(lookup_used: Dict[int, Tuple[str, float, str]], outdir: Path) -> Path:
    ensure_dir(outdir)
    path = outdir / f"{CASE_NAME}_gwa_index_to_z0_lookup_used.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["raw_index", "description", "z0_m", "conversion_note", "source_note"])
        writer.writeheader()
        for code in sorted(lookup_used):
            desc, z0, note = lookup_used[code]
            writer.writerow({
                "raw_index": code,
                "description": desc,
                "z0_m": f"{z0:.8g}" if np.isfinite(z0) else "",
                "conversion_note": note,
                "source_note": "Global Wind Atlas dataset-page roughness-length lookup; base classes align with ESA WorldCover codes",
            })
    print(f"Saved GWA lookup table used: {path}")
    return path


# =============================================================================
# 6. Raster plotting and station extraction for ESA/GWA
# =============================================================================

def extent_from_lons_lats(lons: np.ndarray, lats: np.ndarray) -> List[float]:
    return [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]


def make_discrete_colormap(codes_present: Iterable[int], label_source: str) -> Tuple[ListedColormap, BoundaryNorm, List[int]]:
    codes = sorted(set(int(c) for c in codes_present if np.isfinite(c)))
    if not codes:
        codes = [0]
    if label_source == "esa":
        colors = [LC_COLORS.get(c, "#777777") for c in codes]
        cmap = ListedColormap(colors)
    else:
        base = plt.get_cmap("tab20", len(codes))
        cmap = ListedColormap([base(i) for i in range(len(codes))])
    norm = BoundaryNorm(np.arange(-0.5, len(codes) + 0.5, 1.0), cmap.N)
    return cmap, norm, codes


def remap_codes_for_plot(index_arr: np.ndarray, codes: List[int]) -> np.ndarray:
    out = np.full(index_arr.shape, np.nan, dtype=float)
    for k, code in enumerate(codes):
        out[index_arr == code] = k
    return out


def code_label(code: int, label_source: str, esa_lookup: Optional[Dict[int, Dict[str, object]]] = None) -> str:
    if label_source == "esa":
        assert esa_lookup is not None
        return f"{code}: {esa_code_description(code, esa_lookup)}"
    desc, _, _ = gwa_code_to_description_and_z0(code)
    return f"{code}: {desc}"


def plot_index_map(lons: np.ndarray, lats: np.ndarray, index_arr: np.ndarray, sites: List[Dict],
                   outdir: Path, stem: str, with_names: bool, dpi: int, formats: Iterable[str],
                   label_source: str, esa_lookup: Optional[Dict[int, Dict[str, object]]] = None,
                   min_lon: Optional[float] = None, max_lon: Optional[float] = None,
                   min_lat: Optional[float] = None, max_lat: Optional[float] = None) -> None:
    valid = index_arr[np.isfinite(index_arr)]
    if label_source == "esa":
        valid = valid[valid != 0]
    codes_present = np.unique(valid).astype(int).tolist() if valid.size else np.unique(index_arr[np.isfinite(index_arr)]).astype(int).tolist()
    cmap, norm, codes = make_discrete_colormap(codes_present, label_source)
    plot_arr = remap_codes_for_plot(index_arr, codes)

    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(plot_arr, extent=extent_from_lons_lats(lons, lats), origin="upper", cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
    add_sites(ax, sites, with_names=with_names)
    ax.set_xlabel("Longitude (°E)", fontsize=FIG_LABEL_SIZE)
    ax.set_ylabel("Latitude (°N)", fontsize=FIG_LABEL_SIZE)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    if min_lon is not None:
        ax.set_xlim(min_lon, max_lon)
        ax.set_ylim(min_lat, max_lat)
    if label_source == "esa":
        handles = [Patch(facecolor=LC_COLORS.get(c, "#777777"), edgecolor="black", label=code_label(c, label_source, esa_lookup)) for c in codes]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=FIG_LEGEND_SIZE, frameon=True)
    else:
        cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.025, ticks=np.arange(len(codes)))
        cbar.ax.set_yticklabels([str(c) for c in codes])
        cbar.set_label("GWA roughness-index code", fontsize=FIG_LABEL_SIZE)
    ax.tick_params(labelsize=FIG_TICK_SIZE)
    fig.tight_layout()
    save_figure(fig, outdir, stem, formats, dpi)
    plt.close(fig)


def plot_z0_map(lons: np.ndarray, lats: np.ndarray, z0_arr: np.ndarray, sites: List[Dict],
                outdir: Path, stem: str, with_names: bool, dpi: int, formats: Iterable[str],
                source_label: str, min_lon: Optional[float] = None, max_lon: Optional[float] = None,
                min_lat: Optional[float] = None, max_lat: Optional[float] = None) -> None:
    plot_z0 = np.array(z0_arr, dtype=float)
    plot_z0[~np.isfinite(plot_z0)] = np.nan
    plot_z0[(plot_z0 >= 0) & (plot_z0 < Z0_LOG_PLOT_MIN)] = Z0_LOG_PLOT_MIN
    valid = plot_z0[np.isfinite(plot_z0) & (plot_z0 > 0)]
    if valid.size == 0:
        print(f"No positive z0 values for log plotting: {stem}; skip.")
        return
    vmin = max(Z0_LOG_PLOT_MIN, float(np.nanmin(valid)))
    vmax = min(Z0_LOG_PLOT_MAX, max(float(np.nanmax(valid)), vmin * 10.0))
    if vmax <= vmin:
        vmax = vmin * 10.0

    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(plot_z0, extent=extent_from_lons_lats(lons, lats), origin="upper", cmap="viridis", norm=LogNorm(vmin=vmin, vmax=vmax), interpolation="nearest", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.025)
    cbar.set_label(f"Estimated roughness length z0 (m)\n{source_label}; zero values plotted with log-scale floor", fontsize=FIG_LABEL_SIZE)
    add_sites(ax, sites, with_names=with_names)
    ax.set_xlabel("Longitude (°E)", fontsize=FIG_LABEL_SIZE)
    ax.set_ylabel("Latitude (°N)", fontsize=FIG_LABEL_SIZE)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    if min_lon is not None:
        ax.set_xlim(min_lon, max_lon)
        ax.set_ylim(min_lat, max_lat)
    fig.tight_layout()
    save_figure(fig, outdir, stem, formats, dpi)
    plt.close(fig)


def extract_esa_sites(sites: List[Dict], lons: np.ndarray, lats: np.ndarray,
                      index_arr: np.ndarray, z0_arr: np.ndarray, lookup: Dict[int, Dict[str, object]],
                      outdir: Path, sample_window_pixels: int, veg_mode: str) -> Path:
    rows = []
    for site in sites:
        i = nearest_index(lats, site["lat"])
        j = nearest_index(lons, site["lon"])
        raw_code = int(index_arr[i, j])
        z0_nearest = esa_code_to_z0(raw_code, lookup)
        patch_idx = sample_window(index_arr, i, j, sample_window_pixels)
        patch_z0 = sample_window(z0_arr, i, j, sample_window_pixels)
        patch_valid_z0 = patch_z0[np.isfinite(patch_z0)]
        mode_code = mode_int(patch_idx, ignore_zero=True)
        mode_z0 = esa_code_to_z0(mode_code, lookup) if mode_code is not None else np.nan
        rows.append({
            "site_name": site.get("name", ""),
            "site_short": site.get("short", ""),
            "site_type": site.get("kind", ""),
            "latitude_deg": site["lat"],
            "longitude_deg": site["lon"],
            "nearest_pixel_latitude_deg": float(lats[i]),
            "nearest_pixel_longitude_deg": float(lons[j]),
            "esa_wc_code_nearest": raw_code,
            "esa_wc_description_nearest": esa_code_description(raw_code, lookup),
            "z0_nearest_m": z0_nearest,
            "z0_nearest_note": esa_code_note(raw_code, lookup),
            f"esa_wc_code_mode_{sample_window_pixels}x{sample_window_pixels}": mode_code if mode_code is not None else "",
            f"esa_wc_description_mode_{sample_window_pixels}x{sample_window_pixels}": esa_code_description(mode_code, lookup) if mode_code is not None else "",
            f"z0_mode_lookup_m_{sample_window_pixels}x{sample_window_pixels}": mode_z0,
            "recommended_z0_m": mode_z0 if np.isfinite(mode_z0) else z0_nearest,
            "recommended_z0_basis": f"mode land-cover class in {sample_window_pixels}x{sample_window_pixels} pixels, fallback to nearest pixel if mode unmapped",
            f"z0_mean_{sample_window_pixels}x{sample_window_pixels}_m": float(np.nanmean(patch_valid_z0)) if patch_valid_z0.size else np.nan,
            f"z0_median_{sample_window_pixels}x{sample_window_pixels}_m": float(np.nanmedian(patch_valid_z0)) if patch_valid_z0.size else np.nan,
            f"z0_min_{sample_window_pixels}x{sample_window_pixels}_m": float(np.nanmin(patch_valid_z0)) if patch_valid_z0.size else np.nan,
            f"z0_max_{sample_window_pixels}x{sample_window_pixels}_m": float(np.nanmax(patch_valid_z0)) if patch_valid_z0.size else np.nan,
            f"valid_z0_count_{sample_window_pixels}x{sample_window_pixels}": int(patch_valid_z0.size),
        })
    path = outdir / f"{CASE_NAME}_esa_worldcover_estimated_z0_extraction_{veg_mode}.csv"
    write_rows_csv(rows, path)
    return path




def write_esa_z0_radius_statistics(sites: List[Dict], lons: np.ndarray, lats: np.ndarray,
                                   index_arr: np.ndarray, z0_arr: np.ndarray,
                                   lookup: Dict[int, Dict[str, object]], outdir: Path,
                                   veg_mode: str, radius_values_m: List[float]) -> Path:
    """Write radius-based ESA z0 statistics around each site.

    The key requested column is z0_mean_m, i.e. the mean lookup-derived z0 within
    each site-centred radius: 100 m, 500 m, 1 km, 3 km, and 6 km by default.
    """
    rows = []
    for site in sites:
        for radius_m in radius_values_m:
            raw_vals = radius_values(index_arr, lons, lats, site["lat"], site["lon"], radius_m)
            raw_finite = raw_vals[np.isfinite(raw_vals)].astype(int) if raw_vals.size else np.array([], dtype=int)
            raw_for_mode = raw_finite[raw_finite != 0]
            mode_code = int(Counter(raw_for_mode.tolist()).most_common(1)[0][0]) if raw_for_mode.size else None
            mode_count = int(np.sum(raw_finite == mode_code)) if mode_code is not None else 0
            z0_vals = radius_values(z0_arr, lons, lats, site["lat"], site["lon"], radius_m)
            stats = finite_stats(z0_vals)
            total_pixels = int(raw_finite.size)
            rows.append({
                "site_name": site.get("name", ""),
                "site_short": site.get("short", ""),
                "site_type": site.get("kind", ""),
                "latitude_deg": site["lat"],
                "longitude_deg": site["lon"],
                "radius_m": float(radius_m),
                "radius_label": f"{format_radius_m(radius_m)} m",
                "data_source": "ESA WorldCover 10 m",
                "source_resolution_m": 10,
                "total_pixels_in_radius": total_pixels,
                "valid_z0_pixels": stats["valid_z0_pixels"],
                "valid_z0_fraction": (stats["valid_z0_pixels"] / total_pixels) if total_pixels else np.nan,
                "landcover_mode_code": mode_code if mode_code is not None else "",
                "landcover_mode_description": esa_code_description(mode_code, lookup) if mode_code is not None else "",
                "landcover_mode_count": mode_count,
                "z0_mean_m": stats["z0_mean_m"],
                "z0_median_m": stats["z0_median_m"],
                "z0_std_m": stats["z0_std_m"],
                "z0_min_m": stats["z0_min_m"],
                "z0_max_m": stats["z0_max_m"],
                "z0_conversion_mode": veg_mode,
                "note": "Strict mode leaves tree/shrub/mangrove as blank/NaN; use --esa-veg-mode assumed only for sensitivity tests.",
            })
    path = outdir / f"{CASE_NAME}_esa_worldcover_z0_radius_statistics_{veg_mode}.csv"
    write_rows_csv(rows, path)
    return path


def extract_gwa_sites(sites: List[Dict], lons: np.ndarray, lats: np.ndarray,
                      raw: np.ndarray, z0: np.ndarray, outdir: Path, window_pixels: int, tree_mode: str = "height_code") -> Path:
    rows = []
    for site in sites:
        i = nearest_index(lats, site["lat"])
        j = nearest_index(lons, site["lon"])
        raw_nearest = int(raw[i, j]) if np.isfinite(raw[i, j]) else None
        z0_nearest = float(z0[i, j]) if np.isfinite(z0[i, j]) else np.nan
        desc, _, note = gwa_code_to_description_and_z0(raw_nearest, tree_mode=tree_mode) if raw_nearest is not None else ("", np.nan, "")
        raw_vals = sample_window(raw, i, j, window_pixels).ravel()
        raw_vals = raw_vals[np.isfinite(raw_vals)]
        z0_vals = sample_window(z0, i, j, window_pixels).ravel()
        z0_vals = z0_vals[np.isfinite(z0_vals)]
        raw_mode = mode_int(raw_vals, ignore_zero=False)
        if raw_mode is not None:
            mode_desc, mode_z0_lookup, mode_note = gwa_code_to_description_and_z0(int(raw_mode), tree_mode=tree_mode)
            mode_count = int(np.sum(raw_vals.astype(int) == int(raw_mode)))
        else:
            mode_desc, mode_z0_lookup, mode_note, mode_count = "", np.nan, "", 0
        rows.append({
            "site_name": site.get("name", ""),
            "site_short": site.get("short", ""),
            "site_type": site.get("kind", ""),
            "latitude_deg": site["lat"],
            "longitude_deg": site["lon"],
            "nearest_pixel_latitude_deg": float(lats[i]),
            "nearest_pixel_longitude_deg": float(lons[j]),
            "raw_index_nearest": raw_nearest if raw_nearest is not None else "",
            "raw_index_nearest_description": desc,
            "z0_nearest_m": z0_nearest,
            "conversion_note_nearest": note,
            f"raw_index_mode_{window_pixels}x{window_pixels}": int(raw_mode) if raw_mode is not None else "",
            f"raw_index_mode_count_{window_pixels}x{window_pixels}": mode_count,
            f"raw_index_mode_description_{window_pixels}x{window_pixels}": mode_desc,
            f"z0_mode_lookup_m_{window_pixels}x{window_pixels}": mode_z0_lookup,
            "recommended_z0_m": mode_z0_lookup if np.isfinite(mode_z0_lookup) else z0_nearest,
            "recommended_z0_basis": f"{window_pixels}x{window_pixels} raw-index mode, fallback to nearest pixel if mode unmapped",
            f"z0_mean_{window_pixels}x{window_pixels}_m": float(np.nanmean(z0_vals)) if z0_vals.size else np.nan,
            f"z0_median_{window_pixels}x{window_pixels}_m": float(np.nanmedian(z0_vals)) if z0_vals.size else np.nan,
            f"z0_min_{window_pixels}x{window_pixels}_m": float(np.nanmin(z0_vals)) if z0_vals.size else np.nan,
            f"z0_max_{window_pixels}x{window_pixels}_m": float(np.nanmax(z0_vals)) if z0_vals.size else np.nan,
            f"valid_z0_pixels_{window_pixels}x{window_pixels}": int(z0_vals.size),
        })
    path = outdir / f"{CASE_NAME}_gwa_index_estimated_z0_extraction.csv"
    write_rows_csv(rows, path)
    return path




def write_gwa_z0_radius_statistics(sites: List[Dict], lons: np.ndarray, lats: np.ndarray,
                                   raw: np.ndarray, z0: np.ndarray, outdir: Path,
                                   radius_values_m: List[float], tree_mode: str) -> Path:
    """Write radius-based GWA z0 statistics around each site.

    The key requested column is z0_mean_m, the mean lookup-derived z0 within each
    site-centred radius. With --gwa-tree-mode height_code, codes 101--116 are
    converted as z0 = 0.1 * (code - 100), so Huarui_C can produce finite averages.
    """
    rows = []
    for site in sites:
        for radius_m in radius_values_m:
            raw_vals = radius_values(raw, lons, lats, site["lat"], site["lon"], radius_m)
            raw_finite = raw_vals[np.isfinite(raw_vals)].astype(int) if raw_vals.size else np.array([], dtype=int)
            mode_code = int(Counter(raw_finite.tolist()).most_common(1)[0][0]) if raw_finite.size else None
            mode_count = int(np.sum(raw_finite == mode_code)) if mode_code is not None else 0
            mode_desc = ""
            mode_lookup_z0 = np.nan
            mode_note = ""
            if mode_code is not None:
                mode_desc, mode_lookup_z0, mode_note = gwa_code_to_description_and_z0(mode_code, tree_mode=tree_mode)
            z0_vals = radius_values(z0, lons, lats, site["lat"], site["lon"], radius_m)
            stats = finite_stats(z0_vals)
            total_pixels = int(raw_finite.size)
            rows.append({
                "site_name": site.get("name", ""),
                "site_short": site.get("short", ""),
                "site_type": site.get("kind", ""),
                "latitude_deg": site["lat"],
                "longitude_deg": site["lon"],
                "radius_m": float(radius_m),
                "radius_label": f"{format_radius_m(radius_m)} m",
                "data_source": "GWA roughness index 50 m",
                "source_resolution_m": 50,
                "total_pixels_in_radius": total_pixels,
                "valid_z0_pixels": stats["valid_z0_pixels"],
                "valid_z0_fraction": (stats["valid_z0_pixels"] / total_pixels) if total_pixels else np.nan,
                "raw_index_mode_code": mode_code if mode_code is not None else "",
                "raw_index_mode_description": mode_desc,
                "raw_index_mode_count": mode_count,
                "raw_index_mode_lookup_z0_m": mode_lookup_z0,
                "z0_mean_m": stats["z0_mean_m"],
                "z0_median_m": stats["z0_median_m"],
                "z0_std_m": stats["z0_std_m"],
                "z0_min_m": stats["z0_min_m"],
                "z0_max_m": stats["z0_max_m"],
                "z0_conversion_mode": tree_mode,
                "note": mode_note,
            })
    path = outdir / f"{CASE_NAME}_gwa_index_z0_radius_statistics_{tree_mode}.csv"
    write_rows_csv(rows, path)
    return path


def write_rows_csv(rows: List[Dict], path: Path) -> Path:
    ensure_dir(path.parent)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {}
            for k, v in row.items():
                if isinstance(v, float):
                    out[k] = f"{v:.8g}" if np.isfinite(v) else ""
                else:
                    out[k] = v
            writer.writerow(out)
    print(f"Saved: {path}")
    return path


def print_z0_summary(name: str, z0: np.ndarray) -> None:
    valid = z0[np.isfinite(z0)]
    print("==========================================")
    print(f"{name} estimated z0 summary")
    print("==========================================")
    if valid.size:
        print(f"Valid z0 pixels: {valid.size}")
        print(f"Min / Median / Mean / Max: {np.nanmin(valid):.6g} / {np.nanmedian(valid):.6g} / {np.nanmean(valid):.6g} / {np.nanmax(valid):.6g} m")
    else:
        print("No finite z0 values after lookup conversion.")


def plot_global_and_local_index_z0(lons: np.ndarray, lats: np.ndarray, index_arr: np.ndarray, z0_arr: np.ndarray,
                                   outdir: Path, prefix: str, source_label: str, label_source: str,
                                   args, esa_lookup: Optional[Dict[int, Dict[str, object]]] = None) -> None:
    for with_names in [False, True]:
        suffix = "points_names" if with_names else "points_only"
        plot_index_map(lons, lats, index_arr, SITES, outdir, f"{CASE_NAME}_{prefix}_index_{suffix}", with_names,
                       args.dpi, args.formats, label_source, esa_lookup, args.min_lon, args.max_lon, args.min_lat, args.max_lat)
        plot_z0_map(lons, lats, z0_arr, SITES, outdir, f"{CASE_NAME}_{prefix}_estimated_z0_{suffix}", with_names,
                    args.dpi, args.formats, source_label, args.min_lon, args.max_lon, args.min_lat, args.max_lat)
    if args.no_local_zoom:
        return
    local_outdir = outdir / LOCAL_ZOOM_SUBDIR / prefix
    for site in SITES:
        min_lon = max(float(lons.min()), site["lon"] - args.local_half_lon)
        max_lon = min(float(lons.max()), site["lon"] + args.local_half_lon)
        min_lat = max(float(lats.min()), site["lat"] - args.local_half_lat)
        max_lat = min(float(lats.max()), site["lat"] + args.local_half_lat)
        local_lons, local_lats, local_index = crop_arrays_for_extent(lons, lats, index_arr, min_lon, max_lon, min_lat, max_lat)
        _, _, local_z0 = crop_arrays_for_extent(lons, lats, z0_arr, min_lon, max_lon, min_lat, max_lat)
        label = safe_filename(site.get("short", site.get("name", "site")))
        for with_names in [False, True]:
            suffix = "points_names" if with_names else "points_only"
            plot_index_map(local_lons, local_lats, local_index, [site], local_outdir, f"local_{label}_{prefix}_index_{suffix}",
                           with_names, args.dpi, args.formats, label_source, esa_lookup, min_lon, max_lon, min_lat, max_lat)
            plot_z0_map(local_lons, local_lats, local_z0, [site], local_outdir, f"local_{label}_{prefix}_estimated_z0_{suffix}",
                        with_names, args.dpi, args.formats, source_label, min_lon, max_lon, min_lat, max_lat)


def run_esa_workflow(args, outdir: Path) -> None:
    if args.skip_esa:
        print("Skip ESA WorldCover workflow (--skip-esa).")
        return
    data_dir = outdir / "data"
    veg_mode = args.esa_veg_mode
    min_lon = args.min_lon - args.buffer_deg
    max_lon = args.max_lon + args.buffer_deg
    min_lat = args.min_lat - args.buffer_deg
    max_lat = args.max_lat + args.buffer_deg
    index_path = data_dir / f"{CASE_NAME}_ESA_WorldCover_10m_2021_v200_subset_index.tif"
    z0_path = data_dir / f"{CASE_NAME}_ESA_WorldCover_10m_2021_v200_subset_estimated_z0_m_{veg_mode}.tif"

    read_remote_worldcover_subset(min_lon, max_lon, min_lat, max_lat, index_path, force=args.force_refresh)
    lons, lats, index_arr, _ = read_raster_as_arrays(index_path, convert_nodata_to_nan=False)
    lookup = build_esa_lookup(veg_mode)
    z0_arr = convert_esa_index_to_z0(index_arr, lookup)
    save_z0_geotiff(z0_arr, index_path, z0_path, f"ESA WorldCover 10 m 2021 v200 converted to estimated z0 ({veg_mode})")
    write_esa_lookup_csv(lookup, outdir, veg_mode)
    extract_esa_sites(SITES, lons, lats, index_arr, z0_arr, lookup, outdir, args.sample_window_pixels, veg_mode)
    radius_stats_m = parse_radius_stats_m(args.radius_stats_m)
    write_esa_z0_radius_statistics(SITES, lons, lats, index_arr, z0_arr, lookup, outdir, veg_mode, radius_stats_m)
    write_index_class_fraction_statistics(lons, lats, index_arr, outdir, f"esa_worldcover_{veg_mode}", "esa", args, esa_lookup=lookup)
    print_z0_summary("ESA WorldCover", z0_arr)
    plot_global_and_local_index_z0(lons, lats, index_arr, z0_arr, outdir, f"esa_worldcover_{veg_mode}",
                                   f"ESA WorldCover lookup-derived z0 ({veg_mode})", "esa", args, esa_lookup=lookup)


def run_gwa_workflow(args, outdir: Path) -> None:
    if args.skip_gwa:
        print("Skip GWA roughness-index workflow (--skip-gwa).")
        return
    data_dir = outdir / "data"
    min_lon = args.min_lon - args.buffer_deg
    max_lon = args.max_lon + args.buffer_deg
    min_lat = args.min_lat - args.buffer_deg
    max_lat = args.max_lat + args.buffer_deg
    raw_path = data_dir / f"{CASE_NAME}_GWA4_ESA_WorldCover_2021_50m_subset_index.tif"
    z0_path = data_dir / f"{CASE_NAME}_GWA4_ESA_WorldCover_2021_50m_subset_estimated_z0_m.tif"

    create_gwa_subset_from_remote(args.gwa_remote_url, raw_path, min_lon, max_lon, min_lat, max_lat, force=args.force_refresh)
    lons, lats, raw, _ = read_raster_as_arrays(raw_path, convert_nodata_to_nan=True)
    z0, lookup_used = convert_gwa_index_array_to_z0(raw.astype(int), tree_mode=args.gwa_tree_mode)
    write_gwa_lookup_csv(lookup_used, outdir)
    save_z0_geotiff(z0, raw_path, z0_path, "GWA4 ESA WorldCover 2021 50 m roughness-index converted to estimated z0")
    extract_gwa_sites(SITES, lons, lats, raw, z0, outdir, args.sample_window_pixels, tree_mode=args.gwa_tree_mode)
    radius_stats_m = parse_radius_stats_m(args.radius_stats_m)
    write_gwa_z0_radius_statistics(SITES, lons, lats, raw, z0, outdir, radius_stats_m, args.gwa_tree_mode)
    write_index_class_fraction_statistics(lons, lats, raw, outdir, "gwa_roughness_index", "gwa", args, tree_mode=args.gwa_tree_mode)
    print_z0_summary("GWA roughness-index", z0)
    plot_global_and_local_index_z0(lons, lats, raw, z0, outdir, "gwa_roughness_index",
                                   "GWA roughness-index lookup-derived z0", "gwa", args)


# =============================================================================
# 7. CLI / Main
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YuShe/MiLe: merge SRTM DEM, ESA WorldCover z0, GWA roughness-index z0, and LiDAR-centred 3-D terrain workflows."
    )
    parser.add_argument("--case", choices=["yushe", "mile", "both"], default="both",
                        help="Study site to process. Default is 'both', which runs YuShe and MiLe sequentially.")
    parser.add_argument("--min-lon", type=float, default=None)
    parser.add_argument("--max-lon", type=float, default=None)
    parser.add_argument("--min-lat", type=float, default=None)
    parser.add_argument("--max-lat", type=float, default=None)
    parser.add_argument("--buffer-deg", type=float, default=DEFAULT_BUFFER_DEG)
    parser.add_argument("--outdir", type=str, default=None,
                        help="Output directory. If --case both and this is supplied, each case is written to a case-name subfolder.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--formats", nargs="+", default=DEFAULT_FORMATS)
    parser.add_argument("--local-half-lon", type=float, default=None)
    parser.add_argument("--local-half-lat", type=float, default=None)
    parser.add_argument("--lidar-cfd-half-extent-m", type=float, default=None,
                        help="Half width/length of the LiDAR-centred CFD local terrain domain in metres. Default: 3000 m.")
    parser.add_argument("--sample-window-pixels", type=int, default=DEFAULT_SAMPLE_WINDOW_PIXELS)
    parser.add_argument("--radius-stats-m", type=str, default=",".join(format_radius_m(v) for v in DEFAULT_RADIUS_STATS_M),
                        help="Comma-separated site-centred radius values in metres for z0 radius statistics, e.g. 100,500,1000,3000,6000")
    parser.add_argument("--force-refresh", action="store_true", help="Recreate remote COG subsets even if local files exist")
    parser.add_argument("--no-cache", action="store_true", help="Re-download SRTM/HGT files instead of using cache")
    parser.add_argument("--no-local-zoom", action="store_true", help="Do not generate local zoom maps")
    parser.add_argument("--skip-dem", action="store_true")
    parser.add_argument("--skip-esa", action="store_true")
    parser.add_argument("--skip-gwa", action="store_true")
    parser.add_argument("--esa-veg-mode", choices=["strict", "assumed"], default="strict",
                        help="strict: tree/shrub/mangrove set to NaN; assumed: assign fixed vegetation z0 for sensitivity tests")
    parser.add_argument("--gwa-remote-url", type=str, default=GWA_REMOTE_COG_URL)
    parser.add_argument("--gwa-tree-mode", choices=["strict", "height_code"], default="height_code",
                        help="strict: tree-height codes stay NaN; height_code: convert 101--116 as z0=0.1*(code-100)")
    return parser.parse_args()


def apply_case_defaults(args: argparse.Namespace, case_key: str, base_outdir: Optional[str] = None) -> Path:
    cfg = configure_case(case_key)
    args.min_lon = cfg["min_lon"] if args.min_lon is None else args.min_lon
    args.max_lon = cfg["max_lon"] if args.max_lon is None else args.max_lon
    args.min_lat = cfg["min_lat"] if args.min_lat is None else args.min_lat
    args.max_lat = cfg["max_lat"] if args.max_lat is None else args.max_lat
    args.local_half_lon = cfg["local_half_lon"] if args.local_half_lon is None else args.local_half_lon
    args.local_half_lat = cfg["local_half_lat"] if args.local_half_lat is None else args.local_half_lat
    args.lidar_cfd_half_extent_m = cfg.get("lidar_cfd_half_extent_m", 3000.0) if args.lidar_cfd_half_extent_m is None else args.lidar_cfd_half_extent_m
    if base_outdir:
        args.outdir = str(Path(base_outdir) / cfg["case_name"])
    elif args.outdir is None:
        args.outdir = cfg["outdir"]
    return Path(args.outdir)


def run_one_case(args: argparse.Namespace, case_key: str, base_outdir: Optional[str] = None) -> None:
    # Copy args so running --case both does not let the first case defaults leak into the second case.
    import copy
    case_args = copy.copy(args)
    outdir = apply_case_defaults(case_args, case_key, base_outdir=base_outdir)
    ensure_dir(outdir)

    print("==========================================")
    print(f"{CASE_TITLE}: terrain + z0 + LiDAR-centred 3-D workflow")
    print(f"Script version    : {SCRIPT_VERSION}")
    print(f"Case name         : {CASE_NAME}")
    print(f"Lon range         : {case_args.min_lon} to {case_args.max_lon}")
    print(f"Lat range         : {case_args.min_lat} to {case_args.max_lat}")
    print(f"Output directory  : {outdir}")
    print(f"ESA vegetation z0 : {case_args.esa_veg_mode}")
    print(f"GWA tree mode     : {case_args.gwa_tree_mode}")
    print(f"LiDAR CFD half extent (m): {case_args.lidar_cfd_half_extent_m}")
    print(f"Radius stats (m)  : {parse_radius_stats_m(case_args.radius_stats_m)}")
    sites_with_distance = add_lidar_distances_to_sites(SITES)
    print("Sites:")
    lidar_site = get_lidar_site(sites_with_distance)
    for s in sites_with_distance:
        msg = f"  {s.get('short', s.get('name'))}: lat={s['lat']:.6f}, lon={s['lon']:.6f}, kind={s.get('kind', '')}"
        if lidar_site is not None and not (s.get('short') == lidar_site.get('short') and s.get('station') == lidar_site.get('station')):
            msg += f", distance_from_lidar={float(s.get('distance_from_lidar_km', float('nan'))):.3f} km"
        print(msg)
    print("==========================================")

    write_case_metadata_summary(outdir)
    write_site_table(SITES, outdir)
    write_lidar_station_distances(SITES, outdir)
    run_dem_workflow(case_args, outdir)
    run_esa_workflow(case_args, outdir)
    run_gwa_workflow(case_args, outdir)

    print("Done.")
    print("Important: ESA/GWA z0 outputs are lookup-derived estimates. Do not describe them as direct ESA/GWA metre measurements.")


def main() -> None:
    args = parse_args()
    if args.case == "both":
        base_outdir = args.outdir
        for case_key in ["yushe", "mile"]:
            run_one_case(args, case_key, base_outdir=base_outdir)
    else:
        run_one_case(args, args.case)


if __name__ == "__main__":
    main()
