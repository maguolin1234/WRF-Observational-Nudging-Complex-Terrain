# -*- coding: utf-8 -*-
"""Centralized configuration for the nudging (obs_fdda) input pipeline.

You should only need to edit THIS FILE to change:
- station name / lat / lon / altitude
- input CSV file names
- timezone assumptions
- unit conversions (temperature, pressure, height)
- output folders
- OBS_DOMAIN naming / target domains

Notes:
- WRF obs nudging expects files in OBS_DOMAIN*** format.
- The perl script RT_fdda_reformat_obsnud.pl converts LITTLE_R -> .obsnud.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


# -----------------------------
# 1) Station / site metadata
# -----------------------------
STATION_ID: str = "mile"
LAT: float = 23.86986 
LON: float = 103.2308056 

# Terrain elevation (m, MSL) for the station (used in LITTLE_R header)
STATION_ALT_M: float = 1658.363


# -----------------------------
# 2) Input CSVs and column names
# -----------------------------
# The three CSVs represent the same time axis but different vertical layers/records
INPUT_CSVS: List[str] = [
    "inputToyData_s.csv",
    "inputToyData.csv",
    "inputToyData_e.csv",
]

# Expected columns in each CSV
COL_T = "temperature"         # degC
COL_RH = "humidity"           # % or 0-100 (passed through)
COL_WDIR = "wind_direction"   # degrees (passed through)
COL_WSPD = "wind_speed"       # m/s (passed through)
COL_U = "wind_u"              # m/s
COL_V = "wind_v"              # m/s
COL_Z = "height"              # m AGL in your CSV (will be converted to MSL)
COL_P = "pressure"            # hPa in your CSV (will be converted to Pa)


# -----------------------------
# 3) Timezone assumptions
# -----------------------------
# Your CSV datetime is interpreted as this timezone, then converted to OUT_TZ.
IN_TZ = "Asia/Shanghai"
OUT_TZ = "GMT"  # WRF nudging uses UTC


# -----------------------------
# 4) Unit conversions
# -----------------------------
# Temperature: degC -> K (if enabled)
CONVERT_TEMP_TO_K = True
TEMP_OFFSET_K = 273.15

# Pressure: hPa -> Pa
PRESSURE_MULTIPLIER = 100.0

# Height: your CSV COL_Z is assumed to be AGL (m). We convert to MSL by:
#   z_msl = z_agl + STATION_ALT_M
# If your CSV COL_Z is already MSL, set HEIGHT_IS_AGL = False.
HEIGHT_IS_AGL = True


# -----------------------------
# 5) Paths / outputs
# -----------------------------
OUTPUT_STEP1_DIR = Path("OUTPUT_STEP1")
OUTPUT_STEP2_DIR = Path("OUTPUT_STEP2")
OUTPUT_STEP3_DIR = Path("OUTPUT_STEP3")

# Step1 output file prefix (files will be like: OUTPUT_STEP1/obs:YYYY-mm-dd_HH:MM)
STEP1_OBS_PREFIX = str(OUTPUT_STEP1_DIR / "obs")

# Perl converter script (can be absolute path too)
PERL_SCRIPT = Path("RT_fdda_reformat_obsnud.pl")


# -----------------------------
# 6) OBS_DOMAIN generation
# -----------------------------
# Domains you want to prepare OBS_DOMAIN files for.
DOMAINS = [101, 201, 301, 401]
OBS_DOMAIN_PREFIX = "OBS_DOMAIN"  # Output name: OBS_DOMAIN101, OBS_DOMAIN201, ...


def ensure_dirs() -> None:
    """Create output folders if not present."""
    OUTPUT_STEP1_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_STEP2_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_STEP3_DIR.mkdir(parents=True, exist_ok=True)
