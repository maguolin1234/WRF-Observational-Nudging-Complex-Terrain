# -*- coding: utf-8 -*-
"""
Paper 1 - Section 3.1
Temporal response to observational nudging at the LiDAR sites

Revised Python post-processing for the four-case SCI analysis.
Version 12: absolute UTC+8 correction using the user-supplied DA namelists.

Data-reading revision: tu04(1).zip is the MATLAB baseline; the user-confirmed case directories, latest pasted Yushe WRF-DA MATLAB, and the supplied DA namelists define the absolute UTC/UTC+8 mapping.

Main-paper outputs
------------------
Fig. 4  Full-period temporal response at ~100 m (WS and WD; OBS + four cases).
Fig. 5  Full-period all-height error metrics + correlation coefficients.
Fig. 6B Hourly error boxplots across all LiDAR heights (WS RMSE and WD circular RMSE).
Fig. 6  Selected 1 h wind-speed response at the ORIGINAL/native temporal resolution.
Fig. 7  Raw-resolution DA response/adjustment timescale diagnostic (T_onset, T50, T90).\nFig. 9  Additional temporal-weighting / forcing-response lag mechanism diagnostic.

Statistical outputs
-------------------
- Height-resolved full-period metrics for every LiDAR height and every case.
- Equal-weight all-height summaries (mean, SD, min, max; Fisher-z mean for correlations).
- Pooled all-height x time metrics as an additional diagnostic.
- Paired DA improvements for WRF -> WRF-DA and SRTM-WRF -> SRTM-WRF-DA.
- Empirical adjustment times from sustained rolling-RMSE reduction.
- Site 2 objective 1 h candidate ranking and selected good-performance period.
- Exact common-support data used by each main figure.

Important scientific choices
----------------------------
1) Site-visible labels use only "Site 1" and "Site 2".
2) The calendar evaluation bounds are Site 1: 2022-12-21 to 2022-12-23 LT (UTC+8), and Site 2:
   2023-09-17 to 2023-09-18 LT (UTC+8). Actual case lengths come ONLY from the current MATLAB
   row windows; shorter cases are NOT padded to fill the nominal calendar window.
3) Quantitative metrics use the exact timestamp intersection of OBS + ALL FOUR cases. No nearest-time
   matching is allowed. Full-period time-series plotting preserves each source's real support; quantitative metrics use only the exact common support.
4) WRF U/V profiles are vertically interpolated to the exact LiDAR measurement heights using
   z_agl = zz - hgt, following the user's existing MATLAB workflow. U and V are interpolated
   first; WS/WD are then derived. Wind direction itself is never linearly interpolated.
5) Site 2 raw observations are reduced to 10 min with the same MATLAB ii:ii+600 blocks; WD uses the arithmetic mean exactly as in the supplied MATLAB. Because the raw 1-Hz Excel clock contains paired ±1-s duplicate/skip-label jitter, each aggregated block is assigned its nominal 10-min analysis time (00:00, 00:10, ..., 23:40) before exact OBS/model timestamp matching. The raw clock is not used to shift the aggregated values.
6) Wind-direction errors use shortest angular differences in [-180, 180) degrees.
7) The empirical adjustment time is an outcome diagnostic, NOT obs_twindo and NOT 1/Gq.
   It is referenced to the first LiDAR observation in the nudging/evaluation period.
8) Site 1 short-period example is fixed at 2022-12-22 10:00-11:00 LT, as already used in
   the earlier manuscript as a comparatively well-performing hour. Site 2 selects one 1 h period
   objectively after adjustment, requiring appreciable observed WS variability and preferring
   simultaneous improvement in both DA/no-DA pairs.
9) Site 1 SRTM-WRF currently uses the user-requested 9/3/1/0.33 km no-DA case. Therefore
   SRTM-WRF -> SRTM-WRF-DA at Site 1 is flagged as NOT a clean DA-only contrast unless the
   refined configurations are later verified to match.
10) Section-2 consistency: both DA cases use temporal half window tau = 0.111 h; the LiDAR input interval is 10 min.
11) Figures are saved as 1800-dpi PNG and true vector PDF/SVG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# =============================================================================
# 0. USER SETTINGS
# =============================================================================

# Save next to this script, matching the user's current tu4 workflow.
OUTPUT_DIR = Path(__file__).resolve().parent / "03_03_vertical_profiles"
SAVE_PNG = True
SAVE_PDF = True
SAVE_SVG = True
PNG_DPI = 1800

# Method settings kept consistent with Section 2.
# The comparison cadence is the native 10 min LiDAR/assimilation cadence used in the
# existing MATLAB workflow. Fig. 4 and the selected 1 h time series use these 10 min
# values directly: there is NO additional hourly averaging/smoothing for those plots.
# The 1 h rolling operation is used ONLY for the adjustment-time diagnostic.
# obs_twindo is the temporal HALF window and is a different quantity.
COMPARISON_CADENCE_MIN = 10.0

# Absolute-time rule confirmed from the DA namelists:
# - OBS is already local time (UTC+8) and is NOT shifted in Python.
# - The "-1 h" in the latest Yushe WRF-DA MATLAB is retained only as a documented
#   relative plotting convention: the DA run starts at 2022-12-20 17:00 UTC =
#   2022-12-21 01:00 UTC+8, so MATLAB subtracts 1 when it wants 01:00 LT to appear as 0 h.
YUSHE_OBS_TIME_SHIFT_H = 0.0
YUSHE_MATLAB_RELATIVE_PLOT_SHIFT_H = -1.0
TEMPORAL_HALF_WINDOW_H = {
    "WRF-DA": 0.111,
    "SRTM-WRF-DA": 0.111,
}

# Fig. 9 mechanism diagnostic:
# tau is the prescribed WRF observation-nudging TEMPORAL HALF WINDOW,
# not an exponential relaxation constant.
FIG9_DA_SCHEMES = {
    "WRF-DA 10 min": {
        "obs_interval_min": 10.0,
        "tau_h": 0.111,   # 6.66 min
        "da_prefix": "WRF-DA-10min",
    },
    "WRF-DA 1 h": {
        "obs_interval_min": 60.0,
        "tau_h": 0.666,   # 39.96 min
        "da_prefix": "WRF-DA-1h",
    },
}
FIG9_GRID_SECONDS = 30
FIG9_EXAMPLE_START = pd.Timestamp("2022-12-22 09:00:00")
FIG9_EXAMPLE_END = pd.Timestamp("2022-12-22 11:00:00")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 13.0,
    "axes.labelsize": 14.5,
    "axes.titlesize": 15.0,
    "xtick.labelsize": 12.5,
    "ytick.labelsize": 12.5,
    "legend.fontsize": 11.5,
    "figure.titlesize": 15.5,
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# ALL LiDAR heights from the observation files / Section 2.
SITE_HEIGHTS = {
    "Site 1": [40, 44, 47, 58, 61, 73, 91, 101, 113, 121, 135, 143],
    "Site 2": [40, 60, 80, 90, 100, 110, 120, 140, 160, 180, 200, 210],
}

MAIN_FIGURE_HEIGHT = {"Site 1": 101, "Site 2": 100}
REPRESENTATIVE_HEIGHT = MAIN_FIGURE_HEIGHT.copy()

SIMULATION_PERIOD_UTC = {
    # Broad bookkeeping bounds only; exact post-processing support is defined by MATLAB row windows.
    "Site 1": (pd.Timestamp("2022-12-20 00:00:00"), pd.Timestamp("2022-12-23 00:00:00")),
    "Site 2": (pd.Timestamp("2023-09-16 00:00:00"), pd.Timestamp("2023-09-19 00:00:00")),
}

# DA namelist start times supplied by the user. These are authoritative for the
# absolute clock interpretation; they are NOT extra shifts applied to the data values.
DA_NAMELIST_START_UTC = {
    "Site 1": pd.Timestamp("2022-12-20 17:00:00"),
    "Site 2": pd.Timestamp("2023-09-16 16:00:00"),
}
DA_NAMELIST_START_LOCAL_UTC8 = {
    site: t + pd.Timedelta(hours=8) for site, t in DA_NAMELIST_START_UTC.items()
}
MODEL_SPINUP_H = 16

# End times are exclusive.
EVALUATION_WINDOWS = {
    "Site 1": (pd.Timestamp("2022-12-21 00:00:00"), pd.Timestamp("2022-12-23 00:00:00")),
    "Site 2": (pd.Timestamp("2023-09-17 00:00:00"), pd.Timestamp("2023-09-18 00:00:00")),
}

# Reference time for the empirical response diagnostic. For Site 1 the DA namelists
# start at 17:00 UTC = 01:00 UTC+8, not at local midnight. Site 2 starts at 00:00 UTC+8.
FIRST_ASSIMILATED_OBS_LOCAL = {
    "Site 1": DA_NAMELIST_START_LOCAL_UTC8["Site 1"],
    "Site 2": DA_NAMELIST_START_LOCAL_UTC8["Site 2"],
}

ADJUSTMENT_ROLLING_WINDOW = "1h"
ADJUSTMENT_SUSTAINED_H = 1.0
ADJUSTMENT_THRESHOLDS_PCT = (0.0, 10.0, 20.0)
MAIN_ADJUSTMENT_THRESHOLD_PCT = 10.0

# Representative 1-h windows used in the selected native-resolution figure.
SITE1_SHORT_WINDOW = (
    pd.Timestamp("2022-12-22 10:00:00"),
    pd.Timestamp("2022-12-22 11:00:00"),
)
SITE2_SHORT_WINDOW = (
    pd.Timestamp("2023-09-17 02:00:00"),
    pd.Timestamp("2023-09-17 03:00:00"),
)

# Additional Site-2 native-resolution comparison windows requested by the user.
# These do NOT affect any full-period statistics, metrics, audits, or the selected
# period used elsewhere in the script.  They only generate two extra standalone
# Site-2 figures at 100 m for direct visual comparison.
SITE2_STANDALONE_WINDOWS = [
    ("0200_0300", pd.Timestamp("2023-09-17 02:00:00"), pd.Timestamp("2023-09-17 03:00:00")),
    ("0400_0500", pd.Timestamp("2023-09-17 04:00:00"), pd.Timestamp("2023-09-17 05:00:00")),
]

# Section 3.3 selected-hour vertical-profile comparison requested by the user.
# These windows are independent of the representative-hour selection used in Fig. 7.
SELECTED_PROFILE_WINDOWS = {
    "Site 1": (pd.Timestamp("2022-12-22 10:00:00"), pd.Timestamp("2022-12-22 11:00:00")),
    "Site 2": (pd.Timestamp("2023-09-17 04:00:00"), pd.Timestamp("2023-09-17 05:00:00")),
}

SHORT_WINDOW_DURATION = "1h"
DETAIL_VARIABILITY_QUANTILE = 0.50

CASE_ORDER = ["WRF", "WRF-DA", "SRTM-WRF", "SRTM-WRF-DA"]
CASE_STYLE = {
    # User request: all series are solid lines. Colors are deliberately high-contrast.
    "WRF": dict(color="#0072B2", linestyle="-", linewidth=1.75),
    "WRF-DA": dict(color="#E69F00", linestyle="-", linewidth=1.85),
    "SRTM-WRF": dict(color="#009E73", linestyle="-", linewidth=1.85),
    "SRTM-WRF-DA": dict(color="#CC79A7", linestyle="-", linewidth=2.05),
}
OBS_STYLE = dict(color="#000000", linestyle="-", linewidth=2.35)

METRIC_COLORS = {
    "MAE": "#56B4E9",
    "RMSE": "#E69F00",
    "WS_r": "#0072B2",
    "WD_r": "#CC79A7",
}

def case_legend_handles():
    handles = [Line2D([0], [0], label="OBS", **OBS_STYLE)]
    for case in CASE_ORDER:
        handles.append(Line2D([0], [0], label=case, **CASE_STYLE[case]))
    return handles


# =============================================================================
# PATH RESOLUTION
# =============================================================================

PATH_RESOLUTION_LOG = []

def choose_existing_path(label: str, candidates: Sequence[Path]) -> Path:
    """Choose the first existing candidate on the user's Windows machine.

    Old MATLAB files use several historical drive letters. The current workstation has
    some of those folders moved between D:/H:/I:. We keep all known exact suffixes and
    resolve the drive automatically rather than silently dropping a case.
    """
    cands = [Path(x) for x in candidates]
    chosen = next((x for x in cands if x.exists()), cands[0])
    PATH_RESOLUTION_LOG.append({
        "label": label,
        "selected_path": str(chosen),
        "selected_exists": bool(chosen.exists()),
        "all_candidates": " | ".join(map(str, cands)),
    })
    return chosen

def dash_variants(path_text: str) -> List[Path]:
    vals = [path_text]
    for a, b in [("——", "――"), ("――", "——")]:
        if a in path_text:
            vals.append(path_text.replace(a, b))
    # keep order, remove duplicates
    out = []
    seen = set()
    for x in vals:
        if x not in seen:
            seen.add(x); out.append(Path(x))
    return out

# =============================================================================
# 1. DATA PATHS - PRESERVED FROM THE USER'S MATLAB WORKFLOW
# =============================================================================

MILE_CASE_DIRS: Dict[str, Path] = {
    # Exact model directories confirmed by the user; no silent cross-drive fallback.
    # Drive rule: paths rooted at \tian use I:, while observation paths rooted at H:\2022.3 remain on H:.
    "WRF": choose_existing_path("Site 2 WRF", [
        Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_USGS_1km_without_nudging\last1"),
    ]),
    "WRF-DA": choose_existing_path("Site 2 WRF-DA", [
        Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_USGS_1km_with_nudging\last1"),
    ]),
    "SRTM-WRF": choose_existing_path("Site 2 SRTM-WRF", [
        Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_SRTM_200m_without_nudging_test1\last1"),
    ]),
    "SRTM-WRF-DA": choose_existing_path("Site 2 SRTM-WRF-DA", [
        Path(r"I:\tian\shujuchuli\GW\nudging\mile\meso\mile2_SRTM_200m_with_nudging\last1"),
    ]),
}

MILE_OBS_XLSX = choose_existing_path(
    "Site 2 observations",
    dash_variants(r"H:\2022.3\TIAN\xinguihua\复杂地形非定常——金风\复杂地形下非定常仿真技术预研(1)\复杂山地项目-云南弥勒\data\last\弥勒20230917.xlsx")
    + dash_variants(r"I:\2022.3\TIAN\xinguihua\复杂地形非定常——金风\复杂地形下非定常仿真技术预研(1)\复杂山地项目-云南弥勒\data\last\弥勒20230917.xlsx")
    + dash_variants(r"D:\2022.3\TIAN\xinguihua\复杂地形非定常——金风\复杂地形下非定常仿真技术预研(1)\复杂山地项目-云南弥勒\data\last\弥勒20230917.xlsx")
)
MILE_OBS_SHEET = "弥勒20230917"

YUSHE_CASE_DIRS: Dict[str, Path] = {
    # Exact model directories confirmed by the user; no silent cross-drive fallback.
    # Drive rule: paths rooted at \tian use I:, while observation paths rooted at H:\2022.3 remain on H:.
    "WRF": choose_existing_path("Site 1 WRF", [
        Path(r"I:\tian\shujuchuli\GW\yushe\yueshe_withno_nuding\last"),
    ]),
    "WRF-DA": choose_existing_path("Site 1 WRF-DA (both days)", [
        Path(r"I:\tian\shujuchuli\GW\yushe\yushe_nudging\data\last_upper_air_10min_muti_layers"),
    ]),
    "SRTM-WRF": choose_existing_path("Site 1 SRTM-WRF", [
        Path(r"I:\tian\shujuchuli\GW\yushe\yushe_oldmap\9_3_1_0.33\new"),
    ]),
    "SRTM-WRF-DA": choose_existing_path("Site 1 SRTM-WRF-DA", [
        Path(r"I:\tian\shujuchuli\GW\yushe\yushe_nudging\data_new\last"),
    ]),
}

# Additional Site-1 baseline-grid 1 h-DA experiment used ONLY for the
# raw-resolution response-timescale analysis.  The user's MATLAB explicitly uses
# last_upper_air for 2022-12-21 and last_upper_air_1h for 2022-12-22.
YUSHE_WRF_DA_1H_DAY1_DIR = choose_existing_path("Site 1 WRF-DA 1h day1", [
    Path(r"I:\tian\shujuchuli\GW\yushe\yushe_nudging\data\last_upper_air"),
])
YUSHE_WRF_DA_1H_DAY2_DIR = choose_existing_path("Site 1 WRF-DA 1h day2", [
    Path(r"I:\tian\shujuchuli\GW\yushe\yushe_nudging\data\last_upper_air_1h"),
])

# WRF-DA uses one confirmed directory for both days; no day-specific override.

CASE_CONFIGURATION_NOTE = {
    ("Site 1", "WRF"): "baseline no-DA",
    ("Site 1", "WRF-DA"): "baseline-grid DA",
    ("Site 1", "SRTM-WRF"): "original Site-1 SRTM-WRF no-DA case from yushe_oldmap/9_3_1_0.33/new; retained as the original workflow comparison",
    ("Site 1", "SRTM-WRF-DA"): "refined DA case from original workflow",
    ("Site 2", "WRF"): "baseline no-DA",
    ("Site 2", "WRF-DA"): "baseline-grid DA",
    ("Site 2", "SRTM-WRF"): "matched 200 m refined no-DA",
    ("Site 2", "SRTM-WRF-DA"): "matched 200 m refined DA",
}

YUSHE_OBS_XLSX = {
    pd.Timestamp("2022-12-21"): choose_existing_path(
        "Site 1 observations 2022-12-21",
        dash_variants(r"H:\2022.3\TIAN\xinguihua\复杂地形非定常——金风\复杂地形下非定常仿真技术预研(1)\复杂山地项目-山西榆社\data\last\山西榆社20221221.xlsx")
        + dash_variants(r"D:\2022.3\TIAN\xinguihua\复杂地形非定常——金风\复杂地形下非定常仿真技术预研(1)\复杂山地项目-山西榆社\data\last\山西榆社20221221.xlsx")
        + dash_variants(r"I:\2022.3\TIAN\xinguihua\复杂地形非定常——金风\复杂地形下非定常仿真技术预研(1)\复杂山地项目-山西榆社\data\last\山西榆社20221221.xlsx")
    ),
    pd.Timestamp("2022-12-22"): choose_existing_path(
        "Site 1 observations 2022-12-22",
        dash_variants(r"H:\2022.3\TIAN\xinguihua\复杂地形非定常——金风\复杂地形下非定常仿真技术预研(1)\复杂山地项目-山西榆社\data\last\山西榆社20221222.xlsx")
        + dash_variants(r"D:\2022.3\TIAN\xinguihua\复杂地形非定常——金风\复杂地形下非定常仿真技术预研(1)\复杂山地项目-山西榆社\data\last\山西榆社20221222.xlsx")
        + dash_variants(r"I:\2022.3\TIAN\xinguihua\复杂地形非定常——金风\复杂地形下非定常仿真技术预研(1)\复杂山地项目-山西榆社\data\last\山西榆社20221222.xlsx")
    ),
}
YUSHE_OBS_SHEETS = {
    pd.Timestamp("2022-12-21"): "山西榆社20221221",
    pd.Timestamp("2022-12-22"): "山西榆社20221222",
}


# =============================================================================
# 2. OBSERVATION EXCEL COLUMN MAPS - ALL HEIGHTS
# =============================================================================

YUSHE_OBS_COLUMNS = {
    40:  {"ws": "H",  "std": "I",  "wd": "L"},
    44:  {"ws": "R",  "std": "S",  "wd": "V"},
    47:  {"ws": "AB", "std": "AC", "wd": "AF"},
    58:  {"ws": "AL", "std": "AM", "wd": "AP"},
    61:  {"ws": "AV", "std": "AW", "wd": "AZ"},
    73:  {"ws": "BF", "std": "BG", "wd": "BJ"},
    91:  {"ws": "BP", "std": "BQ", "wd": "BT"},
    101: {"ws": "BZ", "std": "CA", "wd": "CD"},
    113: {"ws": "CJ", "std": "CK", "wd": "CN"},
    121: {"ws": "CT", "std": "CU", "wd": "CX"},
    135: {"ws": "DD", "std": "DE", "wd": "DH"},
    143: {"ws": "DN", "std": "DO", "wd": "DR"},
}
YUSHE_TIME_COLUMNS = {"hour": "DZ", "minute": "EA", "second": "EB"}

MILE_OBS_COLUMNS = {
    40:  {"ws": "Q",  "wd": "R"},
    60:  {"ws": "Y",  "wd": "Z"},
    80:  {"ws": "AG", "wd": "AH"},
    90:  {"ws": "AO", "wd": "AP"},
    100: {"ws": "AW", "wd": "AX"},
    110: {"ws": "BE", "wd": "BF"},
    120: {"ws": "BM", "wd": "BN"},
    140: {"ws": "BU", "wd": "BV"},
    160: {"ws": "CC", "wd": "CD"},
    180: {"ws": "CK", "wd": "CL"},
    200: {"ws": "CS", "wd": "CT"},
    210: {"ws": "DA", "wd": "DB"},
}
MILE_TIME_COLUMNS = {"hour": "DI", "minute": "DJ", "second": "DK"}


# =============================================================================
# 3. RAW WRF SEGMENT MAPPING FROM THE ORIGINAL MATLAB TIME LOGIC
# =============================================================================

@dataclass
class Segment:
    """One MATLAB-defined raw-data segment.

    IMPORTANT:
    - row_start_1based / row_end_1based reproduce MATLAB's time_start:time_end
      selection exactly (inclusive, 1-based).
    - WRF raw time is treated as UTC-based model time. matlab_time_shift_h and
      matlab_time_add_h reproduce the MATLAB expression used to obtain local-hour
      coordinates; those local hours are then anchored to local_day (UTC+8).
    - block_step_rows is the MATLAB ii increment for one nominal 10-min product.
      MATLAB averages ii:ii+block_step_rows (inclusive), so neighboring bins share
      the boundary sample. This script deliberately reproduces that behavior.
    """
    row_start_1based: int
    row_end_1based: int
    local_day: pd.Timestamp
    matlab_time_shift_h: float
    matlab_time_add_h: float
    block_step_rows: int
    source_matlab: str
    base_dir_override: Optional[Path] = None


@dataclass
class CaseConfig:
    site: str
    case: str
    base_dir: Path
    segments: List[Segment] = field(default_factory=list)


# Exact row windows from the CURRENT MATLAB files in tu04(1).zip.
# Do NOT replace these with generic 24 h hour-range filtering.
MILE_SEGMENTS = {
    "WRF": [
        Segment(
            row_start_1based=(24-8)*1620*2,
            row_end_1based=(48-8)*1620*2,
            local_day=pd.Timestamp("2023-09-17"),
            matlab_time_shift_h=(24-8),
            matlab_time_add_h=0.0,
            block_step_rows=270*2,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20230917_new1-wrf.m",
        )
    ],
    "WRF-DA": [
        Segment(
            row_start_1based=(24-8-16)*1620*2 + 1,
            row_end_1based=(48-8-16)*1620*2 - 1,
            local_day=pd.Timestamp("2023-09-17"),
            matlab_time_shift_h=(24-8),
            matlab_time_add_h=0.0,
            block_step_rows=270*2,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20230917_new2-wrf-da.m",
        )
    ],
    "SRTM-WRF": [
        Segment(
            row_start_1based=(24-8)*22500,
            row_end_1based=(48-8)*22500,
            local_day=pd.Timestamp("2023-09-17"),
            matlab_time_shift_h=(24-8),
            matlab_time_add_h=0.0,
            block_step_rows=3750,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20230917_new3-wrf-srtm.m",
        )
    ],
    "SRTM-WRF-DA": [
        Segment(
            row_start_1based=(24-8-16)*22500 + 1,
            row_end_1based=(48-8-16)*22500 - 1,
            local_day=pd.Timestamp("2023-09-17"),
            matlab_time_shift_h=(24-8),
            matlab_time_add_h=0.0,
            block_step_rows=3750,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20230917_new4-wrf-srtm-da.m",
        )
    ],
}

YUSHE_SEGMENTS = {
    "WRF": [
        Segment(
            row_start_1based=(8-8)*1620 + 1,
            row_end_1based=(32-8)*1620 + 1,
            local_day=pd.Timestamp("2022-12-21"),
            matlab_time_shift_h=(8-8),
            matlab_time_add_h=0.0,
            block_step_rows=270,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20221221-3-wrf.m",
        ),
        Segment(
            row_start_1based=(32-8)*1620,
            row_end_1based=int((56-8-1.5)*1620),
            local_day=pd.Timestamp("2022-12-22"),
            matlab_time_shift_h=(32-8),
            matlab_time_add_h=0.0,
            block_step_rows=270,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20221222-4-wrf.m",
        ),
    ],
    "WRF-DA": [
        # Latest user-provided MATLAB, 2022-12-21:
        # time_start=(8-8)*1620+1; time_end=(32-8)*1620+1.
        # The DA namelist starts at 2022-12-20 17:00 UTC = 2022-12-21 01:00 UTC+8.
        # MATLAB used a relative 0-h axis by subtracting 1 h from OBS. Here OBS remains
        # absolute UTC+8, so the WRF-DA relative clock is placed at +1 h local time.
        Segment(
            row_start_1based=(8-8)*1620 + 1,
            row_end_1based=(32-8)*1620 + 1,
            local_day=pd.Timestamp("2022-12-21"),
            matlab_time_shift_h=(8-8),
            matlab_time_add_h=1.0,
            block_step_rows=270,
            source_matlab="USER_LATEST_20221221-wrf-da.m + DA_namelist_absolute_UTC8",
        ),
        # Latest user-provided MATLAB, 2022-12-22:
        # time_start=(32-8)*1620; time_end=(55-8-1.5)*1620.
        # This yields 129 nominal 10-min bins = 21.5 h, so DO NOT pad to 22.5/24 h.
        # Add +1 h for the same absolute UTC+8 clock origin confirmed by the DA namelist.
        Segment(
            row_start_1based=(32-8)*1620,
            row_end_1based=int((55-8-1.5)*1620),
            local_day=pd.Timestamp("2022-12-22"),
            matlab_time_shift_h=(32-8),
            matlab_time_add_h=1.0,
            block_step_rows=270,
            source_matlab="USER_LATEST_20221222-wrf-da.m + DA_namelist_absolute_UTC8",
        ),
    ],
    "SRTM-WRF": [
        Segment(
            row_start_1based=(8-8)*1620*2 + 1,
            row_end_1based=(32-8)*1620*2 + 1,
            local_day=pd.Timestamp("2022-12-21"),
            matlab_time_shift_h=(8-8),
            matlab_time_add_h=0.0,
            block_step_rows=540,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20221221-wrf-srtm.m",
        ),
        Segment(
            row_start_1based=(32-8)*1620*2,
            row_end_1based=(56-8-1)*1620*2,
            local_day=pd.Timestamp("2022-12-22"),
            matlab_time_shift_h=(32-8),
            matlab_time_add_h=0.0,
            block_step_rows=540,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20221222-wrf-srtm.m",
        ),
    ],
    "SRTM-WRF-DA": [
        Segment(
            row_start_1based=(8-8)*7500 + 1,
            row_end_1based=(32-8)*7500 + 1,
            local_day=pd.Timestamp("2022-12-21"),
            matlab_time_shift_h=(8-8),
            matlab_time_add_h=1.0,
            block_step_rows=1250,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20221221_new1-wrf-srtm-da.m",
        ),
        Segment(
            row_start_1based=(24+7-8)*7500,
            row_end_1based=int((24-1.5+7+24-8)*7500),
            local_day=pd.Timestamp("2022-12-22"),
            matlab_time_shift_h=(7-8+24),
            matlab_time_add_h=0.0,
            block_step_rows=1250,
            source_matlab="data_load_v0_org_windshear_timeseries_10min_20221222_new2-wrf-srtm-da.m",
        ),
    ],
}
# Raw 1 h-DA experiment for Site 1, taken directly from the MATLAB pasted by the
# user.  IMPORTANT: unlike the 10-min DA workflow, these two MATLAB scripts use
# time = data_time - shift with NO extra +1 h.  We therefore reproduce the 1-h
# DA MATLAB clock exactly here rather than inheriting the 10-min DA clock rule.
YUSHE_WRF_DA_1H_SEGMENTS = [
    Segment(
        row_start_1based=(8-8)*1620 + 1,
        row_end_1based=(32-8)*1620 + 1,
        local_day=pd.Timestamp("2022-12-21"),
        matlab_time_shift_h=(8-8),
        matlab_time_add_h=0.0,
        block_step_rows=270,
        source_matlab="USER_1H_DA_20221221_last_upper_air.m",
        base_dir_override=YUSHE_WRF_DA_1H_DAY1_DIR,
    ),
    Segment(
        row_start_1based=(32-8)*1620,
        row_end_1based=int((56-8-1.5)*1620),
        local_day=pd.Timestamp("2022-12-22"),
        matlab_time_shift_h=(32-8),
        matlab_time_add_h=0.0,
        block_step_rows=270,
        source_matlab="USER_1H_DA_20221222_last_upper_air_1h.m",
        base_dir_override=YUSHE_WRF_DA_1H_DAY2_DIR,
    ),
]

# =============================================================================
# 4. BASIC UTILITIES
# =============================================================================

def excel_col_to_zero_based(col: str) -> int:
    n = 0
    for c in col.upper().strip():
        if not ("A" <= c <= "Z"):
            raise ValueError(f"Invalid Excel column: {col}")
        n = n * 26 + (ord(c) - ord("A") + 1)
    return n - 1


def read_excel_columns(path: Path, sheet_name: str, columns: Sequence[str], start_row: int, end_row: int) -> pd.DataFrame:
    pairs = sorted((excel_col_to_zero_based(c), c) for c in set(columns))
    usecols = [p[0] for p in pairs]
    nrows = end_row - start_row + 1
    df = pd.read_excel(
        path,
        sheet_name=sheet_name,
        header=None,
        skiprows=start_row - 1,
        nrows=nrows,
        usecols=usecols,
        engine="openpyxl",
    )
    df.columns = [p[1] for p in pairs]
    return df


def clean_numeric(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").astype(float)
    return s.replace([-99999, -9999, -999, 999, 9999, 99999], np.nan)


def clean_ws(s: pd.Series) -> pd.Series:
    s = clean_numeric(s)
    s[(s < 0) | (s > 100)] = np.nan
    return s


def clean_wd(s: pd.Series) -> pd.Series:
    s = clean_numeric(s)
    s[np.abs(s) > 1e4] = np.nan
    return np.mod(s, 360.0)


def circular_mean_deg(values: Iterable[float]) -> float:
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    rad = np.deg2rad(x)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)


def angular_difference_deg(sim: np.ndarray, obs: np.ndarray) -> np.ndarray:
    return (np.asarray(sim, dtype=float) - np.asarray(obs, dtype=float) + 180.0) % 360.0 - 180.0


def wd_plot_shift_deg(values: np.ndarray, center: str = "N") -> np.ndarray:
    """Plot-only direction transform.

    Parameters
    ----------
    center : {"N", "S"}
        Which cardinal direction should appear in the middle of the y-axis.
        ``center="N"`` reproduces the earlier MATLAB-style +180° shift with
        south at the top/bottom edges. ``center="S"`` keeps the physical angle
        unchanged so that south is centered at 180°.
    """
    x = np.asarray(values, dtype=float)
    center = str(center).upper()
    if center == "N":
        return np.mod(x + 180.0, 360.0)
    if center == "S":
        return np.mod(x, 360.0)
    raise ValueError(f"Unsupported wind-direction display center: {center}")


def setup_shifted_wd_axis(ax: plt.Axes, center: str = "N") -> None:
    ax.set_ylim(0, 360)
    ticks = np.arange(0, 361, 45)
    center = str(center).upper()
    if center == "N":
        labels = ["S", "SW", "W", "NW", "N", "NE", "E", "SE", "S"]
    elif center == "S":
        labels = ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "N"]
    else:
        raise ValueError(f"Unsupported wind-direction display center: {center}")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylabel("Wind direction")


def _plot_obs_line_and_band(
    ax: plt.Axes,
    time_index: pd.DatetimeIndex,
    mean_values: pd.Series,
    std_values: Optional[pd.Series] = None,
    *,
    transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    label: str = "OBS",
    band_alpha: float = 0.18,
) -> None:
    """Plot OBS mean line and, when available, ±1 std shaded uncertainty band."""
    y = np.asarray(mean_values.to_numpy(dtype=float), dtype=float)
    x = pd.DatetimeIndex(time_index)

    if std_values is not None:
        std = np.asarray(std_values.reindex(mean_values.index).to_numpy(dtype=float), dtype=float)
        lower = y - std
        upper = y + std
        if transform is not None:
            y_plot = np.asarray(transform(y), dtype=float)
            lower_plot = np.asarray(transform(lower), dtype=float)
            upper_plot = np.asarray(transform(upper), dtype=float)
            for arr in (lower_plot, upper_plot):
                delta = arr - y_plot
                arr[delta > 180.0] -= 360.0
                arr[delta < -180.0] += 360.0
        else:
            y_plot = y
            lower_plot = lower
            upper_plot = upper
        ok = np.isfinite(y_plot) & np.isfinite(lower_plot) & np.isfinite(upper_plot)
        if np.any(ok):
            ax.fill_between(
                x, lower_plot, upper_plot,
                where=ok,
                color=OBS_STYLE["color"], alpha=band_alpha,
                linewidth=0.0, zorder=1,
            )
    else:
        y_plot = np.asarray(transform(y), dtype=float) if transform is not None else y

    ax.plot(x, y_plot, label=label, zorder=8, **OBS_STYLE)


def circular_corr_deg(a_deg: np.ndarray, b_deg: np.ndarray) -> float:
    a = np.deg2rad(np.asarray(a_deg, dtype=float))
    b = np.deg2rad(np.asarray(b_deg, dtype=float))
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    a = a[mask]
    b = b[mask]
    a0 = np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a)))
    b0 = np.arctan2(np.mean(np.sin(b)), np.mean(np.cos(b)))
    sa = np.sin(a - a0)
    sb = np.sin(b - b0)
    den = math.sqrt(float(np.sum(sa**2) * np.sum(sb**2)))
    return np.nan if den == 0 else float(np.sum(sa * sb) / den)


def clip_to_evaluation_window(df: pd.DataFrame, site: str) -> pd.DataFrame:
    start, end = EVALUATION_WINDOWS[site]
    return df[(df.index >= start) & (df.index < end)].copy()


def resolve_wrf_file(base_dir: Path, component: str) -> Path:
    # The user's MATLAB uses t0001.d04.* for the Site-1 1-h DA files.
    # Prefer that exact name, while retaining t001 as a compatibility fallback.
    candidates = [
        base_dir / f"t0001.d04.{component}",
        base_dir / f"t001.d04.{component}",
    ]
    for p in candidates:
        if p.exists():
            return p
    # Return the MATLAB-exact candidate so any warning reports the path the user expects.
    return candidates[0]


def _infer_cadence_minutes(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return np.nan
    return float(np.nanmedian(np.diff(index.view("i8"))) / 60e9)


# =============================================================================
# 5. OBSERVATION READERS
# =============================================================================

def read_yushe_observations() -> pd.DataFrame:
    """Read exact Yushe OBS rows 2:144 on their REAL local UTC+8 clock.

    OBS is local UTC+8 and is not shifted. The latest pasted WRF-DA MATLAB used
    HH+MM/60+SS/3600-1 only to express the 01:00 LT DA start as relative hour 0.
    For absolute-date plots and exact timestamp matching we therefore use the raw
    Excel HH/MM/SS clock directly. Hour labels in [24, 25) are allowed because the
    MATLAB daily files may use 24.xx to denote the early minutes of the next date.
    """
    frames: List[pd.DataFrame] = []
    needed_cols = list(YUSHE_TIME_COLUMNS.values())
    for d in YUSHE_OBS_COLUMNS.values():
        needed_cols.extend([d["ws"], d["std"], d["wd"]])

    for day, path in YUSHE_OBS_XLSX.items():
        sheet = YUSHE_OBS_SHEETS[day]
        # MATLAB uses H2:H144, ..., DZ2:EB144: exactly 143 records/day.
        df = read_excel_columns(path, sheet, needed_cols, 2, 144)
        hh = clean_numeric(df[YUSHE_TIME_COLUMNS["hour"]])
        mm = clean_numeric(df[YUSHE_TIME_COLUMNS["minute"]])
        ss = clean_numeric(df[YUSHE_TIME_COLUMNS["second"]])

        raw_hour = hh + mm / 60.0 + ss / 3600.0
        # Preserve the actual local clock. Allow 24.xx as next-day clock notation.
        valid_clock = mm.between(0, 59) & ss.between(0, 59) & raw_hour.ge(0.0) & raw_hour.lt(25.0)
        local_hour = raw_hour.where(valid_clock)
        t = day + pd.to_timedelta(local_hour, unit="h")
        t = pd.DatetimeIndex(t, name="time").round("1s")

        out = pd.DataFrame(index=t)
        for h, cols in YUSHE_OBS_COLUMNS.items():
            out[f"OBS_WS_{h}"] = clean_ws(df[cols["ws"]]).to_numpy()
            out[f"OBS_WS_STD_{h}"] = clean_numeric(df[cols["std"]]).to_numpy()
            out[f"OBS_WD_{h}"] = clean_wd(df[cols["wd"]]).to_numpy()
        frames.append(out)

    obs = pd.concat(frames).sort_index()
    obs = obs[~obs.index.isna()]
    obs = obs[~obs.index.duplicated(keep="first")]
    return obs


def _matlab_obs_block_stats(values: pd.Series, step_rows: int, circular: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Reproduce MATLAB's ii:ii+step_rows (inclusive), ii=ii+step_rows grouping."""
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    n_bins = len(x) // int(step_rows)
    means = np.full(n_bins, np.nan, dtype=float)
    stds = np.full(n_bins, np.nan, dtype=float)
    for j in range(n_bins):
        i0 = j * int(step_rows)
        # MATLAB ii:ii+step_rows is inclusive => step_rows+1 samples.
        w = x[i0:i0 + int(step_rows) + 1]
        w = w[np.isfinite(w)]
        if w.size == 0:
            continue
        means[j] = circular_mean_deg(w) if circular else float(np.mean(w))
        stds[j] = float(np.std(w, ddof=0))
    return means, stds


def read_mile_observations() -> pd.DataFrame:
    """Read Site 2 OBS on the MATLAB row/block support and a nominal 10-min clock.

    MATLAB reads rows 13:86411 and then uses::

        mj = floor(mi/600)
        ii = 1
        mean(ii:ii+600)
        ii = ii + 600

    Hence 86,399 raw ~1-Hz records produce 143 ten-minute products.  The raw
    Excel HH/MM/SS labels are known to contain paired one-second duplicate/skip
    jitter even though the row sequence itself is continuous.  Using the raw
    block-start clock as the aggregated timestamp can therefore turn a nominal
    10-min block into e.g. 10:00:01, which is then incorrectly rejected by an
    exact inner join against the regular WRF 10-min clock.

    To preserve BOTH the MATLAB averaging and strict exact-time comparison:
      * values are still calculated from the original MATLAB ii:ii+600 blocks;
      * no OBS value is interpolated, resampled, padded, or shifted;
      * only the block label is assigned to the nominal 10-min analysis grid
        2023-09-17 00:00, 00:10, ..., 23:40 (143 points).

    This is the appropriate clock for comparison with the 143-point Site-2 DA
    products, which are likewise on the nominal 10-min grid.
    """
    needed_cols = list(MILE_TIME_COLUMNS.values())
    for d in MILE_OBS_COLUMNS.values():
        needed_cols.extend([d["ws"], d["wd"]])

    df = read_excel_columns(MILE_OBS_XLSX, MILE_OBS_SHEET, needed_cols, 13, 86411)

    # Read the original instrument clock ONLY for QC.  It is deliberately not
    # used as the final aggregated index because its ±1-s label jitter is not a
    # physical data gap and must not break exact OBS/WRF 10-min matching.
    hh = clean_numeric(df[MILE_TIME_COLUMNS["hour"]])
    mm = clean_numeric(df[MILE_TIME_COLUMNS["minute"]])
    ss = clean_numeric(df[MILE_TIME_COLUMNS["second"]])
    valid_clock = hh.between(0, 23) & mm.between(0, 59) & ss.between(0, 59)
    hh = hh.where(valid_clock)
    mm = mm.where(valid_clock)
    ss = ss.where(valid_clock)

    day = pd.Timestamp("2023-09-17")
    raw_time = (
        day
        + pd.to_timedelta(hh, unit="h")
        + pd.to_timedelta(mm, unit="m")
        + pd.to_timedelta(ss, unit="s")
    )

    step = 600
    n_bins = len(df) // step
    if n_bins != 143:
        warnings.warn(
            f"Site 2 OBS: MATLAB floor(N/600) gives {n_bins} bins; expected 143 "
            f"for rows 13:86411. Continuing with the actual MATLAB bin count."
        )

    starts = np.arange(n_bins, dtype=int) * step
    raw_block_start_time = pd.DatetimeIndex(raw_time.iloc[starts], name="raw_block_start_time")

    # IMPORTANT: nominal block clock, not the jittered raw HH/MM/SS label.
    time = pd.date_range(
        start=day,
        periods=n_bins,
        freq="10min",
        name="time",
    )

    # Audit the amount by which the instrument labels deviate from the nominal
    # analysis grid.  This does NOT alter the observations themselves.
    raw_delta_s = np.full(n_bins, np.nan, dtype=float)
    valid_raw = ~raw_block_start_time.isna()
    if np.any(valid_raw):
        raw_delta_s[valid_raw] = (
            raw_block_start_time[valid_raw].view("i8") - time[valid_raw].view("i8")
        ) / 1e9

    out = pd.DataFrame(index=time)
    for h, cols in MILE_OBS_COLUMNS.items():
        ws_raw = clean_ws(df[cols["ws"]])
        wd_raw = clean_wd(df[cols["wd"]])

        ws_mean, ws_std = _matlab_obs_block_stats(
            ws_raw, step_rows=step, circular=False
        )
        # STRICT MATLAB replication: supplied MATLAB uses arithmetic mean and
        # std(...,1) for WD on the same ii:ii+600 blocks.
        wd_mean, wd_std = _matlab_obs_block_stats(
            wd_raw, step_rows=step, circular=False
        )

        out[f"OBS_WS_{h}"] = ws_mean
        out[f"OBS_WS_STD_{h}"] = ws_std
        out[f"OBS_WD_{h}"] = wd_mean
        out[f"OBS_WD_STD_{h}"] = wd_std

    # Strong QC: the aggregated Site-2 index itself must be a unique regular
    # 10-min grid.  Do not silently continue if a future edit breaks this.
    expected = pd.date_range(day, periods=n_bins, freq="10min", name="time")
    if not out.index.equals(expected):
        raise RuntimeError("Site 2 OBS nominal 10-min index construction failed QC.")
    if out.index.has_duplicates:
        raise RuntimeError("Site 2 OBS nominal 10-min index contains duplicates.")

    # Store clock-QC information as lightweight attrs for the run manifest/log.
    finite_delta = raw_delta_s[np.isfinite(raw_delta_s)]
    out.attrs["site2_obs_raw_rows"] = int(len(df))
    out.attrs["site2_obs_10min_bins"] = int(n_bins)
    out.attrs["site2_obs_nominal_start"] = str(time.min()) if len(time) else ""
    out.attrs["site2_obs_nominal_end"] = str(time.max()) if len(time) else ""
    out.attrs["site2_obs_raw_clock_max_abs_offset_s"] = (
        float(np.max(np.abs(finite_delta))) if finite_delta.size else np.nan
    )
    out.attrs["site2_obs_raw_clock_nonzero_block_labels"] = (
        int(np.sum(np.abs(finite_delta) > 1e-9)) if finite_delta.size else 0
    )

    return out


def build_mile_obs_10min_timestamp_audit() -> pd.DataFrame:
    """Return a block-by-block Site-2 raw-clock vs nominal-clock audit table.

    This table is diagnostic only; it does not participate in the averaging.
    """
    cols = [
        MILE_TIME_COLUMNS["hour"],
        MILE_TIME_COLUMNS["minute"],
        MILE_TIME_COLUMNS["second"],
    ]
    df = read_excel_columns(MILE_OBS_XLSX, MILE_OBS_SHEET, cols, 13, 86411)
    hh = clean_numeric(df[MILE_TIME_COLUMNS["hour"]])
    mm = clean_numeric(df[MILE_TIME_COLUMNS["minute"]])
    ss = clean_numeric(df[MILE_TIME_COLUMNS["second"]])
    valid_clock = hh.between(0, 23) & mm.between(0, 59) & ss.between(0, 59)
    hh = hh.where(valid_clock)
    mm = mm.where(valid_clock)
    ss = ss.where(valid_clock)

    day = pd.Timestamp("2023-09-17")
    raw_time = (
        day
        + pd.to_timedelta(hh, unit="h")
        + pd.to_timedelta(mm, unit="m")
        + pd.to_timedelta(ss, unit="s")
    )

    step = 600
    n_bins = len(df) // step
    starts = np.arange(n_bins, dtype=int) * step
    raw_start = pd.DatetimeIndex(raw_time.iloc[starts])
    nominal = pd.date_range(day, periods=n_bins, freq="10min")

    delta = np.full(n_bins, np.nan, dtype=float)
    valid = ~raw_start.isna()
    if np.any(valid):
        delta[valid] = (raw_start[valid].view("i8") - nominal[valid].view("i8")) / 1e9

    return pd.DataFrame({
        "block_index_1based": np.arange(1, n_bins + 1, dtype=int),
        "raw_row_start_1based_within_13_86411": starts + 1,
        "raw_excel_block_start_time": raw_start,
        "nominal_10min_time_used_for_matching": nominal,
        "raw_minus_nominal_seconds": delta,
        "raw_clock_exactly_on_nominal_grid": np.isfinite(delta) & (np.abs(delta) < 1e-9),
    })

# =============================================================================
# 6. WRF PROFILE HEIGHTS AND VERTICAL INTERPOLATION
# =============================================================================

def _first_data_row_ncols(path: Path) -> int:
    row = np.loadtxt(path, dtype=float, max_rows=1, ndmin=2)
    if row.ndim != 2 or row.shape[1] < 2:
        raise ValueError(f"Unexpected WRF file format: {path}")
    return int(row.shape[1])


def read_agl_heights(base_dir: Path, n_var_levels: int) -> Tuple[np.ndarray, str]:
    """Read AGL heights following the existing MATLAB zz-hgt logic."""
    candidates = [
        (base_dir / "zz.txt", base_dir / "hgt.txt", "zz_minus_hgt"),
        (base_dir / "z_lidar_zz.txt", base_dir / "z_lidar_hgt.txt", "z_lidar_zz_minus_hgt"),
    ]
    for fz, fh, label in candidates:
        if not (fz.exists() and fh.exists()):
            continue
        zz = np.asarray(np.loadtxt(fz, dtype=float)).reshape(-1)
        hgt = np.asarray(np.loadtxt(fh, dtype=float)).reshape(-1)
        if hgt.size == 1:
            z = zz - float(hgt[0])
        elif hgt.size == zz.size:
            z = zz - hgt
        else:
            # The user's MATLAB files normally have scalar hgt; do not silently invent a mapping.
            continue
        if z.size == n_var_levels:
            return z.astype(float), label
        if z.size == n_var_levels + 1:
            return (0.5 * (z[:-1] + z[1:])).astype(float), label + "_to_mass"

    # Optional direct-height files sometimes used by the user's NCL/MATLAB workflow.
    for name in ("z_lidar_z.txt", "z_lidar_gmp.txt"):
        p = base_dir / name
        if p.exists():
            z = np.asarray(np.loadtxt(p, dtype=float)).reshape(-1)
            if z.size == n_var_levels:
                return z.astype(float), name + "_direct"
            if z.size == n_var_levels + 1:
                return (0.5 * (z[:-1] + z[1:])).astype(float), name + "_to_mass"

    raise FileNotFoundError(
        f"Cannot determine AGL model heights under {base_dir}; expected zz.txt + hgt.txt "
        f"(or equivalent) matching {n_var_levels} variable levels."
    )


def build_vertical_interpolation_plan(z_agl: np.ndarray, target_heights: Sequence[float]) -> Tuple[List[int], Dict[float, Tuple[int, int, float]]]:
    """
    Build linear interpolation/extrapolation weights using the original model-level indices.
    Only the unique bracketing columns required for all target heights need to be read from disk.
    """
    z = np.asarray(z_agl, dtype=float).reshape(-1)
    good = np.isfinite(z)
    original_indices = np.arange(z.size)[good]
    z = z[good]
    if z.size < 2:
        raise ValueError("At least two valid WRF height levels are required for interpolation.")

    order = np.argsort(z)
    z_sorted = z[order]
    idx_sorted = original_indices[order]

    # Remove duplicate heights while retaining the first corresponding original model level.
    z_unique, unique_pos = np.unique(z_sorted, return_index=True)
    idx_unique = idx_sorted[unique_pos]
    if z_unique.size < 2:
        raise ValueError("WRF AGL heights collapse to fewer than two unique levels.")

    plan: Dict[float, Tuple[int, int, float]] = {}
    needed: List[int] = []
    for ht in map(float, target_heights):
        if ht <= z_unique[0]:
            k0, k1 = 0, 1
        elif ht >= z_unique[-1]:
            k0, k1 = z_unique.size - 2, z_unique.size - 1
        else:
            k1 = int(np.searchsorted(z_unique, ht, side="right"))
            k0 = k1 - 1
        z0, z1 = float(z_unique[k0]), float(z_unique[k1])
        i0, i1 = int(idx_unique[k0]), int(idx_unique[k1])
        alpha = 0.0 if z1 == z0 else (ht - z0) / (z1 - z0)
        plan[ht] = (i0, i1, float(alpha))
        needed.extend([i0, i1])
    return sorted(set(needed)), plan


def _load_time_column(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=float, usecols=[0], ndmin=1)


def _load_selected_profile_columns(path: Path, i0: int, n_rows: int, level_indices: Sequence[int]) -> np.ndarray:
    # File column 0 is time; variable level 0 is file column 1.
    usecols = [1 + int(i) for i in level_indices]
    arr = np.loadtxt(path, dtype=float, usecols=usecols, skiprows=int(i0), max_rows=int(n_rows), ndmin=2)
    return np.asarray(arr, dtype=float)


def _interpolate_selected_levels(data_selected: np.ndarray, selected_level_indices: Sequence[int], plan: Dict[float, Tuple[int, int, float]], target_heights: Sequence[float]) -> np.ndarray:
    pos = {int(idx): j for j, idx in enumerate(selected_level_indices)}
    out = np.full((data_selected.shape[0], len(target_heights)), np.nan, dtype=float)
    for j, ht in enumerate(map(float, target_heights)):
        i0, i1, a = plan[ht]
        x0 = data_selected[:, pos[i0]]
        x1 = data_selected[:, pos[i1]]
        out[:, j] = x0 + a * (x1 - x0)
    return out


def _bin_mean_matrix(bin_idx: np.ndarray, values: np.ndarray, n_bins: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.full((n_bins, values.shape[1]), np.nan, dtype=float)
    for j in range(values.shape[1]):
        v = values[:, j]
        ok = np.isfinite(v) & (bin_idx >= 0) & (bin_idx < n_bins)
        if not np.any(ok):
            continue
        sums = np.bincount(bin_idx[ok], weights=v[ok], minlength=n_bins).astype(float)
        cnts = np.bincount(bin_idx[ok], minlength=n_bins).astype(float)
        valid = cnts > 0
        out[valid, j] = sums[valid] / cnts[valid]
    return out


def _matlab_overlapping_block_mean_matrix(values: np.ndarray, step_rows: int, n_bins: int) -> np.ndarray:
    """MATLAB mean(ii:ii+step_rows), followed by ii=ii+step_rows."""
    values = np.asarray(values, dtype=float)
    out = np.full((int(n_bins), values.shape[1]), np.nan, dtype=float)
    step = int(step_rows)
    for j in range(int(n_bins)):
        i0 = j * step
        i1 = i0 + step + 1  # Python exclusive; MATLAB endpoint is inclusive.
        w = values[i0:i1, :]
        if w.shape[0] != step + 1:
            raise ValueError(
                f"MATLAB block {j} is incomplete: expected {step+1} rows, got {w.shape[0]}"
            )
        out[j, :] = np.nanmean(w, axis=0)
    return out


def _segment_base_dir(case_cfg: CaseConfig, seg: Segment) -> Path:
    return seg.base_dir_override if seg.base_dir_override is not None else case_cfg.base_dir


def aggregate_model_segment(case_cfg: CaseConfig, seg: Segment, heights: Sequence[int]) -> pd.DataFrame:
    """Read one model segment using the CURRENT MATLAB row window, then map UTC -> UTC+8."""
    base_dir = _segment_base_dir(case_cfg, seg)
    u_path = resolve_wrf_file(base_dir, "UU")
    v_path = resolve_wrf_file(base_dir, "VV")
    if not (u_path.exists() and v_path.exists()):
        raise FileNotFoundError(f"Missing WRF U/V file under: {base_dir}")

    ncols_u = _first_data_row_ncols(u_path)
    ncols_v = _first_data_row_ncols(v_path)
    if ncols_u != ncols_v:
        raise ValueError(f"U/V column counts differ in {base_dir}: {ncols_u} vs {ncols_v}")
    n_levels = ncols_u - 1
    z_agl, z_source = read_agl_heights(base_dir, n_levels)
    selected_levels, interp_plan = build_vertical_interpolation_plan(z_agl, heights)

    # MATLAB indexing is 1-based and inclusive.
    t_all = _load_time_column(u_path)
    row0 = int(seg.row_start_1based) - 1
    row1_exclusive = int(seg.row_end_1based)
    if row0 < 0 or row1_exclusive <= row0:
        raise ValueError(
            f"Invalid MATLAB row range {seg.row_start_1based}:{seg.row_end_1based} "
            f"for {case_cfg.site} {case_cfg.case}"
        )
    if row1_exclusive > len(t_all):
        raise ValueError(
            f"MATLAB row range {seg.row_start_1based}:{seg.row_end_1based} exceeds "
            f"{u_path.name} length {len(t_all)} for {case_cfg.site} {case_cfg.case}"
        )

    t = np.asarray(t_all[row0:row1_exclusive], dtype=float)
    n_rows = len(t)
    u_sel = _load_selected_profile_columns(u_path, row0, n_rows, selected_levels)
    v_sel = _load_selected_profile_columns(v_path, row0, n_rows, selected_levels)
    if len(u_sel) != n_rows or len(v_sel) != n_rows:
        raise ValueError(
            f"U/V row count mismatch for MATLAB selection {seg.row_start_1based}:{seg.row_end_1based} "
            f"in {base_dir}"
        )

    u_tgt = _interpolate_selected_levels(u_sel, selected_levels, interp_plan, heights)
    v_tgt = _interpolate_selected_levels(v_sel, selected_levels, interp_plan, heights)
    speed_tgt = np.sqrt(u_tgt**2 + v_tgt**2)

    # Reproduce the CURRENT MATLAB 10-min grouping exactly.
    step = int(seg.block_step_rows)
    n_bins = n_rows // step
    if n_bins < 1:
        raise ValueError(f"No complete MATLAB 10-min blocks for {case_cfg.site} {case_cfg.case}")
    last_required = (n_bins - 1) * step + step
    if last_required >= n_rows:
        raise ValueError(
            f"Last MATLAB averaging block would exceed selected rows for {case_cfg.site} {case_cfg.case}: "
            f"N={n_rows}, step={step}, n_bins={n_bins}"
        )

    speed_mean = _matlab_overlapping_block_mean_matrix(speed_tgt, step, n_bins)
    u_mean = _matlab_overlapping_block_mean_matrix(u_tgt, step, n_bins)
    v_mean = _matlab_overlapping_block_mean_matrix(v_tgt, step, n_bins)
    wd_mean = (270.0 - np.degrees(np.arctan2(v_mean, u_mean))) % 360.0

    # MATLAB labels each 10-min block with time(ii). The MATLAB expression then
    # converts the WRF UTC-based model clock to the local-hour axis. Plot/OBS time
    # is UTC+8, so anchor those local hours to the stated local calendar day.
    raw_label_h = t[np.arange(n_bins, dtype=int) * step]
    local_hour = raw_label_h - float(seg.matlab_time_shift_h) + float(seg.matlab_time_add_h)
    time = pd.DatetimeIndex(
        seg.local_day + pd.to_timedelta(local_hour, unit="h"),
        name="time",
    ).round(f"{int(COMPARISON_CADENCE_MIN)}min")

    if time.has_duplicates:
        raise ValueError(
            f"Duplicate mapped UTC+8 timestamps for {case_cfg.site} {case_cfg.case} "
            f"from {seg.source_matlab}"
        )

    out = pd.DataFrame(index=time)
    for j, h in enumerate(heights):
        out[f"{case_cfg.case}_WS_{h}"] = speed_mean[:, j]
        out[f"{case_cfg.case}_WD_{h}"] = wd_mean[:, j]

    out.attrs["height_source"] = z_source
    out.attrs["n_model_levels"] = n_levels
    out.attrs["selected_model_levels"] = ",".join(map(str, selected_levels))
    out.attrs["matlab_source"] = seg.source_matlab
    out.attrs["matlab_row_start_1based"] = seg.row_start_1based
    out.attrs["matlab_row_end_1based"] = seg.row_end_1based
    out.attrs["matlab_block_step_rows"] = seg.block_step_rows
    out.attrs["mapped_time_basis"] = "WRF UTC-based model clock -> MATLAB local-hour expression -> UTC+8"
    return out

def read_case(case_cfg: CaseConfig, heights: Sequence[int]) -> pd.DataFrame:
    frames = [aggregate_model_segment(case_cfg, seg, heights) for seg in case_cfg.segments]
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out



def read_raw_model_segment(
    case_cfg: CaseConfig,
    seg: Segment,
    heights: Sequence[int],
    start_local: Optional[pd.Timestamp] = None,
    end_local: Optional[pd.Timestamp] = None,
    output_prefix: Optional[str] = None,
) -> pd.DataFrame:
    """Read native-resolution U/V without any 10-min averaging.

    This function is intentionally separate from aggregate_model_segment().
    It uses the same MATLAB row windows, height interpolation, and absolute UTC+8
    clock mapping, but every original WRF time sample is retained.
    """
    base_dir = _segment_base_dir(case_cfg, seg)
    u_path = resolve_wrf_file(base_dir, "UU")
    v_path = resolve_wrf_file(base_dir, "VV")
    if not (u_path.exists() and v_path.exists()):
        raise FileNotFoundError(
            "Missing raw WRF U/V file(s): "
            f"UU={u_path} (exists={u_path.exists()}), "
            f"VV={v_path} (exists={v_path.exists()})"
        )

    ncols_u = _first_data_row_ncols(u_path)
    ncols_v = _first_data_row_ncols(v_path)
    if ncols_u != ncols_v:
        raise ValueError(f"U/V column counts differ in {base_dir}: {ncols_u} vs {ncols_v}")

    n_levels = ncols_u - 1
    z_agl, z_source = read_agl_heights(base_dir, n_levels)
    selected_levels, interp_plan = build_vertical_interpolation_plan(z_agl, heights)

    t_all = _load_time_column(u_path)
    row0 = int(seg.row_start_1based) - 1
    row1_exclusive = int(seg.row_end_1based)
    if row0 < 0 or row1_exclusive <= row0 or row1_exclusive > len(t_all):
        raise ValueError(
            f"Invalid raw row window {seg.row_start_1based}:{seg.row_end_1based} "
            f"for {case_cfg.site} {case_cfg.case}; file length={len(t_all)}"
        )

    t_sel = np.asarray(t_all[row0:row1_exclusive], dtype=float)
    local_hour = t_sel - float(seg.matlab_time_shift_h) + float(seg.matlab_time_add_h)
    time_all = pd.DatetimeIndex(
        seg.local_day + pd.to_timedelta(local_hour, unit="h"),
        name="time",
    ).round("100ms")

    mask = np.ones(len(time_all), dtype=bool)
    if start_local is not None:
        mask &= time_all >= pd.Timestamp(start_local)
    if end_local is not None:
        mask &= time_all < pd.Timestamp(end_local)
    pos = np.flatnonzero(mask)
    if pos.size == 0:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="time"))

    # Read only the contiguous raw-row span needed by the requested window.
    p0, p1 = int(pos[0]), int(pos[-1]) + 1
    n_rows = p1 - p0
    u_sel = _load_selected_profile_columns(u_path, row0 + p0, n_rows, selected_levels)
    v_sel = _load_selected_profile_columns(v_path, row0 + p0, n_rows, selected_levels)
    keep = mask[p0:p1]

    u_tgt = _interpolate_selected_levels(u_sel, selected_levels, interp_plan, heights)[keep]
    v_tgt = _interpolate_selected_levels(v_sel, selected_levels, interp_plan, heights)[keep]
    time = time_all[p0:p1][keep]

    prefix = output_prefix or case_cfg.case
    out = pd.DataFrame(index=time)
    for j, h in enumerate(heights):
        u = u_tgt[:, j]
        v = v_tgt[:, j]
        out[f"{prefix}_U_{h}"] = u
        out[f"{prefix}_V_{h}"] = v
        out[f"{prefix}_WS_{h}"] = np.sqrt(u**2 + v**2)
        out[f"{prefix}_WD_{h}"] = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0

    out = out[~out.index.duplicated(keep="first")].sort_index()
    out.attrs["native_cadence_seconds"] = (
        np.nan if len(out) < 2 else float(np.nanmedian(np.diff(out.index.view("i8"))) / 1e9)
    )
    out.attrs["height_source"] = z_source
    out.attrs["source_matlab"] = seg.source_matlab
    out.attrs["base_dir"] = str(base_dir)
    return out


def _segment_nominal_local_bounds(seg: Segment) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Infer configured native-time support without opening the raw file.

    Every block_step_rows rows correspond to 10 min in the MATLAB averaging loop.
    This is used only to avoid opening an irrelevant daily segment when a selected
    short window lies completely outside that segment.
    """
    n_rows = int(seg.row_end_1based) - int(seg.row_start_1based) + 1
    dt_seconds = 600.0 / float(seg.block_step_rows)
    start = pd.Timestamp(seg.local_day) + pd.to_timedelta(float(seg.matlab_time_add_h), unit="h")
    end_exclusive = start + pd.to_timedelta(max(n_rows, 1) * dt_seconds, unit="s")
    return start, end_exclusive


def read_raw_case(
    case_cfg: CaseConfig,
    heights: Sequence[int],
    start_local: Optional[pd.Timestamp] = None,
    end_local: Optional[pd.Timestamp] = None,
    output_prefix: Optional[str] = None,
) -> pd.DataFrame:
    """Read raw segments robustly.

    Important:
    - A selected short window only opens segments whose configured native support
      overlaps that window.
    - If one historical daily segment is unavailable, the other available segment
      is still retained instead of aborting the entire raw diagnostic.
    """
    frames = []
    errors = []

    for seg in case_cfg.segments:
        # Skip daily pieces that cannot overlap the requested short window.
        if start_local is not None or end_local is not None:
            seg_start, seg_end = _segment_nominal_local_bounds(seg)
            req_start = pd.Timestamp.min if start_local is None else pd.Timestamp(start_local)
            req_end = pd.Timestamp.max if end_local is None else pd.Timestamp(end_local)
            if seg_end <= req_start or seg_start >= req_end:
                continue

        try:
            d = read_raw_model_segment(
                case_cfg, seg, heights,
                start_local=start_local, end_local=end_local,
                output_prefix=output_prefix,
            )
            if not d.empty:
                frames.append(d)
        except FileNotFoundError as exc:
            errors.append(
                f"{seg.source_matlab}: {exc}"
            )
            # Keep going: one unavailable historical day must not suppress
            # another available day (especially the 2022-12-22 last_upper_air_1h run).
            continue

    if not frames:
        if errors:
            raise FileNotFoundError(
                f"No usable raw segment for {case_cfg.site} {case_cfg.case}. "
                + " | ".join(errors)
            )
        return pd.DataFrame(index=pd.DatetimeIndex([], name="time"))

    if errors:
        warnings.warn(
            f"{case_cfg.site} {case_cfg.case}: some raw daily segment(s) were unavailable; "
            f"continuing with available segment(s). " + " | ".join(errors)
        )

    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out


def build_site1_wrf_da_1h_config() -> CaseConfig:
    return CaseConfig(
        site="Site 1",
        case="WRF-DA-1h",
        base_dir=YUSHE_WRF_DA_1H_DAY1_DIR,
        segments=YUSHE_WRF_DA_1H_SEGMENTS,
    )


def read_mile_observations_raw_window(
    start_local: pd.Timestamp,
    end_local: pd.Timestamp,
    height: int,
) -> pd.DataFrame:
    """Read the original 1 Hz Site-2 LiDAR samples for Fig. 7 only."""
    cols = [
        MILE_TIME_COLUMNS["hour"], MILE_TIME_COLUMNS["minute"], MILE_TIME_COLUMNS["second"],
        MILE_OBS_COLUMNS[height]["ws"], MILE_OBS_COLUMNS[height]["wd"],
    ]
    df = read_excel_columns(MILE_OBS_XLSX, MILE_OBS_SHEET, cols, 13, 86411)
    hh = clean_numeric(df[MILE_TIME_COLUMNS["hour"]])
    mm = clean_numeric(df[MILE_TIME_COLUMNS["minute"]])
    ss = clean_numeric(df[MILE_TIME_COLUMNS["second"]])
    valid = hh.between(0, 23) & mm.between(0, 59) & ss.between(0, 59)
    t = (
        pd.Timestamp("2023-09-17")
        + pd.to_timedelta(hh.where(valid), unit="h")
        + pd.to_timedelta(mm.where(valid), unit="m")
        + pd.to_timedelta(ss.where(valid), unit="s")
    )
    out = pd.DataFrame(index=pd.DatetimeIndex(t, name="time").round("1s"))
    out[f"OBS_WS_{height}"] = clean_ws(df[MILE_OBS_COLUMNS[height]["ws"]]).to_numpy()
    out[f"OBS_WD_{height}"] = clean_wd(df[MILE_OBS_COLUMNS[height]["wd"]]).to_numpy()
    out = out[~out.index.isna()]
    out = out[(out.index >= pd.Timestamp(start_local)) & (out.index < pd.Timestamp(end_local))]
    out = out[~out.index.duplicated(keep="first")].sort_index()
    return out


def validate_da_absolute_clock(case_cfg: CaseConfig, data: pd.DataFrame) -> None:
    """Fail loudly if a DA case does not start at the UTC+8 time implied by its namelist."""
    if case_cfg.case not in ("WRF-DA", "SRTM-WRF-DA") or data.empty:
        return
    expected = DA_NAMELIST_START_LOCAL_UTC8[case_cfg.site]
    actual = pd.Timestamp(data.index.min())
    delta_min = abs((actual - expected).total_seconds()) / 60.0
    # A 10-min tolerance allows a left-edge product to begin at the next nominal output,
    # but catches the 1 h error that motivated this revision.
    if delta_min > COMPARISON_CADENCE_MIN + 1e-6:
        raise ValueError(
            f"{case_cfg.site} {case_cfg.case}: absolute UTC+8 start {actual} conflicts with "
            f"namelist start {expected} (difference {delta_min:.1f} min). Check MATLAB row/time mapping."
        )


def build_case_configs() -> List[CaseConfig]:
    cfgs: List[CaseConfig] = []
    for case in CASE_ORDER:
        cfgs.append(CaseConfig("Site 1", case, YUSHE_CASE_DIRS[case], YUSHE_SEGMENTS[case]))
    for case in CASE_ORDER:
        cfgs.append(CaseConfig("Site 2", case, MILE_CASE_DIRS[case], MILE_SEGMENTS[case]))
    return cfgs


# =============================================================================
# 7. COMMON SUPPORT AND METRICS
# =============================================================================

def enforce_common_time_support(site: str, obs: pd.DataFrame, models: Dict[str, pd.DataFrame], height: int, variable: str) -> pd.DataFrame:
    """Return the EXACT common UTC+8 timestamps used for quantitative comparison.

    No nearest-neighbor/asof matching is allowed here. After the MATLAB-based reading
    and UTC->UTC+8 mapping, OBS and all four cases must share the same timestamp.
    Empty results always retain an empty DatetimeIndex so downstream timestamp
    comparisons cannot fail merely because one case/path is unavailable.
    """
    def _empty_common() -> pd.DataFrame:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Timestamp_local_UTC8"))

    missing = [case for case in CASE_ORDER if case not in models]
    if missing:
        warnings.warn(f"{site} {variable} {height} m: four-case comparison requires all cases; missing {missing}")
        return _empty_common()

    obs_col = f"OBS_{variable}_{height}"
    if obs_col not in obs.columns:
        return _empty_common()

    base = obs[[obs_col]].rename(columns={obs_col: "OBS"}).copy().sort_index()
    base = clip_to_evaluation_window(base, site)

    for case in CASE_ORDER:
        col = f"{case}_{variable}_{height}"
        if col not in models[case].columns:
            return _empty_common()
        m = models[case][[col]].rename(columns={col: case}).dropna().sort_index()
        # Exact inner join = same local UTC+8 timestamp, no +/- 5 min tolerance.
        base = base.join(m, how="inner")

    return base.dropna(axis=0, how="any").sort_index()

def ws_metrics(obs: np.ndarray, sim: np.ndarray) -> Dict[str, float]:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    if obs.size == 0:
        return dict(N=0, MAE=np.nan, RMSE=np.nan, MBE=np.nan, r=np.nan)
    e = sim - obs
    r = np.corrcoef(obs, sim)[0, 1] if obs.size >= 3 and np.std(obs) > 0 and np.std(sim) > 0 else np.nan
    return {
        "N": int(obs.size),
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "MBE": float(np.mean(e)),
        "r": float(r) if np.isfinite(r) else np.nan,
    }


def wd_metrics(obs: np.ndarray, sim: np.ndarray) -> Dict[str, float]:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]
    if obs.size == 0:
        return dict(N=0, cMAE=np.nan, cRMSE=np.nan, cMBE=np.nan, circular_r=np.nan)
    e = angular_difference_deg(sim, obs)
    return {
        "N": int(obs.size),
        "cMAE": float(np.mean(np.abs(e))),
        "cRMSE": float(np.sqrt(np.mean(e**2))),
        "cMBE": float(np.mean(e)),
        "circular_r": circular_corr_deg(obs, sim),
    }


def compute_metrics(site: str, obs: pd.DataFrame, models: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for h in SITE_HEIGHTS[site]:
        ws = enforce_common_time_support(site, obs, models, h, "WS")
        wd = enforce_common_time_support(site, obs, models, h, "WD")
        for case in CASE_ORDER:
            if case not in ws.columns or case not in wd.columns:
                continue
            wm = ws_metrics(ws["OBS"].to_numpy(), ws[case].to_numpy())
            dm = wd_metrics(wd["OBS"].to_numpy(), wd[case].to_numpy())
            rows.append({
                "site": site,
                "height_m": h,
                "case": case,
                "evaluation_start_local_UTC8": EVALUATION_WINDOWS[site][0],
                "evaluation_end_exclusive_local_UTC8": EVALUATION_WINDOWS[site][1],
                "WS_N_common": wm["N"],
                "WS_MAE_mps": wm["MAE"],
                "WS_RMSE_mps": wm["RMSE"],
                "WS_MBE_mps": wm["MBE"],
                "WS_Pearson_r": wm["r"],
                "WD_N_common": dm["N"],
                "WD_cMAE_deg": dm["cMAE"],
                "WD_cRMSE_deg": dm["cRMSE"],
                "WD_cMBE_deg": dm["cMBE"],
                "WD_circular_r": dm["circular_r"],
            })
    return pd.DataFrame(rows)


def _fisher_mean_r(values: pd.Series) -> float:
    x = pd.to_numeric(values, errors="coerce").to_numpy(float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    x = np.clip(x, -0.999999, 0.999999)
    return float(np.tanh(np.mean(np.arctanh(x))))


def compute_all_height_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight summary across height-specific full-period metrics."""
    rows = []
    if metrics.empty:
        return pd.DataFrame()
    metric_cols = [
        "WS_MAE_mps", "WS_RMSE_mps", "WS_MBE_mps",
        "WD_cMAE_deg", "WD_cRMSE_deg", "WD_cMBE_deg",
    ]
    for (site, case), g in metrics.groupby(["site", "case"], sort=False):
        row = {"site": site, "case": case, "n_heights": int(g["height_m"].nunique())}
        for col in metric_cols:
            v = pd.to_numeric(g[col], errors="coerce")
            row[f"{col}_mean_across_heights"] = v.mean()
            row[f"{col}_sd_across_heights"] = v.std(ddof=0)
            row[f"{col}_min_across_heights"] = v.min()
            row[f"{col}_max_across_heights"] = v.max()
        row["WS_Pearson_r_Fisher_mean"] = _fisher_mean_r(g["WS_Pearson_r"])
        row["WD_circular_r_Fisher_mean"] = _fisher_mean_r(g["WD_circular_r"])
        rows.append(row)
    return pd.DataFrame(rows)


def compute_pooled_all_height_metrics(site: str, obs: pd.DataFrame, models: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Additional pooled height x time diagnostic; main Fig. 5 uses equal-height weighting instead."""
    rows = []
    for case in CASE_ORDER:
        ws_obs, ws_sim, wd_obs, wd_sim = [], [], [], []
        for h in SITE_HEIGHTS[site]:
            ws = enforce_common_time_support(site, obs, models, h, "WS")
            wd = enforce_common_time_support(site, obs, models, h, "WD")
            if case in ws.columns:
                ws_obs.append(ws["OBS"].to_numpy())
                ws_sim.append(ws[case].to_numpy())
            if case in wd.columns:
                wd_obs.append(wd["OBS"].to_numpy())
                wd_sim.append(wd[case].to_numpy())
        if not ws_obs or not wd_obs:
            continue
        wm = ws_metrics(np.concatenate(ws_obs), np.concatenate(ws_sim))
        dm = wd_metrics(np.concatenate(wd_obs), np.concatenate(wd_sim))
        rows.append({
            "site": site, "case": case,
            "WS_N_pooled": wm["N"], "WS_MAE_pooled_mps": wm["MAE"], "WS_RMSE_pooled_mps": wm["RMSE"], "WS_MBE_pooled_mps": wm["MBE"], "WS_r_pooled": wm["r"],
            "WD_N_pooled": dm["N"], "WD_cMAE_pooled_deg": dm["cMAE"], "WD_cRMSE_pooled_deg": dm["cRMSE"], "WD_cMBE_pooled_deg": dm["cMBE"], "WD_circular_r_pooled": dm["circular_r"],
        })
    return pd.DataFrame(rows)


def reduction_pct(reference: float, improved: float) -> float:
    if not np.isfinite(reference) or not np.isfinite(improved) or reference == 0:
        return np.nan
    return 100.0 * (reference - improved) / reference


def compute_da_improvements(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pairs = [("WRF", "WRF-DA"), ("SRTM-WRF", "SRTM-WRF-DA")]
    if metrics.empty:
        return pd.DataFrame()
    for (site, h), g0 in metrics.groupby(["site", "height_m"]):
        g = g0.set_index("case")
        for ref, da in pairs:
            if ref not in g.index or da not in g.index:
                continue
            r, d = g.loc[ref], g.loc[da]
            rows.append({
                "site": site, "height_m": h, "comparison": f"{ref} -> {da}",
                "WS_MAE_reduction_pct": reduction_pct(r["WS_MAE_mps"], d["WS_MAE_mps"]),
                "WS_RMSE_reduction_pct": reduction_pct(r["WS_RMSE_mps"], d["WS_RMSE_mps"]),
                "WS_r_change": float(d["WS_Pearson_r"] - r["WS_Pearson_r"]),
                "WD_cMAE_reduction_pct": reduction_pct(r["WD_cMAE_deg"], d["WD_cMAE_deg"]),
                "WD_cRMSE_reduction_pct": reduction_pct(r["WD_cRMSE_deg"], d["WD_cRMSE_deg"]),
                "WD_circular_r_change": float(d["WD_circular_r"] - r["WD_circular_r"]),
                "clean_DA_only_contrast": not (site == "Site 1" and ref == "SRTM-WRF"),
            })
    return pd.DataFrame(rows)


def compute_da_improvement_summary(improve: pd.DataFrame) -> pd.DataFrame:
    if improve.empty:
        return pd.DataFrame()
    rows = []
    cols = [c for c in improve.columns if c.endswith("_reduction_pct") or c.endswith("_change")]
    for (site, comparison), g in improve.groupby(["site", "comparison"], sort=False):
        row = {"site": site, "comparison": comparison, "n_heights": int(g["height_m"].nunique())}
        for col in cols:
            v = pd.to_numeric(g[col], errors="coerce")
            row[f"{col}_mean_across_heights"] = v.mean()
            row[f"{col}_sd_across_heights"] = v.std(ddof=0)
            row[f"{col}_min_across_heights"] = v.min()
            row[f"{col}_max_across_heights"] = v.max()
        row["clean_DA_only_contrast"] = bool(g["clean_DA_only_contrast"].all())
        rows.append(row)
    return pd.DataFrame(rows)


def build_common_support_summary(
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Audit exact OBS + four-case timestamps used for every site/height/variable."""
    rows = []
    for site in ("Site 1", "Site 2"):
        obs = obs_by_site.get(site, pd.DataFrame())
        models = models_by_site.get(site, {})
        if obs.empty:
            continue
        eval_start, eval_end = EVALUATION_WINDOWS[site]
        expected_n = int(round((eval_end - eval_start).total_seconds() / 600.0))
        for h in SITE_HEIGHTS[site]:
            for var in ("WS", "WD"):
                d = enforce_common_time_support(site, obs, models, h, var)
                rows.append({
                    "site": site,
                    "height_m": h,
                    "variable": var,
                    "evaluation_start_local_UTC8": eval_start,
                    "evaluation_end_exclusive_local_UTC8": eval_end,
                    "expected_10min_samples_full_window": expected_n,
                    "n_common_four_case_samples": int(len(d)),
                    "common_start_local_UTC8": pd.NaT if d.empty else d.index.min(),
                    "common_end_local_UTC8": pd.NaT if d.empty else d.index.max(),
                    "coverage_pct_of_nominal_10min_window": 100.0 * len(d) / expected_n if expected_n else np.nan,
                    "median_cadence_min": np.nan if d.empty else _infer_cadence_minutes(d.index),
                })
    return pd.DataFrame(rows)


# =============================================================================
# 8. TEMPORAL ADJUSTMENT DIAGNOSTICS
# =============================================================================


def build_source_time_completeness_audit(
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Audit 10-min timestamp completeness for OBS and every WRF case.

    Two notions are deliberately separated:
      1) *internal gaps within a source's own first-to-last support*;
      2) *coverage relative to the nominal full evaluation window*.

    The second quantity is NOT automatically a data-loss flag because some DA
    experiments intentionally start later or end earlier.  The first quantity is
    the clean test for unexpected missing 10-min records inside the available run.
    """
    rows = []
    for site in ("Site 1", "Site 2"):
        sources = {"OBS": obs_by_site.get(site, pd.DataFrame())}
        sources.update(models_by_site.get(site, {}))
        eval_start, eval_end = EVALUATION_WINDOWS[site]
        full_grid = pd.date_range(eval_start, eval_end - pd.Timedelta(minutes=10), freq="10min")

        for source, d in sources.items():
            if d is None or d.empty:
                rows.append({
                    "site": site, "source": source, "n_rows": 0,
                    "start_local_UTC8": pd.NaT, "end_local_UTC8": pd.NaT,
                    "median_cadence_min": np.nan,
                    "n_expected_within_own_support": 0,
                    "n_internal_missing_10min_timestamps": np.nan,
                    "internal_missing_timestamps": "",
                    "n_nominal_full_window": len(full_grid),
                    "n_present_on_full_nominal_grid": 0,
                    "n_not_covered_vs_full_window": len(full_grid),
                })
                continue

            idx = pd.DatetimeIndex(d.index).sort_values().unique()
            start = pd.Timestamp(idx.min())
            end = pd.Timestamp(idx.max())
            own_grid = pd.date_range(start, end, freq="10min")
            missing_internal = own_grid.difference(idx)
            present_full = full_grid.intersection(idx)
            not_covered = full_grid.difference(idx)

            rows.append({
                "site": site,
                "source": source,
                "n_rows": int(len(idx)),
                "start_local_UTC8": start,
                "end_local_UTC8": end,
                "median_cadence_min": _infer_cadence_minutes(idx) if len(idx) > 1 else np.nan,
                "n_expected_within_own_support": int(len(own_grid)),
                "n_internal_missing_10min_timestamps": int(len(missing_internal)),
                "internal_missing_timestamps": ";".join(str(x) for x in missing_internal),
                "n_nominal_full_window": int(len(full_grid)),
                "n_present_on_full_nominal_grid": int(len(present_full)),
                "n_not_covered_vs_full_window": int(len(not_covered)),
            })
    return pd.DataFrame(rows)


def build_finite_value_completeness_audit(
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Count finite WS/WD values at every LiDAR height for both sites and all sources."""
    rows = []
    for site in ("Site 1", "Site 2"):
        source_map = {"OBS": obs_by_site.get(site, pd.DataFrame())}
        source_map.update(models_by_site.get(site, {}))

        for source, d in source_map.items():
            if d is None or d.empty:
                continue
            n_rows = int(len(d))
            for h in SITE_HEIGHTS[site]:
                for var in ("WS", "WD"):
                    col = f"OBS_{var}_{h}" if source == "OBS" else f"{source}_{var}_{h}"
                    if col not in d.columns:
                        rows.append({
                            "site": site, "source": source, "height_m": int(h),
                            "variable": var, "column_present": False,
                            "n_source_rows": n_rows, "n_finite": 0,
                            "n_missing_or_nonfinite": n_rows, "finite_pct": 0.0,
                            "first_finite_time": pd.NaT, "last_finite_time": pd.NaT,
                        })
                        continue
                    s = pd.to_numeric(d[col], errors="coerce")
                    finite = np.isfinite(s.to_numpy(dtype=float))
                    q = s.iloc[np.flatnonzero(finite)] if np.any(finite) else pd.Series(dtype=float)
                    rows.append({
                        "site": site, "source": source, "height_m": int(h),
                        "variable": var, "column_present": True,
                        "n_source_rows": n_rows,
                        "n_finite": int(np.sum(finite)),
                        "n_missing_or_nonfinite": int(n_rows - np.sum(finite)),
                        "finite_pct": float(100.0 * np.sum(finite) / n_rows) if n_rows else np.nan,
                        "first_finite_time": d.index[np.flatnonzero(finite)[0]] if np.any(finite) else pd.NaT,
                        "last_finite_time": d.index[np.flatnonzero(finite)[-1]] if np.any(finite) else pd.NaT,
                    })
    return pd.DataFrame(rows)


def build_exact_common_completeness_audit(
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Audit the exact OBS + four-case common support actually used in metrics.

    For every height and variable, the expected grid is defined only over the
    *mutual first-to-last finite support* of OBS and all four cases.  Missing
    points inside that overlap are therefore genuine holes/time-matching losses,
    not intentional leading/trailing run truncation.

    Returns
    -------
    by_height : one row per site/height/variable
    by_hour   : one row per site/height/variable/calendar-hour
    """
    detail_rows = []
    hourly_rows = []

    for site in ("Site 1", "Site 2"):
        obs = obs_by_site.get(site, pd.DataFrame())
        models = models_by_site.get(site, {})
        if obs.empty or any(case not in models or models[case].empty for case in CASE_ORDER):
            continue

        for h in SITE_HEIGHTS[site]:
            for var in ("WS", "WD"):
                series_map = {}
                ocol = f"OBS_{var}_{h}"
                if ocol not in obs.columns:
                    continue
                series_map["OBS"] = obs[ocol].dropna()
                ok = True
                for case in CASE_ORDER:
                    col = f"{case}_{var}_{h}"
                    if col not in models[case].columns:
                        ok = False
                        break
                    series_map[case] = models[case][col].dropna()
                if not ok or any(s.empty for s in series_map.values()):
                    continue

                overlap_start = max(pd.Timestamp(s.index.min()) for s in series_map.values())
                overlap_end = min(pd.Timestamp(s.index.max()) for s in series_map.values())
                if overlap_end < overlap_start:
                    continue

                expected = pd.date_range(overlap_start, overlap_end, freq="10min")
                common_idx = expected
                for s in series_map.values():
                    common_idx = common_idx.intersection(pd.DatetimeIndex(s.index))
                common_idx = pd.DatetimeIndex(common_idx).sort_values()
                missing = expected.difference(common_idx)

                detail_rows.append({
                    "site": site,
                    "height_m": int(h),
                    "variable": var,
                    "overlap_start_local_UTC8": overlap_start,
                    "overlap_end_local_UTC8": overlap_end,
                    "n_expected_10min_in_mutual_overlap": int(len(expected)),
                    "n_exact_common_OBS_plus_4cases": int(len(common_idx)),
                    "n_missing_inside_mutual_overlap": int(len(missing)),
                    "common_coverage_pct": 100.0 * len(common_idx) / len(expected) if len(expected) else np.nan,
                    "missing_timestamps_inside_overlap": ";".join(str(x) for x in missing),
                })

                # Calendar-hour audit.  This is useful for the hourly all-height boxplots.
                hour_starts = pd.date_range(
                    overlap_start.floor("h"), overlap_end.floor("h"), freq="1h"
                )
                common_set = set(common_idx)
                for hs in hour_starts:
                    he = hs + pd.Timedelta(hours=1)
                    exp_h = expected[(expected >= hs) & (expected < he)]
                    got_h = [t for t in exp_h if t in common_set]
                    miss_h = [t for t in exp_h if t not in common_set]
                    hourly_rows.append({
                        "site": site,
                        "height_m": int(h),
                        "variable": var,
                        "hour_start_local_UTC8": hs,
                        "n_expected_10min_in_hour_within_overlap": int(len(exp_h)),
                        "n_exact_common_10min_in_hour": int(len(got_h)),
                        "n_missing_10min_in_hour": int(len(miss_h)),
                        "missing_timestamps": ";".join(str(x) for x in miss_h),
                    })

    return pd.DataFrame(detail_rows), pd.DataFrame(hourly_rows)


def print_site_data_completeness_summary(
    source_time: pd.DataFrame,
    finite_values: pd.DataFrame,
    common_detail: pd.DataFrame,
) -> None:
    """Print a concise completeness summary for Site 1 and Site 2."""
    print("\nDATA COMPLETENESS AUDIT (10-min processed data):")
    for site in ("Site 1", "Site 2"):
        print(f"  [{site}]")
        st = source_time[source_time["site"] == site] if not source_time.empty else pd.DataFrame()
        for _, r in st.iterrows():
            print(
                f"    {r['source']}: N={int(r['n_rows'])}, "
                f"support={r['start_local_UTC8']} .. {r['end_local_UTC8']}, "
                f"internal_missing_10min={int(r['n_internal_missing_10min_timestamps']) if np.isfinite(r['n_internal_missing_10min_timestamps']) else 'NA'}"
            )

        fv = finite_values[finite_values["site"] == site] if not finite_values.empty else pd.DataFrame()
        if not fv.empty:
            bad = fv[(fv["column_present"] == False) | (fv["n_missing_or_nonfinite"] > 0)]
            if bad.empty:
                print("    finite-value audit: ALL requested WS/WD heights are 100% finite within each source support")
            else:
                print(f"    finite-value audit: {len(bad)} source-height-variable entries contain missing/nonfinite values")

        cd = common_detail[common_detail["site"] == site] if not common_detail.empty else pd.DataFrame()
        if not cd.empty:
            print(
                "    exact OBS+4-case mutual-overlap common N: "
                f"min={int(cd['n_exact_common_OBS_plus_4cases'].min())}, "
                f"max={int(cd['n_exact_common_OBS_plus_4cases'].max())}; "
                f"missing-inside-overlap min={int(cd['n_missing_inside_mutual_overlap'].min())}, "
                f"max={int(cd['n_missing_inside_mutual_overlap'].max())}"
            )

def compute_rolling_errors(site: str, obs: pd.DataFrame, models: Dict[str, pd.DataFrame], height: int, window: str = "1h") -> pd.DataFrame:
    pieces = []
    for var in ("WS", "WD"):
        common = enforce_common_time_support(site, obs, models, height, var)
        if common.empty:
            continue
        cadence = _infer_cadence_minutes(common.index)
        minp = max(2, int(round(pd.Timedelta(window).total_seconds() / 60.0 / cadence))) if np.isfinite(cadence) and cadence > 0 else 6
        for case in CASE_ORDER:
            if var == "WS":
                err = common[case] - common["OBS"]
            else:
                err = pd.Series(angular_difference_deg(common[case].to_numpy(), common["OBS"].to_numpy()), index=common.index)
            mae = err.abs().rolling(window=window, min_periods=minp).mean().rename(f"{case}_{var}_rolling_{window}_MAE")
            rmse = np.sqrt((err**2).rolling(window=window, min_periods=minp).mean()).rename(f"{case}_{var}_rolling_{window}_RMSE")
            pieces.extend([mae, rmse])
    return pd.concat(pieces, axis=1).sort_index() if pieces else pd.DataFrame()


def compute_rolling_pair_reduction(rolling: pd.DataFrame, metric: str = "RMSE", window: str = "1h", percent: bool = True) -> pd.DataFrame:
    if rolling.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=rolling.index)
    for var in ("WS", "WD"):
        for ref, da in (("WRF", "WRF-DA"), ("SRTM-WRF", "SRTM-WRF-DA")):
            a = f"{ref}_{var}_rolling_{window}_{metric}"
            b = f"{da}_{var}_rolling_{window}_{metric}"
            if a not in rolling.columns or b not in rolling.columns:
                continue
            if percent:
                denom = rolling[a].replace(0, np.nan)
                out[f"{ref}_to_{da}_{var}_{metric}_reduction_pct"] = 100.0 * (rolling[a] - rolling[b]) / denom
            else:
                out[f"{ref}_to_{da}_{var}_{metric}_reduction"] = rolling[a] - rolling[b]
    return out


def _first_sustained_true(mask: pd.Series, sustain_h: float) -> Optional[pd.Timestamp]:
    mask = mask.dropna().astype(bool)
    if mask.empty:
        return None
    cadence = _infer_cadence_minutes(mask.index)
    if not np.isfinite(cadence) or cadence <= 0:
        return None
    n_need = max(1, int(math.ceil(sustain_h * 60.0 / cadence)))
    v = mask.to_numpy(bool)
    for i in range(len(v) - n_need + 1):
        if v[i:i+n_need].all():
            return pd.Timestamp(mask.index[i])
    return None


def estimate_adjustment_times(site: str, rolling: pd.DataFrame) -> pd.DataFrame:
    """Empirical sustained-error-reduction time referenced to the first assimilated LiDAR observation."""
    red = compute_rolling_pair_reduction(rolling, metric="RMSE", window=ADJUSTMENT_ROLLING_WINDOW, percent=True)
    if red.empty:
        return pd.DataFrame()
    reference = FIRST_ASSIMILATED_OBS_LOCAL[site]
    rows = []
    for var in ("WS", "WD"):
        for ref, da in (("WRF", "WRF-DA"), ("SRTM-WRF", "SRTM-WRF-DA")):
            col = f"{ref}_to_{da}_{var}_RMSE_reduction_pct"
            if col not in red.columns:
                continue
            series = red[col].dropna()
            for threshold in ADJUSTMENT_THRESHOLDS_PCT:
                t = _first_sustained_true(series >= threshold, ADJUSTMENT_SUSTAINED_H)
                rows.append({
                    "site": site,
                    "height_m": REPRESENTATIVE_HEIGHT[site],
                    "variable": var,
                    "comparison": f"{ref} -> {da}",
                    "rolling_metric": "RMSE" if var == "WS" else "cRMSE",
                    "rolling_window": ADJUSTMENT_ROLLING_WINDOW,
                    "threshold_reduction_pct": float(threshold),
                    "sustained_duration_h": ADJUSTMENT_SUSTAINED_H,
                    "first_assimilated_observation_local_UTC8": reference,
                    "adjustment_diagnostic_timestamp_local_UTC8": pd.NaT if t is None else t,
                    "hours_after_first_assimilated_observation": np.nan if t is None else (t-reference).total_seconds()/3600.0,
                    "clean_DA_only_contrast": True,
                })
    return pd.DataFrame(rows)



# =============================================================================
# 8B. RAW-RESOLUTION DA RESPONSE / ADJUSTMENT TIMESCALE
# =============================================================================

RAW_RESPONSE_SMOOTH_SECONDS = 30.0
RAW_RESPONSE_BASELINE_SECONDS = 60.0
RAW_RESPONSE_MIN_AMPLITUDE_MPS = 0.05
RAW_RESPONSE_MIN_SNR = 6.0


def _first_crossing_minutes(series: pd.Series, threshold: float, t0: pd.Timestamp) -> float:
    s = series.dropna()
    if s.empty or not np.isfinite(threshold):
        return np.nan
    hit = s[s >= float(threshold)]
    if hit.empty:
        return np.nan
    return float((pd.Timestamp(hit.index[0]) - pd.Timestamp(t0)).total_seconds() / 60.0)


def _raw_uv_effect_frame(ref: pd.DataFrame, da: pd.DataFrame, height: int, ref_prefix: str, da_prefix: str) -> pd.DataFrame:
    cols_ref = [f"{ref_prefix}_U_{height}", f"{ref_prefix}_V_{height}"]
    cols_da = [f"{da_prefix}_U_{height}", f"{da_prefix}_V_{height}"]
    if any(c not in ref.columns for c in cols_ref) or any(c not in da.columns for c in cols_da):
        return pd.DataFrame()
    a = ref[cols_ref].rename(columns={cols_ref[0]: "U_ref", cols_ref[1]: "V_ref"})
    b = da[cols_da].rename(columns={cols_da[0]: "U_da", cols_da[1]: "V_da"})
    # Raw diagnostics use exact common native timestamps after the shared absolute-clock mapping.
    d = a.join(b, how="inner").dropna()
    if d.empty:
        return d
    d["dU"] = d["U_da"] - d["U_ref"]
    d["dV"] = d["V_da"] - d["V_ref"]
    return d


def compute_raw_da_response_events(
    ref: pd.DataFrame,
    da: pd.DataFrame,
    heights: Sequence[int],
    *,
    da_label: str,
    update_interval_min: float,
    ref_prefix: str = "WRF",
    da_prefix: str,
) -> pd.DataFrame:
    """Estimate event-wise T_onset, T50 and T90 from native-resolution U/V.

    Scientific definition:
    - Compare DA and no-DA on the SAME WRF grid and exact native timestamps.
    - For each configured observation-update cycle, compute the DA-minus-noDA
      horizontal wind-vector difference.
    - Remove the pre-update vector offset, so the response is the *incremental*
      change caused during the current DA cycle rather than accumulated history.
    - Response amplitude is |delta(U,V)|.
    - The robust target amplitude A is the median response over the last 20% of
      that update interval.
    - An event is accepted only if A >= max(0.05 m/s, 6 x pre-update RMS noise).
    - T_onset is the first time the trailing-30-s median exceeds
      max(10% A, 3 x noise, 0.03 m/s); T50/T90 are first crossings of 50/90% A.
    """
    rows = []
    if ref.empty or da.empty:
        return pd.DataFrame()

    common_start = max(pd.Timestamp(ref.index.min()), pd.Timestamp(da.index.min()))
    common_end = min(pd.Timestamp(ref.index.max()), pd.Timestamp(da.index.max()))
    t0 = pd.Timestamp(da.index.min())
    if t0 < common_start:
        t0 = common_start

    step = pd.Timedelta(minutes=float(update_interval_min))
    update_times = []
    tt = t0
    while tt + step <= common_end + pd.Timedelta(seconds=1):
        update_times.append(tt)
        tt = tt + step

    for h in heights:
        eff = _raw_uv_effect_frame(ref, da, h, ref_prefix, da_prefix)
        if eff.empty:
            continue

        native_dt_s = (
            np.nan if len(eff) < 2
            else float(np.nanmedian(np.diff(eff.index.view("i8"))) / 1e9)
        )

        for ievent, event_t0 in enumerate(update_times):
            event_t1 = event_t0 + step
            pre0 = event_t0 - pd.Timedelta(seconds=RAW_RESPONSE_BASELINE_SECONDS)
            pre = eff[(eff.index >= pre0) & (eff.index < event_t0)]
            cur = eff[(eff.index >= event_t0) & (eff.index < event_t1)].copy()
            if len(cur) < 3:
                continue

            if pre.empty:
                # First available update: use the first native sample as zero-response
                # reference. This is explicitly marked so it can be excluded later.
                du0 = float(cur["dU"].iloc[0])
                dv0 = float(cur["dV"].iloc[0])
                noise_rms = 0.0
                baseline_method = "first_sample_no_preupdate_data"
            else:
                du0 = float(np.nanmedian(pre["dU"]))
                dv0 = float(np.nanmedian(pre["dV"]))
                pre_mag = np.sqrt((pre["dU"] - du0)**2 + (pre["dV"] - dv0)**2)
                noise_rms = float(np.sqrt(np.nanmean(pre_mag.to_numpy(dtype=float)**2)))
                baseline_method = "60s_preupdate_median"

            resp = np.sqrt((cur["dU"] - du0)**2 + (cur["dV"] - dv0)**2)
            resp = pd.Series(resp.to_numpy(dtype=float), index=cur.index, name="response_mps")

            smooth = resp.rolling(
                f"{int(RAW_RESPONSE_SMOOTH_SECONDS)}s",
                min_periods=max(2, int(round(RAW_RESPONSE_SMOOTH_SECONDS / native_dt_s))) if np.isfinite(native_dt_s) and native_dt_s > 0 else 2,
            ).median()

            late0 = event_t0 + 0.80 * step
            late = smooth[(smooth.index >= late0) & (smooth.index < event_t1)]
            A = float(np.nanmedian(late.to_numpy(dtype=float))) if len(late) else np.nan

            valid = bool(
                np.isfinite(A)
                and A >= max(RAW_RESPONSE_MIN_AMPLITUDE_MPS, RAW_RESPONSE_MIN_SNR * max(noise_rms, 0.0))
            )

            onset_thr = np.nan
            t_onset = t50 = t90 = np.nan
            if valid:
                onset_thr = max(0.10 * A, 3.0 * noise_rms, 0.03)
                t_onset = _first_crossing_minutes(smooth, onset_thr, event_t0)
                t50 = _first_crossing_minutes(smooth, 0.50 * A, event_t0)
                t90 = _first_crossing_minutes(smooth, 0.90 * A, event_t0)

            rows.append({
                "site": "Site 1",
                "DA_scheme": da_label,
                "update_interval_min": float(update_interval_min),
                "height_m": int(h),
                "event_index": int(ievent),
                "update_time_local_UTC8": event_t0,
                "native_common_cadence_s": native_dt_s,
                "baseline_method": baseline_method,
                "preupdate_noise_rms_mps": noise_rms,
                "target_response_amplitude_mps": A,
                "onset_threshold_mps": onset_thr,
                "event_valid": valid,
                "T_onset_min": t_onset,
                "T50_min": t50,
                "T90_min": t90,
                "response_definition": "incremental horizontal wind-vector DA-minus-noDA magnitude",
                "smooth_seconds": RAW_RESPONSE_SMOOTH_SECONDS,
            })
    return pd.DataFrame(rows)


def summarize_raw_da_response_events(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    good = events[events["event_valid"] == True].copy()
    if good.empty:
        return pd.DataFrame()

    rows = []
    for (scheme, interval, h), g in good.groupby(["DA_scheme", "update_interval_min", "height_m"], sort=False):
        row = {
            "site": "Site 1",
            "DA_scheme": scheme,
            "update_interval_min": interval,
            "height_m": h,
            "n_valid_events": int(len(g)),
        }
        for col in ("T_onset_min", "T50_min", "T90_min", "target_response_amplitude_mps"):
            v = pd.to_numeric(g[col], errors="coerce").dropna()
            row[f"{col}_median"] = v.median() if len(v) else np.nan
            row[f"{col}_q25"] = v.quantile(0.25) if len(v) else np.nan
            row[f"{col}_q75"] = v.quantile(0.75) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)



def build_raw_da_response_composite(
    ref: pd.DataFrame,
    da: pd.DataFrame,
    height: int,
    *,
    da_label: str,
    update_interval_min: float,
    ref_prefix: str,
    da_prefix: str,
) -> pd.DataFrame:
    """Build a normalized, event-centered DA response composite at one height.

    Uses the SAME response definition and event-validity criteria as
    compute_raw_da_response_events(). Events without a true pre-update baseline
    are excluded from this composite.
    """
    eff = _raw_uv_effect_frame(ref, da, height, ref_prefix, da_prefix)
    if eff.empty:
        return pd.DataFrame()

    common_start = pd.Timestamp(eff.index.min())
    common_end = pd.Timestamp(eff.index.max())
    t0 = max(pd.Timestamp(da.index.min()), common_start)
    step = pd.Timedelta(minutes=float(update_interval_min))

    native_dt_s = (
        np.nan if len(eff) < 2
        else float(np.nanmedian(np.diff(eff.index.view("i8"))) / 1e9)
    )
    min_periods = (
        max(2, int(round(RAW_RESPONSE_SMOOTH_SECONDS / native_dt_s)))
        if np.isfinite(native_dt_s) and native_dt_s > 0 else 2
    )

    rows = []
    event_index = 0
    event_t0 = t0

    while event_t0 + step <= common_end + pd.Timedelta(seconds=1):
        event_t1 = event_t0 + step
        pre0 = event_t0 - pd.Timedelta(seconds=RAW_RESPONSE_BASELINE_SECONDS)
        pre = eff[(eff.index >= pre0) & (eff.index < event_t0)]
        cur = eff[(eff.index >= event_t0) & (eff.index < event_t1)].copy()

        if len(pre) >= 2 and len(cur) >= 3:
            du0 = float(np.nanmedian(pre["dU"]))
            dv0 = float(np.nanmedian(pre["dV"]))

            pre_mag = np.sqrt((pre["dU"] - du0) ** 2 + (pre["dV"] - dv0) ** 2)
            noise_rms = float(np.sqrt(np.nanmean(pre_mag.to_numpy(dtype=float) ** 2)))

            resp = np.sqrt((cur["dU"] - du0) ** 2 + (cur["dV"] - dv0) ** 2)
            resp = pd.Series(resp.to_numpy(dtype=float), index=cur.index)

            smooth = resp.rolling(
                f"{int(RAW_RESPONSE_SMOOTH_SECONDS)}s",
                min_periods=min_periods,
            ).median()

            late0 = event_t0 + 0.80 * step
            late = smooth[(smooth.index >= late0) & (smooth.index < event_t1)]
            A = float(np.nanmedian(late.to_numpy(dtype=float))) if len(late) else np.nan

            valid = bool(
                np.isfinite(A)
                and A >= max(
                    RAW_RESPONSE_MIN_AMPLITUDE_MPS,
                    RAW_RESPONSE_MIN_SNR * max(noise_rms, 0.0),
                )
            )

            if valid and A > 0:
                elapsed_min = (
                    (smooth.index - event_t0).total_seconds().to_numpy(dtype=float) / 60.0
                )
                norm = smooth.to_numpy(dtype=float) / A

                for x, y in zip(elapsed_min, norm):
                    if np.isfinite(x) and np.isfinite(y):
                        rows.append({
                            "site": "Site 1",
                            "DA_scheme": da_label,
                            "update_interval_min": float(update_interval_min),
                            "height_m": int(height),
                            "event_index": int(event_index),
                            "elapsed_min": float(np.round(x, 5)),
                            "normalized_response": float(y),
                        })

        event_index += 1
        event_t0 = event_t0 + step

    long = pd.DataFrame(rows)
    if long.empty:
        return long

    out_rows = []
    for (scheme, interval, h, elapsed), g in long.groupby(
        ["DA_scheme", "update_interval_min", "height_m", "elapsed_min"],
        sort=True,
    ):
        v = pd.to_numeric(g["normalized_response"], errors="coerce").dropna()
        if v.empty:
            continue
        out_rows.append({
            "site": "Site 1",
            "DA_scheme": scheme,
            "update_interval_min": interval,
            "height_m": h,
            "elapsed_min": elapsed,
            "response_median": float(v.median()),
            "response_q25": float(v.quantile(0.25)),
            "response_q75": float(v.quantile(0.75)),
            "n_events": int(g["event_index"].nunique()),
        })
    return pd.DataFrame(out_rows)



def compute_site1_raw_response_diagnostics() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read Site-1 WRF/noDA, 10-min-DA and 1-h-DA at native resolution."""
    heights = SITE_HEIGHTS["Site 1"]
    rep_h = REPRESENTATIVE_HEIGHT["Site 1"]

    wrf_cfg = CaseConfig("Site 1", "WRF", YUSHE_CASE_DIRS["WRF"], YUSHE_SEGMENTS["WRF"])
    da10_cfg = CaseConfig("Site 1", "WRF-DA", YUSHE_CASE_DIRS["WRF-DA"], YUSHE_SEGMENTS["WRF-DA"])
    da1_cfg = build_site1_wrf_da_1h_config()

    raw = {}
    for label, cfg, prefix in (
        ("WRF", wrf_cfg, "WRF"),
        ("WRF-DA 10min", da10_cfg, "WRF-DA-10min"),
        ("WRF-DA 1h", da1_cfg, "WRF-DA-1h"),
    ):
        try:
            raw[label] = read_raw_case(cfg, heights, output_prefix=prefix)
        except Exception as exc:
            warnings.warn(f"Raw response reader failed for {label}: {exc}")
            raw[label] = pd.DataFrame()

    cadence_rows = []
    for label, d in raw.items():
        cadence_rows.append({
            "site": "Site 1",
            "series": label,
            "n_native_samples": int(len(d)),
            "start_local_UTC8": pd.NaT if d.empty else d.index.min(),
            "end_local_UTC8": pd.NaT if d.empty else d.index.max(),
            "native_cadence_s": (
                np.nan if len(d) < 2
                else float(np.nanmedian(np.diff(d.index.view("i8"))) / 1e9)
            ),
        })
    cadence = pd.DataFrame(cadence_rows)

    event_frames = []
    composite_frames = []

    if not raw["WRF"].empty and not raw["WRF-DA 10min"].empty:
        event_frames.append(
            compute_raw_da_response_events(
                raw["WRF"], raw["WRF-DA 10min"], heights,
                da_label="WRF-DA 10 min", update_interval_min=10.0,
                ref_prefix="WRF", da_prefix="WRF-DA-10min",
            )
        )
        composite_frames.append(
            build_raw_da_response_composite(
                raw["WRF"], raw["WRF-DA 10min"], rep_h,
                da_label="WRF-DA 10 min", update_interval_min=10.0,
                ref_prefix="WRF", da_prefix="WRF-DA-10min",
            )
        )

    if not raw["WRF"].empty and not raw["WRF-DA 1h"].empty:
        event_frames.append(
            compute_raw_da_response_events(
                raw["WRF"], raw["WRF-DA 1h"], heights,
                da_label="WRF-DA 1 h", update_interval_min=60.0,
                ref_prefix="WRF", da_prefix="WRF-DA-1h",
            )
        )
        composite_frames.append(
            build_raw_da_response_composite(
                raw["WRF"], raw["WRF-DA 1h"], rep_h,
                da_label="WRF-DA 1 h", update_interval_min=60.0,
                ref_prefix="WRF", da_prefix="WRF-DA-1h",
            )
        )

    events = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    summary = summarize_raw_da_response_events(events)

    nonempty_composites = [d for d in composite_frames if d is not None and not d.empty]
    composite = (
        pd.concat(nonempty_composites, ignore_index=True)
        if nonempty_composites else pd.DataFrame()
    )

    return events, summary, cadence, composite


# =============================================================================
# 9. REPRESENTATIVE GOOD-PERFORMANCE 1 H PERIOD
# =============================================================================

def _window_metrics(common: pd.DataFrame) -> Dict[str, float]:
    obs = common["OBS"].to_numpy(float)
    out = {
        "OBS_mean_WS_mps": float(np.nanmean(obs)),
        "OBS_std_WS_mps": float(np.nanstd(obs, ddof=0)),
        "OBS_range_WS_mps": float(np.nanmax(obs) - np.nanmin(obs)),
    }
    for case in CASE_ORDER:
        m = ws_metrics(obs, common[case].to_numpy(float))
        out[f"{case}_MAE_mps"] = m["MAE"]
        out[f"{case}_RMSE_mps"] = m["RMSE"]
        out[f"{case}_MBE_mps"] = m["MBE"]
    out["baseline_pair_DA_improves"] = bool(out["WRF-DA_RMSE_mps"] <= out["WRF_RMSE_mps"])
    out["refined_pair_DA_improves"] = bool(out["SRTM-WRF-DA_RMSE_mps"] <= out["SRTM-WRF_RMSE_mps"])
    out["mean_DA_RMSE_mps"] = float(np.nanmean([out["WRF-DA_RMSE_mps"], out["SRTM-WRF-DA_RMSE_mps"]]))
    out["mean_all_case_RMSE_mps"] = float(np.nanmean([out[f"{c}_RMSE_mps"] for c in CASE_ORDER]))
    return out


def candidate_site2_good_hours(obs: pd.DataFrame, models: Dict[str, pd.DataFrame], not_before: pd.Timestamp) -> pd.DataFrame:
    site = "Site 2"
    h = REPRESENTATIVE_HEIGHT[site]
    common = enforce_common_time_support(site, obs, models, h, "WS")
    common = common[common.index >= not_before]
    if common.empty:
        return pd.DataFrame()
    cadence = _infer_cadence_minutes(common.index)
    if not np.isfinite(cadence) or cadence <= 0:
        return pd.DataFrame()
    n_need = max(2, int(round(60.0 / cadence)))

    rows = []
    for i in range(0, len(common)-n_need+1):
        w = common.iloc[i:i+n_need]
        # Require a truly contiguous nominal 1 h sample set.
        expected_end = w.index[0] + pd.Timedelta(minutes=cadence * n_need)
        actual_end = w.index[-1] + pd.Timedelta(minutes=cadence)
        if abs((actual_end - expected_end).total_seconds()) > 1:
            continue
        row = {
            "site": site,
            "height_m": h,
            "duration": "1h",
            "start_local_UTC8": w.index[0],
            "end_exclusive_local_UTC8": actual_end,
            "n_10min": len(w),
        }
        row.update(_window_metrics(w))
        rows.append(row)
    return pd.DataFrame(rows)


def select_site2_good_hour(candidates: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame()
    d = candidates.dropna(subset=["OBS_std_WS_mps", "mean_DA_RMSE_mps"]).copy()
    if d.empty:
        return pd.DataFrame()
    q = float(d["OBS_std_WS_mps"].quantile(DETAIL_VARIABILITY_QUANTILE))
    dynamic = d[d["OBS_std_WS_mps"] >= q].copy()
    if dynamic.empty:
        dynamic = d.copy()

    both_improve = dynamic[dynamic["baseline_pair_DA_improves"] & dynamic["refined_pair_DA_improves"]].copy()
    if not both_improve.empty:
        pool = both_improve
        rule = (
            f"after adjustment; OBS WS std >= median ({q:.3f} m/s); both DA pairs reduce 1 h RMSE; "
            "minimum mean RMSE of the two DA cases"
        )
    else:
        pool = dynamic
        rule = (
            f"after adjustment; OBS WS std >= median ({q:.3f} m/s); no window met both-pair improvement; "
            "fallback to minimum mean RMSE of the two DA cases"
        )
    chosen = pool.sort_values(["mean_DA_RMSE_mps", "mean_all_case_RMSE_mps", "start_local_UTC8"]).head(1).copy()
    chosen["selection_rule"] = rule
    return chosen


def choose_short_windows(obs_by_site: Dict[str, pd.DataFrame], models_by_site: Dict[str, Dict[str, pd.DataFrame]], adjustment_times: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    selected_rows = []
    candidate_frames = []

    # Site 1: fixed hour from the old manuscript.
    if "Site 1" in obs_by_site:
        common1 = enforce_common_time_support("Site 1", obs_by_site["Site 1"], models_by_site.get("Site 1", {}), REPRESENTATIVE_HEIGHT["Site 1"], "WS")
        s, e = SITE1_SHORT_WINDOW
        if common1.empty:
            w = common1
        else:
            w = common1[(common1.index >= s) & (common1.index < e)]
        if not w.empty:
            row = {
                "site": "Site 1", "height_m": REPRESENTATIVE_HEIGHT["Site 1"], "duration": "1h",
                "start_local_UTC8": s, "end_exclusive_local_UTC8": e, "n_10min": len(w),
                "selection_rule": "predefined well-performing hour retained from the earlier manuscript",
            }
            row.update(_window_metrics(w))
            selected_rows.append(row)

    # Site 2: keep the objective candidate table for diagnostics, but use the
    # user-selected representative period 02:00-03:00 LT in the plotted 1-h figure.
    if "Site 2" in obs_by_site:
        reference = FIRST_ASSIMILATED_OBS_LOCAL["Site 2"]
        not_before = reference
        if adjustment_times is not None and not adjustment_times.empty:
            a = adjustment_times[
                (adjustment_times["site"] == "Site 2") &
                (adjustment_times["variable"] == "WS") &
                (adjustment_times["threshold_reduction_pct"] == MAIN_ADJUSTMENT_THRESHOLD_PCT) &
                (adjustment_times["clean_DA_only_contrast"] == True)
            ]
            vals = pd.to_numeric(a["hours_after_first_assimilated_observation"], errors="coerce").dropna()
            if len(vals):
                not_before = reference + pd.Timedelta(hours=float(vals.max()))
        c = candidate_site2_good_hours(obs_by_site["Site 2"], models_by_site.get("Site 2", {}), not_before)
        if not c.empty:
            c["selection_not_before_local_UTC8"] = not_before
            candidate_frames.append(c)

        common2 = enforce_common_time_support(
            "Site 2", obs_by_site["Site 2"], models_by_site.get("Site 2", {}),
            REPRESENTATIVE_HEIGHT["Site 2"], "WS"
        )
        s, e = SITE2_SHORT_WINDOW
        w = common2[(common2.index >= s) & (common2.index < e)] if not common2.empty else common2
        if not w.empty:
            row = {
                "site": "Site 2", "height_m": REPRESENTATIVE_HEIGHT["Site 2"], "duration": "1h",
                "start_local_UTC8": s, "end_exclusive_local_UTC8": e, "n_10min": len(w),
                "selection_rule": "predefined representative dynamically varying hour",
            }
            row.update(_window_metrics(w))
            selected_rows.append(row)

    candidates = pd.concat(candidate_frames, ignore_index=True) if candidate_frames else pd.DataFrame()
    selected = pd.DataFrame(selected_rows)
    return candidates, selected


def extract_selected_window_common(site: str, obs: pd.DataFrame, models: Dict[str, pd.DataFrame], selected_row: pd.Series, variable: str = "WS") -> pd.DataFrame:
    h = REPRESENTATIVE_HEIGHT[site]
    common = enforce_common_time_support(site, obs, models, h, variable)
    start = pd.Timestamp(selected_row["start_local_UTC8"])
    end = pd.Timestamp(selected_row["end_exclusive_local_UTC8"])
    return common[(common.index >= start) & (common.index < end)].copy()


# =============================================================================
# 10. FIGURE HELPERS
# =============================================================================

def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.08, facecolor="white")
    if SAVE_PNG:
        fig.savefig(OUTPUT_DIR / f"{stem}.png", dpi=PNG_DPI, **kw)
    if SAVE_PDF:
        fig.savefig(OUTPUT_DIR / f"{stem}.pdf", **kw)
    if SAVE_SVG:
        fig.savefig(OUTPUT_DIR / f"{stem}.svg", **kw)
    plt.close(fig)


def setup_time_axis(ax: plt.Axes, minticks: int = 4, maxticks: int = 8) -> None:
    loc = mdates.AutoDateLocator(minticks=minticks, maxticks=maxticks)
    fmt = mdates.ConciseDateFormatter(loc)
    fmt.offset_formats = ["", "", "", "", "", ""]
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.get_offset_text().set_visible(False)
    ax.grid(True, axis="y", alpha=0.20, linewidth=0.55)
    ax.tick_params(direction="out", length=4.0, width=0.9)


def add_panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(0.012, 0.982, text, transform=ax.transAxes, ha="left", va="top", fontweight="bold", fontsize=13.2,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.5), zorder=20)


def _bar_labels(ax: plt.Axes, bars, fmt: str) -> None:
    vals = [b.get_height() for b in bars]
    labels = [fmt.format(v) if np.isfinite(v) else "" for v in vals]
    ax.bar_label(bars, labels=labels, padding=2, fontsize=8.8, rotation=0)


# =============================================================================
# 11. MAIN FIGURES
# =============================================================================

def plot_fig4_full_period_temporal(obs_by_site: Dict[str, pd.DataFrame], models_by_site: Dict[str, Dict[str, pd.DataFrame]]) -> None:
    # Wider and slightly shorter panels for the paper-style multi-panel layout.
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 5.9), sharex="row")
    letters = ["(a)", "(b)", "(c)", "(d)"]
    k = 0
    for r, site in enumerate(("Site 1", "Site 2")):
        h = MAIN_FIGURE_HEIGHT[site]
        obs = obs_by_site.get(site, pd.DataFrame())
        models = models_by_site.get(site, {})

        # Wind speed: each source keeps its own REAL support; OBS gets a ±1 std band.
        ax = axes[r, 0]
        obs_ws_col = f"OBS_WS_{h}"
        obs_ws_std_col = f"OBS_WS_STD_{h}"
        if obs.empty or obs_ws_col not in obs.columns:
            ax.text(0.5, 0.5, "No OBS data", transform=ax.transAxes, ha="center", va="center")
        else:
            obs_cols = [obs_ws_col] + ([obs_ws_std_col] if obs_ws_std_col in obs.columns else [])
            d_obs = clip_to_evaluation_window(obs[obs_cols].dropna(subset=[obs_ws_col]), site)
            s_obs = d_obs[obs_ws_col]
            s_obs_std = d_obs[obs_ws_std_col] if obs_ws_std_col in d_obs.columns else None
            _plot_obs_line_and_band(ax, s_obs.index, s_obs, s_obs_std)
            for case in CASE_ORDER:
                dcase = models.get(case, pd.DataFrame())
                col = f"{case}_WS_{h}"
                if col in dcase.columns:
                    s_case = clip_to_evaluation_window(dcase[[col]].dropna(), site)[col]
                    ax.plot(s_case.index, s_case.to_numpy(), label=case, zorder=4, **CASE_STYLE[case])
        ax.set_ylabel("WS (m s$^{-1}$)")
        ax.set_xlim(*EVALUATION_WINDOWS[site])
        setup_time_axis(ax)
        add_panel_label(ax, f"{letters[k]} {site}, {h} m")
        k += 1

        # Wind direction: Site 1 keeps north centered; Site 2 uses south centered.
        ax = axes[r, 1]
        obs_wd_col = f"OBS_WD_{h}"
        obs_wd_std_col = f"OBS_WD_STD_{h}"
        wd_center = "S" if site == "Site 2" else "N"
        wd_transform = lambda arr, center=wd_center: wd_plot_shift_deg(arr, center=center)
        if obs.empty or obs_wd_col not in obs.columns:
            ax.text(0.5, 0.5, "No OBS data", transform=ax.transAxes, ha="center", va="center")
        else:
            obs_cols = [obs_wd_col] + ([obs_wd_std_col] if obs_wd_std_col in obs.columns else [])
            d_obs = clip_to_evaluation_window(obs[obs_cols].dropna(subset=[obs_wd_col]), site)
            s_obs = d_obs[obs_wd_col]
            s_obs_std = d_obs[obs_wd_std_col] if obs_wd_std_col in d_obs.columns else None
            _plot_obs_line_and_band(ax, s_obs.index, s_obs, s_obs_std, transform=wd_transform)
            for case in CASE_ORDER:
                dcase = models.get(case, pd.DataFrame())
                col = f"{case}_WD_{h}"
                if col in dcase.columns:
                    s_case = clip_to_evaluation_window(dcase[[col]].dropna(), site)[col]
                    ax.plot(s_case.index, wd_transform(s_case.to_numpy()), label=case, zorder=4, **CASE_STYLE[case])
        setup_shifted_wd_axis(ax, center=wd_center)
        ax.set_xlim(*EVALUATION_WINDOWS[site])
        setup_time_axis(ax)
        add_panel_label(ax, f"{letters[k]} {site}, {h} m")
        k += 1

    axes[0, 0].set_title("Wind speed")
    axes[0, 1].set_title("Wind direction")
    axes[-1, 0].set_xlabel("Local time (UTC+8)")
    axes[-1, 1].set_xlabel("Local time (UTC+8)")
    fig.legend(handles=case_legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=5,
               frameon=False, columnspacing=1.25, handlelength=2.25)
    fig.subplots_adjust(left=0.075, right=0.988, bottom=0.11, top=0.86, hspace=0.30, wspace=0.22)
    save_figure(fig, "Fig_4_full_period_temporal_response")



def plot_site_three_height_temporal_response(
    site: str,
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
) -> None:
    """Additional full-period temporal-response figure for one site at 3 heights.

    Rows are the lowest LiDAR height, the representative height used in Fig. 4,
    and the highest LiDAR height. Columns are wind speed and wind direction.
    The original Fig. 4 is intentionally unchanged.
    """
    if site not in SITE_HEIGHTS:
        return

    heights_all = list(SITE_HEIGHTS[site])
    if not heights_all:
        return

    h_low = int(min(heights_all))
    h_mid = int(MAIN_FIGURE_HEIGHT[site])
    h_high = int(max(heights_all))
    heights = [h_low, h_mid, h_high]

    obs = obs_by_site.get(site, pd.DataFrame())
    models = models_by_site.get(site, {})

    # Use one common WS y-range across the three heights within each site.
    # Site 1 and Site 2 are allowed to have different ranges; the goal is fair
    # vertical comparison within each site.  The OBS upper uncertainty envelope
    # is included so the shaded band is not clipped.
    ws_max_candidates: List[float] = []
    for h in heights:
        obs_ws_col = f"OBS_WS_{h}"
        obs_ws_std_col = f"OBS_WS_STD_{h}"
        if not obs.empty and obs_ws_col in obs.columns:
            s = pd.to_numeric(obs[obs_ws_col], errors="coerce")
            if obs_ws_std_col in obs.columns:
                sd = pd.to_numeric(obs[obs_ws_std_col], errors="coerce").reindex(s.index)
                upper = s + sd
            else:
                upper = s
            vals = upper.to_numpy(dtype=float)
            if np.isfinite(vals).any():
                ws_max_candidates.append(float(np.nanmax(vals)))
        for case in CASE_ORDER:
            dcase = models.get(case, pd.DataFrame())
            col = f"{case}_WS_{h}"
            if col in dcase.columns:
                vals = pd.to_numeric(dcase[col], errors="coerce").to_numpy(dtype=float)
                if np.isfinite(vals).any():
                    ws_max_candidates.append(float(np.nanmax(vals)))

    if ws_max_candidates:
        raw_ws_max = max(ws_max_candidates)
        # Small headroom, then round to a readable site-specific upper limit.
        padded = max(1.0, raw_ws_max * 1.05)
        step = 2.0 if padded <= 20.0 else 5.0
        ws_ylim = (0.0, float(np.ceil(padded / step) * step))
    else:
        ws_ylim = (0.0, 1.0)

    fig, axes = plt.subplots(
        3, 2,
        figsize=(12.8, 8.8),
        sharex=True,
        constrained_layout=False,
    )
    letters = [['(a)', '(b)'], ['(c)', '(d)'], ['(e)', '(f)']]

    for r, h in enumerate(heights):
        # -------------------------------------------------------------
        # Wind speed
        # -------------------------------------------------------------
        ax = axes[r, 0]
        obs_ws_col = f"OBS_WS_{h}"
        obs_ws_std_col = f"OBS_WS_STD_{h}"

        if obs.empty or obs_ws_col not in obs.columns:
            ax.text(0.5, 0.5, "No OBS data", transform=ax.transAxes,
                    ha="center", va="center")
        else:
            obs_cols = [obs_ws_col] + ([obs_ws_std_col] if obs_ws_std_col in obs.columns else [])
            d_obs = clip_to_evaluation_window(
                obs[obs_cols].dropna(subset=[obs_ws_col]), site
            )
            s_obs = d_obs[obs_ws_col]
            s_obs_std = d_obs[obs_ws_std_col] if obs_ws_std_col in d_obs.columns else None
            _plot_obs_line_and_band(ax, s_obs.index, s_obs, s_obs_std)

            for case in CASE_ORDER:
                dcase = models.get(case, pd.DataFrame())
                col = f"{case}_WS_{h}"
                if col in dcase.columns:
                    s_case = clip_to_evaluation_window(
                        dcase[[col]].dropna(), site
                    )[col]
                    ax.plot(
                        s_case.index, s_case.to_numpy(),
                        label=case, zorder=4, **CASE_STYLE[case]
                    )

        ax.set_ylabel("WS (m s$^{-1}$)")
        ax.set_ylim(*ws_ylim)
        ax.set_xlim(*EVALUATION_WINDOWS[site])
        setup_time_axis(ax)
        add_panel_label(ax, f"{letters[r][0]} {h} m")
        ax.grid(True, alpha=0.16, linewidth=0.5)

        # -------------------------------------------------------------
        # Wind direction
        # -------------------------------------------------------------
        ax = axes[r, 1]
        obs_wd_col = f"OBS_WD_{h}"
        obs_wd_std_col = f"OBS_WD_STD_{h}"
        wd_center = "S" if site == "Site 2" else "N"
        wd_transform = lambda arr, center=wd_center: wd_plot_shift_deg(arr, center=center)

        if obs.empty or obs_wd_col not in obs.columns:
            ax.text(0.5, 0.5, "No OBS data", transform=ax.transAxes,
                    ha="center", va="center")
        else:
            obs_cols = [obs_wd_col] + ([obs_wd_std_col] if obs_wd_std_col in obs.columns else [])
            d_obs = clip_to_evaluation_window(
                obs[obs_cols].dropna(subset=[obs_wd_col]), site
            )
            s_obs = d_obs[obs_wd_col]
            s_obs_std = d_obs[obs_wd_std_col] if obs_wd_std_col in d_obs.columns else None
            _plot_obs_line_and_band(
                ax, s_obs.index, s_obs, s_obs_std, transform=wd_transform
            )

            for case in CASE_ORDER:
                dcase = models.get(case, pd.DataFrame())
                col = f"{case}_WD_{h}"
                if col in dcase.columns:
                    s_case = clip_to_evaluation_window(
                        dcase[[col]].dropna(), site
                    )[col]
                    ax.plot(
                        s_case.index, wd_transform(s_case.to_numpy()),
                        label=case, zorder=4, **CASE_STYLE[case]
                    )

        setup_shifted_wd_axis(ax, center=wd_center)
        ax.set_ylim(0.0, 360.0)  # identical WD range for all three heights
        ax.set_xlim(*EVALUATION_WINDOWS[site])
        setup_time_axis(ax)
        add_panel_label(ax, f"{letters[r][1]} {h} m")
        ax.grid(True, alpha=0.16, linewidth=0.5)

    axes[0, 0].set_title("Wind speed")
    axes[0, 1].set_title("Wind direction")
    axes[-1, 0].set_xlabel("Local time (UTC+8)")
    axes[-1, 1].set_xlabel("Local time (UTC+8)")

    fig.suptitle(
        f"{site}: full-period temporal response at low, representative, and high levels",
        y=0.965, fontsize=15.2,
    )
    fig.legend(
        handles=case_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=5,
        frameon=False,
        columnspacing=1.25,
        handlelength=2.25,
    )
    fig.subplots_adjust(
        left=0.075, right=0.988, bottom=0.075, top=0.84,
        hspace=0.28, wspace=0.22,
    )

    site_tag = site.replace(" ", "")
    save_figure(
        fig,
        f"Fig_4_{site_tag}_three_heights_full_period_temporal_response"
    )



# =============================================================================
# ADDITIONAL FIGURE - DIURNAL ERROR BOXPLOTS AT REPRESENTATIVE HEIGHT
# =============================================================================

def build_diurnal_error_boxplot_samples(
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Build hourly error distributions across LiDAR heights for four cases.

    IMPORTANT IMPLEMENTATION DETAIL
    -------------------------------
    Site 2 OBS values are first placed on the nominal MATLAB 10-min block clock
    (00:00, 00:10, ..., 23:40).  This removes only the known ±1-s instrument
    timestamp-label jitter; it does NOT alter, interpolate, or fill the OBS values.

    The hourly-boxplot logic is:
      1) At EACH height, use enforce_common_time_support(), so OBS + all four model
         cases share exactly the same timestamps at that height (no asof/nearest
         matching and no case-specific support).
      2) Within each local hour, compute one height-specific error metric on those
         exact common timestamps:
            WS -> RMSE
            WD -> circular RMSE (cRMSE)
      3) For each site/hour/case, the boxplot is formed from the height-specific
         hourly RMSE/cRMSE values across all heights that have valid support in
         that hour.

    This preserves four-case fairness at every height while avoiding the false
    whole-profile truncation caused by a global cross-height timestamp intersection.
    No multi-height mean is taken.
    """
    rows = []

    for site in ('Site 1', 'Site 2'):
        if site not in obs_by_site:
            continue
        obs = obs_by_site[site]
        models = models_by_site.get(site, {})
        if not models:
            continue

        heights = [int(h) for h in SITE_HEIGHTS[site]]

        for var in ('WS', 'WD'):
            for h in heights:
                d = enforce_common_time_support(site, obs, models, h, var)
                if d.empty:
                    continue

                required_cols = ['OBS'] + [c for c in CASE_ORDER if c in d.columns]
                d = d.dropna(subset=required_cols).sort_index()
                if d.empty:
                    continue

                obs_v_all = pd.to_numeric(d['OBS'], errors='coerce').to_numpy(dtype=float)
                local_hours = d.index.hour.to_numpy(dtype=int)

                for case in CASE_ORDER:
                    if case not in d.columns:
                        continue
                    sim_v_all = pd.to_numeric(d[case], errors='coerce').to_numpy(dtype=float)

                    if var == 'WS':
                        point_err_all = sim_v_all - obs_v_all
                        metric_name = 'Hourly WS RMSE across exact common 10-min samples'
                        unit = 'm s^-1'
                    else:
                        point_err_all = angular_difference_deg(sim_v_all, obs_v_all)
                        metric_name = 'Hourly WD circular RMSE across exact common 10-min samples'
                        unit = 'deg'

                    for hour in range(24):
                        mask = (local_hours == hour) & np.isfinite(point_err_all)
                        vals = point_err_all[mask]
                        if vals.size == 0:
                            continue

                        hourly_rmse = float(np.sqrt(np.nanmean(vals ** 2)))
                        hour_times = d.index[mask]
                        rows.append({
                            'site': site,
                            'height_m': int(h),
                            'variable': var,
                            'case': case,
                            'local_hour': int(hour),
                            'hourly_error': hourly_rmse,
                            'N_10min_samples': int(vals.size),
                            'hour_first_timestamp_local_UTC8': hour_times.min(),
                            'hour_last_timestamp_local_UTC8': hour_times.max(),
                            'height_common_start_local_UTC8': d.index.min(),
                            'height_common_end_local_UTC8': d.index.max(),
                            'N_height_common_timestamps': int(len(d)),
                            'error_metric': metric_name,
                            'unit': unit,
                        })

    return pd.DataFrame(rows)


def summarize_diurnal_error_boxplot_samples(samples: pd.DataFrame) -> pd.DataFrame:
    """Summary of the hourly distributions across available LiDAR heights."""
    if samples is None or samples.empty:
        return pd.DataFrame()

    def _q25(x):
        return float(np.nanpercentile(np.asarray(x, dtype=float), 25.0))

    def _q75(x):
        return float(np.nanpercentile(np.asarray(x, dtype=float), 75.0))

    return (
        samples
        .groupby(['site', 'variable', 'case', 'local_hour'], as_index=False)
        .agg(
            N_heights=('height_m', 'nunique'),
            median=('hourly_error', 'median'),
            mean=('hourly_error', 'mean'),
            q25=('hourly_error', _q25),
            q75=('hourly_error', _q75),
            min=('hourly_error', 'min'),
            max=('hourly_error', 'max'),
            total_10min_samples=('N_10min_samples', 'sum'),
            min_10min_samples_per_height=('N_10min_samples', 'min'),
            max_10min_samples_per_height=('N_10min_samples', 'max'),
        )
    )


def build_diurnal_error_coverage_audit(samples: pd.DataFrame) -> pd.DataFrame:
    """Audit hourly height coverage used by the boxplots.

    Because each height first uses exact OBS+four-case common support, N_heights
    should be identical for the four cases within a site/variable/hour.  The audit
    makes any incomplete hour explicit instead of silently truncating the figure.
    """
    if samples is None or samples.empty:
        return pd.DataFrame()

    rows = []
    for (site, var, hour), g in samples.groupby(['site', 'variable', 'local_hour'], sort=True):
        expected = len(SITE_HEIGHTS[site])
        case_counts = {
            case: int(g.loc[g['case'] == case, 'height_m'].nunique())
            for case in CASE_ORDER
        }
        heights_union = sorted(set(pd.to_numeric(g['height_m'], errors='coerce').dropna().astype(int)))
        missing = [int(h) for h in SITE_HEIGHTS[site] if int(h) not in heights_union]
        rows.append({
            'site': site,
            'variable': var,
            'local_hour': int(hour),
            'expected_heights': int(expected),
            'WRF_N_heights': case_counts.get('WRF', 0),
            'WRF_DA_N_heights': case_counts.get('WRF-DA', 0),
            'SRTM_WRF_N_heights': case_counts.get('SRTM-WRF', 0),
            'SRTM_WRF_DA_N_heights': case_counts.get('SRTM-WRF-DA', 0),
            'all_cases_have_expected_heights': all(v == expected for v in case_counts.values()),
            'heights_present_union': ';'.join(map(str, heights_union)),
            'missing_heights_union': ';'.join(map(str, missing)),
            'min_10min_samples_per_height_case': int(g['N_10min_samples'].min()) if len(g) else 0,
            'max_10min_samples_per_height_case': int(g['N_10min_samples'].max()) if len(g) else 0,
        })
    return pd.DataFrame(rows)


def _plot_consecutive_hourly_medians(ax, x: list, y: list, *, color: str) -> None:
    """Connect medians only across consecutive hours; never bridge data gaps."""
    if not x:
        return
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    order = np.argsort(x_arr)
    x_arr = x_arr[order]
    y_arr = y_arr[order]

    if len(x_arr) == 1:
        ax.plot(x_arr, y_arr, color=color, marker='o', markersize=2.2,
                linestyle='None', alpha=0.95, zorder=3)
        return

    # Offset positions differ by case but consecutive local hours still differ by 1.
    cuts = np.where(np.diff(x_arr) > 1.01)[0] + 1
    for xx, yy in zip(np.split(x_arr, cuts), np.split(y_arr, cuts)):
        ax.plot(xx, yy, color=color, linewidth=1.20, marker='o',
                markersize=2.2, alpha=0.95, zorder=3)


def plot_diurnal_error_boxplots(samples: pd.DataFrame) -> None:
    """2x2 hourly boxplots; each box is a distribution across LiDAR heights.

    At each height, OBS + all four cases use exact common timestamps.  The box at
    a given hour contains the height-specific hourly RMSE/cRMSE values available
    for that hour.  Missing height/hour combinations are not fabricated.
    """
    if samples is None or samples.empty:
        warnings.warn('Hourly all-height error boxplot skipped because no samples were available.')
        return

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.9), constrained_layout=False)
    panel_map = [
        ('Site 1', 'WS', axes[0, 0], '(a)'),
        ('Site 1', 'WD', axes[0, 1], '(b)'),
        ('Site 2', 'WS', axes[1, 0], '(c)'),
        ('Site 2', 'WD', axes[1, 1], '(d)'),
    ]

    offsets = {
        'WRF': -0.30,
        'WRF-DA': -0.10,
        'SRTM-WRF': 0.10,
        'SRTM-WRF-DA': 0.30,
    }
    box_width = 0.16

    for site, var, ax, letter in panel_map:
        d = samples[(samples['site'] == site) & (samples['variable'] == var)].copy()
        if d.empty:
            ax.text(0.5, 0.5, 'No common-support data', transform=ax.transAxes,
                    ha='center', va='center')
            add_panel_label(ax, letter)
            continue

        expected_heights = len(SITE_HEIGHTS[site])
        incomplete_hours = []

        for hour in range(24):
            gh = d[d['local_hour'] == hour]
            if gh.empty:
                incomplete_hours.append(hour)
                continue
            # Since every height is built from strict four-case common support,
            # all four cases should have the same height count. Keep an explicit
            # check so a future code/path change cannot silently break fairness.
            counts = [int(gh.loc[gh['case'] == case, 'height_m'].nunique()) for case in CASE_ORDER]
            if len(set(counts)) != 1:
                warnings.warn(
                    f'Hourly boxplot {site} {var} {hour:02d}:00 has unequal height counts '
                    f'across cases: {dict(zip(CASE_ORDER, counts))}. The figure uses the '
                    f'available values, but inspect the coverage audit.'
                )
            if min(counts) < expected_heights:
                incomplete_hours.append(hour)

        if incomplete_hours:
            warnings.warn(
                f'Hourly boxplot {site} {var}: not all {expected_heights} heights are '
                f'available in hours {sorted(set(incomplete_hours))}. No data are padded; '
                f'see 3_1_hourly_all_height_coverage_audit.csv.'
            )

        for case in CASE_ORDER:
            color = CASE_STYLE[case]['color']
            positions = []
            data_groups = []
            med_x = []
            med_y = []

            for hour in range(24):
                vals = d[(d['case'] == case) & (d['local_hour'] == hour)]['hourly_error'].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue

                pos = hour + offsets[case]
                positions.append(pos)
                data_groups.append(vals)
                med_x.append(pos)
                med_y.append(float(np.nanmedian(vals)))

            if data_groups:
                bp = ax.boxplot(
                    data_groups,
                    positions=positions,
                    widths=box_width,
                    patch_artist=True,
                    showfliers=False,
                    whis=1.5,
                    manage_ticks=False,
                    zorder=2,
                    medianprops=dict(color='black', linewidth=0.75),
                    whiskerprops=dict(color=color, linewidth=0.75),
                    capprops=dict(color=color, linewidth=0.75),
                    boxprops=dict(edgecolor=color, linewidth=0.85),
                )
                for patch in bp['boxes']:
                    patch.set_facecolor(color)
                    patch.set_alpha(0.30)

                # Visual guide only; do not draw a misleading line across missing hours.
                _plot_consecutive_hourly_medians(ax, med_x, med_y, color=color)

        ax.set_xlim(-0.7, 23.7)
        ax.set_xticks(np.arange(0, 24, 3))
        ax.set_xticklabels([f'{hh:02d}:00' for hh in range(0, 24, 3)])
        ax.grid(True, axis='y', alpha=0.18, linewidth=0.5)
        ax.grid(True, axis='x', alpha=0.08, linewidth=0.4)

        if var == 'WS':
            ax.set_ylabel('Hourly WS RMSE (m s$^{-1}$)')
            ax.set_title(f'{site} — Wind speed')
        else:
            ax.set_ylabel('Hourly WD cRMSE (°)')
            ax.set_title(f'{site} — Wind direction')

        add_panel_label(ax, letter)

    axes[1, 0].set_xlabel('Local time (UTC+8)')
    axes[1, 1].set_xlabel('Local time (UTC+8)')

    legend_handles = [
        Patch(
            facecolor=CASE_STYLE[case]['color'],
            edgecolor=CASE_STYLE[case]['color'],
            alpha=0.34,
            label=case,
        )
        for case in CASE_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.985),
        ncol=4,
        frameon=False,
        columnspacing=1.5,
        handlelength=1.8,
    )
    fig.suptitle(
        'Hourly error distributions across LiDAR heights',
        y=0.995, fontsize=15.0,
    )
    fig.subplots_adjust(
        left=0.075, right=0.985, bottom=0.095, top=0.88,
        hspace=0.34, wspace=0.25,
    )
    save_figure(fig, 'Fig_6B_hourly_all_height_error_boxplots')


def plot_fig5_error_metrics_only(summary: pd.DataFrame) -> None:
    """Fig. 5: 2×2 all-height error metrics with correlation merged into each panel.

    Rows: Site 1 / Site 2.
    Columns: wind speed / wind direction.

    In each panel:
      - MAE (or cMAE) and RMSE (or cRMSE) use the left y-axis.
      - Pearson r (WS) or circular r (WD) is shown as a third bar using the right y-axis.
    """
    if summary.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), constrained_layout=False)
    letters = [["(a)", "(b)"], ["(c)", "(d)"]]
    x = np.arange(len(CASE_ORDER), dtype=float)
    width = 0.23

    for r, site in enumerate(("Site 1", "Site 2")):
        g = summary[summary["site"] == site].set_index("case").reindex(CASE_ORDER)

        for c, variable in enumerate(("WS", "WD")):
            ax = axes[r, c]
            ax_r = ax.twinx()

            if variable == "WS":
                mae_col = "WS_MAE_mps_mean_across_heights"
                rmse_col = "WS_RMSE_mps_mean_across_heights"
                mae_sd = "WS_MAE_mps_sd_across_heights"
                rmse_sd = "WS_RMSE_mps_sd_across_heights"
                r_col = "WS_Pearson_r_Fisher_mean"
                ylabel = "WS error (m s$^{-1}$)"
                title = "Wind speed"
                err_fmt = "{:.2f}"
                r_color = METRIC_COLORS["WS_r"]
            else:
                mae_col = "WD_cMAE_deg_mean_across_heights"
                rmse_col = "WD_cRMSE_deg_mean_across_heights"
                mae_sd = "WD_cMAE_deg_sd_across_heights"
                rmse_sd = "WD_cRMSE_deg_sd_across_heights"
                r_col = "WD_circular_r_Fisher_mean"
                ylabel = "WD circular error (°)"
                title = "Wind direction"
                err_fmt = "{:.1f}"
                r_color = METRIC_COLORS["WD_r"]

            b1 = ax.bar(
                x - width, g[mae_col], width,
                yerr=g[mae_sd], capsize=3.0,
                color=METRIC_COLORS["MAE"],
                edgecolor="black", linewidth=0.55, zorder=3,
            )
            b2 = ax.bar(
                x, g[rmse_col], width,
                yerr=g[rmse_sd], capsize=3.0,
                color=METRIC_COLORS["RMSE"],
                edgecolor="black", linewidth=0.55, zorder=3,
            )
            br = ax_r.bar(
                x + width, g[r_col], width,
                color=r_color,
                edgecolor="black", linewidth=0.55, alpha=0.90, zorder=4,
            )

            _bar_labels(ax, b1, err_fmt)
            _bar_labels(ax, b2, err_fmt)

            r_vals = [bar.get_height() for bar in br]
            r_labels = [f"{v:.2f}" if np.isfinite(v) else "" for v in r_vals]
            ax_r.bar_label(br, labels=r_labels, padding=2, fontsize=8.6)

            ax_r.set_ylim(-1.05, 1.05)
            ax_r.axhline(0.0, color="0.25", linewidth=0.70, zorder=1)
            if c == 1:
                ax_r.set_ylabel("Correlation coefficient")
            ax_r.tick_params(direction="out", length=3.8, width=0.85, colors=r_color)

            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.set_xticks(x)
            ax.set_xticklabels(CASE_ORDER, rotation=18, ha="right")
            ax.grid(True, axis="y", alpha=0.20, linewidth=0.55)
            ax.tick_params(direction="out", length=4.0, width=0.9)
            ax.margins(y=0.18)
            add_panel_label(ax, f"{letters[r][c]} {site}")

    handles = [
        Patch(facecolor=METRIC_COLORS["MAE"], edgecolor="black", label="MAE / cMAE"),
        Patch(facecolor=METRIC_COLORS["RMSE"], edgecolor="black", label="RMSE / cRMSE"),
        Patch(facecolor=METRIC_COLORS["WS_r"], edgecolor="black", label="WS Pearson r"),
        Patch(facecolor=METRIC_COLORS["WD_r"], edgecolor="black", label="WD circular r"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center", bbox_to_anchor=(0.5, 0.992),
        ncol=4, frameon=False, columnspacing=1.5, handlelength=1.6,
    )
    fig.subplots_adjust(
        left=0.075, right=0.925, bottom=0.13, top=0.88,
        hspace=0.42, wspace=0.34,
    )
    save_figure(fig, "Fig_5_error_metrics_and_correlations_2x2")

def plot_fig5_combined_metrics_and_da_improvement(summary: pd.DataFrame, improvements: pd.DataFrame) -> None:
    """Fig. 5: 2×4 layout.

    Top row: absolute all-height metrics in four 2×2-style panels
             (Site 1 WS, Site 1 WD, Site 2 WS, Site 2 WD), where
             MAE + RMSE stay on the left y-axis and correlation r is
             merged into the same panel as a BAR referenced to the right y-axis.
    Bottom row: height-resolved DA improvement relative to the corresponding no-DA run.
    """
    if summary.empty:
        return

    fig, axes = plt.subplots(2, 4, figsize=(17.4, 7.9), constrained_layout=False)
    letters = iter([f"({chr(ord('a') + i)})" for i in range(8)])
    x = np.arange(len(CASE_ORDER), dtype=float)
    width = 0.23

    pair_specs = [
        ("WRF -> WRF-DA", "WRF-DA"),
        ("SRTM-WRF -> SRTM-WRF-DA", "SRTM-WRF-DA"),
    ]

    top_specs = [
        ("Site 1", "WS"),
        ("Site 1", "WD"),
        ("Site 2", "WS"),
        ("Site 2", "WD"),
    ]

    for c, (site, variable) in enumerate(top_specs):
        ax = axes[0, c]
        ax_r = ax.twinx()
        g = summary[summary["site"] == site].set_index("case").reindex(CASE_ORDER)

        if variable == "WS":
            mae_col = "WS_MAE_mps_mean_across_heights"
            rmse_col = "WS_RMSE_mps_mean_across_heights"
            mae_sd = "WS_MAE_mps_sd_across_heights"
            rmse_sd = "WS_RMSE_mps_sd_across_heights"
            r_col = "WS_Pearson_r_Fisher_mean"
            ylabel = "WS error (m s$^{-1}$)"
            title = f"{site} wind speed"
            err_fmt = "{:.2f}"
            r_color = METRIC_COLORS["WS_r"]
            r_label = "WS Pearson r"
        else:
            mae_col = "WD_cMAE_deg_mean_across_heights"
            rmse_col = "WD_cRMSE_deg_mean_across_heights"
            mae_sd = "WD_cMAE_deg_sd_across_heights"
            rmse_sd = "WD_cRMSE_deg_sd_across_heights"
            r_col = "WD_circular_r_Fisher_mean"
            ylabel = "WD circular error (°)"
            title = f"{site} wind direction"
            err_fmt = "{:.1f}"
            r_color = METRIC_COLORS["WD_r"]
            r_label = "WD circular r"

        if g[[mae_col, rmse_col]].notna().any().any():
            b1 = ax.bar(
                x - width, g[mae_col], width,
                yerr=g[mae_sd], capsize=3.0,
                color=METRIC_COLORS["MAE"], edgecolor="black", linewidth=0.55,
                zorder=3,
            )
            b2 = ax.bar(
                x, g[rmse_col], width,
                yerr=g[rmse_sd], capsize=3.0,
                color=METRIC_COLORS["RMSE"], edgecolor="black", linewidth=0.55,
                zorder=3,
            )
            _bar_labels(ax, b1, err_fmt)
            _bar_labels(ax, b2, err_fmt)
        else:
            ax.text(0.5, 0.5, "No common four-case data", transform=ax.transAxes, ha="center", va="center")

        # r merged into the same panel as a BAR on the right axis
        if r_col in g.columns and pd.to_numeric(g[r_col], errors="coerce").notna().any():
            b3 = ax_r.bar(
                x + width, g[r_col], width,
                color=r_color, edgecolor="black", linewidth=0.55, alpha=0.88,
                zorder=4,
            )
            vals = [bar.get_height() for bar in b3]
            labels = [f"{v:.2f}" if np.isfinite(v) else "" for v in vals]
            ax_r.bar_label(b3, labels=labels, padding=2, fontsize=8.5)
        ax_r.set_ylim(-0.25, 1.02)
        ax_r.axhline(0.0, color="0.25", linewidth=0.75, zorder=1)
        ax_r.set_ylabel("Correlation coefficient" if c in (1, 3) else "")
        ax_r.tick_params(direction="out", length=3.8, width=0.85, colors=r_color)

        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(CASE_ORDER, rotation=18, ha="right")
        ax.grid(True, axis="y", alpha=0.20, linewidth=0.55)
        ax.tick_params(direction="out", length=4.0, width=0.9)
        ax.margins(y=0.18)
        add_panel_label(ax, f"{next(letters)}")
        if c == 0:
            ax.text(0.98, 0.95, r_label, transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.6, color=r_color)
        elif c == 1:
            ax.text(0.98, 0.95, r_label, transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.6, color=r_color)
        elif c == 2:
            ax.text(0.98, 0.95, r_label, transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.6, color=r_color)
        else:
            ax.text(0.98, 0.95, r_label, transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.6, color=r_color)

    bottom_specs = [
        ("Site 1", "WS_RMSE_reduction_pct", "WS RMSE reduction (%)", "Site 1 WS improvement"),
        ("Site 1", "WD_cRMSE_reduction_pct", "WD cRMSE reduction (%)", "Site 1 WD improvement"),
        ("Site 2", "WS_RMSE_reduction_pct", "WS RMSE reduction (%)", "Site 2 WS improvement"),
        ("Site 2", "WD_cRMSE_reduction_pct", "WD cRMSE reduction (%)", "Site 2 WD improvement"),
    ]

    for c, (site, metric_col, ylabel, title) in enumerate(bottom_specs):
        ax = axes[1, c]
        gsite = improvements[improvements["site"] == site] if not improvements.empty else pd.DataFrame()
        if gsite.empty or metric_col not in gsite.columns:
            ax.text(0.5, 0.5, "No DA-improvement data", transform=ax.transAxes, ha="center", va="center")
        else:
            for comparison, da_case in pair_specs:
                g = gsite[gsite["comparison"] == comparison].sort_values("height_m")
                if g.empty:
                    continue
                line_style = dict(CASE_STYLE[da_case])
                line_style.update(marker="o", markersize=5.0, linewidth=1.8)
                ax.plot(
                    g["height_m"], g[metric_col],
                    label=comparison, zorder=4,
                    **line_style,
                )
            ax.axhline(0.0, color="0.35", linewidth=0.9)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("LiDAR height (m)")
        ax.grid(True, alpha=0.20, linewidth=0.55)
        ax.tick_params(direction="out", length=4.0, width=0.9)
        add_panel_label(ax, f"{next(letters)}")

    handles = [
        Patch(facecolor=METRIC_COLORS["MAE"], edgecolor="black", label="MAE / cMAE"),
        Patch(facecolor=METRIC_COLORS["RMSE"], edgecolor="black", label="RMSE / cRMSE"),
        Patch(facecolor=METRIC_COLORS["WS_r"], edgecolor="black", label="WS Pearson r"),
        Patch(facecolor=METRIC_COLORS["WD_r"], edgecolor="black", label="WD circular r"),
        Line2D(
            [0], [0], label="WRF → WRF-DA improvement",
            **{**CASE_STYLE["WRF-DA"], "marker": "o", "linewidth": 1.8},
        ),
        Line2D(
            [0], [0], label="SRTM-WRF → SRTM-WRF-DA improvement",
            **{**CASE_STYLE["SRTM-WRF-DA"], "marker": "o", "linewidth": 1.8},
        ),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.992),
               ncol=6, frameon=False, columnspacing=1.2, handlelength=1.9)
    fig.subplots_adjust(left=0.055, right=0.988, bottom=0.09, top=0.84, hspace=0.42, wspace=0.42)
    save_figure(fig, "Fig_S3_1_combined_metrics_and_DA_improvement_2x4")

def build_raw_selected_hour_data(
    selected_windows: pd.DataFrame,
    obs_by_site: Dict[str, pd.DataFrame],
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Read only the selected one-hour interval at each source's ORIGINAL resolution."""
    out: Dict[str, Dict[str, pd.DataFrame]] = {}
    if selected_windows is None or selected_windows.empty:
        return out

    cfg_lookup = {(cfg.site, cfg.case): cfg for cfg in build_case_configs()}

    # Fig. 6 Site 1 is the fixed Dec-22 selected hour.  Use the user's exact
    # Dec-22 1-h DA directory/segment only, so a missing Dec-21 historical raw
    # directory can never suppress this curve.
    da1_fig6_cfg = CaseConfig(
        site="Site 1",
        case="WRF-DA-1h",
        base_dir=YUSHE_WRF_DA_1H_DAY2_DIR,
        segments=[YUSHE_WRF_DA_1H_SEGMENTS[1]],
    )

    for _, row in selected_windows.iterrows():
        site = str(row["site"])
        start = pd.Timestamp(row["start_local_UTC8"])
        end = pd.Timestamp(row["end_exclusive_local_UTC8"])
        h = int(REPRESENTATIVE_HEIGHT[site])
        out[site] = {}

        # OBS at its own original resolution.
        if site == "Site 1":
            obs = obs_by_site.get(site, pd.DataFrame())
            if not obs.empty and f"OBS_WS_{h}" in obs.columns:
                out[site]["OBS"] = obs[(obs.index >= start) & (obs.index < end)][[f"OBS_WS_{h}"]].copy()
        else:
            try:
                out[site]["OBS"] = read_mile_observations_raw_window(start, end, h)
            except Exception as exc:
                warnings.warn(f"Raw Site-2 OBS selected-hour read failed: {exc}")

        # Main four model cases, no averaging.
        for case in CASE_ORDER:
            cfg = cfg_lookup.get((site, case))
            if cfg is None:
                continue
            try:
                d = read_raw_case(cfg, [h], start_local=start, end_local=end, output_prefix=case)
                if not d.empty:
                    out[site][case] = d
            except Exception as exc:
                warnings.warn(f"Raw selected-hour read failed for {site} {case}: {exc}")

        # Site 1 additionally compares the baseline-grid 1 h-DA experiment.
        if site == "Site 1":
            try:
                d = read_raw_case(
                    da1_fig6_cfg, [h], start_local=start, end_local=end,
                    output_prefix="WRF-DA-1h",
                )
                if not d.empty:
                    out[site]["WRF-DA-1h"] = d
                    cadence_s = (
                        np.nan if len(d) < 2
                        else float(np.nanmedian(np.diff(d.index.view("i8"))) / 1e9)
                    )
                    print(
                        f"  Fig.6 Site 1 WRF-DA (1 h) raw: N={len(d)}, "
                        f"time={d.index.min()} .. {d.index.max()}, cadence={cadence_s:.3f} s, "
                        f"dir={YUSHE_WRF_DA_1H_DAY2_DIR}"
                    )
                else:
                    warnings.warn(
                        "Fig.6 Site 1 WRF-DA (1 h) returned zero samples from "
                        f"{YUSHE_WRF_DA_1H_DAY2_DIR} for {start} .. {end}."
                    )
            except Exception as exc:
                warnings.warn(
                    "Raw selected-hour read failed for Site 1 WRF-DA (1 h), "
                    f"Dec-22 directory={YUSHE_WRF_DA_1H_DAY2_DIR}: {exc}"
                )
    return out


def export_raw_selected_hour_data(raw_selected: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    audit = []
    for site, series_map in raw_selected.items():
        h = REPRESENTATIVE_HEIGHT[site]
        pieces = []
        for label, d in series_map.items():
            if d.empty:
                continue
            if label == "OBS":
                col = f"OBS_WS_{h}"
            elif label == "WRF-DA-1h":
                col = f"WRF-DA-1h_WS_{h}"
            else:
                col = f"{label}_WS_{h}"
            if col not in d.columns:
                continue
            s = d[col].rename(label)
            pieces.append(s)
            audit.append({
                "site": site,
                "series": label,
                "height_m": h,
                "n_native_samples_in_selected_hour": int(len(s)),
                "start_local_UTC8": s.index.min(),
                "end_local_UTC8": s.index.max(),
                "native_cadence_s": np.nan if len(s) < 2 else float(np.nanmedian(np.diff(s.index.view("i8"))) / 1e9),
            })
        if pieces:
            joined = pd.concat(pieces, axis=1).sort_index()
            joined.to_csv(
                OUTPUT_DIR / f"3_1_{site.replace(' ', '')}_selected_1h_RAW_resolution.csv",
                encoding="utf-8-sig",
            )
    return pd.DataFrame(audit)


def plot_fig7_selected_1h_raw_response(
    selected_windows: pd.DataFrame,
    raw_selected: Dict[str, Dict[str, pd.DataFrame]],
) -> None:
    """Fig. 7: selected 1 h WS response at each source's native temporal resolution."""
    if selected_windows is None or selected_windows.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8), constrained_layout=False)
    extra_style = dict(color="#7A3E00", linestyle="--", linewidth=2.0)

    for i, site in enumerate(("Site 1", "Site 2")):
        ax = axes[i]
        h = REPRESENTATIVE_HEIGHT[site]
        sel = selected_windows[selected_windows["site"] == site]
        if sel.empty or site not in raw_selected:
            ax.text(0.5, 0.5, "No selected raw-resolution window", transform=ax.transAxes, ha="center", va="center")
            continue
        row = sel.iloc[0]
        start = pd.Timestamp(row["start_local_UTC8"])
        end = pd.Timestamp(row["end_exclusive_local_UTC8"])
        series_map = raw_selected[site]

        if "OBS" in series_map:
            d = series_map["OBS"]
            col = f"OBS_WS_{h}"
            if col in d.columns:
                ax.plot(d.index, d[col], label="OBS", zorder=10, **OBS_STYLE)

        for case in CASE_ORDER:
            d = series_map.get(case, pd.DataFrame())
            col = f"{case}_WS_{h}"
            if not d.empty and col in d.columns:
                # The baseline-grid DA case is the 10-min DA at both sites.
                # Keep one identical label so the merged legend does not create a
                # fake second "WRF-DA" entry.
                label = "WRF-DA (10 min)" if case == "WRF-DA" else case
                ax.plot(d.index, d[col], label=label, zorder=4, **CASE_STYLE[case])

        if site == "Site 1":
            d = series_map.get("WRF-DA-1h", pd.DataFrame())
            col = f"WRF-DA-1h_WS_{h}"
            if not d.empty and col in d.columns:
                ax.plot(d.index, d[col], label="WRF-DA (1 h, Site 1 only)", zorder=6, **extra_style)

        ax.set_xlim(start, end)
        ax.set_ylabel("WS (m s$^{-1}$)")
        ax.set_xlabel("Local time (UTC+8)")

        # Put the actual calendar date and selected one-hour window directly
        # in the panel title so the reader does not need to infer the day
        # from the x-axis tick labels.
        date_label = start.strftime("%d %b %Y")
        time_label = f"{start.strftime('%H:%M')}–{end.strftime('%H:%M')}"
        ax.set_title(f"{site}, {h} m — {date_label}, {time_label}")

        setup_time_axis(ax, minticks=4, maxticks=7)
        ax.grid(True, alpha=0.18, linewidth=0.5)
        add_panel_label(ax, f"({'ab'[i]})")

    hnd, lbl = axes[0].get_legend_handles_labels()
    # Include Site-2-only labels too, if any are missing from panel (a).
    h2, l2 = axes[1].get_legend_handles_labels()
    seen = set(lbl)
    for hh, ll in zip(h2, l2):
        if ll not in seen:
            hnd.append(hh); lbl.append(ll); seen.add(ll)
    if hnd:
        fig.legend(hnd, lbl, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                   ncol=min(6, len(lbl)), frameon=False, columnspacing=1.15, handlelength=2.2)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15, top=0.80, wspace=0.22)
    save_figure(fig, "Fig_7_selected_1h_RAW_resolution_response")




def build_and_plot_site2_standalone_raw_windows(
    obs_by_site: Dict[str, pd.DataFrame],
) -> None:
    """Generate two standalone Site-2 native-resolution WS figures.

    Requested windows:
      * 17 Sep 2023, 02:00-03:00 LT
      * 17 Sep 2023, 04:00-05:00 LT

    This helper deliberately reuses ``build_raw_selected_hour_data`` so the OBS
    and all four model cases are read with exactly the same native-resolution
    logic as the existing selected-hour figure.  No full-period metric or
    selected-window logic is modified.
    """
    if "Site 2" not in obs_by_site:
        return

    site = "Site 2"
    h = REPRESENTATIVE_HEIGHT[site]

    for tag, start, end in SITE2_STANDALONE_WINDOWS:
        tmp_selected = pd.DataFrame([{
            "site": site,
            "height_m": h,
            "duration": "1h",
            "start_local_UTC8": start,
            "end_exclusive_local_UTC8": end,
            "n_10min": 6,
            "selection_rule": "user-specified standalone Site-2 comparison window",
        }])

        raw_tmp = build_raw_selected_hour_data(tmp_selected, obs_by_site)
        series_map = raw_tmp.get(site, {})
        if not series_map:
            warnings.warn(f"Site 2 standalone raw window {start} .. {end}: no data available.")
            continue

        # Export the exact native-resolution series used by this standalone plot.
        pieces = []
        for label, d in series_map.items():
            if d is None or d.empty:
                continue
            if label == "OBS":
                col = f"OBS_WS_{h}"
            else:
                col = f"{label}_WS_{h}"
            if col in d.columns:
                pieces.append(d[col].rename(label))
        if pieces:
            pd.concat(pieces, axis=1).sort_index().to_csv(
                OUTPUT_DIR / f"3_1_Site2_{tag}_RAW_resolution.csv",
                encoding="utf-8-sig",
            )

        fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.8), constrained_layout=False)

        if "OBS" in series_map:
            d = series_map["OBS"]
            col = f"OBS_WS_{h}"
            if col in d.columns:
                ax.plot(d.index, d[col], label="OBS", zorder=10, **OBS_STYLE)

        for case in CASE_ORDER:
            d = series_map.get(case, pd.DataFrame())
            col = f"{case}_WS_{h}"
            if not d.empty and col in d.columns:
                label = "WRF-DA (10 min)" if case == "WRF-DA" else case
                ax.plot(d.index, d[col], label=label, zorder=4, **CASE_STYLE[case])

        ax.set_xlim(start, end)
        ax.set_ylabel("WS (m s$^{-1}$)")
        ax.set_xlabel("Local time (UTC+8)")
        date_label = start.strftime("%d %b %Y")
        time_label = f"{start.strftime('%H:%M')}–{end.strftime('%H:%M')}"
        ax.set_title(f"Site 2, {h} m — {date_label}, {time_label}")
        setup_time_axis(ax, minticks=5, maxticks=7)
        ax.grid(True, alpha=0.18, linewidth=0.5)

        hnd, lbl = ax.get_legend_handles_labels()
        if hnd:
            fig.legend(
                hnd, lbl, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                ncol=min(5, len(lbl)), frameon=False,
                columnspacing=1.15, handlelength=2.2,
            )
        fig.subplots_adjust(left=0.12, right=0.985, bottom=0.16, top=0.80)
        save_figure(fig, f"Fig_7_Site2_{tag}_RAW_resolution_response")



# =============================================================================
# 11b. SELECTED-HOUR VERTICAL PROFILES FOR SECTION 3.3
# =============================================================================

def _circular_std_deg(values: Iterable[float]) -> float:
    """Circular standard deviation in degrees."""
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    rad = np.deg2rad(x)
    c = float(np.mean(np.cos(rad)))
    s = float(np.mean(np.sin(rad)))
    R = float(np.hypot(c, s))
    if R <= 0.0:
        return np.nan
    R = min(1.0, max(R, 1e-12))
    return float(np.rad2deg(np.sqrt(-2.0 * np.log(R))))


def _read_site2_raw_obs_profile_window(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Read all Site-2 LiDAR heights at original ~1-Hz resolution for one hour.

    Duplicate/skip second labels are retained as rows here because they are clock-label
    jitter, not missing wind samples.  The raw profile mean therefore uses every physical
    record within the requested local-time window.
    """
    needed_cols = list(MILE_TIME_COLUMNS.values())
    for d in MILE_OBS_COLUMNS.values():
        needed_cols.extend([d["ws"], d["wd"]])
    df = read_excel_columns(MILE_OBS_XLSX, MILE_OBS_SHEET, needed_cols, 13, 86411)

    hh = clean_numeric(df[MILE_TIME_COLUMNS["hour"]])
    mm = clean_numeric(df[MILE_TIME_COLUMNS["minute"]])
    ss = clean_numeric(df[MILE_TIME_COLUMNS["second"]])
    valid_clock = hh.between(0, 23) & mm.between(0, 59) & ss.between(0, 59)
    t = (
        pd.Timestamp("2023-09-17")
        + pd.to_timedelta(hh.where(valid_clock), unit="h")
        + pd.to_timedelta(mm.where(valid_clock), unit="m")
        + pd.to_timedelta(ss.where(valid_clock), unit="s")
    )
    mask = t.notna() & (t >= pd.Timestamp(start)) & (t < pd.Timestamp(end))
    dsel = df.loc[mask].copy()

    rows = []
    for h, cols in MILE_OBS_COLUMNS.items():
        ws = clean_ws(dsel[cols["ws"]]).to_numpy(dtype=float)
        wd = clean_wd(dsel[cols["wd"]]).to_numpy(dtype=float)
        ws_f = ws[np.isfinite(ws)]
        wd_f = wd[np.isfinite(wd)]
        rows.append({
            "site": "Site 2",
            "height_m": float(h),
            "OBS_WS_mean_mps": float(np.mean(ws_f)) if ws_f.size else np.nan,
            "OBS_WS_std_mps": float(np.std(ws_f, ddof=0)) if ws_f.size else np.nan,
            "OBS_WD_mean_deg": circular_mean_deg(wd_f),
            "OBS_WD_circstd_deg": _circular_std_deg(wd_f),
            "OBS_N_WS": int(ws_f.size),
            "OBS_N_WD": int(wd_f.size),
        })
    return pd.DataFrame(rows).sort_values("height_m").reset_index(drop=True)


def _build_selected_hour_obs_profile(site: str, obs_by_site: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the observed mean profile and uncertainty for the fixed Section-3.3 hour."""
    start, end = SELECTED_PROFILE_WINDOWS[site]
    if site == "Site 2":
        out = _read_site2_raw_obs_profile_window(start, end)
        out["start_local_UTC8"] = start
        out["end_exclusive_local_UTC8"] = end
        return out

    obs = obs_by_site.get(site, pd.DataFrame())
    rows = []
    for h in SITE_HEIGHTS[site]:
        ws_col = f"OBS_WS_{h}"
        ws_std_col = f"OBS_WS_STD_{h}"
        wd_col = f"OBS_WD_{h}"
        d = obs[(obs.index >= start) & (obs.index < end)].copy()
        ws = pd.to_numeric(d.get(ws_col, pd.Series(index=d.index, dtype=float)), errors="coerce").to_numpy(float)
        wd = pd.to_numeric(d.get(wd_col, pd.Series(index=d.index, dtype=float)), errors="coerce").to_numpy(float)
        ws_f = ws[np.isfinite(ws)]
        wd_f = wd[np.isfinite(wd)]
        ws_mean = float(np.mean(ws_f)) if ws_f.size else np.nan

        # Site 1 provides a within-bin WS standard deviation. Combine that with
        # between-bin variability using the law of total variance so the plotted
        # ±1σ bar represents the complete selected-hour WS spread as closely as
        # possible from the available 10-min products.
        if ws_std_col in d.columns and ws_f.size:
            mu = pd.to_numeric(d[ws_col], errors="coerce").to_numpy(float)
            sig = pd.to_numeric(d[ws_std_col], errors="coerce").to_numpy(float)
            ok = np.isfinite(mu) & np.isfinite(sig)
            if np.any(ok):
                var_hour = np.mean(sig[ok] ** 2 + (mu[ok] - ws_mean) ** 2)
                ws_std = float(np.sqrt(max(var_hour, 0.0)))
            else:
                ws_std = float(np.std(ws_f, ddof=0))
        else:
            ws_std = float(np.std(ws_f, ddof=0)) if ws_f.size else np.nan

        rows.append({
            "site": site,
            "height_m": float(h),
            "OBS_WS_mean_mps": ws_mean,
            "OBS_WS_std_mps": ws_std,
            "OBS_WD_mean_deg": circular_mean_deg(wd_f),
            "OBS_WD_circstd_deg": _circular_std_deg(wd_f),
            "OBS_N_WS": int(ws_f.size),
            "OBS_N_WD": int(wd_f.size),
            "start_local_UTC8": start,
            "end_exclusive_local_UTC8": end,
        })
    return pd.DataFrame(rows).sort_values("height_m").reset_index(drop=True)


def _read_native_model_mean_profile(case_cfg: CaseConfig, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Read a one-hour native-level WRF profile and average at each model level.

    WS is the time mean of instantaneous sqrt(U^2+V^2).  Mean WD is derived from
    the time-mean U and V components, avoiding arithmetic averaging across 0/360°.
    """
    pieces = []
    for seg in case_cfg.segments:
        seg_start, seg_end = _segment_nominal_local_bounds(seg)
        if seg_end <= start or seg_start >= end:
            continue

        base_dir = _segment_base_dir(case_cfg, seg)
        u_path = resolve_wrf_file(base_dir, "UU")
        v_path = resolve_wrf_file(base_dir, "VV")
        if not (u_path.exists() and v_path.exists()):
            continue

        ncols_u = _first_data_row_ncols(u_path)
        ncols_v = _first_data_row_ncols(v_path)
        if ncols_u != ncols_v:
            raise ValueError(f"U/V column counts differ in {base_dir}: {ncols_u} vs {ncols_v}")
        n_levels = ncols_u - 1
        z_agl, z_source = read_agl_heights(base_dir, n_levels)

        t_all = _load_time_column(u_path)
        row0 = int(seg.row_start_1based) - 1
        row1_exclusive = int(seg.row_end_1based)
        if row0 < 0 or row1_exclusive <= row0 or row1_exclusive > len(t_all):
            raise ValueError(
                f"Invalid native profile row window {seg.row_start_1based}:{seg.row_end_1based} "
                f"for {case_cfg.site} {case_cfg.case}"
            )
        t_sel = np.asarray(t_all[row0:row1_exclusive], dtype=float)
        local_hour = t_sel - float(seg.matlab_time_shift_h) + float(seg.matlab_time_add_h)
        time_all = pd.DatetimeIndex(
            seg.local_day + pd.to_timedelta(local_hour, unit="h"), name="time"
        ).round("100ms")
        mask = (time_all >= start) & (time_all < end)
        pos = np.flatnonzero(mask)
        if pos.size == 0:
            continue
        p0, p1 = int(pos[0]), int(pos[-1]) + 1
        keep = mask[p0:p1]
        n_rows = p1 - p0
        usecols = list(range(1, n_levels + 1))
        u = np.loadtxt(u_path, dtype=float, usecols=usecols, skiprows=row0 + p0, max_rows=n_rows, ndmin=2)[keep]
        v = np.loadtxt(v_path, dtype=float, usecols=usecols, skiprows=row0 + p0, max_rows=n_rows, ndmin=2)[keep]
        if u.shape != v.shape or u.shape[1] != n_levels:
            raise ValueError(f"Unexpected native-profile U/V shape for {case_cfg.site} {case_cfg.case}")

        ws = np.sqrt(u ** 2 + v ** 2)
        u_mean = np.nanmean(u, axis=0)
        v_mean = np.nanmean(v, axis=0)
        ws_mean = np.nanmean(ws, axis=0)
        wd_mean = (270.0 - np.degrees(np.arctan2(v_mean, u_mean))) % 360.0

        d = pd.DataFrame({
            "height_m": np.asarray(z_agl, dtype=float),
            "WS_mean_mps": ws_mean,
            "WD_mean_deg": wd_mean,
            "U_mean_mps": u_mean,
            "V_mean_mps": v_mean,
            "N_raw": int(u.shape[0]),
        })
        d["site"] = case_cfg.site
        d["case"] = case_cfg.case
        d["start_local_UTC8"] = start
        d["end_exclusive_local_UTC8"] = end
        d["height_source"] = z_source
        pieces.append(d)

    if not pieces:
        return pd.DataFrame()
    d = pd.concat(pieces, ignore_index=True)
    d = d[np.isfinite(pd.to_numeric(d["height_m"], errors="coerce"))].copy()
    d = d.sort_values("height_m").drop_duplicates(subset=["height_m"], keep="first")
    return d.reset_index(drop=True)


def _selected_hour_metrics_at_lidar_heights(
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Selected-hour error metrics using exact 10-min common support.

    Two summaries are exported:
      * per-height metrics over the six nominal 10-min samples;
      * per-case summary containing (i) mean-profile errors across heights and
        (ii) pooled time×height errors across the same exact common samples.
    """
    height_rows = []
    summary_rows = []

    for site in ("Site 1", "Site 2"):
        if site not in obs_by_site:
            continue
        start, end = SELECTED_PROFILE_WINDOWS[site]
        models = models_by_site.get(site, {})
        obs = obs_by_site[site]

        profile_acc = {case: {"obs_ws": [], "sim_ws": [], "obs_wd": [], "sim_wd": [],
                              "pool_obs_ws": [], "pool_sim_ws": [], "pool_obs_wd": [], "pool_sim_wd": []}
                       for case in CASE_ORDER}

        for h in SITE_HEIGHTS[site]:
            ws = enforce_common_time_support(site, obs, models, h, "WS")
            wd = enforce_common_time_support(site, obs, models, h, "WD")
            ws = ws[(ws.index >= start) & (ws.index < end)].copy()
            wd = wd[(wd.index >= start) & (wd.index < end)].copy()

            for case in CASE_ORDER:
                if case not in ws.columns or case not in wd.columns:
                    continue
                wm = ws_metrics(ws["OBS"].to_numpy(float), ws[case].to_numpy(float))
                dm = wd_metrics(wd["OBS"].to_numpy(float), wd[case].to_numpy(float))
                obs_ws_mean = float(np.nanmean(ws["OBS"].to_numpy(float))) if not ws.empty else np.nan
                sim_ws_mean = float(np.nanmean(ws[case].to_numpy(float))) if not ws.empty else np.nan
                obs_wd_mean = circular_mean_deg(wd["OBS"].to_numpy(float)) if not wd.empty else np.nan
                sim_wd_mean = circular_mean_deg(wd[case].to_numpy(float)) if not wd.empty else np.nan

                height_rows.append({
                    "site": site, "case": case, "height_m": int(h),
                    "start_local_UTC8": start, "end_exclusive_local_UTC8": end,
                    "N_WS_10min": wm["N"], "WS_MAE_mps": wm["MAE"], "WS_RMSE_mps": wm["RMSE"],
                    "WS_MBE_mps": wm["MBE"], "WS_Pearson_r": wm["r"],
                    "N_WD_10min": dm["N"], "WD_cMAE_deg": dm["cMAE"], "WD_cRMSE_deg": dm["cRMSE"],
                    "WD_cMBE_deg": dm["cMBE"], "WD_circular_r": dm["circular_r"],
                    "OBS_WS_hour_mean_mps": obs_ws_mean, "MODEL_WS_hour_mean_mps": sim_ws_mean,
                    "OBS_WD_hour_circmean_deg": obs_wd_mean, "MODEL_WD_hour_circmean_deg": sim_wd_mean,
                })

                if np.isfinite(obs_ws_mean) and np.isfinite(sim_ws_mean):
                    profile_acc[case]["obs_ws"].append(obs_ws_mean)
                    profile_acc[case]["sim_ws"].append(sim_ws_mean)
                if np.isfinite(obs_wd_mean) and np.isfinite(sim_wd_mean):
                    profile_acc[case]["obs_wd"].append(obs_wd_mean)
                    profile_acc[case]["sim_wd"].append(sim_wd_mean)
                if not ws.empty:
                    profile_acc[case]["pool_obs_ws"].extend(ws["OBS"].to_numpy(float).tolist())
                    profile_acc[case]["pool_sim_ws"].extend(ws[case].to_numpy(float).tolist())
                if not wd.empty:
                    profile_acc[case]["pool_obs_wd"].extend(wd["OBS"].to_numpy(float).tolist())
                    profile_acc[case]["pool_sim_wd"].extend(wd[case].to_numpy(float).tolist())

        for case in CASE_ORDER:
            a = profile_acc[case]
            pm_ws = ws_metrics(np.asarray(a["obs_ws"], float), np.asarray(a["sim_ws"], float))
            pm_wd = wd_metrics(np.asarray(a["obs_wd"], float), np.asarray(a["sim_wd"], float))
            pool_ws = ws_metrics(np.asarray(a["pool_obs_ws"], float), np.asarray(a["pool_sim_ws"], float))
            pool_wd = wd_metrics(np.asarray(a["pool_obs_wd"], float), np.asarray(a["pool_sim_wd"], float))
            summary_rows.append({
                "site": site, "case": case, "start_local_UTC8": start, "end_exclusive_local_UTC8": end,
                "n_profile_heights": pm_ws["N"],
                "PROFILE_WS_MAE_mps": pm_ws["MAE"], "PROFILE_WS_RMSE_mps": pm_ws["RMSE"],
                "PROFILE_WS_MBE_mps": pm_ws["MBE"], "PROFILE_WS_Pearson_r": pm_ws["r"],
                "PROFILE_WD_cMAE_deg": pm_wd["cMAE"], "PROFILE_WD_cRMSE_deg": pm_wd["cRMSE"],
                "PROFILE_WD_cMBE_deg": pm_wd["cMBE"], "PROFILE_WD_circular_r": pm_wd["circular_r"],
                "N_pooled_time_height_WS": pool_ws["N"],
                "POOLED_WS_MAE_mps": pool_ws["MAE"], "POOLED_WS_RMSE_mps": pool_ws["RMSE"],
                "POOLED_WS_MBE_mps": pool_ws["MBE"], "POOLED_WS_Pearson_r": pool_ws["r"],
                "N_pooled_time_height_WD": pool_wd["N"],
                "POOLED_WD_cMAE_deg": pool_wd["cMAE"], "POOLED_WD_cRMSE_deg": pool_wd["cRMSE"],
                "POOLED_WD_cMBE_deg": pool_wd["cMBE"], "POOLED_WD_circular_r": pool_wd["circular_r"],
            })

    return pd.DataFrame(height_rows), pd.DataFrame(summary_rows)


def build_selected_hour_vertical_profile_analysis(
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build plot data + selected-hour metrics for the Section-3.3 profile figure."""
    obs_profiles = []
    model_profiles = []
    cfg_lookup = {(cfg.site, cfg.case): cfg for cfg in build_case_configs()}

    for site in ("Site 1", "Site 2"):
        if site not in obs_by_site:
            continue
        start, end = SELECTED_PROFILE_WINDOWS[site]
        obs_profiles.append(_build_selected_hour_obs_profile(site, obs_by_site))
        for case in CASE_ORDER:
            cfg = cfg_lookup.get((site, case))
            if cfg is None:
                continue
            try:
                d = _read_native_model_mean_profile(cfg, start, end)
                if not d.empty:
                    model_profiles.append(d)
            except Exception as exc:
                warnings.warn(f"Selected-hour native vertical profile failed for {site} {case}: {exc}")

    by_height, summary = _selected_hour_metrics_at_lidar_heights(obs_by_site, models_by_site)
    return (
        pd.concat(obs_profiles, ignore_index=True) if obs_profiles else pd.DataFrame(),
        pd.concat(model_profiles, ignore_index=True) if model_profiles else pd.DataFrame(),
        by_height,
        summary,
    )


def _profile_wd_reference(values: Sequence[float]) -> float:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return circular_mean_deg(x) if x.size else 0.0


def _unwrap_wd_about_reference(values: Sequence[float], reference_deg: float) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    return reference_deg + angular_difference_deg(x, reference_deg)


def _compass_label_from_deg(x: float) -> str:
    labels = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return labels[int(np.round((x % 360.0) / 45.0)) % 8]


def _setup_profile_wd_xaxis(ax: plt.Axes, all_unwrapped: np.ndarray) -> None:
    x = np.asarray(all_unwrapped, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        ax.set_xlim(225, 405)
        ticks = np.arange(225, 406, 45)
    else:
        lo = float(np.nanmin(x)) - 12.0
        hi = float(np.nanmax(x)) + 12.0
        if hi - lo < 90.0:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - 45.0, mid + 45.0
        lo = 45.0 * np.floor(lo / 45.0)
        hi = 45.0 * np.ceil(hi / 45.0)
        if hi - lo > 270.0:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - 135.0, mid + 135.0
        ax.set_xlim(lo, hi)
        ticks = np.arange(lo, hi + 0.1, 45.0)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_compass_label_from_deg(t) for t in ticks])
    ax.set_xlabel("Wind direction")


def plot_selected_hour_vertical_profiles(
    obs_profiles: pd.DataFrame,
    model_profiles: pd.DataFrame,
) -> None:
    """2×2 selected-hour mean profiles at the two LiDAR locations."""
    if obs_profiles.empty or model_profiles.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.0), constrained_layout=False)
    panel_letters = {("Site 1", "WS"): "(a)", ("Site 1", "WD"): "(b)",
                     ("Site 2", "WS"): "(c)", ("Site 2", "WD"): "(d)"}
    obs_color = "#B00020"

    for r, site in enumerate(("Site 1", "Site 2")):
        start, end = SELECTED_PROFILE_WINDOWS[site]
        o = obs_profiles[obs_profiles["site"] == site].sort_values("height_m")
        max_obs_h = float(max(SITE_HEIGHTS[site]))
        y_top = 160.0 if site == "Site 1" else 225.0

        # WS panel
        ax = axes[r, 0]
        ax.errorbar(
            o["OBS_WS_mean_mps"], o["height_m"], xerr=o["OBS_WS_std_mps"],
            fmt="o", markersize=5.2, markerfacecolor="none", markeredgewidth=1.2,
            color=obs_color, ecolor=obs_color, elinewidth=1.4, capsize=3.2,
            capthick=1.4, linestyle="none", label="OBS mean ± 1 std", zorder=8,
        )
        for case in CASE_ORDER:
            g = model_profiles[(model_profiles["site"] == site) & (model_profiles["case"] == case)].copy()
            g = g[(g["height_m"] >= 0.0) & (g["height_m"] <= y_top)].sort_values("height_m")
            if not g.empty:
                ax.plot(g["WS_mean_mps"], g["height_m"], label=case, **CASE_STYLE[case])
        ax.set_ylim(0.0, y_top)
        ax.set_ylabel("Height above ground (m)")
        ax.set_xlabel("Wind speed (m s$^{-1}$)")
        ax.set_title(f"{site} — {start.strftime('%H:%M')}–{end.strftime('%H:%M')} LT")
        add_panel_label(ax, panel_letters[(site, "WS")])
        ax.grid(True, alpha=0.18, linewidth=0.5)

        # WD panel: unwrap around the circular mean only for plotting.
        ax = axes[r, 1]
        wd_vals = o["OBS_WD_mean_deg"].to_numpy(float).tolist()
        site_model = model_profiles[model_profiles["site"] == site]
        for case in CASE_ORDER:
            g = site_model[(site_model["case"] == case) & (site_model["height_m"] >= 0.0) & (site_model["height_m"] <= y_top)]
            wd_vals.extend(pd.to_numeric(g["WD_mean_deg"], errors="coerce").to_numpy(float).tolist())
        ref = _profile_wd_reference(wd_vals)
        obs_wd_plot = _unwrap_wd_about_reference(o["OBS_WD_mean_deg"].to_numpy(float), ref)
        ax.errorbar(obs_wd_plot, o["height_m"], xerr=o["OBS_WD_circstd_deg"],
                fmt="o", markersize=5.2, markerfacecolor="none", markeredgewidth=1.2,
                color=obs_color, ecolor=obs_color, elinewidth=0.9, capsize=2.2,
                capthick=0.9, linestyle="none", label="OBS mean ± 1 std", zorder=8)
        all_unwrapped = list(obs_wd_plot)
        for case in CASE_ORDER:
            g = model_profiles[(model_profiles["site"] == site) & (model_profiles["case"] == case)].copy()
            g = g[(g["height_m"] >= 0.0) & (g["height_m"] <= y_top)].sort_values("height_m")
            if g.empty:
                continue
            xplot = _unwrap_wd_about_reference(g["WD_mean_deg"].to_numpy(float), ref)
            all_unwrapped.extend(xplot.tolist())
            ax.plot(xplot, g["height_m"], label=case, **CASE_STYLE[case])
        ax.set_ylim(0.0, y_top)
        ax.set_ylabel("Height above ground (m)")
        _setup_profile_wd_xaxis(ax, np.asarray(all_unwrapped, float))
        ax.set_title(f"{site} — {start.strftime('%H:%M')}–{end.strftime('%H:%M')} LT")
        add_panel_label(ax, panel_letters[(site, "WD")])
        ax.grid(True, alpha=0.18, linewidth=0.5)

    handles = [
        Line2D([0], [0], linestyle="none", marker="o", markersize=6,
               markerfacecolor="none", markeredgewidth=1.2, color=obs_color,
               label="OBS mean")
    ]
    for case in CASE_ORDER:
        handles.append(Line2D([0], [0], label=case, **CASE_STYLE[case]))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=5, frameon=False, columnspacing=1.5, handlelength=2.4)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.09, top=0.89, hspace=0.34, wspace=0.27)
    save_figure(fig, "Fig_3_3_selected_hour_mean_vertical_profiles_Site1_10_11_Site2_04_05")



def plot_selected_hour_vertical_profiles_0_5000m(
    obs_profiles: pd.DataFrame,
    model_profiles: pd.DataFrame,
) -> None:
    """Same selected-hour mean-profile figure, but with a fixed 0–5000 m AGL range and OBS means only (no error bars)."""
    if obs_profiles.empty or model_profiles.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.0), constrained_layout=False)
    panel_letters = {("Site 1", "WS"): "(a)", ("Site 1", "WD"): "(b)",
                     ("Site 2", "WS"): "(c)", ("Site 2", "WD"): "(d)"}
    obs_color = "#B00020"
    y_top = 5000.0

    for r, site in enumerate(("Site 1", "Site 2")):
        start, end = SELECTED_PROFILE_WINDOWS[site]
        o = obs_profiles[obs_profiles["site"] == site].sort_values("height_m")

        ax = axes[r, 0]
        ax.plot(
            o["OBS_WS_mean_mps"], o["height_m"],
            linestyle="none", marker="o", markersize=5.2,
            markerfacecolor="none", markeredgewidth=1.2,
            color=obs_color, label="OBS mean", zorder=8,
        )
        for case in CASE_ORDER:
            g = model_profiles[(model_profiles["site"] == site) & (model_profiles["case"] == case)].copy()
            g = g[(g["height_m"] >= 0.0) & (g["height_m"] <= y_top)].sort_values("height_m")
            if not g.empty:
                ax.plot(g["WS_mean_mps"], g["height_m"], label=case, **CASE_STYLE[case])
        ax.set_ylim(0.0, y_top)
        ax.set_ylabel("Height above ground (m)")
        ax.set_xlabel("Wind speed (m s$^{-1}$)")
        ax.set_title(f"{site} — {start.strftime('%H:%M')}–{end.strftime('%H:%M')} LT")
        add_panel_label(ax, panel_letters[(site, "WS")])
        ax.grid(True, alpha=0.18, linewidth=0.5)

        ax = axes[r, 1]
        wd_vals = o["OBS_WD_mean_deg"].to_numpy(float).tolist()
        site_model = model_profiles[model_profiles["site"] == site]
        for case in CASE_ORDER:
            g = site_model[(site_model["case"] == case) &
                           (site_model["height_m"] >= 0.0) &
                           (site_model["height_m"] <= y_top)]
            wd_vals.extend(pd.to_numeric(g["WD_mean_deg"], errors="coerce").to_numpy(float).tolist())
        ref = _profile_wd_reference(wd_vals)
        obs_wd_plot = _unwrap_wd_about_reference(o["OBS_WD_mean_deg"].to_numpy(float), ref)
        ax.plot(
            obs_wd_plot, o["height_m"],
            linestyle="none", marker="o", markersize=5.2,
            markerfacecolor="none", markeredgewidth=1.2,
            color=obs_color, label="OBS mean", zorder=8,
        )
        all_unwrapped = list(obs_wd_plot)
        for case in CASE_ORDER:
            g = model_profiles[(model_profiles["site"] == site) & (model_profiles["case"] == case)].copy()
            g = g[(g["height_m"] >= 0.0) & (g["height_m"] <= y_top)].sort_values("height_m")
            if g.empty:
                continue
            xplot = _unwrap_wd_about_reference(g["WD_mean_deg"].to_numpy(float), ref)
            all_unwrapped.extend(xplot.tolist())
            ax.plot(xplot, g["height_m"], label=case, **CASE_STYLE[case])
        ax.set_ylim(0.0, y_top)
        ax.set_ylabel("Height above ground (m)")
        _setup_profile_wd_xaxis(ax, np.asarray(all_unwrapped, float))
        ax.set_title(f"{site} — {start.strftime('%H:%M')}–{end.strftime('%H:%M')} LT")
        add_panel_label(ax, panel_letters[(site, "WD")])
        ax.grid(True, alpha=0.18, linewidth=0.5)

    handles = [
        Line2D([0], [0], linestyle="none", marker="o", markersize=6,
               markerfacecolor="none", markeredgewidth=1.2, color=obs_color,
               label="OBS mean")
    ]
    for case in CASE_ORDER:
        handles.append(Line2D([0], [0], label=case, **CASE_STYLE[case]))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=5, frameon=False, columnspacing=1.5, handlelength=2.4)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.09, top=0.89, hspace=0.34, wspace=0.27)
    save_figure(fig, "Fig_3_3_selected_hour_mean_vertical_profiles_0_5000m")


def plot_selected_hour_error_metrics_summary(metrics_summary: pd.DataFrame) -> None:
    """Selected-hour mean-profile MAE/RMSE/correlation summary for both sites.

    The plotted metrics are computed from the 1-h mean vertical profiles across
    the LiDAR heights (PROFILE_* columns), matching the Section-3.3 mean-profile
    interpretation.  WS uses MAE, RMSE and Pearson r; WD uses cMAE, cRMSE and
    circular r.  The correlation is shown on the secondary axis as point markers.
    """
    if metrics_summary is None or metrics_summary.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.0), constrained_layout=False)
    panel_letters = {("Site 1", "WS"): "(a)", ("Site 1", "WD"): "(b)",
                     ("Site 2", "WS"): "(c)", ("Site 2", "WD"): "(d)"}
    x = np.arange(len(CASE_ORDER), dtype=float)
    width = 0.33
    col_mae = "#56B4E9"
    col_rmse = "#E69F00"
    col_r_ws = "#0072B2"
    col_r_wd = "#CC79A7"

    for rr, site in enumerate(("Site 1", "Site 2")):
        start, end = SELECTED_PROFILE_WINDOWS[site]
        gs = metrics_summary[metrics_summary["site"] == site].copy()
        if gs.empty:
            continue
        gs = gs.set_index("case").reindex(CASE_ORDER)

        # Wind speed: MAE / RMSE + Pearson r.
        ax = axes[rr, 0]
        mae = pd.to_numeric(gs["PROFILE_WS_MAE_mps"], errors="coerce").to_numpy(float)
        rmse = pd.to_numeric(gs["PROFILE_WS_RMSE_mps"], errors="coerce").to_numpy(float)
        rval = pd.to_numeric(gs["PROFILE_WS_Pearson_r"], errors="coerce").to_numpy(float)
        b1 = ax.bar(x - width/2, mae, width, color=col_mae, edgecolor="black", linewidth=0.6, label="MAE")
        b2 = ax.bar(x + width/2, rmse, width, color=col_rmse, edgecolor="black", linewidth=0.6, label="RMSE")
        ax2 = ax.twinx()
        ax2.plot(x, rval, linestyle="none", marker="o", markersize=6.0,
                 color=col_r_ws, markeredgecolor="black", markeredgewidth=0.4,
                 label="Pearson r", zorder=6)
        ax2.set_ylim(-1.0, 1.0)
        ax2.axhline(0.0, color="0.55", linewidth=0.6, zorder=0)
        ax.set_ylabel("WS error (m s$^{-1}$)")
        ax2.set_ylabel("Pearson r", color=col_r_ws)
        ax2.tick_params(axis="y", colors=col_r_ws)
        ax.set_xticks(x)
        ax.set_xticklabels(CASE_ORDER, rotation=22, ha="right")
        ax.set_title(f"{site} — WS — {start.strftime('%H:%M')}–{end.strftime('%H:%M')} LT")
        add_panel_label(ax, panel_letters[(site, "WS")])
        ax.grid(True, axis="y", alpha=0.16, linewidth=0.5)
        for bars in (b1, b2):
            for rect in bars:
                h = rect.get_height()
                if np.isfinite(h):
                    ax.text(rect.get_x()+rect.get_width()/2, h, f"{h:.2f}",
                            ha="center", va="bottom", fontsize=8)
        for xi, rv in zip(x, rval):
            if np.isfinite(rv):
                ax2.text(xi, rv, f"{rv:.2f}", ha="center",
                         va="bottom" if rv < 0.92 else "top", fontsize=8, color=col_r_ws)

        # Wind direction: circular MAE / RMSE + circular r.
        ax = axes[rr, 1]
        mae = pd.to_numeric(gs["PROFILE_WD_cMAE_deg"], errors="coerce").to_numpy(float)
        rmse = pd.to_numeric(gs["PROFILE_WD_cRMSE_deg"], errors="coerce").to_numpy(float)
        rval = pd.to_numeric(gs["PROFILE_WD_circular_r"], errors="coerce").to_numpy(float)
        b1 = ax.bar(x - width/2, mae, width, color=col_mae, edgecolor="black", linewidth=0.6, label="cMAE")
        b2 = ax.bar(x + width/2, rmse, width, color=col_rmse, edgecolor="black", linewidth=0.6, label="cRMSE")
        ax2 = ax.twinx()
        ax2.plot(x, rval, linestyle="none", marker="o", markersize=6.0,
                 color=col_r_wd, markeredgecolor="black", markeredgewidth=0.4,
                 label="circular r", zorder=6)
        ax2.set_ylim(-1.0, 1.0)
        ax2.axhline(0.0, color="0.55", linewidth=0.6, zorder=0)
        ax.set_ylabel("WD circular error (°)")
        ax2.set_ylabel("Circular r", color=col_r_wd)
        ax2.tick_params(axis="y", colors=col_r_wd)
        ax.set_xticks(x)
        ax.set_xticklabels(CASE_ORDER, rotation=22, ha="right")
        ax.set_title(f"{site} — WD — {start.strftime('%H:%M')}–{end.strftime('%H:%M')} LT")
        add_panel_label(ax, panel_letters[(site, "WD")])
        ax.grid(True, axis="y", alpha=0.16, linewidth=0.5)
        for bars in (b1, b2):
            for rect in bars:
                h = rect.get_height()
                if np.isfinite(h):
                    ax.text(rect.get_x()+rect.get_width()/2, h, f"{h:.1f}",
                            ha="center", va="bottom", fontsize=8)
        for xi, rv in zip(x, rval):
            if np.isfinite(rv):
                ax2.text(xi, rv, f"{rv:.2f}", ha="center",
                         va="bottom" if rv < 0.92 else "top", fontsize=8, color=col_r_wd)

    # Figure-level legend: metric bars and correlation markers.
    handles = [
        Patch(facecolor=col_mae, edgecolor="black", linewidth=0.6, label="MAE / cMAE"),
        Patch(facecolor=col_rmse, edgecolor="black", linewidth=0.6, label="RMSE / cRMSE"),
        Line2D([0], [0], linestyle="none", marker="o", markersize=6, color=col_r_ws,
               markeredgecolor="black", markeredgewidth=0.4, label="WS Pearson r"),
        Line2D([0], [0], linestyle="none", marker="o", markersize=6, color=col_r_wd,
               markeredgecolor="black", markeredgewidth=0.4, label="WD circular r"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=4, frameon=False, columnspacing=1.5, handlelength=2.0)
    fig.subplots_adjust(left=0.085, right=0.925, bottom=0.11, top=0.90, hspace=0.38, wspace=0.38)
    save_figure(fig, "Fig_3_3_selected_hour_MAE_RMSE_r_summary")


def write_selected_hour_profile_metrics_txt(summary: pd.DataFrame) -> None:
    if summary is None or summary.empty:
        return
    lines = [
        "Selected-hour vertical-profile error metrics",
        "===========================================",
        "Profile metrics compare the 1-h mean model and OBS values across the 12 LiDAR heights.",
        "Pooled metrics use all exact common 10-min samples across all 12 heights within the same hour.",
        "Wind-direction errors use shortest angular differences.",
        "",
    ]
    for site in ("Site 1", "Site 2"):
        g = summary[summary["site"] == site]
        if g.empty:
            continue
        s, e = SELECTED_PROFILE_WINDOWS[site]
        lines.append(f"{site}: {s} to {e} (UTC+8)")
        for _, r in g.iterrows():
            lines.append(
                f"  {r['case']}: PROFILE WS MAE={r['PROFILE_WS_MAE_mps']:.3f} m/s, "
                f"RMSE={r['PROFILE_WS_RMSE_mps']:.3f} m/s, r={r['PROFILE_WS_Pearson_r']:.3f}; "
                f"WD cMAE={r['PROFILE_WD_cMAE_deg']:.2f} deg, "
                f"cRMSE={r['PROFILE_WD_cRMSE_deg']:.2f} deg, circular r={r['PROFILE_WD_circular_r']:.3f}; "
                f"POOLED WS RMSE={r['POOLED_WS_RMSE_mps']:.3f} m/s, "
                f"WD cRMSE={r['POOLED_WD_cRMSE_deg']:.2f} deg"
            )
        lines.append("")
    (OUTPUT_DIR / "3_3_selected_hour_vertical_profile_metrics_summary.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def plot_fig8_raw_da_adjustment_times(
    summary: pd.DataFrame,
    response_composite: pd.DataFrame,
) -> None:
    """Fig. 8: native-resolution DA response and adjustment timescale (2×2).

    (a) Event-centered normalized response at the representative Site-1 height.
    (b) T_onset versus height.
    (c) T50 versus height.
    (d) T90 versus height.

    Median curves/points are shown together with Q25–Q75 uncertainty bands.
    """
    if (summary is None or summary.empty) and (response_composite is None or response_composite.empty):
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.3, 8.0), constrained_layout=False)
    scheme_style = {
        "WRF-DA 10 min": dict(
            color=CASE_STYLE["WRF-DA"]["color"],
            linestyle="-", marker="o", linewidth=1.9,
        ),
        "WRF-DA 1 h": dict(
            color="#7A3E00",
            linestyle="--", marker="s", linewidth=1.9,
        ),
    }

    # --------------------------------------------------------
    # (a) Normalized event-centered DA response
    # --------------------------------------------------------
    ax = axes[0, 0]
    rep_h = REPRESENTATIVE_HEIGHT["Site 1"]

    if response_composite is not None and not response_composite.empty:
        max_t90 = np.nan
        if summary is not None and not summary.empty:
            grep = summary[summary["height_m"] == rep_h]
            vals = pd.to_numeric(grep.get("T90_min_median", pd.Series(dtype=float)), errors="coerce")
            if vals.notna().any():
                max_t90 = float(vals.max())

        xmax = 12.0
        if np.isfinite(max_t90):
            xmax = min(60.0, max(12.0, 1.25 * max_t90))

        for scheme in ("WRF-DA 10 min", "WRF-DA 1 h"):
            g = response_composite[response_composite["DA_scheme"] == scheme].sort_values("elapsed_min")
            if g.empty:
                continue

            x = pd.to_numeric(g["elapsed_min"], errors="coerce").to_numpy(dtype=float)
            med = pd.to_numeric(g["response_median"], errors="coerce").to_numpy(dtype=float)
            q25 = pd.to_numeric(g["response_q25"], errors="coerce").to_numpy(dtype=float)
            q75 = pd.to_numeric(g["response_q75"], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(med) & np.isfinite(q25) & np.isfinite(q75)

            if not np.any(ok):
                continue

            st = scheme_style[scheme]
            ax.plot(
                x[ok], med[ok],
                color=st["color"], linestyle=st["linestyle"],
                linewidth=st["linewidth"], label=scheme,
            )
            ax.fill_between(
                x[ok], q25[ok], q75[ok],
                color=st["color"], alpha=0.16, linewidth=0,
            )

        ax.axhline(0.50, color="0.45", linestyle="--", linewidth=0.9)
        ax.axhline(0.90, color="0.45", linestyle=":", linewidth=0.9)
        ax.text(0.985, 0.50, "50%", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=8.6, color="0.35")
        ax.text(0.985, 0.90, "90%", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=8.6, color="0.35")

        ax.set_xlim(0.0, xmax)
        ax.set_xlabel("Elapsed time after DA update (min)")
        ax.set_ylabel("Normalized DA response")
        ax.set_title(f"Event-centered response, Site 1 ({rep_h} m)")
    else:
        ax.text(0.5, 0.5, "No valid raw-response composite",
                transform=ax.transAxes, ha="center", va="center")
        ax.set_xlabel("Elapsed time after DA update (min)")
        ax.set_ylabel("Normalized DA response")
        ax.set_title(f"Event-centered response, Site 1 ({rep_h} m)")

    add_panel_label(ax, "(a)")
    ax.grid(True, alpha=0.18, linewidth=0.5)

    # --------------------------------------------------------
    # (b)-(d) Height dependence of response times
    # --------------------------------------------------------
    specs = [
        (axes[0, 1], "T_onset_min", r"$T_{onset}$ (min)", "Response onset time", "(b)"),
        (axes[1, 0], "T50_min", r"$T_{50}$ (min)", "50% adjustment time", "(c)"),
        (axes[1, 1], "T90_min", r"$T_{90}$ (min)", "90% adjustment time", "(d)"),
    ]

    if summary is not None and not summary.empty:
        for ax, base, ylabel, title, panel in specs:
            for scheme in ("WRF-DA 10 min", "WRF-DA 1 h"):
                g = summary[summary["DA_scheme"] == scheme].sort_values("height_m")
                if g.empty:
                    continue

                x = pd.to_numeric(g["height_m"], errors="coerce").to_numpy(dtype=float)
                med = pd.to_numeric(g[f"{base}_median"], errors="coerce").to_numpy(dtype=float)
                q25 = pd.to_numeric(g[f"{base}_q25"], errors="coerce").to_numpy(dtype=float)
                q75 = pd.to_numeric(g[f"{base}_q75"], errors="coerce").to_numpy(dtype=float)
                ok = np.isfinite(x) & np.isfinite(med) & np.isfinite(q25) & np.isfinite(q75)

                if not np.any(ok):
                    continue

                st = scheme_style[scheme]
                ax.plot(
                    x[ok], med[ok],
                    color=st["color"], linestyle=st["linestyle"],
                    marker=st["marker"], markersize=5.0,
                    linewidth=st["linewidth"], label=scheme,
                )
                ax.fill_between(
                    x[ok], q25[ok], q75[ok],
                    color=st["color"], alpha=0.14, linewidth=0,
                )

            ax.set_xlabel("LiDAR height (m)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, alpha=0.20, linewidth=0.55)
            ax.tick_params(direction="out", length=4, width=0.9)
            add_panel_label(ax, panel)

    # Shared legend.
    handles = []
    labels = []
    for ax in axes.flat:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    if handles:
        fig.legend(
            handles, labels,
            loc="upper center", bbox_to_anchor=(0.5, 0.992),
            ncol=min(2, len(labels)), frameon=False,
            columnspacing=2.0, handlelength=2.7,
        )

    fig.subplots_adjust(
        left=0.085, right=0.985, bottom=0.095, top=0.88,
        hspace=0.34, wspace=0.27,
    )
    save_figure(fig, "Fig_8_RAW_DA_response_and_adjustment_timescale_2x2")

def plot_fig6_adjustment_and_short_response(
    rolling_by_site: Dict[str, pd.DataFrame],
    selected_windows: pd.DataFrame,
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
    adjustment_times: pd.DataFrame,
) -> None:
    """Simplified main Fig. 6.

    Top row: WS adjustment diagnostic only (one panel per site).
    Bottom row: selected good-performance 1 h WS response (one panel per site).
    WD adjustment is exported separately as a supplementary diagnostic to keep the main
    figure readable.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), constrained_layout=False)
    letters = [["(a)", "(b)"], ["(c)", "(d)"]]
    pair_specs = [
        ("WRF", "WRF-DA", "WRF → WRF-DA"),
        ("SRTM-WRF", "SRTM-WRF-DA", "SRTM-WRF → SRTM-WRF-DA"),
    ]

    for c, site in enumerate(("Site 1", "Site 2")):
        h = REPRESENTATIVE_HEIGHT[site]
        rolling = rolling_by_site.get(site, pd.DataFrame())
        red = compute_rolling_pair_reduction(rolling, metric="RMSE", window="1h", percent=True)

        # Top: WS adjustment diagnostic.
        ax = axes[0, c]
        if red.empty:
            ax.text(0.5, 0.5, "No common data", transform=ax.transAxes, ha="center", va="center")
        else:
            for ref, da, label in pair_specs:
                col = f"{ref}_to_{da}_WS_RMSE_reduction_pct"
                if col in red.columns:
                    ax.plot(red.index, red[col], label=label, **CASE_STYLE[da])
            ax.axhline(0.0, color="0.35", linewidth=0.9)
            # Vertical markers only; no text annotations inside the panel.
            if adjustment_times is not None and not adjustment_times.empty:
                a = adjustment_times[
                    (adjustment_times["site"] == site) &
                    (adjustment_times["variable"] == "WS") &
                    (adjustment_times["threshold_reduction_pct"] == MAIN_ADJUSTMENT_THRESHOLD_PCT)
                ]
                for _, rr in a.iterrows():
                    t = rr["adjustment_diagnostic_timestamp_local_UTC8"]
                    if pd.notna(t):
                        da_case = "WRF-DA" if str(rr["comparison"]).startswith("WRF ->") else "SRTM-WRF-DA"
                        ax.axvline(pd.Timestamp(t), linewidth=1.0, color=CASE_STYLE[da_case]["color"], alpha=0.75)
        ax.set_xlim(*EVALUATION_WINDOWS[site])
        ax.set_ylabel("1 h WS RMSE reduction (%)")
        setup_time_axis(ax)
        add_panel_label(ax, f"{letters[0][c]} {site}, {h} m")

        # Bottom: selected good-performance 1 h WS series.
        ax = axes[1, c]
        sel = selected_windows[selected_windows["site"] == site] if selected_windows is not None and not selected_windows.empty else pd.DataFrame()
        if sel.empty or site not in obs_by_site:
            ax.text(0.5, 0.5, "No selected 1 h period", transform=ax.transAxes, ha="center", va="center")
        else:
            row = sel.iloc[0]
            d = extract_selected_window_common(site, obs_by_site[site], models_by_site.get(site, {}), row, "WS")
            if not d.empty:
                ax.plot(d.index, d["OBS"], label="OBS", marker="o", markersize=4.0, zorder=8, **OBS_STYLE)
                for case in CASE_ORDER:
                    ax.plot(d.index, d[case], label=case, marker="o", markersize=3.2, **CASE_STYLE[case])
                ax.set_xlim(pd.Timestamp(row["start_local_UTC8"]), pd.Timestamp(row["end_exclusive_local_UTC8"]))
            setup_time_axis(ax, minticks=3, maxticks=7)
        ax.set_ylabel("WS (m s$^{-1}$)")
        ax.set_xlabel("Local time (UTC+8)")
        add_panel_label(ax, f"{letters[1][c]} {site}, selected 1 h")

    pair_handles = [
        Line2D([0], [0], label="WRF → WRF-DA", **CASE_STYLE["WRF-DA"]),
        Line2D([0], [0], label="SRTM-WRF → SRTM-WRF-DA", **CASE_STYLE["SRTM-WRF-DA"]),
    ]
    fig.legend(handles=pair_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2,
               frameon=False, columnspacing=2.2, handlelength=2.6)
    fig.legend(handles=case_legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.002), ncol=5,
               frameon=False, columnspacing=1.15, handlelength=2.3)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.105, top=0.91, hspace=0.42, wspace=0.24)
    save_figure(fig, "Fig_6_WS_adjustment_and_selected_1h_response")


def plot_supplement_wd_adjustment(rolling_by_site: Dict[str, pd.DataFrame], adjustment_times: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.5), constrained_layout=False)
    pair_specs = [
        ("WRF", "WRF-DA", "WRF → WRF-DA"),
        ("SRTM-WRF", "SRTM-WRF-DA", "SRTM-WRF → SRTM-WRF-DA"),
    ]
    for i, site in enumerate(("Site 1", "Site 2")):
        ax = axes[i]
        rolling = rolling_by_site.get(site, pd.DataFrame())
        red = compute_rolling_pair_reduction(rolling, metric="RMSE", window="1h", percent=True)
        if red.empty:
            ax.text(0.5, 0.5, "No common data", transform=ax.transAxes, ha="center", va="center")
        else:
            for ref, da, label in pair_specs:
                col = f"{ref}_to_{da}_WD_RMSE_reduction_pct"
                if col in red.columns:
                    ax.plot(red.index, red[col], label=label, **CASE_STYLE[da])
            ax.axhline(0.0, color="0.35", linewidth=0.9)
        ax.set_xlim(*EVALUATION_WINDOWS[site])
        ax.set_ylabel(f"{site}\n1 h WD cRMSE reduction (%)")
        setup_time_axis(ax)
    axes[-1].set_xlabel("Local time (UTC+8)")
    fig.legend(handles=[
        Line2D([0], [0], label="WRF → WRF-DA", **CASE_STYLE["WRF-DA"]),
        Line2D([0], [0], label="SRTM-WRF → SRTM-WRF-DA", **CASE_STYLE["SRTM-WRF-DA"]),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.13, right=0.985, bottom=0.10, top=0.91, hspace=0.36)
    save_figure(fig, "Fig_S3_1_WD_adjustment_diagnostic")


# =============================================================================
# 12. SUPPLEMENTARY / DIAGNOSTIC FIGURES
# =============================================================================


def plot_fig6_height_resolved_rmse(metrics: pd.DataFrame) -> None:
    """Fig. 6: WS RMSE and WD cRMSE versus LiDAR height (2×2)."""
    if metrics.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), sharex="row", constrained_layout=False)
    letters = [["(a)", "(b)"], ["(c)", "(d)"]]

    for r, site in enumerate(("Site 1", "Site 2")):
        gsite = metrics[metrics["site"] == site]

        for case in CASE_ORDER:
            g = gsite[gsite["case"] == case].sort_values("height_m")
            if g.empty:
                continue

            axes[r, 0].plot(
                g["height_m"], g["WS_RMSE_mps"],
                marker="o", markersize=5.0,
                label=case, **CASE_STYLE[case],
            )
            axes[r, 1].plot(
                g["height_m"], g["WD_cRMSE_deg"],
                marker="o", markersize=5.0,
                label=case, **CASE_STYLE[case],
            )

        axes[r, 0].set_ylabel(f"{site}\nWS RMSE (m s$^{{-1}}$)")
        axes[r, 1].set_ylabel(f"{site}\nWD cRMSE (°)")
        add_panel_label(axes[r, 0], letters[r][0])
        add_panel_label(axes[r, 1], letters[r][1])

        for ax in axes[r, :]:
            ax.grid(True, alpha=0.20, linewidth=0.55)
            ax.tick_params(direction="out", length=4.0, width=0.9)

    axes[0, 0].set_title("Wind speed")
    axes[0, 1].set_title("Wind direction")
    axes[-1, 0].set_xlabel("LiDAR height (m)")
    axes[-1, 1].set_xlabel("LiDAR height (m)")

    h, l = axes[0, 0].get_legend_handles_labels()
    if h:
        fig.legend(
            h, l,
            loc="upper center", bbox_to_anchor=(0.5, 0.995),
            ncol=4, frameon=False, columnspacing=1.5, handlelength=2.1,
        )

    fig.subplots_adjust(
        left=0.10, right=0.985, bottom=0.10, top=0.89,
        hspace=0.34, wspace=0.25,
    )
    save_figure(fig, "Fig_3_3_full_period_height_resolved_RMSE_cRMSE_2x2")


def plot_supplement_da_improvement_by_height(improvements: pd.DataFrame) -> None:
    """Supplement: DA improvement relative to each corresponding no-DA run (2×2)."""
    if improvements.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), sharex="row", constrained_layout=False)
    letters = [["(a)", "(b)"], ["(c)", "(d)"]]
    pair_specs = [
        ("WRF -> WRF-DA", "WRF-DA", "WRF → WRF-DA"),
        ("SRTM-WRF -> SRTM-WRF-DA", "SRTM-WRF-DA", "SRTM-WRF → SRTM-WRF-DA"),
    ]

    for r, site in enumerate(("Site 1", "Site 2")):
        gsite = improvements[improvements["site"] == site]

        for comparison, da_case, label in pair_specs:
            g = gsite[gsite["comparison"] == comparison].sort_values("height_m")
            if g.empty:
                continue

            style = dict(CASE_STYLE[da_case])
            style.update(marker="o", markersize=5.0, linewidth=1.8)

            axes[r, 0].plot(
                g["height_m"], g["WS_RMSE_reduction_pct"],
                label=label, **style,
            )
            axes[r, 1].plot(
                g["height_m"], g["WD_cRMSE_reduction_pct"],
                label=label, **style,
            )

        axes[r, 0].axhline(0.0, color="0.35", linewidth=0.85)
        axes[r, 1].axhline(0.0, color="0.35", linewidth=0.85)
        axes[r, 0].set_ylabel(f"{site}\nWS RMSE reduction (%)")
        axes[r, 1].set_ylabel(f"{site}\nWD cRMSE reduction (%)")
        add_panel_label(axes[r, 0], letters[r][0])
        add_panel_label(axes[r, 1], letters[r][1])

        for ax in axes[r, :]:
            ax.grid(True, alpha=0.20, linewidth=0.55)
            ax.tick_params(direction="out", length=4.0, width=0.9)

    axes[0, 0].set_title("Wind speed DA improvement")
    axes[0, 1].set_title("Wind direction DA improvement")
    axes[-1, 0].set_xlabel("LiDAR height (m)")
    axes[-1, 1].set_xlabel("LiDAR height (m)")

    h, l = axes[0, 0].get_legend_handles_labels()
    if h:
        fig.legend(
            h, l,
            loc="upper center", bbox_to_anchor=(0.5, 0.995),
            ncol=2, frameon=False, columnspacing=2.0, handlelength=2.4,
        )

    fig.subplots_adjust(
        left=0.10, right=0.985, bottom=0.10, top=0.89,
        hspace=0.34, wspace=0.25,
    )
    save_figure(fig, "Fig_3_3_full_period_DA_improvement_by_height_2x2")

def plot_selected_1h_standalone(selected_windows: pd.DataFrame, obs_by_site: Dict[str, pd.DataFrame], models_by_site: Dict[str, Dict[str, pd.DataFrame]]) -> None:
    if selected_windows.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.4), constrained_layout=False)
    for i, site in enumerate(("Site 1", "Site 2")):
        ax = axes[i]
        sel = selected_windows[selected_windows["site"] == site]
        if sel.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            continue
        row = sel.iloc[0]
        d = extract_selected_window_common(site, obs_by_site[site], models_by_site.get(site, {}), row, "WS")
        ax.plot(d.index, d["OBS"], label="OBS", marker="o", markersize=4.3, **OBS_STYLE)
        for case in CASE_ORDER:
            ax.plot(d.index, d[case], label=case, marker="o", markersize=3.4, **CASE_STYLE[case])
        ax.set_ylabel(f"{site}\nWS (m s$^{{-1}}$)")
        ax.set_xlim(pd.Timestamp(row["start_local_UTC8"]), pd.Timestamp(row["end_exclusive_local_UTC8"]))
        setup_time_axis(ax, minticks=3, maxticks=7)
    axes[-1].set_xlabel("Local time (UTC+8)")
    fig.legend(handles=case_legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=5, frameon=False)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.11, top=0.91, hspace=0.34)
    save_figure(fig, "Fig_S3_1_selected_1h_WS_response")


# =============================================================================
# 13. CSV EXPORTS
# =============================================================================

def export_main_timeseries_data(obs_by_site: Dict[str, pd.DataFrame], models_by_site: Dict[str, Dict[str, pd.DataFrame]]) -> None:
    for site in ("Site 1", "Site 2"):
        if site not in obs_by_site:
            continue
        h = MAIN_FIGURE_HEIGHT[site]
        obs = obs_by_site[site]
        models = models_by_site.get(site, {})

        pieces = []
        for var in ("WS", "WD"):
            ocol = f"OBS_{var}_{h}"
            if ocol in obs.columns:
                pieces.append(clip_to_evaluation_window(obs[[ocol]], site).rename(columns={ocol:f"{var}_OBS"}))
            for case in CASE_ORDER:
                dcase = models.get(case, pd.DataFrame())
                col = f"{case}_{var}_{h}"
                if col in dcase.columns:
                    pieces.append(clip_to_evaluation_window(dcase[[col]], site).rename(columns={col:f"{var}_{case}"}))
        if pieces:
            d = pd.concat(pieces, axis=1).sort_index()
            d.index.name = "time_local_UTC8"
            d.to_csv(OUTPUT_DIR / f"3_1_{site.replace(' ', '')}_{h}m_Fig4_actual_support_timeseries.csv", encoding="utf-8-sig")

        # Separate export for the exact common timestamps used by error metrics.
        ws = enforce_common_time_support(site, obs, models, h, "WS")
        wd = enforce_common_time_support(site, obs, models, h, "WD")
        if not ws.empty or not wd.empty:
            dc = ws.add_prefix("WS_").join(wd.add_prefix("WD_"), how="outer")
            dc.index.name = "time_local_UTC8"
            dc.to_csv(OUTPUT_DIR / f"3_1_{site.replace(' ', '')}_{h}m_METRICS_common_support_timeseries.csv", encoding="utf-8-sig")


def export_selected_window_timeseries(selected: pd.DataFrame, obs_by_site: Dict[str, pd.DataFrame], models_by_site: Dict[str, Dict[str, pd.DataFrame]]) -> None:
    if selected.empty:
        return
    for _, row in selected.iterrows():
        site = str(row["site"])
        d = extract_selected_window_common(site, obs_by_site[site], models_by_site.get(site, {}), row, "WS")
        if d.empty:
            continue
        d.index.name = "time_local_UTC8"
        d.to_csv(OUTPUT_DIR / f"3_1_{site.replace(' ', '')}_selected_1h_WS_timeseries.csv", encoding="utf-8-sig")


def build_run_manifest(obs_by_site: Dict[str, pd.DataFrame], models_by_site: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for site in ("Site 1", "Site 2"):
        dirs = YUSHE_CASE_DIRS if site == "Site 1" else MILE_CASE_DIRS
        for case in CASE_ORDER:
            d = models_by_site.get(site, {}).get(case)
            rows.append({
                "site": site,
                "case": case,
                "configured_path": str(dirs[case]),
                "case_loaded": bool(d is not None and not d.empty),
                "broad_bookkeeping_start_UTC": SIMULATION_PERIOD_UTC[site][0],
                "broad_bookkeeping_end_UTC": SIMULATION_PERIOD_UTC[site][1],
                "model_spinup_h_from_manuscript": MODEL_SPINUP_H,
                "DA_namelist_start_UTC": DA_NAMELIST_START_UTC[site] if case in ("WRF-DA", "SRTM-WRF-DA") else pd.NaT,
                "DA_namelist_start_local_UTC8": DA_NAMELIST_START_LOCAL_UTC8[site] if case in ("WRF-DA", "SRTM-WRF-DA") else pd.NaT,
                "evaluation_start_local_UTC8": EVALUATION_WINDOWS[site][0],
                "evaluation_end_exclusive_local_UTC8": EVALUATION_WINDOWS[site][1],
                "configuration_note": CASE_CONFIGURATION_NOTE[(site, case)],
                "LiDAR_input_interval_min": COMPARISON_CADENCE_MIN if case in ("WRF-DA", "SRTM-WRF-DA") else np.nan,
                "temporal_half_window_h": TEMPORAL_HALF_WINDOW_H.get(case, np.nan),
                "temporal_half_window_min": 60.0 * TEMPORAL_HALF_WINDOW_H[case] if case in TEMPORAL_HALF_WINDOW_H else np.nan,
                "model_first_time": pd.NaT if d is None or d.empty else d.index.min(),
                "model_last_time": pd.NaT if d is None or d.empty else d.index.max(),
                "model_n_10min": 0 if d is None else len(d),
                "obs_n_rows_after_clip": 0 if site not in obs_by_site else len(obs_by_site[site]),
            })
    return pd.DataFrame(rows)


# =============================================================================
# 14. MAIN
# =============================================================================

def write_methodology_consistency_csv() -> None:
    rows = []
    for site in ("Site 1", "Site 2"):
        start, end = EVALUATION_WINDOWS[site]
        rows.append({
            "site": site,
            "evaluation_start_local_UTC8": start,
            "evaluation_end_exclusive_local_UTC8": end,
            "evaluation_duration_h": (end - start).total_seconds() / 3600.0,
            "model_spinup_h": MODEL_SPINUP_H,
            "DA_namelist_start_UTC": DA_NAMELIST_START_UTC[site],
            "DA_namelist_start_local_UTC8": DA_NAMELIST_START_LOCAL_UTC8[site],
            "first_assimilated_reference_local_UTC8": FIRST_ASSIMILATED_OBS_LOCAL[site],
            "LiDAR_input_interval_min": COMPARISON_CADENCE_MIN,
            "WRF_DA_temporal_half_window_h": TEMPORAL_HALF_WINDOW_H["WRF-DA"],
            "SRTM_WRF_DA_temporal_half_window_h": TEMPORAL_HALF_WINDOW_H["SRTM-WRF-DA"],
            "WRF_DA_temporal_half_window_min": 60.0 * TEMPORAL_HALF_WINDOW_H["WRF-DA"],
            "SRTM_WRF_DA_temporal_half_window_min": 60.0 * TEMPORAL_HALF_WINDOW_H["SRTM-WRF-DA"],
            "main_figure_height_m": MAIN_FIGURE_HEIGHT[site],
            "all_LiDAR_heights_m": ";".join(map(str, SITE_HEIGHTS[site])),
            "refined_pair_clean_DA_only_contrast": site != "Site 1",
            "note": (
                "Site 1 refined no-DA currently uses the user-requested 9/3/1/0.33 km run; "
                "do not interpret this refined pair as DA-only until grid matching is verified."
                if site == "Site 1" else
                "Site 2 refined no-DA and DA cases use the matched 200 m refined configuration."
            ),
        })
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "3_1_methodology_consistency.csv", index=False, encoding="utf-8-sig")


def write_path_resolution_csv() -> None:
    pd.DataFrame(PATH_RESOLUTION_LOG).to_csv(
        OUTPUT_DIR / "3_1_path_resolution_audit.csv", index=False, encoding="utf-8-sig"
    )

def build_one_hour_alignment_audit() -> pd.DataFrame:
    """Document why MATLAB had a -1 h relative plot shift without applying it to OBS.

    Site 1 DA namelist start: 2022-12-20 17:00 UTC = 2022-12-21 01:00 UTC+8.
    The Python analysis keeps absolute UTC+8 clocks, so OBS shift = 0 h.
    """
    rows = []
    for day, path in YUSHE_OBS_XLSX.items():
        try:
            sheet = YUSHE_OBS_SHEETS[day]
            df = read_excel_columns(path, sheet, list(YUSHE_TIME_COLUMNS.values()), 2, 144)
            hh = clean_numeric(df[YUSHE_TIME_COLUMNS["hour"]])
            mm = clean_numeric(df[YUSHE_TIME_COLUMNS["minute"]])
            ss = clean_numeric(df[YUSHE_TIME_COLUMNS["second"]])
            raw_h_all = hh + mm/60.0 + ss/3600.0
            relative_h_all = raw_h_all + float(YUSHE_MATLAB_RELATIVE_PLOT_SHIFT_H)
            ok = mm.between(0,59) & ss.between(0,59) & raw_h_all.notna()
            raw_h = raw_h_all[ok].dropna()
            relative_h = relative_h_all[ok].dropna()
            rows.append({
                "site":"Site 1",
                "local_day":day,
                "obs_file":str(path),
                "obs_raw_first_clock_h":raw_h.iloc[0] if len(raw_h) else np.nan,
                "obs_raw_last_clock_h":raw_h.iloc[-1] if len(raw_h) else np.nan,
                "old_matlab_relative_first_h":relative_h.iloc[0] if len(relative_h) else np.nan,
                "old_matlab_relative_last_h":relative_h.iloc[-1] if len(relative_h) else np.nan,
                "old_matlab_relative_expression":"HH+MM/60+SS/3600-1",
                "applied_python_obs_shift_h":float(YUSHE_OBS_TIME_SHIFT_H),
                "DA_namelist_start_UTC":DA_NAMELIST_START_UTC["Site 1"],
                "DA_namelist_start_local_UTC8":DA_NAMELIST_START_LOCAL_UTC8["Site 1"],
                "UTC_to_local_conversion_h":8.0,
                "note":"Absolute plots use raw OBS UTC+8. The MATLAB -1 h is a relative-axis convention for a DA run whose local start is 01:00."
            })
        except Exception as exc:
            rows.append({"site":"Site 1","local_day":day,"obs_file":str(path),"note":f"ERROR: {exc}"})
    return pd.DataFrame(rows)


def build_raw_time_range_audit() -> pd.DataFrame:
    """Audit exact MATLAB row selections and UTC->UTC+8 mapping before statistics."""
    rows = []

    # Site 1 OBS: CURRENT MATLAB uses rows 2:144 exactly.
    for day, path in YUSHE_OBS_XLSX.items():
        try:
            sheet = YUSHE_OBS_SHEETS[day]
            cols = list(YUSHE_TIME_COLUMNS.values())
            df = read_excel_columns(path, sheet, cols, 2, 144)
            hh = clean_numeric(df[YUSHE_TIME_COLUMNS["hour"]])
            mm = clean_numeric(df[YUSHE_TIME_COLUMNS["minute"]])
            ss = clean_numeric(df[YUSHE_TIME_COLUMNS["second"]])
            raw_hour = hh + mm/60.0 + ss/3600.0
            local_hour = raw_hour  # OBS is already UTC+8; no -1 h shift in absolute time.
            ok = mm.between(0,59) & ss.between(0,59) & local_hour.ge(0.0) & local_hour.lt(25.0)
            tt = day + pd.to_timedelta(local_hour[ok], unit="h")
            idx2 = pd.DatetimeIndex(tt).round("1s").sort_values()
            rows.append({
                "site":"Site 1", "source":"OBS", "file":str(path),
                "time_basis":"OBS raw Excel HH/MM/SS interpreted directly as local UTC+8; rows 2:144; old MATLAB -1 h used only for relative plotting",
                "raw_N":len(idx2), "raw_time_min":idx2.min() if len(idx2) else pd.NaT,
                "raw_time_max":idx2.max() if len(idx2) else pd.NaT,
                "raw_cadence_sec":_infer_cadence_minutes(idx2)*60 if len(idx2)>1 else np.nan,
                "matlab_row_start_1based":2, "matlab_row_end_1based":144,
                "mapped_local_start":idx2.min() if len(idx2) else pd.NaT,
                "mapped_local_end":idx2.max() if len(idx2) else pd.NaT,
                "selected_N_in_segment":len(idx2),
            })
        except Exception as exc:
            rows.append({"site":"Site 1","source":"OBS","file":str(path),"time_basis":f"ERROR: {exc}"})

    # Site 2 OBS: CURRENT MATLAB reads rows 13:86411; 10-min product uses 600-row steps.
    try:
        cols = list(MILE_TIME_COLUMNS.values())
        df = read_excel_columns(MILE_OBS_XLSX, MILE_OBS_SHEET, cols, 13, 86411)
        hh = clean_numeric(df[MILE_TIME_COLUMNS["hour"]])
        mm = clean_numeric(df[MILE_TIME_COLUMNS["minute"]])
        ss = clean_numeric(df[MILE_TIME_COLUMNS["second"]])
        ok = hh.between(0,23) & mm.between(0,59) & ss.between(0,59)
        tt = pd.Timestamp("2023-09-17") + pd.to_timedelta(hh[ok], unit="h") + pd.to_timedelta(mm[ok], unit="m") + pd.to_timedelta(ss[ok], unit="s")
        idx2 = pd.DatetimeIndex(tt).round("1s").sort_values()
        rows.append({
            "site":"Site 2", "source":"OBS", "file":str(MILE_OBS_XLSX),
            "time_basis":"OBS clock already UTC+8; MATLAB Excel rows 13:86411; 600-row 10-min steps",
            "raw_N":len(idx2), "raw_time_min":idx2.min() if len(idx2) else pd.NaT,
            "raw_time_max":idx2.max() if len(idx2) else pd.NaT,
            "raw_cadence_sec":_infer_cadence_minutes(idx2)*60 if len(idx2)>1 else np.nan,
            "matlab_row_start_1based":13, "matlab_row_end_1based":86411,
            "mapped_local_start":idx2.min() if len(idx2) else pd.NaT,
            "mapped_local_end":idx2.max() if len(idx2) else pd.NaT,
            "selected_N_in_segment":len(idx2),
            "expected_matlab_10min_bins":len(df)//600,
        })
    except Exception as exc:
        rows.append({"site":"Site 2","source":"OBS","file":str(MILE_OBS_XLSX),"time_basis":f"ERROR: {exc}"})

    # WRF: exact MATLAB 1-based inclusive row windows, not raw-hour masks.
    for cfg in build_case_configs():
        for iseg, seg in enumerate(cfg.segments, start=1):
            base_dir = _segment_base_dir(cfg, seg)
            try:
                up = resolve_wrf_file(base_dir, "UU")
                vp = resolve_wrf_file(base_dir, "VV")
                tu = _load_time_column(up)
                tv = _load_time_column(vp)
                finite_u = tu[np.isfinite(tu)]
                finite_v = tv[np.isfinite(tv)]
                raw_dt_sec = float(np.nanmedian(np.diff(finite_u))*3600.0) if len(finite_u)>1 else np.nan

                i0 = int(seg.row_start_1based) - 1
                i1 = int(seg.row_end_1based)
                if i0 < 0 or i1 > len(tu) or i1 <= i0:
                    raise ValueError(
                        f"MATLAB rows {seg.row_start_1based}:{seg.row_end_1based} outside file length {len(tu)}"
                    )
                ts = np.asarray(tu[i0:i1], dtype=float)
                local_h = ts - float(seg.matlab_time_shift_h) + float(seg.matlab_time_add_h)
                mapped = pd.DatetimeIndex(seg.local_day + pd.to_timedelta(local_h, unit="h")).round("1s")
                n_bins = len(ts)//int(seg.block_step_rows)
                label_idx = np.arange(n_bins, dtype=int)*int(seg.block_step_rows)
                mapped_10min = pd.DatetimeIndex(mapped[label_idx]).round(f"{int(COMPARISON_CADENCE_MIN)}min")

                rows.append({
                    "site":cfg.site, "source":cfg.case, "file":str(up),
                    "time_basis":"WRF UTC-based model clock -> current MATLAB time expression -> local UTC+8",
                    "source_matlab":seg.source_matlab,
                    "raw_N":len(finite_u),
                    "raw_time_min":float(np.nanmin(finite_u)) if len(finite_u) else np.nan,
                    "raw_time_max":float(np.nanmax(finite_u)) if len(finite_u) else np.nan,
                    "raw_cadence_sec":raw_dt_sec,
                    "V_raw_N":len(finite_v),
                    "V_raw_time_min":float(np.nanmin(finite_v)) if len(finite_v) else np.nan,
                    "V_raw_time_max":float(np.nanmax(finite_v)) if len(finite_v) else np.nan,
                    "segment_index":iseg,
                    "matlab_row_start_1based":seg.row_start_1based,
                    "matlab_row_end_1based":seg.row_end_1based,
                    "matlab_time_shift_h":seg.matlab_time_shift_h,
                    "matlab_time_add_h":seg.matlab_time_add_h,
                    "matlab_block_step_rows":seg.block_step_rows,
                    "selected_N_in_segment":len(ts),
                    "processed_10min_N":n_bins,
                    "mapped_local_start":mapped_10min.min() if len(mapped_10min) else pd.NaT,
                    "mapped_local_end":mapped_10min.max() if len(mapped_10min) else pd.NaT,
                    "mapped_utc_start":(mapped_10min.min()-pd.Timedelta(hours=8)) if len(mapped_10min) else pd.NaT,
                    "mapped_utc_end":(mapped_10min.max()-pd.Timedelta(hours=8)) if len(mapped_10min) else pd.NaT,
                })
            except Exception as exc:
                rows.append({
                    "site":cfg.site, "source":cfg.case, "file":str(base_dir),
                    "source_matlab":seg.source_matlab, "time_basis":f"ERROR: {exc}"
                })
    return pd.DataFrame(rows)

def print_raw_time_audit(audit: pd.DataFrame) -> None:
    print("\nRAW INPUT TIME-RANGE AUDIT (CURRENT MATLAB row windows; WRF converted to UTC+8):")
    if audit.empty:
        print("  <empty>")
        return
    for _, r in audit.iterrows():
        print(
            f"  {r.get('site','')} | {r.get('source','')} | "
            f"rows={r.get('matlab_row_start_1based',np.nan)}:{r.get('matlab_row_end_1based',np.nan)} | "
            f"Nselected={r.get('selected_N_in_segment',np.nan)} | N10min={r.get('processed_10min_N',np.nan)} | "
            f"local={r.get('mapped_local_start','')} .. {r.get('mapped_local_end','')} | "
            f"UTC={r.get('mapped_utc_start','')} .. {r.get('mapped_utc_end','')} | "
            f"MATLAB={r.get('source_matlab','')}"
        )

def build_expected_10min_gap_audit(obs_by_site: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows=[]
    for site, obs in obs_by_site.items():
        if obs.empty:
            continue
        start,end=EVALUATION_WINDOWS[site]
        expected=pd.date_range(start, end-pd.Timedelta(minutes=10), freq="10min")
        present=pd.DatetimeIndex(obs.index).round("1s")
        missing=expected.difference(present)
        for t in missing:
            rows.append({"site":site,"missing_expected_10min_timestamp_local_UTC8":t})
    return pd.DataFrame(rows)


def build_data_sanity_table(obs_by_site: Dict[str, pd.DataFrame], models_by_site: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for site in ("Site 1", "Site 2"):
        obs = obs_by_site.get(site, pd.DataFrame())
        for h in SITE_HEIGHTS[site]:
            for var in ("WS", "WD"):
                ocol = f"OBS_{var}_{h}"
                if ocol in obs.columns:
                    q = obs[ocol].dropna()
                    rows.append({
                        "site": site, "source": "OBS", "height_m": h, "variable": var,
                        "N": len(q), "start": q.index.min() if len(q) else pd.NaT,
                        "end": q.index.max() if len(q) else pd.NaT,
                        "cadence_min": _infer_cadence_minutes(q.index) if len(q) > 1 else np.nan,
                        "mean": circular_mean_deg(q.to_numpy()) if var == "WD" and len(q) else (q.mean() if len(q) else np.nan),
                        "std": q.std(ddof=0) if len(q) else np.nan,
                        "min": q.min() if len(q) else np.nan, "max": q.max() if len(q) else np.nan,
                    })
                for case in CASE_ORDER:
                    d = models_by_site.get(site, {}).get(case, pd.DataFrame())
                    col = f"{case}_{var}_{h}"
                    if col in d.columns:
                        q = d[col].dropna()
                        rows.append({
                            "site": site, "source": case, "height_m": h, "variable": var,
                            "N": len(q), "start": q.index.min() if len(q) else pd.NaT,
                            "end": q.index.max() if len(q) else pd.NaT,
                            "cadence_min": _infer_cadence_minutes(q.index) if len(q) > 1 else np.nan,
                            "mean": circular_mean_deg(q.to_numpy()) if var == "WD" and len(q) else (q.mean() if len(q) else np.nan),
                            "std": q.std(ddof=0) if len(q) else np.nan,
                            "min": q.min() if len(q) else np.nan, "max": q.max() if len(q) else np.nan,
                        })
    return pd.DataFrame(rows)


# =============================================================================
# 12B. FIG. 9 - PRESCRIBED TEMPORAL FORCING VS ACTUAL MODEL RESPONSE
# =============================================================================

def _met_wind_to_uv(ws: np.ndarray, wd_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert meteorological wind direction (from-direction) to U/V."""
    th = np.deg2rad(np.asarray(wd_deg, dtype=float))
    spd = np.asarray(ws, dtype=float)
    u = -spd * np.sin(th)
    v = -spd * np.cos(th)
    return u, v


def _obs_temporal_weight(delta_min: np.ndarray, tau_min: float) -> np.ndarray:
    """WRF observation-nudging trapezoidal temporal weight for one observation.

    W=1 for |dt| <= tau/2;
    W decreases linearly to zero from tau/2 to tau;
    W=0 outside |dt| >= tau.
    """
    a = np.abs(np.asarray(delta_min, dtype=float))
    w = np.zeros_like(a, dtype=float)
    core = a <= (0.5 * tau_min)
    ramp = (a > 0.5 * tau_min) & (a < tau_min)
    w[core] = 1.0
    w[ramp] = 2.0 * (1.0 - a[ramp] / tau_min)
    return np.clip(w, 0.0, 1.0)


def _interp_numeric_time(
    index: pd.DatetimeIndex,
    values: np.ndarray,
    target: pd.DatetimeIndex,
) -> np.ndarray:
    """Linear interpolation on datetime nanoseconds, ignoring NaNs."""
    x = index.view("i8").astype(float)
    y = np.asarray(values, dtype=float)
    xt = target.view("i8").astype(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if np.sum(ok) < 2:
        return np.full(len(target), np.nan, dtype=float)
    xok = x[ok]
    yok = y[ok]
    order = np.argsort(xok)
    xok = xok[order]
    yok = yok[order]
    out = np.interp(xt, xok, yok, left=np.nan, right=np.nan)
    return out


def _select_obs_schedule(
    obs: pd.DataFrame,
    height: int,
    interval_min: float,
) -> pd.DataFrame:
    """Select Site-1 LiDAR observations that represent each DA input schedule."""
    ws_col = f"OBS_WS_{height}"
    wd_col = f"OBS_WD_{height}"
    if ws_col not in obs.columns or wd_col not in obs.columns:
        return pd.DataFrame()

    d = obs[[ws_col, wd_col]].dropna().copy()
    if d.empty:
        return d

    if interval_min <= 10.0 + 1e-6:
        # The LiDAR source itself is 10-min.
        return d

    # The 1-h DA experiment is represented by top-of-hour LiDAR records.
    hourly = d[(d.index.minute == 0) & (d.index.second == 0)].copy()
    if not hourly.empty:
        return hourly

    # Fallback only if the workbook clock has no exact top-of-hour record.
    stride = max(1, int(round(interval_min / 10.0)))
    return d.iloc[::stride].copy()


def build_temporal_innovation_proxy(
    obs: pd.DataFrame,
    ref_raw: pd.DataFrame,
    height: int,
    *,
    obs_interval_min: float,
    tau_h: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    grid_seconds: int = FIG9_GRID_SECONDS,
) -> pd.DataFrame:
    """Construct a temporal-only observation-nudging forcing proxy.

    The temporal part follows the WRF observation-nudging weighting form:

        proxy_q(t) = sum[ W_i(t)^2 * innovation_i ] / sum[ W_i(t) ]

    where innovation_i = OBS_i - WRF_noDA_i.

    This is still deliberately called a *proxy*, rather than the actual nudging
    tendency, because the true WRF tendency also contains the nudging coefficient,
    horizontal/vertical influence weights, and model-internal details.
    """
    tau_min = float(tau_h) * 60.0
    grid = pd.date_range(
        pd.Timestamp(start),
        pd.Timestamp(end),
        freq=f"{int(grid_seconds)}s",
        inclusive="left",
        name="time",
    )
    if len(grid) == 0:
        return pd.DataFrame(index=grid)

    sched = _select_obs_schedule(obs, height, obs_interval_min)
    if sched.empty:
        return pd.DataFrame(index=grid)

    # Include observations whose temporal support overlaps the requested grid.
    support0 = pd.Timestamp(start) - pd.Timedelta(minutes=tau_min)
    support1 = pd.Timestamp(end) + pd.Timedelta(minutes=tau_min)
    sched = sched[(sched.index >= support0) & (sched.index <= support1)].copy()
    if sched.empty:
        return pd.DataFrame(index=grid)

    ws = sched[f"OBS_WS_{height}"].to_numpy(dtype=float)
    wd = sched[f"OBS_WD_{height}"].to_numpy(dtype=float)
    u_obs, v_obs = _met_wind_to_uv(ws, wd)

    u_ref_col = f"WRF_U_{height}"
    v_ref_col = f"WRF_V_{height}"
    if u_ref_col not in ref_raw.columns or v_ref_col not in ref_raw.columns:
        return pd.DataFrame(index=grid)

    u_ref_obs = _interp_numeric_time(
        ref_raw.index, ref_raw[u_ref_col].to_numpy(dtype=float), sched.index
    )
    v_ref_obs = _interp_numeric_time(
        ref_raw.index, ref_raw[v_ref_col].to_numpy(dtype=float), sched.index
    )
    innov_u = u_obs - u_ref_obs
    innov_v = v_obs - v_ref_obs

    grid_ns = grid.view("i8").astype(float)
    num_u = np.zeros(len(grid), dtype=float)
    num_v = np.zeros(len(grid), dtype=float)
    den = np.zeros(len(grid), dtype=float)

    for t_obs, du, dv in zip(sched.index, innov_u, innov_v):
        if not (np.isfinite(du) and np.isfinite(dv)):
            continue
        delta_min = (grid_ns - float(pd.Timestamp(t_obs).value)) / 60e9
        w = _obs_temporal_weight(delta_min, tau_min)

        # WRF-consistent temporal weighting form for the proxy:
        # numerator uses W^2, denominator uses W.
        num_u += (w ** 2) * du
        num_v += (w ** 2) * dv
        den += w

    with np.errstate(invalid="ignore", divide="ignore"):
        fu = np.where(den > 0.0, num_u / den, np.nan)
        fv = np.where(den > 0.0, num_v / den, np.nan)

    out = pd.DataFrame(index=grid)
    out["forcing_proxy_U"] = fu
    out["forcing_proxy_V"] = fv
    out["forcing_proxy_mag"] = np.sqrt(fu**2 + fv**2)
    out["temporal_weight_sum"] = den
    return out




def build_temporal_innovation_proxy_dynamic(
    obs: pd.DataFrame,
    ref_raw: pd.DataFrame,
    height: int,
    *,
    obs_interval_min: float,
    tau_h: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    grid_seconds: int = FIG9_GRID_SECONDS,
) -> pd.DataFrame:
    """Construct a temporal-only forcing proxy using *current-time* No-DA state.

    This follows the same WRF-consistent temporal weighting form as Fig. 9,
    but updates the innovation at every model-analysis time t instead of fixing
    it at each observation timestamp t_i:

        proxy_q(t) = sum[ W_i(t)^2 * (OBS_i - WRF_noDA(t)) ] / sum[ W_i(t) ]

    The result is still a *proxy*, not the exact WRF nudging tendency, because
    the real tendency also includes the nudging coefficient plus spatial
    influence weights and model-internal details.
    """
    tau_min = float(tau_h) * 60.0
    grid = pd.date_range(
        pd.Timestamp(start),
        pd.Timestamp(end),
        freq=f"{int(grid_seconds)}s",
        inclusive="left",
        name="time",
    )
    if len(grid) == 0:
        return pd.DataFrame(index=grid)

    sched = _select_obs_schedule(obs, height, obs_interval_min)
    if sched.empty:
        return pd.DataFrame(index=grid)

    support0 = pd.Timestamp(start) - pd.Timedelta(minutes=tau_min)
    support1 = pd.Timestamp(end) + pd.Timedelta(minutes=tau_min)
    sched = sched[(sched.index >= support0) & (sched.index <= support1)].copy()
    if sched.empty:
        return pd.DataFrame(index=grid)

    ws = sched[f"OBS_WS_{height}"].to_numpy(dtype=float)
    wd = sched[f"OBS_WD_{height}"].to_numpy(dtype=float)
    u_obs, v_obs = _met_wind_to_uv(ws, wd)

    u_ref_col = f"WRF_U_{height}"
    v_ref_col = f"WRF_V_{height}"
    if u_ref_col not in ref_raw.columns or v_ref_col not in ref_raw.columns:
        return pd.DataFrame(index=grid)

    # Current-time No-DA reference state q_m(t) on the uniform analysis grid.
    u_ref_grid = _interp_numeric_time(
        ref_raw.index, ref_raw[u_ref_col].to_numpy(dtype=float), grid
    )
    v_ref_grid = _interp_numeric_time(
        ref_raw.index, ref_raw[v_ref_col].to_numpy(dtype=float), grid
    )

    grid_ns = grid.view("i8").astype(float)
    num_u = np.zeros(len(grid), dtype=float)
    num_v = np.zeros(len(grid), dtype=float)
    den = np.zeros(len(grid), dtype=float)

    for t_obs, uo, vo in zip(sched.index, u_obs, v_obs):
        if not (np.isfinite(uo) and np.isfinite(vo)):
            continue
        delta_min = (grid_ns - float(pd.Timestamp(t_obs).value)) / 60e9
        w = _obs_temporal_weight(delta_min, tau_min)
        num_u += (w ** 2) * (uo - u_ref_grid)
        num_v += (w ** 2) * (vo - v_ref_grid)
        den += w

    with np.errstate(invalid="ignore", divide="ignore"):
        fu = np.where(den > 0.0, num_u / den, np.nan)
        fv = np.where(den > 0.0, num_v / den, np.nan)

    out = pd.DataFrame(index=grid)
    out["forcing_proxy_U"] = fu
    out["forcing_proxy_V"] = fv
    out["forcing_proxy_mag"] = np.sqrt(fu**2 + fv**2)
    out["temporal_weight_sum"] = den
    return out


def build_da_minus_noda_response_on_grid(
    ref_raw: pd.DataFrame,
    da_raw: pd.DataFrame,
    height: int,
    grid: pd.DatetimeIndex,
    *,
    ref_prefix: str = "WRF",
    da_prefix: str,
) -> pd.DataFrame:
    """Interpolate DA-minus-noDA U/V response onto one uniform grid."""
    cols = [
        f"{ref_prefix}_U_{height}", f"{ref_prefix}_V_{height}",
        f"{da_prefix}_U_{height}", f"{da_prefix}_V_{height}",
    ]
    if (
        cols[0] not in ref_raw.columns or cols[1] not in ref_raw.columns
        or cols[2] not in da_raw.columns or cols[3] not in da_raw.columns
    ):
        return pd.DataFrame(index=grid)

    u_ref = _interp_numeric_time(ref_raw.index, ref_raw[cols[0]].to_numpy(dtype=float), grid)
    v_ref = _interp_numeric_time(ref_raw.index, ref_raw[cols[1]].to_numpy(dtype=float), grid)
    u_da = _interp_numeric_time(da_raw.index, da_raw[cols[2]].to_numpy(dtype=float), grid)
    v_da = _interp_numeric_time(da_raw.index, da_raw[cols[3]].to_numpy(dtype=float), grid)

    du = u_da - u_ref
    dv = v_da - v_ref

    out = pd.DataFrame(index=grid)
    out["response_U"] = du
    out["response_V"] = dv
    out["response_mag"] = np.sqrt(du**2 + dv**2)
    return out


def _vector_lag_correlation(
    forcing: pd.DataFrame,
    response: pd.DataFrame,
    *,
    tau_min: float,
    max_lag_min: Optional[float] = None,
    grid_seconds: int = FIG9_GRID_SECONDS,
) -> Tuple[float, float, pd.DataFrame]:
    """Find the positive lag maximizing vector-component forcing/response correlation.

    By default the search remains 0..tau_min (legacy/Fig.10 behavior).  Fig.9 now
    explicitly passes max_lag_min=observation interval so the diagnostic is not
    artificially capped at T_lag/tau <= 1.
    """
    d = forcing[["forcing_proxy_U", "forcing_proxy_V"]].join(
        response[["response_U", "response_V"]], how="inner"
    ).dropna()
    if len(d) < 20:
        return np.nan, np.nan, pd.DataFrame()

    arr = d.to_numpy(dtype=float)
    # Standardize each component independently so U and V have equal leverage.
    for j in range(arr.shape[1]):
        mu = np.nanmean(arr[:, j])
        sd = np.nanstd(arr[:, j])
        if not np.isfinite(sd) or sd <= 0:
            arr[:, j] = np.nan
        else:
            arr[:, j] = (arr[:, j] - mu) / sd

    search_max_lag_min = float(tau_min) if max_lag_min is None else float(max_lag_min)
    if not np.isfinite(search_max_lag_min) or search_max_lag_min <= 0:
        search_max_lag_min = float(tau_min)
    max_steps = max(1, int(round(search_max_lag_min * 60.0 / float(grid_seconds))))
    rows = []

    for k in range(max_steps + 1):
        if k == 0:
            f = arr[:, 0:2]
            r = arr[:, 2:4]
        else:
            f = arr[:-k, 0:2]
            r = arr[k:, 2:4]

        valid = np.isfinite(f).all(axis=1) & np.isfinite(r).all(axis=1)
        if np.sum(valid) < 20:
            corr = np.nan
        else:
            # Flatten standardized U and V together: one vector correlation metric.
            xf = f[valid].reshape(-1)
            yr = r[valid].reshape(-1)
            if np.nanstd(xf) <= 0 or np.nanstd(yr) <= 0:
                corr = np.nan
            else:
                corr = float(np.corrcoef(xf, yr)[0, 1])

        rows.append({
            "lag_min": k * float(grid_seconds) / 60.0,
            "correlation": corr,
        })

    curve = pd.DataFrame(rows)
    good = curve.dropna(subset=["correlation"])
    if good.empty:
        return np.nan, np.nan, curve

    ibest = good["correlation"].idxmax()
    tlag = float(good.loc[ibest, "lag_min"])
    peak = float(good.loc[ibest, "correlation"])
    return tlag, peak, curve


def _robust_unit_scale(values: pd.Series) -> np.ndarray:
    """Robust 0-1 scaling for mechanism-panel visualization only."""
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(x)
    out = np.full_like(x, np.nan, dtype=float)
    if np.sum(ok) < 2:
        return out
    lo = float(np.nanpercentile(x[ok], 5.0))
    hi = float(np.nanpercentile(x[ok], 95.0))
    if not np.isfinite(hi - lo) or hi <= lo:
        return out
    out[ok] = (x[ok] - lo) / (hi - lo)
    return np.clip(out, -0.10, 1.20)


def compute_fig9_temporal_forcing_response(
    obs_by_site: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Compute Fig. 9 using the fixed-observation-innovation W^2 proxy.

    Panel (b) remains a clean Site-1 WRF-DA frequency comparison (10 min vs 1 h).
    Panels (c,d) use Site 1 only: WRF-DA (10 min), SRTM-WRF-DA (10 min),
    and WRF-DA (1 h).  This avoids mixing the Site-2 10-min observation stream
    into the mechanism diagnostic while retaining the Site-1 terrain-refined DA case.
    """

    lag_rows = []
    corr_curves: Dict[str, pd.DataFrame] = {}
    representative_rows = []

    analysis_specs = []

    if 'Site 1' in obs_by_site and not obs_by_site['Site 1'].empty:
        obs1 = obs_by_site['Site 1']
        analysis_specs.extend([
            dict(
                site='Site 1',
                obs=obs1,
                label='Site 1 WRF-DA (10 min)',
                rep_label='WRF-DA 10 min',
                ref_cfg=CaseConfig('Site 1', 'WRF', YUSHE_CASE_DIRS['WRF'], YUSHE_SEGMENTS['WRF']),
                da_cfg=CaseConfig('Site 1', 'WRF-DA', YUSHE_CASE_DIRS['WRF-DA'], YUSHE_SEGMENTS['WRF-DA']),
                heights=SITE_HEIGHTS['Site 1'],
                ref_prefix='WRF',
                da_prefix='WRF-DA-10min',
                obs_interval_min=10.0,
                tau_h=0.111,
                include_representative=True,
            ),
            dict(
                site='Site 1',
                obs=obs1,
                label='Site 1 SRTM-WRF-DA (10 min)',
                rep_label=None,
                ref_cfg=CaseConfig('Site 1', 'SRTM-WRF', YUSHE_CASE_DIRS['SRTM-WRF'], YUSHE_SEGMENTS['SRTM-WRF']),
                da_cfg=CaseConfig('Site 1', 'SRTM-WRF-DA', YUSHE_CASE_DIRS['SRTM-WRF-DA'], YUSHE_SEGMENTS['SRTM-WRF-DA']),
                heights=SITE_HEIGHTS['Site 1'],
                ref_prefix='WRF',
                da_prefix='SRTM-WRF-DA-10min',
                obs_interval_min=10.0,
                tau_h=0.111,
                include_representative=False,
            ),
            dict(
                site='Site 1',
                obs=obs1,
                label='Site 1 WRF-DA (1 h)',
                rep_label='WRF-DA 1 h',
                ref_cfg=CaseConfig('Site 1', 'WRF', YUSHE_CASE_DIRS['WRF'], YUSHE_SEGMENTS['WRF']),
                da_cfg=build_site1_wrf_da_1h_config(),
                heights=SITE_HEIGHTS['Site 1'],
                ref_prefix='WRF',
                da_prefix='WRF-DA-1h',
                obs_interval_min=60.0,
                tau_h=0.666,
                include_representative=True,
            ),
        ])

    raw_cache = {}

    def _read_cached(cfg: CaseConfig, heights, prefix: str) -> pd.DataFrame:
        key = (cfg.site, cfg.case, prefix)
        if key not in raw_cache:
            raw_cache[key] = read_raw_case(cfg, heights, output_prefix=prefix)
        return raw_cache[key]

    for spec in analysis_specs:
        site = spec['site']
        obs = spec['obs']
        heights = spec['heights']
        tau_h = float(spec['tau_h'])
        tau_min = tau_h * 60.0
        interval = float(spec['obs_interval_min'])
        label = str(spec['label'])
        rep_label = spec['rep_label']

        try:
            raw_ref = _read_cached(spec['ref_cfg'], heights, 'WRF')
        except Exception as exc:
            warnings.warn(f"Fig.9 raw no-DA read failed for {label}: {exc}")
            continue
        try:
            raw_da = _read_cached(spec['da_cfg'], heights, str(spec['da_prefix']))
        except Exception as exc:
            warnings.warn(f"Fig.9 raw DA read failed for {label}: {exc}")
            continue

        if raw_ref.empty or raw_da.empty:
            continue

        common_start = max(
            pd.Timestamp(raw_ref.index.min()),
            pd.Timestamp(raw_da.index.min()),
            pd.Timestamp(obs.index.min()),
        )
        common_end = min(
            pd.Timestamp(raw_ref.index.max()),
            pd.Timestamp(raw_da.index.max()),
            pd.Timestamp(obs.index.max()),
        )

        # Fair frequency/case comparison at Site 1: all Fig.9 Site-1 lag curves
        # use the same Dec-22 interval that is available to the 1-h experiment.
        if site == 'Site 1':
            common_start = max(common_start, pd.Timestamp('2022-12-22 01:00:00'))
            common_end = min(common_end, pd.Timestamp('2022-12-22 22:20:00'))

        if common_end <= common_start:
            continue

        for h in heights:
            forcing = build_temporal_innovation_proxy(
                obs, raw_ref, h,
                obs_interval_min=interval,
                tau_h=tau_h,
                start=common_start,
                end=common_end,
            )
            if forcing.empty:
                continue

            response = build_da_minus_noda_response_on_grid(
                raw_ref, raw_da, h, forcing.index,
                ref_prefix='WRF', da_prefix=str(spec['da_prefix']),
            )
            # Search over one full observation/update interval, not merely tau.
            # This allows T_lag/tau to exceed 1 when the diagnosed peak genuinely
            # occurs later than the prescribed temporal half window.
            tlag, peak_corr, curve = _vector_lag_correlation(
                forcing, response,
                tau_min=tau_min,
                max_lag_min=interval,
            )

            corr_join = forcing[["forcing_proxy_U", "forcing_proxy_V"]].join(
                response[["response_U", "response_V"]], how="inner"
            ).dropna()
            n_common_grid = int(len(corr_join))
            lag_tol = float(FIG9_GRID_SECONDS) / 60.0 + 1e-9
            peak_at_boundary = bool(
                np.isfinite(tlag) and abs(float(tlag) - float(interval)) <= lag_tol
            )
            if peak_at_boundary:
                warnings.warn(
                    f"Fig.9 {label} at {h} m: correlation peak occurs at the "
                    f"search boundary ({interval:.1f} min); true lag may be longer."
                )

            lag_rows.append({
                'site': site,
                'DA_scheme': label,
                'height_m': int(h),
                'obs_interval_min': interval,
                'tau_h': tau_h,
                'tau_min': tau_min,
                'tau_over_obs_interval': tau_min / interval,
                'T_lag_min': tlag,
                'T_lag_over_tau': tlag / tau_min if np.isfinite(tlag) and tau_min > 0 else np.nan,
                'peak_vector_correlation': peak_corr,
                'search_max_lag_min': interval,
                'peak_at_search_boundary': peak_at_boundary,
                'N_common_grid_samples': n_common_grid,
                'analysis_start_local_UTC8': common_start,
                'analysis_end_local_UTC8': common_end,
                'grid_seconds': FIG9_GRID_SECONDS,
                'forcing_definition': 'sum(W_t^2 * (OBS-WRF_noDA)) / sum(W_t), temporal-only U/V innovation proxy',
                'response_definition': 'DA-minus-noDA U/V response against the matched no-DA reference',
            })

            if rep_label is not None and h == REPRESENTATIVE_HEIGHT['Site 1']:
                c = curve.copy()
                if not c.empty:
                    c['DA_scheme'] = rep_label
                    c['height_m'] = h
                    c['tau_min'] = tau_min
                    corr_curves[rep_label] = c

        if rep_label is not None and spec.get('include_representative', False):
            h = REPRESENTATIVE_HEIGHT['Site 1']
            seg_start = max(pd.Timestamp(FIG9_EXAMPLE_START), common_start)
            seg_end = min(pd.Timestamp(FIG9_EXAMPLE_END), common_end)
            if seg_end > seg_start:
                forcing = build_temporal_innovation_proxy(
                    obs, raw_ref, h,
                    obs_interval_min=interval,
                    tau_h=tau_h,
                    start=seg_start,
                    end=seg_end,
                )
                response = build_da_minus_noda_response_on_grid(
                    raw_ref, raw_da, h, forcing.index,
                    ref_prefix='WRF', da_prefix=str(spec['da_prefix']),
                )
                d = forcing[['forcing_proxy_mag']].join(response[['response_mag']], how='inner')
                if not d.empty:
                    fscaled = _robust_unit_scale(d['forcing_proxy_mag'])
                    rscaled = _robust_unit_scale(d['response_mag'])
                    for tt, fs, rs in zip(d.index, fscaled, rscaled):
                        representative_rows.append({
                            'time_local_UTC8': tt,
                            'DA_scheme': rep_label,
                            'height_m': h,
                            'forcing_proxy_normalized': fs,
                            'response_DA_minus_noDA_normalized': rs,
                            'forcing_proxy_mag_mps': float(d.loc[tt, 'forcing_proxy_mag']) if np.isfinite(d.loc[tt, 'forcing_proxy_mag']) else np.nan,
                            'response_mag_mps': float(d.loc[tt, 'response_mag']) if np.isfinite(d.loc[tt, 'response_mag']) else np.nan,
                        })

    lag_table = pd.DataFrame(lag_rows)
    representative = pd.DataFrame(representative_rows)
    return lag_table, representative, corr_curves



def compute_fig10_temporal_forcing_response(
    obs_site1: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Compute Fig. 10 using the current-time innovation forcing proxy.

    Fig. 9 is retained as the fixed-observation-innovation W^2 proxy;
    Fig. 10 recomputes the mechanism diagnostic with

        sum[W_t^2 * (OBS_i - WRF_noDA(t))] / sum[W_t].
    """
    heights = SITE_HEIGHTS["Site 1"]

    wrf_cfg = CaseConfig(
        "Site 1", "WRF",
        YUSHE_CASE_DIRS["WRF"], YUSHE_SEGMENTS["WRF"],
    )
    da10_cfg = CaseConfig(
        "Site 1", "WRF-DA",
        YUSHE_CASE_DIRS["WRF-DA"], YUSHE_SEGMENTS["WRF-DA"],
    )
    da1_cfg = build_site1_wrf_da_1h_config()

    raw_ref = read_raw_case(wrf_cfg, heights, output_prefix="WRF")

    raw_da = {}
    try:
        raw_da["WRF-DA 10 min"] = read_raw_case(
            da10_cfg, heights, output_prefix="WRF-DA-10min"
        )
    except Exception as exc:
        warnings.warn(f"Fig.10 10-min DA raw read failed: {exc}")
        raw_da["WRF-DA 10 min"] = pd.DataFrame()

    try:
        raw_da["WRF-DA 1 h"] = read_raw_case(
            da1_cfg, heights, output_prefix="WRF-DA-1h"
        )
    except Exception as exc:
        warnings.warn(f"Fig.10 1-h DA raw read failed: {exc}")
        raw_da["WRF-DA 1 h"] = pd.DataFrame()

    lag_rows = []
    corr_curves: Dict[str, pd.DataFrame] = {}
    representative_rows = []

    for scheme, cfg in FIG9_DA_SCHEMES.items():
        da = raw_da.get(scheme, pd.DataFrame())
        if raw_ref.empty or da.empty:
            continue

        tau_min = float(cfg["tau_h"]) * 60.0
        interval = float(cfg["obs_interval_min"])
        da_prefix = str(cfg["da_prefix"])

        common_start = max(
            pd.Timestamp(raw_ref.index.min()),
            pd.Timestamp(da.index.min()),
            pd.Timestamp(obs_site1.index.min()),
        )
        common_end = min(
            pd.Timestamp(raw_ref.index.max()),
            pd.Timestamp(da.index.max()),
            pd.Timestamp(obs_site1.index.max()),
        )
        if common_end <= common_start:
            continue

        for h in heights:
            forcing = build_temporal_innovation_proxy_dynamic(
                obs_site1, raw_ref, h,
                obs_interval_min=interval,
                tau_h=float(cfg["tau_h"]),
                start=common_start,
                end=common_end,
            )
            if forcing.empty:
                continue

            response = build_da_minus_noda_response_on_grid(
                raw_ref, da, h, forcing.index,
                ref_prefix="WRF", da_prefix=da_prefix,
            )
            tlag, peak_corr, curve = _vector_lag_correlation(
                forcing, response, tau_min=tau_min,
            )

            lag_rows.append({
                "site": "Site 1",
                "DA_scheme": scheme,
                "height_m": int(h),
                "obs_interval_min": interval,
                "tau_h": float(cfg["tau_h"]),
                "tau_min": tau_min,
                "tau_over_obs_interval": tau_min / interval,
                "T_lag_min": tlag,
                "T_lag_over_tau": tlag / tau_min if np.isfinite(tlag) and tau_min > 0 else np.nan,
                "peak_vector_correlation": peak_corr,
                "analysis_start_local_UTC8": common_start,
                "analysis_end_local_UTC8": common_end,
                "grid_seconds": FIG9_GRID_SECONDS,
                "forcing_definition": "sum(W_t^2 * (OBS_i-WRF_noDA(t))) / sum(W_t), temporal-only U/V innovation proxy",
                "response_definition": "DA-minus-noDA WRF U/V",
            })

            if h == REPRESENTATIVE_HEIGHT["Site 1"]:
                c = curve.copy()
                if not c.empty:
                    c["DA_scheme"] = scheme
                    c["height_m"] = h
                    c["tau_min"] = tau_min
                    corr_curves[scheme] = c

        h = REPRESENTATIVE_HEIGHT["Site 1"]
        seg_start = max(pd.Timestamp(FIG9_EXAMPLE_START), common_start)
        seg_end = min(pd.Timestamp(FIG9_EXAMPLE_END), common_end)

        if seg_end > seg_start:
            forcing = build_temporal_innovation_proxy_dynamic(
                obs_site1, raw_ref, h,
                obs_interval_min=interval,
                tau_h=float(cfg["tau_h"]),
                start=seg_start,
                end=seg_end,
            )
            response = build_da_minus_noda_response_on_grid(
                raw_ref, da, h, forcing.index,
                ref_prefix="WRF", da_prefix=da_prefix,
            )

            d = forcing[["forcing_proxy_mag"]].join(
                response[["response_mag"]], how="inner"
            )
            if not d.empty:
                fscaled = _robust_unit_scale(d["forcing_proxy_mag"])
                rscaled = _robust_unit_scale(d["response_mag"])
                for tt, fs, rs in zip(d.index, fscaled, rscaled):
                    representative_rows.append({
                        "time_local_UTC8": tt,
                        "DA_scheme": scheme,
                        "height_m": h,
                        "forcing_proxy_normalized": fs,
                        "response_DA_minus_noDA_normalized": rs,
                        "forcing_proxy_mag_mps": float(d.loc[tt, "forcing_proxy_mag"])
                        if np.isfinite(d.loc[tt, "forcing_proxy_mag"]) else np.nan,
                        "response_mag_mps": float(d.loc[tt, "response_mag"])
                        if np.isfinite(d.loc[tt, "response_mag"]) else np.nan,
                    })

    lag_table = pd.DataFrame(lag_rows)
    representative = pd.DataFrame(representative_rows)
    return lag_table, representative, corr_curves


def plot_fig10_temporal_forcing_and_response(
    lag_table: pd.DataFrame,
    representative: pd.DataFrame,
) -> None:
    """Fig. 10: temporal-weighting/forcing-response diagnostic using current-time innovation."""
    if lag_table is None or lag_table.empty:
        warnings.warn("Fig.10 skipped because no forcing-response lag diagnostics were available.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), constrained_layout=False)

    scheme_style = {
        "WRF-DA 10 min": dict(color=CASE_STYLE["WRF-DA"]["color"], marker="o"),
        "WRF-DA 1 h": dict(color="#7A3E00", marker="s"),
    }

    def _annotate_extrema(ax, x, y, scheme: str, value_fmt: str = "{:.1f}") -> None:
        """Annotate Fig.10(c,d) extrema into the central blank space.

        Placement rule requested for readability:
          - lower 10-min DA curve: labels always above the curve;
          - upper 1-h DA curve: labels always below the curve.
        Horizontal offsets are adjusted near the left/right edges so labels stay inside.
        """
        x_arr = np.asarray(pd.Series(x), dtype=float)
        y_arr = np.asarray(pd.Series(y), dtype=float)
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        if valid.sum() == 0:
            return
        x_arr = x_arr[valid]
        y_arr = y_arr[valid]
        idx_min = int(np.argmin(y_arr))
        idx_max = int(np.argmax(y_arr))
        x_mid = float(np.nanmedian(x_arr))

        # Vertical placement depends only on which curve it is.
        # 10-min DA is the lower curve -> put both labels above it.
        # 1-h DA is the upper curve   -> put both labels below it.
        if scheme == "WRF-DA 10 min":
            dy = 12
            va = "bottom"
        else:
            dy = -12
            va = "top"

        for kind, idx in (("min", idx_min), ("max", idx_max)):
            xx = float(x_arr[idx])
            yy = float(y_arr[idx])

            # Small horizontal separation: keep labels away from panel edges.
            if xx >= x_mid:
                dx = -8
                ha = "right"
            else:
                dx = 8
                ha = "left"

            label = f"{kind}=" + value_fmt.format(yy)
            ax.annotate(
                label,
                xy=(xx, yy),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha, va=va,
                fontsize=8.8,
                color=scheme_style[scheme]["color"],
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.18),
                arrowprops=dict(
                    arrowstyle="-",
                    color=scheme_style[scheme]["color"],
                    lw=0.8, alpha=0.75,
                    shrinkA=0, shrinkB=0,
                ),
                zorder=6,
            )

    ax = axes[0, 0]
    xnorm = np.linspace(-1.8, 1.8, 1000)
    tau_ratio = 0.111 * 60.0 / 10.0
    individual = []
    for center in (-1.0, 0.0, 1.0):
        delta_norm = xnorm - center
        a = np.abs(delta_norm)
        w = np.zeros_like(a)
        w[a <= tau_ratio / 2.0] = 1.0
        ramp = (a > tau_ratio / 2.0) & (a < tau_ratio)
        w[ramp] = 2.0 * (1.0 - a[ramp] / tau_ratio)
        individual.append(w)
        ax.plot(xnorm, w, color="0.68", linewidth=1.0, linestyle="-", alpha=0.85)
    total = np.sum(np.vstack(individual), axis=0)
    ax.plot(xnorm, total, color="black", linewidth=2.0)
    ax.text(0.03, 0.15, "Grey: individual temporal weights\nBlack: combined temporal weight",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8,
            bbox=dict(facecolor="white", edgecolor="0.82", alpha=0.88, boxstyle="round,pad=0.25"))
    for center in (-1.0, 0.0, 1.0):
        ax.axvline(center, color="0.82", linewidth=0.7)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-0.03, max(1.18, np.nanmax(total) * 1.08))
    ax.set_xlabel(r"Normalized time, $(t-t_0)/\Delta t_{obs}$")
    ax.set_ylabel(r"Temporal weight, $W_t$")
    ax.set_title("Prescribed temporal weighting")
    ax.text(0.03, 0.96,
            "10-min DA: $\tau$=6.66 min\n"
            "1-h DA: $\tau$=39.96 min\n"
            r"$\tau/\Delta t_{obs}$=0.666 for both",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.1)
    add_panel_label(ax, "(a)")
    ax.grid(True, alpha=0.16, linewidth=0.5)

    ax = axes[0, 1]
    if representative is not None and not representative.empty:
        for scheme in ("WRF-DA 10 min", "WRF-DA 1 h"):
            g = representative[representative["DA_scheme"] == scheme].sort_values("time_local_UTC8")
            if g.empty:
                continue
            st = scheme_style[scheme]
            ax.plot(g["time_local_UTC8"], g["forcing_proxy_normalized"], color=st["color"], linestyle=":", linewidth=1.45, alpha=0.92)
            ax.plot(g["time_local_UTC8"], g["response_DA_minus_noDA_normalized"], color=st["color"], linestyle="-", linewidth=2.05)
        ax.set_ylim(-0.10, 1.20)
        ax.set_xlabel("Local time (UTC+8)")
        ax.set_ylabel("Normalized magnitude")
        ax.set_title(f"Current-time innovation proxy and DA response, Site 1 ({REPRESENTATIVE_HEIGHT['Site 1']} m)")
        setup_time_axis(ax, minticks=4, maxticks=6)
    else:
        ax.text(0.5, 0.5, "No representative forcing-response series", transform=ax.transAxes, ha="center", va="center")
    add_panel_label(ax, "(b)")
    ax.grid(True, alpha=0.16, linewidth=0.5)

    ax = axes[1, 0]
    for scheme in ("WRF-DA 10 min", "WRF-DA 1 h"):
        g = lag_table[lag_table["DA_scheme"] == scheme].sort_values("height_m")
        if g.empty:
            continue
        st = scheme_style[scheme]
        ax.plot(g["height_m"], g["T_lag_min"], color=st["color"], linestyle="-", marker=st["marker"], markersize=5.2, linewidth=1.9, label=scheme)
    for scheme in ("WRF-DA 10 min", "WRF-DA 1 h"):
        g = lag_table[lag_table["DA_scheme"] == scheme].sort_values("height_m")
        if g.empty:
            continue
        _annotate_extrema(ax, g["height_m"], g["T_lag_min"], scheme, value_fmt="{:.1f}")
    ax.set_xlabel("LiDAR height (m)")
    ax.set_ylabel(r"$T_{lag}$ (min)")
    ax.set_title("Forcing-response lag")
    add_panel_label(ax, "(c)")
    ax.grid(True, alpha=0.20, linewidth=0.55)

    ax = axes[1, 1]
    for scheme in ("WRF-DA 10 min", "WRF-DA 1 h"):
        g = lag_table[lag_table["DA_scheme"] == scheme].sort_values("height_m")
        if g.empty:
            continue
        st = scheme_style[scheme]
        ax.plot(g["height_m"], g["T_lag_over_tau"], color=st["color"], linestyle="-", marker=st["marker"], markersize=5.2, linewidth=1.9, label=scheme)
    ax.axhline(1.0, color="0.45", linestyle=":", linewidth=0.9, label=r"$T_{lag}/	au=1$")
    for scheme in ("WRF-DA 10 min", "WRF-DA 1 h"):
        g = lag_table[lag_table["DA_scheme"] == scheme].sort_values("height_m")
        if g.empty:
            continue
        _annotate_extrema(ax, g["height_m"], g["T_lag_over_tau"], scheme, value_fmt="{:.2f}")
    ax.set_xlabel("LiDAR height (m)")
    ax.set_ylabel(r"$T_{lag}/	au$")
    ax.set_title("Lag normalized by temporal half window")
    add_panel_label(ax, "(d)")
    ax.grid(True, alpha=0.20, linewidth=0.55)

    from matplotlib.lines import Line2D as _L2D
    legend_handles = [
        _L2D([], [], linestyle="None", marker=None, label="DA frequency:"),
        _L2D([0], [0], color=scheme_style["WRF-DA 10 min"]["color"], linestyle="-", marker="o", markersize=6.0, linewidth=1.9, label="WRF-DA (10 min)"),
        _L2D([0], [0], color=scheme_style["WRF-DA 1 h"]["color"], linestyle="-", marker="s", markersize=6.0, linewidth=1.9, label="WRF-DA (1 h)"),
        _L2D([], [], linestyle="None", marker=None, label="Line type:"),
        _L2D([0], [0], color="0.20", linestyle="-", linewidth=2.0, label="Actual model response"),
        _L2D([0], [0], color="0.20", linestyle=":", linewidth=2.0, label="Temporal forcing proxy"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3,
               frameon=False, columnspacing=1.55, handlelength=2.6, handletextpad=0.55, borderaxespad=0.0)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.095, top=0.855, hspace=0.34, wspace=0.27)
    save_figure(fig, "Fig_10_temporal_weighting_forcing_response_lag_2x2_dynamic_proxy")


def plot_fig9_temporal_forcing_and_response(
    lag_table: pd.DataFrame,
    representative: pd.DataFrame,
) -> None:
    """Fig. 9: Site-1 temporal weighting and forcing-response lag diagnostic (2×2).

    Panel (b): Site-1 WRF-DA frequency comparison (10 min vs 1 h).
    Panels (c,d): Site 1 only, with three clearly separated curves:
      - WRF-DA (10 min)
      - SRTM-WRF-DA (10 min)
      - WRF-DA (1 h)
    Min/max values are intentionally NOT annotated on the figure; they are
    exported to a dedicated CSV table instead.
    """
    if lag_table is None or lag_table.empty:
        warnings.warn('Fig.9 skipped because no forcing-response lag diagnostics were available.')
        return

    # Defensive filtering: Fig.9(c,d) must remain Site-1-only even if a stale
    # CSV/DataFrame containing Site 2 is accidentally passed to this function.
    lag_table = lag_table[lag_table['site'] == 'Site 1'].copy()
    if lag_table.empty:
        warnings.warn('Fig.9 skipped because no Site-1 lag diagnostics were available.')
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), constrained_layout=False)

    # High-contrast, color-blind-friendly separation.
    # Keep the same colors consistently in panels (b), (c), and (d).
    COL_10 = '#E69F00'      # orange: WRF-DA 10 min
    COL_SRTM10 = '#CC79A7'  # magenta: SRTM-WRF-DA 10 min
    COL_1H = '#0072B2'      # deep blue: WRF-DA 1 h

    panel_b_style = {
        'WRF-DA 10 min': dict(color=COL_10),
        'WRF-DA 1 h': dict(color=COL_1H),
    }
    panel_cd_style = {
        'Site 1 WRF-DA (10 min)': dict(color=COL_10, marker='o'),
        'Site 1 SRTM-WRF-DA (10 min)': dict(color=COL_SRTM10, marker='D'),
        'Site 1 WRF-DA (1 h)': dict(color=COL_1H, marker='s'),
    }
    ordered_cd = [
        'Site 1 WRF-DA (10 min)',
        'Site 1 SRTM-WRF-DA (10 min)',
        'Site 1 WRF-DA (1 h)',
    ]

    # ---------------------------------------------------------
    # (a) Prescribed WRF temporal weighting: dimensionless form.
    # ---------------------------------------------------------
    ax = axes[0, 0]
    xnorm = np.linspace(-1.8, 1.8, 1000)
    tau_ratio = 0.111 * 60.0 / 10.0  # 0.666; same normalized geometry for 1 h

    individual = []
    for center in (-1.0, 0.0, 1.0):
        delta_norm = xnorm - center
        a = np.abs(delta_norm)
        w = np.zeros_like(a)
        w[a <= tau_ratio / 2.0] = 1.0
        ramp = (a > tau_ratio / 2.0) & (a < tau_ratio)
        w[ramp] = 2.0 * (1.0 - a[ramp] / tau_ratio)
        individual.append(w)
        ax.plot(xnorm, w, color='0.72', linewidth=1.0, linestyle='-', alpha=0.90)

    total = np.sum(np.vstack(individual), axis=0)
    ax.plot(xnorm, total, color='black', linewidth=2.0)
    ax.text(
        0.03, 0.15,
        'Grey: individual temporal weights\nBlack: combined temporal weight',
        transform=ax.transAxes, ha='left', va='bottom', fontsize=8.8,
        bbox=dict(facecolor='white', edgecolor='0.82', alpha=0.88, boxstyle='round,pad=0.25'),
    )
    for center in (-1.0, 0.0, 1.0):
        ax.axvline(center, color='0.82', linewidth=0.7)

    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-0.03, max(1.18, np.nanmax(total) * 1.08))
    ax.set_xlabel(r'Normalized time, $(t-t_0)/\Delta t_{obs}$')
    ax.set_ylabel(r'Temporal weight, $W_t$')
    ax.set_title('Prescribed temporal weighting')
    ax.text(
        0.03, 0.96,
        '10-min DA: $\\tau$=6.66 min\n'
        '1-h DA: $\\tau$=39.96 min\n'
        '$\\tau/\\Delta t_{obs}$=0.666 for both',
        transform=ax.transAxes, ha='left', va='top', fontsize=9.1,
    )
    add_panel_label(ax, '(a)')
    ax.grid(True, alpha=0.16, linewidth=0.5)

    # ---------------------------------------------------------
    # (b) Representative temporal forcing proxy and actual response.
    # ---------------------------------------------------------
    ax = axes[0, 1]
    if representative is not None and not representative.empty:
        for scheme in ('WRF-DA 10 min', 'WRF-DA 1 h'):
            g = representative[representative['DA_scheme'] == scheme].sort_values('time_local_UTC8')
            if g.empty:
                continue
            st = panel_b_style[scheme]
            ax.plot(
                g['time_local_UTC8'], g['forcing_proxy_normalized'],
                color=st['color'], linestyle=':', linewidth=1.45, alpha=0.95,
            )
            ax.plot(
                g['time_local_UTC8'], g['response_DA_minus_noDA_normalized'],
                color=st['color'], linestyle='-', linewidth=2.05,
            )
        ax.set_ylim(-0.10, 1.20)
        ax.set_xlabel('Local time (UTC+8)')
        ax.set_ylabel('Normalized magnitude')
        ax.set_title(f"Forcing proxy and DA response, Site 1 ({REPRESENTATIVE_HEIGHT['Site 1']} m)")
        setup_time_axis(ax, minticks=4, maxticks=6)
    else:
        ax.text(0.5, 0.5, 'No representative forcing-response series',
                transform=ax.transAxes, ha='center', va='center')
    add_panel_label(ax, '(b)')
    ax.grid(True, alpha=0.16, linewidth=0.5)

    # ---------------------------------------------------------
    # (c) Empirical lag across Site-1 DA experiments.
    # ---------------------------------------------------------
    ax = axes[1, 0]
    x_all = []
    for scheme in ordered_cd:
        g = lag_table[lag_table['DA_scheme'] == scheme].sort_values('height_m')
        if g.empty:
            continue
        st = panel_cd_style[scheme]
        x_all.extend(list(pd.to_numeric(g['height_m'], errors='coerce').dropna().to_numpy()))
        ax.plot(
            g['height_m'], g['T_lag_min'],
            color=st['color'], linestyle='-', marker=st['marker'],
            markersize=5.3, linewidth=2.0, label=scheme,
        )
    if x_all:
        ax.set_xlim(min(x_all) - 5, max(x_all) + 5)
    ax.set_xlabel('LiDAR height (m)')
    ax.set_ylabel(r'$T_{lag}$ (min)')
    ax.set_title('Forcing-response lag, Site 1')
    add_panel_label(ax, '(c)')
    ax.grid(True, alpha=0.20, linewidth=0.55)

    # ---------------------------------------------------------
    # (d) Lag normalized by the prescribed temporal half window tau.
    # ---------------------------------------------------------
    ax = axes[1, 1]
    x_all = []
    for scheme in ordered_cd:
        g = lag_table[lag_table['DA_scheme'] == scheme].sort_values('height_m')
        if g.empty:
            continue
        st = panel_cd_style[scheme]
        x_all.extend(list(pd.to_numeric(g['height_m'], errors='coerce').dropna().to_numpy()))
        ax.plot(
            g['height_m'], g['T_lag_over_tau'],
            color=st['color'], linestyle='-', marker=st['marker'],
            markersize=5.3, linewidth=2.0, label=scheme,
        )
    ax.axhline(1.0, color='0.45', linestyle=':', linewidth=0.9)
    if x_all:
        ax.set_xlim(min(x_all) - 5, max(x_all) + 5)
    ax.set_xlabel('LiDAR height (m)')
    ax.set_ylabel(r'$T_{lag}/\tau$')
    ax.set_title('Lag normalized by temporal half window, Site 1')
    add_panel_label(ax, '(d)')
    ax.grid(True, alpha=0.20, linewidth=0.55)

    from matplotlib.lines import Line2D as _L2D
    legend_handles = [
        _L2D([], [], linestyle='None', marker=None, label='Panel (b):'),
        _L2D([0], [0], color=COL_10, linestyle='-', linewidth=2.0, label='WRF-DA (10 min)'),
        _L2D([0], [0], color=COL_1H, linestyle='-', linewidth=2.0, label='WRF-DA (1 h)'),
        _L2D([0], [0], color='0.20', linestyle='-', linewidth=2.0, label='Actual model response'),
        _L2D([0], [0], color='0.20', linestyle=':', linewidth=2.0, label='Temporal forcing proxy'),
        _L2D([], [], linestyle='None', marker=None, label='Panels (c,d):'),
        _L2D([0], [0], color=COL_10, marker='o', linestyle='-', linewidth=2.0,
             markersize=5.8, label='WRF-DA (10 min)'),
        _L2D([0], [0], color=COL_SRTM10, marker='D', linestyle='-', linewidth=2.0,
             markersize=5.4, label='SRTM-WRF-DA (10 min)'),
        _L2D([0], [0], color=COL_1H, marker='s', linestyle='-', linewidth=2.0,
             markersize=5.8, label='WRF-DA (1 h)'),
    ]

    fig.legend(
        handles=legend_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        columnspacing=1.35,
        handlelength=2.4,
        handletextpad=0.50,
        borderaxespad=0.0,
        fontsize=10.3,
    )

    fig.subplots_adjust(
        left=0.085, right=0.985, bottom=0.095, top=0.84,
        hspace=0.34, wspace=0.28,
    )
    save_figure(fig, 'Fig_9_temporal_weighting_forcing_response_lag_2x2_W2_proxy')




def build_full_period_vertical_statistics_table(
    metrics: pd.DataFrame,
    improvements: pd.DataFrame,
) -> pd.DataFrame:
    """One wide table containing the two new Section-3.3 figures' plotted values.

    Each row is one site/height.  Four-case full-period WS RMSE and WD cRMSE are
    written side by side, followed by the paired DA reductions used in the DA-
    improvement figure.  This is a presentation/export table only; the numerical
    calculations remain those from compute_metrics() and compute_da_improvements().
    """
    if metrics.empty:
        return pd.DataFrame()

    base = metrics.pivot_table(
        index=["site", "height_m"],
        columns="case",
        values=["WS_MAE_mps", "WS_RMSE_mps", "WS_Pearson_r",
                "WD_cMAE_deg", "WD_cRMSE_deg", "WD_circular_r"],
        aggfunc="first",
    )
    base.columns = [f"{metric}__{case}" for metric, case in base.columns]
    base = base.reset_index()

    if improvements.empty:
        return base.sort_values(["site", "height_m"]).reset_index(drop=True)

    imp = improvements.pivot_table(
        index=["site", "height_m"],
        columns="comparison",
        values=["WS_MAE_reduction_pct", "WS_RMSE_reduction_pct", "WS_r_change",
                "WD_cMAE_reduction_pct", "WD_cRMSE_reduction_pct", "WD_circular_r_change"],
        aggfunc="first",
    )
    imp.columns = [f"{metric}__{comparison}" for metric, comparison in imp.columns]
    imp = imp.reset_index()

    out = base.merge(imp, on=["site", "height_m"], how="left")
    return out.sort_values(["site", "height_m"]).reset_index(drop=True)

def main() -> None:
    """Section 3.3 only: vertical profiles + vertical error/DA-effect analysis.

    Outputs include selected-hour mean profiles, full-period RMSE/cRMSE versus
    height, DA-improvement versus height, and their related statistics.  No
    Section-3.1 temporal figures, Fig.9/Fig.10 mechanism diagnostics, or hourly
    boxplots are generated by this script.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Section 3.3 profile-only run")
    print("  Site 1: 2022-12-22 10:00–11:00 LT")
    print("  Site 2: 2023-09-17 04:00–05:00 LT")

    obs_by_site: Dict[str, pd.DataFrame] = {}
    print("[1/4] Reading observations ...")
    obs_by_site["Site 1"] = clip_to_evaluation_window(read_yushe_observations(), "Site 1")
    obs_by_site["Site 2"] = clip_to_evaluation_window(read_mile_observations(), "Site 2")
    print(f"  Site 1 OBS: N={len(obs_by_site['Site 1'])}")
    print(f"  Site 2 OBS: N={len(obs_by_site['Site 2'])}")

    print("[2/4] Reading four WRF cases at exact LiDAR heights ...")
    models_by_site: Dict[str, Dict[str, pd.DataFrame]] = {"Site 1": {}, "Site 2": {}}
    for cfg in build_case_configs():
        missing_dirs = sorted({
            str(_segment_base_dir(cfg, seg))
            for seg in cfg.segments
            if not _segment_base_dir(cfg, seg).exists()
        })
        if missing_dirs:
            warnings.warn(f"Missing path(s): {cfg.site} | {cfg.case} | {' | '.join(missing_dirs)}")
            continue
        try:
            d = clip_to_evaluation_window(read_case(cfg, SITE_HEIGHTS[cfg.site]), cfg.site)
            validate_da_absolute_clock(cfg, d)
            models_by_site[cfg.site][cfg.case] = d
            print(f"  OK {cfg.site} | {cfg.case} | n_processed={len(d)}")
        except Exception as exc:
            warnings.warn(f"Failed {cfg.site} | {cfg.case}: {exc}")

    print("[3/4] Computing full-period vertical error metrics and DA improvements ...")
    full_period_metrics_parts = []
    for site in ("Site 1", "Site 2"):
        m = compute_metrics(site, obs_by_site[site], models_by_site[site])
        if not m.empty:
            full_period_metrics_parts.append(m)
    full_period_metrics = (
        pd.concat(full_period_metrics_parts, ignore_index=True)
        if full_period_metrics_parts else pd.DataFrame()
    )
    full_period_summary = compute_all_height_summary(full_period_metrics)
    full_period_improvements = compute_da_improvements(full_period_metrics)
    full_period_improvement_summary = compute_da_improvement_summary(full_period_improvements)
    full_period_wide = build_full_period_vertical_statistics_table(
        full_period_metrics, full_period_improvements
    )

    full_period_metrics.to_csv(
        OUTPUT_DIR / "3_3_full_period_metrics_by_height.csv",
        index=False, encoding="utf-8-sig"
    )
    full_period_summary.to_csv(
        OUTPUT_DIR / "3_3_full_period_metrics_summary_across_heights.csv",
        index=False, encoding="utf-8-sig"
    )
    full_period_improvements.to_csv(
        OUTPUT_DIR / "3_3_full_period_DA_improvement_by_height.csv",
        index=False, encoding="utf-8-sig"
    )
    full_period_improvement_summary.to_csv(
        OUTPUT_DIR / "3_3_full_period_DA_improvement_summary.csv",
        index=False, encoding="utf-8-sig"
    )
    full_period_wide.to_csv(
        OUTPUT_DIR / "3_3_full_period_vertical_statistics_table.csv",
        index=False, encoding="utf-8-sig"
    )

    # The two new Section-3.3 figures requested by the user.
    plot_fig6_height_resolved_rmse(full_period_metrics)
    plot_supplement_da_improvement_by_height(full_period_improvements)

    print("[4/4] Building selected-hour profiles, selected-hour metrics, and figures ...")
    profile_obs, profile_models, metrics_by_height, metrics_summary = (
        build_selected_hour_vertical_profile_analysis(obs_by_site, models_by_site)
    )

    # Data/statistics outputs used directly by Section 3.3.
    profile_obs.to_csv(
        OUTPUT_DIR / "3_3_selected_hour_OBS_mean_profiles.csv",
        index=False, encoding="utf-8-sig"
    )
    profile_models.to_csv(
        OUTPUT_DIR / "3_3_selected_hour_native_model_mean_profiles.csv",
        index=False, encoding="utf-8-sig"
    )
    metrics_by_height.to_csv(
        OUTPUT_DIR / "3_3_selected_hour_error_metrics_by_height.csv",
        index=False, encoding="utf-8-sig"
    )
    metrics_summary.to_csv(
        OUTPUT_DIR / "3_3_selected_hour_error_metrics_summary.csv",
        index=False, encoding="utf-8-sig"
    )
    metric_cols = [
        "site", "case", "start_local_UTC8", "end_exclusive_local_UTC8",
        "PROFILE_WS_MAE_mps", "PROFILE_WS_RMSE_mps", "PROFILE_WS_Pearson_r",
        "PROFILE_WD_cMAE_deg", "PROFILE_WD_cRMSE_deg", "PROFILE_WD_circular_r",
    ]
    metrics_summary[[c for c in metric_cols if c in metrics_summary.columns]].to_csv(
        OUTPUT_DIR / "3_3_selected_hour_MAE_RMSE_r_for_figure.csv",
        index=False, encoding="utf-8-sig"
    )
    write_selected_hour_profile_metrics_txt(metrics_summary)

    # Figures: LiDAR-height view, additional 0–5000 m view, and MAE/RMSE/r summary figure.
    plot_selected_hour_vertical_profiles(profile_obs, profile_models)
    plot_selected_hour_vertical_profiles_0_5000m(profile_obs, profile_models)
    plot_selected_hour_error_metrics_summary(metrics_summary)

    print("Done. Section-3.3 vertical profiles, full-period vertical errors, DA improvements, and related statistics were generated.")


if __name__ == "__main__":
    main()
