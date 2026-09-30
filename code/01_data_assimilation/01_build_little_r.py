#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Step 1: CSV -> LITTLE_R (one file per timestamp)

This script reads 3 CSV files (by default: inputToyData_s.csv, inputToyData.csv,
inputToyData_e.csv), interprets their datetime in IN_TZ, converts to OUT_TZ (UTC),
and writes LITTLE_R files to OUTPUT_STEP1/obs:YYYY-mm-dd_HH:MM.

All constants are controlled in config.py.
"""

import pandas as pd

import config as CFG
from time_series_converter1 import time_series_to_little_r1
from time_series_converter2 import time_series_to_little_r2
from time_series_converter3 import time_series_to_little_r3


def _read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=",")
    df.set_index(pd.to_datetime(df["datetime"]), drop=False, inplace=True)
    df.index = df.index.tz_localize(CFG.IN_TZ).tz_convert(CFG.OUT_TZ)
    return df


def main() -> None:
    CFG.ensure_dirs()

    if len(CFG.INPUT_CSVS) != 3:
        raise ValueError("This pipeline expects exactly 3 input CSVs (for header/data/closing).")

    df1 = _read_csv(CFG.INPUT_CSVS[0])
    df2 = _read_csv(CFG.INPUT_CSVS[1])
    df3 = _read_csv(CFG.INPUT_CSVS[2])

    common_kwargs = dict(
        station_id=CFG.STATION_ID,
        lat=CFG.LAT,
        lon=CFG.LON,
        height_base=CFG.STATION_ALT_M,
        variable1=CFG.COL_T,
        variable2=CFG.COL_RH,
        variable3=CFG.COL_WDIR,
        variable4=CFG.COL_WSPD,
        variable5=CFG.COL_U,
        variable6=CFG.COL_V,
        variable7=CFG.COL_Z,
        variable8=CFG.COL_P,
        obs_filename=CFG.STEP1_OBS_PREFIX,
        convert_to_kelvin=CFG.CONVERT_TEMP_TO_K,
        temp_offset_k=CFG.TEMP_OFFSET_K,
        pressure_multiplier=CFG.PRESSURE_MULTIPLIER,
        height_is_agl=CFG.HEIGHT_IS_AGL,
    )

    # Header
    time_series_to_little_r1(
        df1.index,
        df1[CFG.COL_T],
        df1[CFG.COL_RH],
        df1[CFG.COL_WDIR],
        df1[CFG.COL_WSPD],
        df1[CFG.COL_U],
        df1[CFG.COL_V],
        df1[CFG.COL_Z],
        df1[CFG.COL_P],
        **common_kwargs,
    )

    # Data record(s)
    time_series_to_little_r2(
        df2.index,
        df2[CFG.COL_T],
        df2[CFG.COL_RH],
        df2[CFG.COL_WDIR],
        df2[CFG.COL_WSPD],
        df2[CFG.COL_U],
        df2[CFG.COL_V],
        df2[CFG.COL_Z],
        df2[CFG.COL_P],
        **common_kwargs,
    )

    # Closing
    time_series_to_little_r3(
        df3.index,
        df3[CFG.COL_T],
        df3[CFG.COL_RH],
        df3[CFG.COL_WDIR],
        df3[CFG.COL_WSPD],
        df3[CFG.COL_U],
        df3[CFG.COL_V],
        df3[CFG.COL_Z],
        df3[CFG.COL_P],
        **common_kwargs,
    )

    print(f"[Step1] Wrote LITTLE_R files under: {CFG.OUTPUT_STEP1_DIR.resolve()}")


if __name__ == "__main__":
    main()
