# -*- coding: utf-8 -*-
"""
Paper 1 - Section 3.3
Hourly vertical-profile accuracy comparison:
    WRF-DA  vs  SRTM-WRF-DA

Purpose
-------
This script answers one specific question:

    Is SRTM-WRF-DA generally more accurate than WRF-DA in reproducing
    the observed LiDAR vertical profiles?

The comparison is performed hour by hour and separately for:
    1) wind-speed profile MAE / RMSE
    2) wind-direction profile circular MAE / circular RMSE

For each 1-h window:
    - use exact common timestamps of OBS + WRF-DA + SRTM-WRF-DA only;
    - calculate the hourly mean at every LiDAR height;
    - calculate profile error metrics ACROSS HEIGHTS;
    - compare the two DA configurations on exactly the same support.

Important interpretation
------------------------
Positive SRTM improvement (%) means SRTM-WRF-DA has the smaller error.
Negative SRTM_minus_WRFDA means SRTM-WRF-DA has the smaller error.
No combined weighted WS+WD score is invented; WS and WD are reported separately,
and an additional flag reports hours when SRTM-WRF-DA is better in BOTH RMSE metrics.

This is a standalone diagnostic script. It imports the existing Section-3.3 script
only to reuse its already-verified data readers, time mapping, LiDAR heights, and
metric functions. It does NOT change the original Section-3.3 outputs.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# 0. USER SETTINGS
# =============================================================================

HERE = Path(__file__).resolve().parent

# Put this diagnostic script in the SAME folder as your Section-3.3 base script.
# The exact name is tried first; a conservative fallback search is provided.
BASE_SCRIPT_NAMES = [
    "paper1_3_3_vertical_profiles_v22_ADD_FULLPERIOD_VERTICAL_ERROR_AND_DA_IMPROVEMENT.py",
    "paper1_3_3_vertical_profiles_v22_ADD_FULLPERIOD_VERTICAL_ERROR_AND_DA_IMPROVEMENT(6).py",
]

OUTPUT_SUBDIR = "3_3_hourly_profile_WRFDA_vs_SRTM_WRFDA"
DA_CASES = ("WRF-DA", "SRTM-WRF-DA")

# Require at least this many valid LiDAR heights before an hourly profile metric
# is regarded as valid. 3 is intentionally permissive; the output also records
# the exact number of heights so stricter filtering can be applied later.
MIN_PROFILE_HEIGHTS = 3

# Require at least this many exact common 10-min samples within an hour at a
# particular height before that height enters the hourly mean profile.
# With nominal 10-min data there can be up to 6 samples per hour.
MIN_SAMPLES_PER_HEIGHT = 1


# =============================================================================
# 1. LOAD THE EXISTING SECTION-3.3 SCRIPT
# =============================================================================

def resolve_base_script() -> Path:
    for name in BASE_SCRIPT_NAMES:
        p = HERE / name
        if p.exists() and p.resolve() != Path(__file__).resolve():
            return p

    candidates = sorted(
        p for p in HERE.glob(
            "paper1_3_3_vertical_profiles_v22_ADD_FULLPERIOD_VERTICAL_ERROR_AND_DA_IMPROVEMENT*.py"
        )
        if p.resolve() != Path(__file__).resolve()
        and "hourly_profile_WRFDA_vs_SRTM_WRFDA" not in p.name
    )
    if candidates:
        # Prefer the shortest/most canonical name.
        candidates = sorted(candidates, key=lambda p: (len(p.name), p.name))
        return candidates[0]

    raise FileNotFoundError(
        "Cannot find the Section-3.3 base script. Put this file in the same folder "
        "as paper1_3_3_vertical_profiles_v22_ADD_FULLPERIOD_VERTICAL_ERROR_AND_DA_IMPROVEMENT*.py"
    )


def load_base_module(path: Path):
    spec = importlib.util.spec_from_file_location("paper1_3_3_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import base script: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# 2. EXACT COMMON SUPPORT FOR THE TWO DA CASES ONLY
# =============================================================================

def exact_common_two_da(base, site: str, obs: pd.DataFrame,
                        models: Dict[str, pd.DataFrame],
                        height: int, variable: str) -> pd.DataFrame:
    """OBS + WRF-DA + SRTM-WRF-DA exact common timestamps only.

    This deliberately does NOT require WRF or SRTM-WRF to be present because the
    scientific question here is a direct DA-vs-DA profile comparison.
    """
    obs_col = f"OBS_{variable}_{height}"
    if obs_col not in obs.columns:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Timestamp_local_UTC8"))

    missing = [c for c in DA_CASES if c not in models]
    if missing:
        warnings.warn(f"{site}: missing DA cases {missing}")
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Timestamp_local_UTC8"))

    d = obs[[obs_col]].rename(columns={obs_col: "OBS"}).copy().sort_index()
    d = base.clip_to_evaluation_window(d, site)

    for case in DA_CASES:
        col = f"{case}_{variable}_{height}"
        if col not in models[case].columns:
            warnings.warn(f"{site} {height} m {variable}: missing column {col}")
            return pd.DataFrame(index=pd.DatetimeIndex([], name="Timestamp_local_UTC8"))
        m = models[case][[col]].rename(columns={col: case}).dropna().sort_index()
        d = d.join(m, how="inner")

    return d.dropna(axis=0, how="any").sort_index()


# =============================================================================
# 3. HOURLY PROFILE METRICS
# =============================================================================

def pct_reduction(reference_error: float, new_error: float) -> float:
    """Positive = new_error is smaller/better than reference_error."""
    if not np.isfinite(reference_error) or not np.isfinite(new_error) or reference_error <= 0:
        return np.nan
    return float(100.0 * (reference_error - new_error) / reference_error)


def compute_hourly_profile_comparison(
    base,
    obs_by_site: Dict[str, pd.DataFrame],
    models_by_site: Dict[str, Dict[str, pd.DataFrame]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return hourly metrics, site summaries, and height-level audit table."""

    hourly_rows = []
    audit_rows = []

    for site in ("Site 1", "Site 2"):
        if site not in obs_by_site:
            continue

        obs = obs_by_site[site]
        models = models_by_site.get(site, {})
        if any(c not in models for c in DA_CASES):
            warnings.warn(f"{site}: skipped because both DA cases are not available")
            continue

        # Read each height/variable exact common support only once.
        common = {}
        for h in base.SITE_HEIGHTS[site]:
            common[h] = {
                "WS": exact_common_two_da(base, site, obs, models, h, "WS"),
                "WD": exact_common_two_da(base, site, obs, models, h, "WD"),
            }

        eval_start, eval_end = base.EVALUATION_WINDOWS[site]
        hour_starts = pd.date_range(
            pd.Timestamp(eval_start),
            pd.Timestamp(eval_end) - pd.Timedelta(hours=1),
            freq="1h",
        )

        for hour_start in hour_starts:
            hour_end = hour_start + pd.Timedelta(hours=1)

            acc = {
                case: {
                    "obs_ws": [], "sim_ws": [],
                    "obs_wd": [], "sim_wd": [],
                }
                for case in DA_CASES
            }

            ws_valid_heights = 0
            wd_valid_heights = 0

            for h in base.SITE_HEIGHTS[site]:
                ws = common[h]["WS"]
                wd = common[h]["WD"]
                ws_h = ws[(ws.index >= hour_start) & (ws.index < hour_end)]
                wd_h = wd[(wd.index >= hour_start) & (wd.index < hour_end)]

                # ---------------- WS hourly mean at this height ----------------
                if len(ws_h) >= MIN_SAMPLES_PER_HEIGHT:
                    obs_ws_mean = float(np.nanmean(ws_h["OBS"].to_numpy(float)))
                    wrf_ws_mean = float(np.nanmean(ws_h["WRF-DA"].to_numpy(float)))
                    srtm_ws_mean = float(np.nanmean(ws_h["SRTM-WRF-DA"].to_numpy(float)))
                    if all(np.isfinite(v) for v in (obs_ws_mean, wrf_ws_mean, srtm_ws_mean)):
                        ws_valid_heights += 1
                        for case, sim in (
                            ("WRF-DA", wrf_ws_mean),
                            ("SRTM-WRF-DA", srtm_ws_mean),
                        ):
                            acc[case]["obs_ws"].append(obs_ws_mean)
                            acc[case]["sim_ws"].append(sim)

                        audit_rows.append({
                            "site": site,
                            "start_local_UTC8": hour_start,
                            "height_m": h,
                            "variable": "WS",
                            "N_exact_common_samples": int(len(ws_h)),
                            "OBS_hour_mean": obs_ws_mean,
                            "WRF-DA_hour_mean": wrf_ws_mean,
                            "SRTM-WRF-DA_hour_mean": srtm_ws_mean,
                        })

                # ---------------- WD circular hourly mean at this height --------
                if len(wd_h) >= MIN_SAMPLES_PER_HEIGHT:
                    obs_wd_mean = base.circular_mean_deg(wd_h["OBS"].to_numpy(float))
                    wrf_wd_mean = base.circular_mean_deg(wd_h["WRF-DA"].to_numpy(float))
                    srtm_wd_mean = base.circular_mean_deg(wd_h["SRTM-WRF-DA"].to_numpy(float))
                    if all(np.isfinite(v) for v in (obs_wd_mean, wrf_wd_mean, srtm_wd_mean)):
                        wd_valid_heights += 1
                        for case, sim in (
                            ("WRF-DA", wrf_wd_mean),
                            ("SRTM-WRF-DA", srtm_wd_mean),
                        ):
                            acc[case]["obs_wd"].append(obs_wd_mean)
                            acc[case]["sim_wd"].append(sim)

                        audit_rows.append({
                            "site": site,
                            "start_local_UTC8": hour_start,
                            "height_m": h,
                            "variable": "WD",
                            "N_exact_common_samples": int(len(wd_h)),
                            "OBS_hour_mean": obs_wd_mean,
                            "WRF-DA_hour_mean": wrf_wd_mean,
                            "SRTM-WRF-DA_hour_mean": srtm_wd_mean,
                        })

            row = {
                "site": site,
                "start_local_UTC8": hour_start,
                "end_exclusive_local_UTC8": hour_end,
                "N_profile_heights_WS": ws_valid_heights,
                "N_profile_heights_WD": wd_valid_heights,
            }

            # Calculate profile errors ACROSS LiDAR heights.
            for case in DA_CASES:
                a = acc[case]

                if len(a["obs_ws"]) >= MIN_PROFILE_HEIGHTS:
                    wm = base.ws_metrics(
                        np.asarray(a["obs_ws"], float),
                        np.asarray(a["sim_ws"], float),
                    )
                else:
                    wm = dict(N=0, MAE=np.nan, RMSE=np.nan, MBE=np.nan, r=np.nan)

                if len(a["obs_wd"]) >= MIN_PROFILE_HEIGHTS:
                    dm = base.wd_metrics(
                        np.asarray(a["obs_wd"], float),
                        np.asarray(a["sim_wd"], float),
                    )
                else:
                    dm = dict(N=0, cMAE=np.nan, cRMSE=np.nan, cMBE=np.nan, circular_r=np.nan)

                row.update({
                    f"{case}_PROFILE_WS_MAE_mps": wm["MAE"],
                    f"{case}_PROFILE_WS_RMSE_mps": wm["RMSE"],
                    f"{case}_PROFILE_WS_MBE_mps": wm["MBE"],
                    f"{case}_PROFILE_WS_Pearson_r": wm["r"],
                    f"{case}_PROFILE_WD_cMAE_deg": dm["cMAE"],
                    f"{case}_PROFILE_WD_cRMSE_deg": dm["cRMSE"],
                    f"{case}_PROFILE_WD_cMBE_deg": dm["cMBE"],
                    f"{case}_PROFILE_WD_circular_r": dm["circular_r"],
                })

            # Direct error differences: negative = SRTM-WRF-DA is better.
            metric_names = (
                "PROFILE_WS_MAE_mps",
                "PROFILE_WS_RMSE_mps",
                "PROFILE_WD_cMAE_deg",
                "PROFILE_WD_cRMSE_deg",
            )
            for metric in metric_names:
                wrf_v = row.get(f"WRF-DA_{metric}", np.nan)
                srtm_v = row.get(f"SRTM-WRF-DA_{metric}", np.nan)
                row[f"SRTM_minus_WRFDA_{metric}"] = (
                    float(srtm_v - wrf_v)
                    if np.isfinite(wrf_v) and np.isfinite(srtm_v)
                    else np.nan
                )
                row[f"SRTM_improvement_vs_WRFDA_{metric}_pct"] = pct_reduction(wrf_v, srtm_v)

            ws_delta = row.get("SRTM_minus_WRFDA_PROFILE_WS_RMSE_mps", np.nan)
            wd_delta = row.get("SRTM_minus_WRFDA_PROFILE_WD_cRMSE_deg", np.nan)

            row["SRTM_better_WS_RMSE"] = (
                bool(ws_delta < 0) if np.isfinite(ws_delta) else np.nan
            )
            row["SRTM_better_WD_cRMSE"] = (
                bool(wd_delta < 0) if np.isfinite(wd_delta) else np.nan
            )
            row["SRTM_better_both_RMSE"] = (
                bool((ws_delta < 0) and (wd_delta < 0))
                if np.isfinite(ws_delta) and np.isfinite(wd_delta)
                else np.nan
            )

            hourly_rows.append(row)

    hourly = pd.DataFrame(hourly_rows)
    audit = pd.DataFrame(audit_rows)

    if hourly.empty:
        return hourly, pd.DataFrame(), audit

    # -------------------------------------------------------------------------
    # Site-level summary: how often is SRTM-WRF-DA actually better?
    # -------------------------------------------------------------------------
    summary_rows = []
    metric_specs = [
        ("WS_MAE", "PROFILE_WS_MAE_mps"),
        ("WS_RMSE", "PROFILE_WS_RMSE_mps"),
        ("WD_cMAE", "PROFILE_WD_cMAE_deg"),
        ("WD_cRMSE", "PROFILE_WD_cRMSE_deg"),
    ]

    for site, d in hourly.groupby("site", sort=False):
        out = {
            "site": site,
            "N_nominal_hours": int(len(d)),
        }

        for short, metric in metric_specs:
            wrf = pd.to_numeric(d[f"WRF-DA_{metric}"], errors="coerce")
            srtm = pd.to_numeric(d[f"SRTM-WRF-DA_{metric}"], errors="coerce")
            valid = np.isfinite(wrf) & np.isfinite(srtm)
            wrf_v = wrf[valid]
            srtm_v = srtm[valid]
            delta = srtm_v - wrf_v

            n = int(valid.sum())
            n_srtm = int((delta < 0).sum())
            n_wrf = int((delta > 0).sum())
            n_tie = int(np.isclose(delta, 0.0, atol=1e-12).sum())

            out.update({
                f"N_valid_hours_{short}": n,
                f"SRTM_DA_better_hours_{short}": n_srtm,
                f"SRTM_DA_better_pct_{short}": 100.0 * n_srtm / n if n else np.nan,
                f"WRF_DA_better_hours_{short}": n_wrf,
                f"WRF_DA_better_pct_{short}": 100.0 * n_wrf / n if n else np.nan,
                f"tie_hours_{short}": n_tie,
                f"WRF_DA_mean_hourly_{short}": float(np.nanmean(wrf_v)) if n else np.nan,
                f"SRTM_DA_mean_hourly_{short}": float(np.nanmean(srtm_v)) if n else np.nan,
                f"WRF_DA_median_hourly_{short}": float(np.nanmedian(wrf_v)) if n else np.nan,
                f"SRTM_DA_median_hourly_{short}": float(np.nanmedian(srtm_v)) if n else np.nan,
                f"mean_SRTM_minus_WRFDA_{short}": float(np.nanmean(delta)) if n else np.nan,
                f"median_SRTM_minus_WRFDA_{short}": float(np.nanmedian(delta)) if n else np.nan,
            })

        ws_delta = pd.to_numeric(
            d["SRTM_minus_WRFDA_PROFILE_WS_RMSE_mps"], errors="coerce"
        )
        wd_delta = pd.to_numeric(
            d["SRTM_minus_WRFDA_PROFILE_WD_cRMSE_deg"], errors="coerce"
        )
        valid_both = np.isfinite(ws_delta) & np.isfinite(wd_delta)
        n_both = int(valid_both.sum())
        n_srtm_both = int(((ws_delta[valid_both] < 0) & (wd_delta[valid_both] < 0)).sum())
        n_wrf_both = int(((ws_delta[valid_both] > 0) & (wd_delta[valid_both] > 0)).sum())

        out.update({
            "N_valid_hours_both_RMSE": n_both,
            "SRTM_DA_better_both_RMSE_hours": n_srtm_both,
            "SRTM_DA_better_both_RMSE_pct": 100.0 * n_srtm_both / n_both if n_both else np.nan,
            "WRF_DA_better_both_RMSE_hours": n_wrf_both,
            "WRF_DA_better_both_RMSE_pct": 100.0 * n_wrf_both / n_both if n_both else np.nan,
        })

        summary_rows.append(out)

    return hourly, pd.DataFrame(summary_rows), audit


# =============================================================================
# 4. HUMAN-READABLE SUMMARY
# =============================================================================

def write_summary_txt(summary: pd.DataFrame, output_dir: Path) -> None:
    lines = []
    lines.append("Hourly vertical-profile comparison: WRF-DA vs SRTM-WRF-DA")
    lines.append("Positive SRTM improvement / negative SRTM-minus-WRFDA error = SRTM-WRF-DA better.")
    lines.append("")

    if summary.empty:
        lines.append("No valid summary was produced.")
    else:
        for _, r in summary.iterrows():
            site = r["site"]
            lines.append(str(site))
            lines.append(
                f"  WS RMSE: SRTM-WRF-DA better in "
                f"{int(r.get('SRTM_DA_better_hours_WS_RMSE', 0))}/"
                f"{int(r.get('N_valid_hours_WS_RMSE', 0))} valid hours "
                f"({r.get('SRTM_DA_better_pct_WS_RMSE', np.nan):.1f}%)."
            )
            lines.append(
                f"  WD cRMSE: SRTM-WRF-DA better in "
                f"{int(r.get('SRTM_DA_better_hours_WD_cRMSE', 0))}/"
                f"{int(r.get('N_valid_hours_WD_cRMSE', 0))} valid hours "
                f"({r.get('SRTM_DA_better_pct_WD_cRMSE', np.nan):.1f}%)."
            )
            lines.append(
                f"  Both WS RMSE and WD cRMSE: SRTM-WRF-DA better in "
                f"{int(r.get('SRTM_DA_better_both_RMSE_hours', 0))}/"
                f"{int(r.get('N_valid_hours_both_RMSE', 0))} valid hours "
                f"({r.get('SRTM_DA_better_both_RMSE_pct', np.nan):.1f}%)."
            )
            lines.append(
                f"  Mean hourly WS RMSE: WRF-DA="
                f"{r.get('WRF_DA_mean_hourly_WS_RMSE', np.nan):.4f} m/s, "
                f"SRTM-WRF-DA={r.get('SRTM_DA_mean_hourly_WS_RMSE', np.nan):.4f} m/s."
            )
            lines.append(
                f"  Mean hourly WD cRMSE: WRF-DA="
                f"{r.get('WRF_DA_mean_hourly_WD_cRMSE', np.nan):.3f} deg, "
                f"SRTM-WRF-DA={r.get('SRTM_DA_mean_hourly_WD_cRMSE', np.nan):.3f} deg."
            )
            lines.append("")

    (output_dir / "3_3_hourly_DA_profile_comparison_summary.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )


# =============================================================================
# 5. MAIN
# =============================================================================

def main() -> None:
    base_path = resolve_base_script()
    print(f"Base Section-3.3 script: {base_path}")
    base = load_base_module(base_path)

    output_dir = HERE / OUTPUT_SUBDIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # OBS
    # -------------------------------------------------------------------------
    print("[1/3] Reading observations ...")
    obs_by_site: Dict[str, pd.DataFrame] = {
        "Site 1": base.clip_to_evaluation_window(base.read_yushe_observations(), "Site 1"),
        "Site 2": base.clip_to_evaluation_window(base.read_mile_observations(), "Site 2"),
    }
    print(f"  Site 1 OBS N={len(obs_by_site['Site 1'])}")
    print(f"  Site 2 OBS N={len(obs_by_site['Site 2'])}")

    # -------------------------------------------------------------------------
    # ONLY the two DA cases are needed for this clean comparison.
    # -------------------------------------------------------------------------
    print("[2/3] Reading WRF-DA and SRTM-WRF-DA ...")
    models_by_site: Dict[str, Dict[str, pd.DataFrame]] = {"Site 1": {}, "Site 2": {}}

    for cfg in base.build_case_configs():
        if cfg.case not in DA_CASES:
            continue

        missing_dirs = sorted({
            str(base._segment_base_dir(cfg, seg))
            for seg in cfg.segments
            if not base._segment_base_dir(cfg, seg).exists()
        })
        if missing_dirs:
            warnings.warn(
                f"Missing path(s): {cfg.site} | {cfg.case} | {' | '.join(missing_dirs)}"
            )
            continue

        try:
            d = base.clip_to_evaluation_window(
                base.read_case(cfg, base.SITE_HEIGHTS[cfg.site]), cfg.site
            )
            base.validate_da_absolute_clock(cfg, d)
            models_by_site[cfg.site][cfg.case] = d
            print(f"  OK {cfg.site} | {cfg.case} | n_processed={len(d)}")
        except Exception as exc:
            warnings.warn(f"Failed {cfg.site} | {cfg.case}: {exc}")

    # -------------------------------------------------------------------------
    # Hourly profile comparison.
    # -------------------------------------------------------------------------
    print("[3/3] Computing hourly profile error metrics ...")
    hourly, summary, audit = compute_hourly_profile_comparison(
        base, obs_by_site, models_by_site
    )

    hourly_path = output_dir / "3_3_hourly_DA_profile_comparison.csv"
    summary_path = output_dir / "3_3_hourly_DA_profile_comparison_summary.csv"
    audit_path = output_dir / "3_3_hourly_DA_profile_height_audit.csv"

    hourly.to_csv(hourly_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
    write_summary_txt(summary, output_dir)

    print("")
    print("Done.")
    print(f"Hourly metrics : {hourly_path}")
    print(f"Site summary   : {summary_path}")
    print(f"Height audit   : {audit_path}")
    print(f"Text summary   : {output_dir / '3_3_hourly_DA_profile_comparison_summary.txt'}")
    print("")

    if not summary.empty:
        cols = [
            "site",
            "N_valid_hours_WS_RMSE",
            "SRTM_DA_better_pct_WS_RMSE",
            "N_valid_hours_WD_cRMSE",
            "SRTM_DA_better_pct_WD_cRMSE",
            "N_valid_hours_both_RMSE",
            "SRTM_DA_better_both_RMSE_pct",
            "WRF_DA_mean_hourly_WS_RMSE",
            "SRTM_DA_mean_hourly_WS_RMSE",
            "WRF_DA_mean_hourly_WD_cRMSE",
            "SRTM_DA_mean_hourly_WD_cRMSE",
        ]
        cols = [c for c in cols if c in summary.columns]
        print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()
