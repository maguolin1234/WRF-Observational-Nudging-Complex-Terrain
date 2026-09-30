# High-Frequency Observational Nudging in WRF over Complex Terrain

This repository contains the computational material associated with the manuscript on high-frequency, multi-level LiDAR observational nudging in WRF over complex terrain.

## Repository scope

The repository is organized around three reproducibility components:

1. **Observational nudging preprocessing and data-assimilation workflow**: preparation of WRF observational-nudging input, conversion to LITTLE_R/obsnud format, and construction of `OBS_DOMAIN*` files.
2. **Representative WRF/WPS configurations and run scripts**: representative configuration files and portable batch-script templates for the baseline/refined nudging experiments. The manuscript is the authoritative source for the experiment definitions and model settings; files in `code/02_wrf_runs/` are representative examples rather than an archive of every production run.
3. **Post-processing and analysis code**: scripts used for the temporal, vertical, spatial, remote-station, and flow-condition analyses reported in the manuscript.

## High-resolution SRTM terrain replacement

The terrain-replacement workflow is maintained separately and is not duplicated here:

https://github.com/maguolin1234/Using-High-Resolution-SRTM-Topography-in-WRF

## Data availability

The original LiDAR observational data are not publicly distributed in this repository and are available from the corresponding author upon reasonable request. Public meteorological observations used for independent validation can be obtained from the NOAA/NCEI Global Surface Hourly archive and the University of Wyoming radiosonde archive. ERA5, USGS, and SRTM data are obtained from the original providers cited in the manuscript.

No full `wrfout*` archives are distributed here because of their size. Scripts that require native WRF output are retained so that the diagnostics can be regenerated from the production simulations.

## Manuscript-to-code map

| Manuscript item | Main script in this repository |
|---|---|
| Fig. 1 | `code/03_postprocessing/fig01_study_sites_and_terrain.py` |
| Fig. 2 | Schematic based on the nudging equations described in the manuscript; no dedicated production script is required |
| Fig. 3 | Generated with NCL during model setup; the NCL plotting script is not distributed here |
| Figs. 4-6 | `code/03_postprocessing/section_3_1/lidar_diurnal_variability.py` and `fig05_lidar_performance_metrics.py` |
| Fig. 7 | `code/03_postprocessing/section_3_1/site2_boundary_layer_diagnostics.py` |
| Figs. 8-9 | `code/03_postprocessing/section_3_2/temporal_response.py` |
| Figs. 10-11 | `code/03_postprocessing/section_3_3/vertical_profiles.py` |
| Fig. 12 | `code/03_postprocessing/section_3_4/site2_spatial_vertical_response.py` plus vertical-profile analysis |
| Fig. 13 | `code/03_postprocessing/section_3_4/site2_spatial_vertical_response.py` |
| Figs. 14-15 | scripts in `code/03_postprocessing/remote_validation/` |
| Fig. 16 | scripts in `code/03_postprocessing/section_3_5/` |

## Notes on paths

The research scripts were originally developed across local Windows workstations and HPC systems. The release keeps the verified scientific calculations intact. Before running a script, edit the clearly marked user-settings/path section to point to local data. Restricted LiDAR files are intentionally not included.

## Python dependencies

Install the packages listed in `requirements.txt`. Some workflows also require a functioning WRF/WPS installation and standard shell/SLURM tools.
