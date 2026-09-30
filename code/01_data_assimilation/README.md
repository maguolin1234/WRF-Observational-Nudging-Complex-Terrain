# Observational nudging preprocessing

`prepare_nudging_input.py` prepares the three station CSV inputs used by the LITTLE_R conversion workflow. The original LiDAR workbook is restricted and is therefore not distributed.

The numbered scripts then build LITTLE_R records, convert them to WRF observation-nudging format, and construct `OBS_DOMAIN*` files.

Files under `third_party/` are adapted from or distributed with pre-existing LITTLE_R/WRF utilities. Their original attribution and copyright headers are retained.
