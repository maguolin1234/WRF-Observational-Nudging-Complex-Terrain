#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Step 3: concatenate *.obsnud -> OBS_DOMAIN*** files.

WRF obs nudging expects files named like:
  OBS_DOMAIN101, OBS_DOMAIN201, ...

This script reads all .obsnud files in OUTPUT_STEP2 and writes one OBS_DOMAIN
file per domain (DOMAINS in config.py). By default it duplicates the same
observations to each requested domain, matching the common WRF workflow.

All constants are controlled in config.py.
"""

from __future__ import annotations

from pathlib import Path

import config as CFG


def _concat_files(in_files, out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("wb") as w:
        for f in in_files:
            w.write(f.read_bytes())


def main() -> None:
    CFG.ensure_dirs()

    step2_dir = CFG.OUTPUT_STEP2_DIR
    obs_files = sorted(step2_dir.glob("*.obsnud"))
    if not obs_files:
        raise FileNotFoundError(f"No .obsnud files found in {step2_dir}. Run Step 2 first.")

    for d in CFG.DOMAINS:
        out_name = f"{CFG.OBS_DOMAIN_PREFIX}{d}"
        out_path = CFG.OUTPUT_STEP3_DIR / out_name
        _concat_files(obs_files, out_path)
        print(f"[Step3] Wrote {out_path} from {len(obs_files)} obs files")

    print(f"[Step3] Done. OBS_DOMAIN files are under: {CFG.OUTPUT_STEP3_DIR.resolve()}")


if __name__ == "__main__":
    main()
