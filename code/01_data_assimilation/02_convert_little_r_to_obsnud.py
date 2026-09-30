#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Step 2: LITTLE_R -> .obsnud (WRF obs_fdda format)

For each file created in OUTPUT_STEP1 (e.g., OUTPUT_STEP1/obs:YYYY-mm-dd_HH:MM),
run:
  perl RT_fdda_reformat_obsnud.pl <little_r_file>

The perl script creates:
  <little_r_file>.obsnud

We then move .obsnud files to OUTPUT_STEP2.

All constants are controlled in config.py.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import config as CFG


def main() -> None:
    CFG.ensure_dirs()

    perl = str(CFG.PERL_SCRIPT)
    if not CFG.PERL_SCRIPT.exists():
        raise FileNotFoundError(
            f"Perl script not found: {CFG.PERL_SCRIPT}. "
            "Put RT_fdda_reformat_obsnud.pl next to this script, or set PERL_SCRIPT in config.py"
        )

    step1_dir = CFG.OUTPUT_STEP1_DIR
    step2_dir = CFG.OUTPUT_STEP2_DIR

    little_r_files = sorted([p for p in step1_dir.iterdir() if p.is_file() and ":" in p.name])
    if not little_r_files:
        raise FileNotFoundError(f"No LITTLE_R files found in {step1_dir}. Run Step 1 first.")

    for f in little_r_files:
        print(f"[Step2] Converting: {f}")
        # Run perl converter
        subprocess.run(["perl", perl, str(f)], check=True)

        out_obsnud = Path(str(f) + ".obsnud")
        if out_obsnud.exists():
            shutil.move(str(out_obsnud), str(step2_dir / out_obsnud.name))

        # Clean tmp if produced
        tmp_file = Path(str(f) + ".tmp")
        if tmp_file.exists():
            tmp_file.unlink()

    print(f"[Step2] .obsnud files saved under: {step2_dir.resolve()}")


if __name__ == "__main__":
    main()
