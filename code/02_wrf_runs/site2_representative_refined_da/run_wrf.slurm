#!/bin/bash
#SBATCH -N 1
#SBATCH -n 64

# Portable template. Load the modules required by your local WRF build before running.
# For DA experiments, place or link the required OBS_DOMAIN* files in the run directory.
srun -n ${SLURM_NTASKS:-64} ./wrf.exe
