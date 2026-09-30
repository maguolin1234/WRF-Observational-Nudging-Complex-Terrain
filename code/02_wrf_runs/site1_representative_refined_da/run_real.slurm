#!/bin/bash
#SBATCH -N 1
#SBATCH -n 64

# Portable template. Load the modules required by your local WRF build before running.
srun -n ${SLURM_NTASKS:-64} ./real.exe
