#!/bin/bash
#SBATCH -J test
#SBATCH -p bcores48,bcores48-3,bcores48-2
#SBATCH -n 1
#SBATCH --error=%J.err   
#SBATCH --output=%J.out
ulimit -s unlimited

module load anaconda3/2022.5
python3  step2_run_perl_RT_fdda_reformat_obsnud.py
