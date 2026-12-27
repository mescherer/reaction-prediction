#!/bin/bash
#SBATCH --job-name=mp2-test
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out
set -eu
module purge
module load chemistry orca/5.0.3
here=$SLURM_SUBMIT_DIR
cp "$here/orca.inp" "$L_SCRATCH_JOB/"; cd "$L_SCRATCH_JOB"      # node-local, purged when the job ends
"$(command -v orca)" orca.inp > "$here/orca.out"      # parallel ORCA needs its full path
cp orca.engrad "$here/"
