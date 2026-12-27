#!/bin/bash
#SBATCH --job-name=mp2-paths
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out
# One single-core ORCA per CPU, side by side: small molecules scale badly over cores.
set -eu
module purge
module load chemistry orca/5.0.3
export OMP_NUM_THREADS=1 ORCA="$(command -v orca)"
here=$SLURM_SUBMIT_DIR
mkdir "$L_SCRATCH_JOB/run"; cd "$L_SCRATCH_JOB/run"; tar xf "$here/inputs.tar"
one() { n=${1%.inp}; mkdir "$n"; mv "$1" "$n/"; cd "$n"; "$ORCA" "$1" > "$n.out" 2>&1 || echo "FAILED $n"; }
export -f one
ls *.inp | xargs -P "$SLURM_CPUS_PER_TASK" -I{} bash -c 'one {}'
tar czf "$here/results.tar.gz" */*.out */*.engrad
echo "normal ends: $(grep -l 'ORCA TERMINATED NORMALLY' */*.out | wc -l) of $(ls -d */ | wc -l)"
