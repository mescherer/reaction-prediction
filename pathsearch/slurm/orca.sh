#!/bin/bash
# Check finished searches at the models' own quantum method: single-core ORCA jobs side by side.
# usage: rxnpath orca-write results/*/*   then   sbatch slurm/orca.sh   then   rxnpath orca-check results/*/*
#SBATCH --job-name=rxnpath-orca
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
set -eu
module purge
module load chemistry orca/6.1.0
export OMP_NUM_THREADS=1 ORCA="$(command -v orca)" HERE=$SLURM_SUBMIT_DIR WORK=$L_SCRATCH_JOB
one() {  # run on the node's own disk, copy back only what the check needs
  n=$(basename "$1" .inp); d=$(dirname "$1"); t=$(mktemp -d "$WORK/XXXXXX"); cp "$1" "$t/"; cd "$t"
  "$ORCA" "$n.inp" > "$n.out" 2>&1 || echo "FAILED $1"
  cp "$n.out" "$HERE/$d/"; cp "$n.engrad" "$HERE/$d/" 2>/dev/null || true; rm -rf "$t"
}
export -f one
find results -path '*/orca/*' -name '*.inp' | xargs -P "$SLURM_CPUS_PER_TASK" -I{} bash -c 'one {}'
