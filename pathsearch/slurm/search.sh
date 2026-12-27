#!/bin/bash
# One GPU job that searches every reaction in reactions/ with the listed models.
# usage: sbatch slurm/search.sh "mace-omol mace-polar-l"     (from the pathsearch folder, after: uv sync --extra mace --extra orb)
#SBATCH --job-name=rxnpath
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
set -u
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1 RXNPATH_MODELS=${RXNPATH_MODELS:-$SCRATCH/rxnpath-models}
for r in reactions/*.toml; do .venv/bin/python -m rxnpath.cli run "$r" --model $1 --out results --device cuda; done
.venv/bin/python -m rxnpath.cli table results
