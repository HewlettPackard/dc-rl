#!/bin/bash
# Like geo_run.sbatch, but for the parallel planners: every process single-threaded (GEO_THREADS, default 1) so that
# --workers forked processes use the job's cores, instead of each solver / BLAS spawning one thread per core.
#   sbatch --cpus-per-task=32 --mem=64G --time=08:00:00 scripts/slurm/geo_parallel_run.sbatch geo_scaling.py ... --workers 32
#SBATCH --job-name=geo-par
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.out          # submit_scaling_runs.sh passes $SCRATCH/sustaindc-rl_results/slurm/ instead

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -f geo_index.py ] || { echo "Submit from the repo root"; exit 1; }
[ -f data/Jobs/alibaba2020_jobs.npz ] || { echo "Run scripts/import_dccluster_data.py first"; exit 1; }
PYTHON=${PYTHON:-$HOME/.conda/envs/sustaindc/bin/python}
export OMP_NUM_THREADS=${GEO_THREADS:-1} OPENBLAS_NUM_THREADS=${GEO_THREADS:-1} MKL_NUM_THREADS=${GEO_THREADS:-1}
echo "[$(date)] $SLURM_JOB_NAME ($SLURM_JOB_ID) on $(hostname), $SLURM_CPUS_PER_TASK cpus: python $*"
"$PYTHON" -u "$@"
echo "[$(date)] done"
