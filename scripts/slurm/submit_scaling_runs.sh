#!/bin/bash
# Scaling experiments: the 4 forecast-only planners x fleet sizes, 1-day episodes, July 2023, seeds 1-3.
# A (size, planner) pair runs only where its one-step decision fits in 15 min and in memory (one_step_timing.py):
#   n5    origin, mpc_fc_step_med (bundled), mpc_fc_step_med_nobundle (unbundled), mpc_fc_class_med (option 1),
#         dual_fc_class_med (option 1, price coordination)
#   n20   origin, bundled, option-1 MPC, option-1 dual          (unbundled: out of memory / LP > 30 min)
#   n100  origin, bundled, option-1 MPC, option-1 dual
#   n500  origin, option-1 dual                                  (both MPCs hit the 15-min limit)
# plus the regional MPC (mpc_region_fc_class_med, geo_mpc_regional.py: option 1's joint LP over the 15 regions instead
# of the sites) at every size: its joint LP does not grow with the number of sites.
# All on long-cpu: main-cpu caps a user at 8 CPUs and 64 GB in total.
# One job per (size, planner, seed), each planner in its own output directory (no concurrent writes to a case file);
# origin runs inside the dual's job (seconds). Per-site work in parallel on 32 cores (--workers 32), one thread per
# process; MPC joint solves capped at 900 s (a timeout is counted and the step falls back, as in deployment).
#
#   bash scripts/slurm/submit_scaling_runs.sh          # submit
#   DRY_RUN=1 bash scripts/slurm/submit_scaling_runs.sh # print the jobs only
#   ONLY=mpc_region bash scripts/slurm/submit_scaling_runs.sh   # only the rows whose planners match this regex
# Results under $RES (default $SCRATCH/sustaindc-rl_results); needs data/ imported (scripts/import_dccluster_data.py).
set -euo pipefail
cd "$(dirname "$0")/../.."
RES=${RES:-${SCRATCH:?set SCRATCH or RES}/sustaindc-rl_results}
ROOT=${ROOT:-$RES/geo_scaling_runs/v1}
SEEDS=${SEEDS:-"1 2 3"}
mkdir -p "$ROOT" "$RES/slurm"

# size planner partition hours memory_GB cpus
PLAN="
n5   origin,mpc_fc_step_med          long-cpu 4  16  4
n5   mpc_fc_step_med_nobundle        long-cpu 10 16  4
n5   mpc_fc_class_med                long-cpu 4  16  4
n5   dual_fc_class_med               long-cpu 4  16  4
n20  mpc_fc_step_med                 long-cpu 6  16  32
n20  mpc_fc_class_med                long-cpu 6  16  32
n20  origin,dual_fc_class_med        long-cpu 6  16  32
n100 mpc_fc_step_med                 long-cpu 36 64  32
n100 mpc_fc_class_med                long-cpu 10 64  32
n100 origin,dual_fc_class_med        long-cpu 8  64  32
n500 origin,dual_fc_class_med        long-cpu 12 128 32
n5   mpc_region_fc_class_med         long-cpu 4  16  4
n20  mpc_region_fc_class_med         long-cpu 6  16  32
n100 mpc_region_fc_class_med         long-cpu 10 64  32
n500 mpc_region_fc_class_med         long-cpu 16 128 32
"
n=0
while read -r size methods part hours mem cpus; do
  [ -z "$size" ] && continue
  [ -n "${ONLY:-}" ] && ! [[ $methods =~ $ONLY ]] && continue
  tagm=${methods##*,}
  for seed in $SEEDS; do
    out="$ROOT/$tagm"
    cmd=(sbatch --job-name="run-$size-$tagm-s$seed" --partition="$part" --time="$hours:00:00" --mem="${mem}G"
         --cpus-per-task="$cpus" --output="$RES/slurm/%x-%j.out" --export=ALL,GEO_THREADS=1
         scripts/slurm/geo_parallel_run.sbatch geo_scaling.py --scenario "$size" --year 2023 --month 6 --days 1
         --util 0.5 --seed "$seed" --methods "$methods" --workers "$cpus" --time_limit 900 --trace --out_dir "$out")
    n=$((n + 1))
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
  done
done <<< "$PLAN"
echo "$n jobs$([ "${DRY_RUN:-0}" = 1 ] && echo ' (dry run, nothing submitted)'); results in $ROOT/<planner>/"
