"""Time ONE decision of the forecast-only rolling LP (bundled or unbundled) at a given fleet size.

The episode (July, 1 MW-scale sites from geo_scenarios n<N>, seed) is warmed up for `--warmup` steps with the fast
`merit` router, so the sites have running jobs and arrivals have built up (the very first step, with empty queues,
would understate the cost); then the MPC is reset on that state and one decision (act) is timed. One (N, method) per
process, so peak memory is clean; appends one JSON line to --out.

    python scripts/one_step_timing.py --scenario n20 --method bundled --out <jsonl>
    (methods: bundled, nobundle, class = MPC option 1, dual_class = dual option 1, region_class = regional MPC)
"""
import argparse
import json
import os
import random
import resource
import sys
import time
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import numpy as np

METHODS = {'bundled': dict(future_arrivals='step_median', per_job=False),
           'nobundle': dict(future_arrivals='step_median_jobs', per_job=True),
           'class': dict(future_arrivals='step_median_class', per_job=False),          # option 1, joint LP
           'dual_class': dict(future_arrivals='step_median_class', warm='last'),       # option 1, price coordination
           'region_class': dict(future_arrivals='step_median_class')}                  # option 1, joint LP over regions


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenario', required=True)
    p.add_argument('--method', required=True, choices=list(METHODS))
    p.add_argument('--year', type=int, default=2023)
    p.add_argument('--month', type=int, default=6)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--warmup', type=int, default=8)
    p.add_argument('--time_limit', type=float, default=None, help='seconds allowed for the joint LP solve')
    p.add_argument('--workers', type=int, default=1, help='processes for the per-site LPs')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    from geo_jobs import GeoJobsDC
    from geo_job_baselines import JobRouter
    from geo_mpc_forecast import ForecastMPCPolicy
    from geo_scenarios import site_configs

    rec = {'scenario': args.scenario, 'method': args.method, 'seed': args.seed, 'status': 'started'}
    t0 = time.time()
    geo = GeoJobsDC({'sites': site_configs(args.scenario, year=args.year), 'month': args.month,
                     'days_per_episode': 1, 'target_util': 0.5, 'routing': 'site_queue'})
    random.seed(args.seed)
    np.random.seed(args.seed)
    geo.reset()
    rec['build_s'] = time.time() - t0
    rec['n_sites'] = geo.n_sites
    warm = JobRouter('merit')
    warm.reset(geo)
    for _ in range(args.warmup):                     # 2 h of cheap operation: running jobs, arrivals
        geo.step({'route': warm.route(geo), 'starts': None, 'sites': None})
    rec['arrivals_now'] = int(len(geo.arrivals()))
    rec['running_jobs'] = int(sum(len(geo.running(i)) for i in range(geo.n_sites)))
    try:
        if args.method == 'dual_class':
            from geo_mpc_forecast import ForecastDualPolicy
            pol = ForecastDualPolicy(window_h=24, levels=4, admission='latest', workers=args.workers,
                                     **METHODS[args.method])
        elif args.method == 'region_class':
            from geo_mpc_regional import RegionalMPCPolicy
            pol = RegionalMPCPolicy(window_h=24, levels=4, admission='latest', time_limit=args.time_limit,
                                    workers=args.workers, **METHODS[args.method])
        else:
            pol = ForecastMPCPolicy(window_h=24, levels=4, admission='latest', time_limit=args.time_limit, workers=args.workers,
                                    **METHODS[args.method])
        t0 = time.time()
        pol.reset(geo)
        rec['policy_reset_s'] = time.time() - t0
        b0 = pol.future.stats['bundles']
        t0 = time.time()
        act = pol.act(geo)
        rec['decision_s'] = time.time() - t0
        rec['forecast_items'] = int(pol.future.stats['bundles'] - b0)
        if args.method == 'dual_class':
            st = pol.stats

            def dual_rec(k):
                return {'rounds': int(st['dw_rounds'][k]), 'converged': bool(st['dw_converged'][k]),
                        'parallel_s': float(st['dw_site_s'][k] + st['dw_master_s'][k]),
                        'serial_s': float(st['dw_total_s'][k]), 'master_s': float(st['dw_master_s'][k]),
                        'site_lps': int(st['dw_site_lps'][k]), 'unrouted': float(st['dw_unrouted'][k]),
                        'wall_s': float(st['dw_wall_s'][k]) if st.get('dw_wall_s') else None}
            rec['first_decision'] = dual_rec(-1)                  # cold: no previous prices
            geo.step(act)                                         # one more step: warm-started from the last prices
            t0 = time.time()
            pol.act(geo)
            rec['second_decision_s'] = time.time() - t0
            rec['second_decision'] = dual_rec(-1)
            rec['status'] = 'ok'
        else:
            rec['joint_lp_solve_s'] = float(pol.stats['joint_s'][-1]) if pol.stats['joint_s'] else None
            rec['joint_lp_vars'] = int(pol.stats['joint_vars'][-1]) if pol.stats['joint_vars'] else None
            rec['status'] = 'joint LP hit the time limit' if pol.stats['timeouts'] else 'ok'
        rec['site_lp_solves'] = int(pol.stats['lp_solves'])
        rec['time_limit_s'] = args.time_limit
        rec['workers'] = args.workers
        rec['stage2_s'] = pol.stats.get('stage2_s')
        rec['setup_lines_s'] = pol.stats.get('setup_lines_s')
    except MemoryError:
        rec['status'] = 'out of memory'
    rec['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    with open(args.out, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
