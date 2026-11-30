"""How does the forecast-only rolling LP scale with and without bundles? Per-step timing on the first steps of an
episode (not whole episodes: the unbundled LP becomes too slow to run for days at large N).

Methods:
    bundled    mpc_fc_step_med: per-step median forecast, one bundle per (future step, slack class); jobs in classes
    nobundle   mpc_fc_step_med_nobundle: every real, queued and forecast job on its own
For each scenario and method, the simulator runs `--steps` steps (the queues fill); for the steps after `--skip`,
reported per step: joint-LP variables and nonzeros, joint-LP solve time, whole decision time (joint LP + site LPs +
routing), and the number of forecast jobs / classes. A joint solve longer than `--time_limit` s stops that method at
that scenario (reported as a timeout).

    python scripts/probe_mpc_scaling.py --scenarios tiny,dccluster5,n20,n50 --out <json>
"""
import argparse
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import numpy as np

METHODS = {'bundled': dict(future_arrivals='step_median', per_job=False),
           'nobundle': dict(future_arrivals='step_median_jobs', per_job=True)}


def make_geo(scen, year, month, seed):
    from geo_jobs import GeoJobsDC
    from geo_milp import tiny_geo
    from geo_scenarios import site_configs
    if scen == 'tiny':
        geo = tiny_geo(['US-CAL-CISO', 'DE-LU', 'CL-SIC', 'SG', 'AU-NSW'], cap_mw=0.02, days=2, month=month, year=year)
    else:
        geo = GeoJobsDC({'sites': site_configs(scen, year=year), 'month': month, 'days_per_episode': 2,
                         'target_util': 0.5, 'routing': 'site_queue'})
    random.seed(seed)
    np.random.seed(seed)
    geo.reset()
    return geo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenarios', default='tiny,dccluster5,n20,n50')
    p.add_argument('--methods', default='bundled,nobundle')
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--skip', type=int, default=4)
    p.add_argument('--time_limit', type=float, default=1800)
    p.add_argument('--year', type=int, default=2023)
    p.add_argument('--month', type=int, default=6)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    from geo_mpc_forecast import ForecastMPCPolicy

    out = {}
    if os.path.exists(args.out):
        out = json.load(open(args.out))
    for scen in args.scenarios.split(','):
        for meth in args.methods.split(','):
            key = f'{scen}/{meth}'
            if key in out:
                continue
            geo = make_geo(scen, args.year, args.month, args.seed)
            pol = ForecastMPCPolicy(window_h=24, levels=4, admission='latest', time_limit=args.time_limit,
                                    **METHODS[meth])
            t0 = time.time()
            pol.reset(geo)
            reset_s = time.time() - t0
            rec = {'n_sites': geo.n_sites, 'reset_s': reset_s, 'steps': []}
            for k in range(args.steps):
                n_js = len(pol.stats['joint_s'])
                b0 = pol.future.stats['bundles']
                t0 = time.time()
                act = pol.act(geo)
                dec = time.time() - t0
                row = {'t': k, 'decision_s': dec, 'arrivals': int(len(geo.arrivals())) if False else None,
                       'forecast_classes': pol.future.stats['bundles'] - b0}
                if len(pol.stats['joint_s']) > n_js:
                    row.update({'joint_s': pol.stats['joint_s'][-1], 'joint_vars': pol.stats['joint_vars'][-1]})
                rec['steps'].append(row)
                print(f'[{key}] step {k}: decision {dec:.2f}s' +
                      (f', joint LP {row["joint_s"]:.2f}s, {row["joint_vars"]} vars' if 'joint_s' in row else '') +
                      f', {row["forecast_classes"]} forecast classes', flush=True)
                geo.step(act)
                if row.get('joint_s', 0) >= args.time_limit or pol.stats['timeouts']:
                    rec['timeout'] = True
                    break
            S = [r for r in rec['steps'][args.skip:] if 'joint_s' in r]
            if S:
                rec['summary'] = {k: float(np.mean([r[k] for r in S])) for k in ('decision_s', 'joint_s', 'joint_vars',
                                                                                  'forecast_classes')}
            out[key] = rec
            with open(args.out, 'w') as f:
                json.dump(out, f, indent=1)
    print(f'\n{"scenario":>11} {"sites":>5} | {"method":>9} | {"forecast classes":>16} | {"joint vars":>10} | '
          f'{"joint LP s":>10} | {"decision s":>10}')
    for key, rec in out.items():
        s = rec.get('summary', {})
        scen, meth = key.split('/')
        print(f'{scen:>11} {rec["n_sites"]:5d} | {meth:>9} | {s.get("forecast_classes", float("nan")):16.0f} | '
              f'{s.get("joint_vars", float("nan")):10.0f} | {s.get("joint_s", float("nan")):10.2f} | '
              f'{s.get("decision_s", float("nan")):10.2f}' + ('   TIMEOUT' if rec.get('timeout') else ''))


if __name__ == '__main__':
    main()
