"""Exact job-level MILP (B2) vs the rolling LP (B1) on one tiny episode: how much do the fluid relaxation, the rounding
to whole jobs and the online information cost?

Same episode for everything (same jobs, CI and weather for a given seed): `tiny_geo` sites of `--cap_mw` IT each
(20 kW by default, so a few hundred jobs per day), the dccluster5 regions by default.

    milp            exact job-level hindsight optimum (geo_milp, true CI and every job known in advance; integer starts
                    and sites, exact setpoints with the 1 C ramp, continuous battery): its model CO2
    milp_relax      the same model with integrality dropped: the LP relaxation of the exact problem
    milp_replay     the MILP schedule replayed in the simulator (simulated CO2)
    bound           the fluid LP bound used everywhere else (geo_lp_oracle geo_time, battery + cooling envelope)
    origin, merit   simulated heuristics
    mpc             B1 as now: joint LP every 15 min over each step's actual arrivals, noisy CI forecast (--sigma24)
    mpc_oracle_ci   the same with perfect CI forecasts (sigma24 = 0): what is left is the online gap (arrivals are not
                    known in advance) and the rounding
    mpc_hourly      the original B1 (hourly joint LP, past hour's arrivals as the bundle)

Gaps reported against the MILP's simulated replay (the best schedule actually executed) and against its model CO2.

    python scripts/compare_milp_lp.py --seed 1 --out_dir <dir> [--time_limit 1800]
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

DCC5 = ['US-CAL-CISO', 'DE-LU', 'CL-SIC', 'SG', 'AU-NSW']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--regions', default=','.join(DCC5))
    p.add_argument('--cap_mw', type=float, default=0.02)
    p.add_argument('--days', type=int, default=1)
    p.add_argument('--month', type=int, default=6)
    p.add_argument('--year', type=int, default=2023)
    p.add_argument('--util', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--sigma24', type=float, default=0.1)
    p.add_argument('--time_limit', type=float, default=1800, help='seconds per MILP solve')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--methods', default='origin,merit,mpc,mpc_oracle_ci,mpc_hourly',
                   help='simulated policies; also mpc_arr_oracle, mpc_arr_med, mpc_arr_q90 (future arrivals as input)')
    p.add_argument('--milp_from', default=None,
                   help='directory of an earlier run on the same instance: reuse its milp / milp_relax / milp_replay / '
                        'bound results instead of solving the MILP again')
    args = p.parse_args()

    from geo_index import run_index_episode
    from geo_job_baselines import JobRouter, run_queue_episode
    from geo_lp_oracle import solve_bound
    from geo_milp import MILPReplay, solve_job_milp, tiny_geo
    from geo_mpc import JointMPCPolicy

    os.makedirs(args.out_dir, exist_ok=True)
    regions = args.regions.split(',')
    geo = tiny_geo(regions, cap_mw=args.cap_mw, days=args.days, util=args.util, month=args.month, year=args.year)
    tag = f'[{len(regions)} sites x {args.cap_mw * 1e3:.0f} kW, {args.days} d, m{args.month} {args.year}, s{args.seed}]'
    out = {'args': vars(args), 'results': {}}
    res = out['results']

    def save():
        with open(os.path.join(args.out_dir, f'milp_vs_lp_s{args.seed}.json'), 'w') as f:
            json.dump(out, f, indent=1, default=float)

    def sim(name, fn, pol=None):
        t0 = time.time()
        m = fn()
        res[name] = {'co2_kg': m['co2_kg'], 'sla_violations': m['sla_violations'], 'late_job_hours': m['late_job_hours'],
                     'sla_violation_rate': m['sla_violation_rate'], 'jobs': m['jobs'],
                     'jobs_unstarted': m['jobs_unstarted'], 'seconds': time.time() - t0}
        if 'decision_s_mean' in m:
            res[name].update({'decision_s_mean': m['decision_s_mean'], 'decision_s_max': m['decision_s_max']})
        if pol is not None and pol.stats.get('joint_s'):
            js = np.array(pol.stats['joint_s'])
            res[name].update({'joint_s_mean': float(js.mean()), 'joint_s_max': float(js.max()),
                              'joint_s_total': float(js.sum()), 'joint_vars_mean': float(np.mean(pol.stats['joint_vars'])),
                              'joint_vars_max': int(np.max(pol.stats['joint_vars'])),
                              'lp_seconds_total': float(pol.stats['lp_seconds'])})
        if pol is not None and pol.stats.get('dw_rounds'):
            st = pol.stats
            res[name].update({'dw_rounds_mean': float(np.mean(st['dw_rounds'])), 'dw_rounds_max': int(np.max(st['dw_rounds'])),
                              'dw_converged_frac': float(np.mean(st['dw_converged'])),
                              'dw_unrouted_max': float(np.max(st['dw_unrouted'])),
                              'dw_parallel_s_mean': float(np.mean(st['dw_site_s']) + np.mean(st['dw_master_s'])),
                              'dw_total_s_mean': float(np.mean(st['dw_total_s'])),
                              'dw_master_fail': int(st['dw_master_fail'])})
        extra = (f', decision {res[name]["decision_s_mean"]:.3f}s mean, joint LP {res[name]["joint_s_mean"]:.3f}s mean '
                 f'/ {res[name]["joint_vars_max"]} vars max') if 'joint_s_mean' in res[name] else ''
        if 'dw_rounds_mean' in res[name]:
            r = res[name]
            extra += (f', dual: converged {r["dw_converged_frac"]:.2f}, rounds {r["dw_rounds_mean"]:.1f} mean / '
                      f'{r["dw_rounds_max"]} max, parallel time {r["dw_parallel_s_mean"]:.3f}s, serial '
                      f'{r["dw_total_s_mean"]:.3f}s, unrouted max {r["dw_unrouted_max"]:.3f}')
        print(f'{tag} {name:>16}: {m["co2_kg"]:9.3f} kg (simulated), sla {m["sla_violations"]}, '
              f'{time.time() - t0:.0f}s{extra}', flush=True)
        save()

    if args.milp_from:
        with open(os.path.join(args.milp_from, f'milp_vs_lp_s{args.seed}.json')) as f:
            prev = json.load(f)
        for k in ('milp', 'milp_relax', 'milp_replay', 'bound'):
            res[k] = prev['results'][k]
        res['milp']['reused_from'] = args.milp_from
        print(f'{tag} MILP, replay and bound reused from {args.milp_from}: replay '
              f'{res["milp_replay"]["co2_kg"]:.3f} kg', flush=True)
        save()
    else:
        # exact MILP and its relaxation
        sol = solve_job_milp(geo, seed=args.seed, cooling='exact', time_limit=args.time_limit)
        res['milp'] = {k: sol.get(k) for k in ('status', 'co2_model_kg', 'objective_g', 'mip_gap', 'solve_s',
                                               'n_jobs', 'n_binaries', 'overflow')}
        print(f'{tag}           milp: {sol.get("co2_model_kg", np.nan):9.3f} kg (model), status {sol["status"]}, '
              f'gap {sol.get("mip_gap", np.nan):.1e}, {sol["n_jobs"]} jobs, {sol["n_binaries"]} binaries, '
              f'{sol["solve_s"]:.0f}s', flush=True)
        save()
        rel = solve_job_milp(geo, seed=args.seed, cooling='exact', relax=True, time_limit=args.time_limit)
        res['milp_relax'] = {k: rel.get(k) for k in ('status', 'co2_model_kg', 'objective_g', 'solve_s')}
        print(f'{tag}     milp_relax: {rel.get("co2_model_kg", np.nan):9.3f} kg (model), '
              f'objective {rel["objective_g"] / 1e3:.3f} vs MILP {sol["objective_g"] / 1e3:.3f} kg-eq', flush=True)
        save()
        sim('milp_replay', lambda: run_index_episode(geo, MILPReplay(sol), args.seed))

        # fluid LP bound (same episode)
        random.seed(args.seed)
        np.random.seed(args.seed)
        geo.reset()
        b = solve_bound(geo, 'geo_time', verbose=False, site_flex='battery+cooling')
        res['bound'] = {'co2_kg': b['co2_kg'], 'status': b.get('status')}
        print(f'{tag}          bound: {b["co2_kg"]:9.3f} kg (fluid LP, hindsight)', flush=True)
        save()

    # simulated policies
    kw = dict(window_h=24, levels=4, admission='latest')
    noisy = dict(sigma24=args.sigma24, fc_seed=args.seed, **kw)
    policies = {
        'mpc': lambda: JointMPCPolicy(**noisy),
        'mpc_oracle_ci': lambda: JointMPCPolicy(sigma24=0.0, **kw),
        'mpc_hourly': lambda: JointMPCPolicy(coord_every=4, arrivals='past_hour', **noisy),
        'mpc_arr_oracle': lambda: JointMPCPolicy(future_arrivals='oracle', **noisy),
        'mpc_arr_med': lambda: JointMPCPolicy(future_arrivals='median', **noisy),
        'mpc_arr_q90': lambda: JointMPCPolicy(future_arrivals='q90', **noisy),
    }
    # forecasts only (CI forecaster, yesterday's weather, workload forecaster); _jobs: every job planned on its own
    from geo_mpc_forecast import ForecastMPCPolicy
    for fut, tag_q in (('median', 'med'), ('q90', 'q90'), ('step_median', 'step_med')):
        policies[f'mpc_fc_{tag_q}'] = lambda fut=fut: ForecastMPCPolicy(future_arrivals=fut, **kw)
        policies[f'mpc_fc_{tag_q}_jobs'] = lambda fut=fut: ForecastMPCPolicy(future_arrivals=fut, per_job=True, **kw)
    # no bundles anywhere: every real, queued and forecast job on its own
    policies['mpc_fc_step_med_nobundle'] = lambda: ForecastMPCPolicy(future_arrivals='step_median_jobs', per_job=True,
                                                                     **kw)
    # decomposed planners on forecasts only: price coordination (same problem as mpc_fc_step_med) and the index
    from geo_mpc_forecast import ForecastDualPolicy, ForecastIndexPolicy
    policies['dual_fc_step_med'] = lambda: ForecastDualPolicy(future_arrivals='step_median', **kw)
    # option 1: one forecast bundle per slack class over the 12 h (6 prices per step); the dual warm-starts from the
    # previous step's prices
    policies['mpc_fc_class_med'] = lambda: ForecastMPCPolicy(future_arrivals='step_median_class', **kw)
    policies['dual_fc_class_med'] = lambda: ForecastDualPolicy(future_arrivals='step_median_class', warm='last', **kw)
    policies['index_fc'] = lambda: ForecastIndexPolicy(mode='nominal', **kw)
    for name in args.methods.split(','):
        if name in ('origin', 'merit'):
            sim(name, lambda name=name: run_queue_episode(geo, JobRouter(name), args.seed))
        else:
            pol = policies[name]()
            sim(name, lambda pol=pol: run_index_episode(geo, pol, args.seed), pol)

    ref = res['milp_replay']['co2_kg']
    print(f'\n{tag} vs the MILP replay ({ref:.3f} kg, simulated) and the MILP model '
          f'({res["milp"].get("co2_model_kg", np.nan):.3f} kg):')
    for k, v in res.items():
        c = v.get('co2_kg', v.get('co2_model_kg'))
        if c is not None:
            print(f'  {k:>14}: {c:9.3f} kg  {100 * (c / ref - 1):+6.2f}% vs replay')
    save()


if __name__ == '__main__':
    main()
