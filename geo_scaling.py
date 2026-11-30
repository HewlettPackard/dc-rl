"""Compare routing methods on GeoJobsDC(routing='site_queue') across network sizes: CO2, SLA, time per decision,
and the screening statistics.

Methods (all on the same episode: same jobs, CI and weather for a given seed):
    origin, greedy_ci, merit   JobRouter (geo_job_baselines.py), earliest-deadline-first starts, no battery / cooling
    index                      IndexPolicy: every site uses its nominal CI forecast (the truth when --sigma24 0)
    screen                     ScreenedIndexPolicy: nominal + box everywhere, refined forecast on boundary sites only
    screen_lin                 screen with exact linear index intervals (sufficiency/screen.py, interval='linear')
    screen_meas                screen_lin, but boundary segments send one projected difference each instead of the
                               site's whole refined forecast (refine='measure'; sites failing the linearity guard
                               still get the whole forecast)
    index_full                 every site uses the refined forecast and the fine curve (full information)
    mpc                        B1, JointMPCPolicy (nominal forecasts): joint LP every 15-min step over this step's
                               actual arrivals; --time_limit caps each joint solve. (Results before 2026-11-28 named
                               'mpc' are what is now mpc_hourly.)
    mpc_pasthour               B1 every 15 min, but with the past hour's arrivals as a stand-in bundle
    mpc_hourly                 B1 as originally: joint LP hourly, past hour's arrivals as the bundle
    mpc_full                   mpc with the refined forecasts
    mpc_arr_q90 / _med         mpc + forecast future arrivals of the next 12 h as LP input (forecast/arrival_bundles.py:
                               the window model's conformal 0.9 bound / its median); they shape the plan, route nothing
    mpc_arr_oracle             mpc + the TRUE future arrivals, aggregated the same way (upper bound, not deployable)
    dual                       price-coordinated routing (geo_dual.py): Dantzig-Wolfe on B1's joint LP, each site
                               solving only its own LP; reaches B1's optimum
    dual_w<warm>[_r<k>]        dual warm-started (warm = last: the previous hour's prices; index: the index policy's
                               clearing prices; both), at most k rounds (dual_r<k>: cold, at most k rounds)
    dual_screen                dual + screening (sufficiency/dual_screen.py): refined forecasts only for the sites
                               whose answer to the prices changes within their forecast box
    dual_full                  dual with refined forecasts at every site (full information)
    mpc_region_fc_<fut>[_merit]  regional MPC (geo_mpc_regional.py): the forecast-only joint LP over REGIONS (sites of a
                               region pooled into one), each region's share split among its sites by capacity share
                               (_merit: by marginal CO2 inside the region); <fut> as for mpc_fc_ (class_med = option 1)
    ppo:<run_dir>              B3, a router trained by train_geo_job_ppo.py (best checkpoint of the run)
and, with --bound, the hindsight LP bound (geo_lp_oracle geo_time, battery + cooling envelope) for "captured":
    captured(m) = (origin - m) / (origin - bound)

Run from the repo root, e.g.
    python geo_scaling.py --scenario dccluster5 --days 2 --methods origin,merit,index,screen,mpc --bound   # smoke
    python geo_scaling.py --scenario n50 --days 7 --sigma24 0.1 --methods merit,index,screen,mpc --time_limit 900
One process per case (e.g. a Slurm array), then  python geo_scaling.py --combine <out_dir>
"""
import argparse
import datetime
import glob
import json
import os
import random
import re
import sys
import time
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())

import numpy as np


def make_geo(args):
    from geo_jobs import GeoJobsDC
    from geo_scenarios import site_configs
    return GeoJobsDC({'sites': site_configs(args.scenario, year=args.year), 'month': args.month,
                      'days_per_episode': args.days, 'target_util': args.util, 'sla_multiplier': args.sla_multiplier,
                      'rigid_fraction': args.rigid_fraction, 'routing': 'site_queue',
                      'record_steps': bool(getattr(args, 'trace', False))})


def make_method(name, args):
    """('router', JobRouter) or ('policy', act-policy)."""
    from geo_job_baselines import JOB_ROUTERS, JobRouter
    kw = {'window_h': args.window_h, 'levels': args.levels, 'admission': args.admission}
    fc = {'sigma24': args.sigma24, 'rho': args.rho, 'fc_seed': args.seed}
    if name in JOB_ROUTERS:
        return 'router', JobRouter(name)
    if name in ('index', 'screen', 'index_full', 'screen_lin', 'screen_meas'):
        from sufficiency.screen import ScreenedIndexPolicy
        mode = {'index': 'nominal', 'index_full': 'refine_all'}.get(name, 'screen')
        extra = {'screen_lin': {'interval': 'linear'},
                 'screen_meas': {'interval': 'linear', 'refine': 'measure'}}.get(name, {})
        return 'policy', ScreenedIndexPolicy(mode=mode, levels_fine=args.levels_fine, n_samples=args.n_samples, **fc, **kw,
                                             **extra)
    if name in ('mpc', 'mpc_full', 'mpc_hourly', 'mpc_pasthour', 'mpc_arr_oracle', 'mpc_arr_med') or \
            re.fullmatch(r'mpc_arr_q\d+', name):
        from geo_mpc import JointMPCPolicy
        cadence = {'mpc_hourly': dict(coord_every=4, arrivals='past_hour'),
                   'mpc_pasthour': dict(coord_every=1, arrivals='past_hour')}.get(name, dict(coord_every=1,
                                                                                       arrivals='current'))
        fut = {'mpc_arr_oracle': 'oracle', 'mpc_arr_med': 'median'}.get(name)
        if name.startswith('mpc_arr_q'):
            fut = name[len('mpc_arr_'):]                      # q<percentile>, e.g. q70, q90, q95
        if fut:
            cadence['future_arrivals'] = fut
            cadence['arrival_model'] = args.arrival_model
        return 'policy', JointMPCPolicy(time_limit=args.time_limit, forecast='refined' if name == 'mpc_full' else 'nominal',
                                        **cadence, **fc, **kw)
    if name in ('dual_fc_step_med', 'dual_fc_class_med', 'index_fc'):   # decomposed planners on forecasts only
        from geo_mpc_forecast import ForecastDualPolicy, ForecastIndexPolicy
        w = {'workers': args.workers}
        if name.startswith('dual'):
            fut = 'step_median_class' if name == 'dual_fc_class_med' else 'step_median'
            return 'policy', ForecastDualPolicy(future_arrivals=fut, warm='last', time_limit=args.time_limit, **w, **kw)
        return 'policy', ForecastIndexPolicy(mode='nominal', **w, **kw)
    if name == 'mpc_fc_class_med':   # option 1: one forecast bundle per slack class over the 12 h
        from geo_mpc_forecast import ForecastMPCPolicy
        return 'policy', ForecastMPCPolicy(future_arrivals='step_median_class', time_limit=args.time_limit,
                                           workers=args.workers, **kw)
    if name == 'mpc_fc_step_med_nobundle':   # no bundles anywhere: every real, queued and FORECAST job on its own
        from geo_mpc_forecast import ForecastMPCPolicy
        return 'policy', ForecastMPCPolicy(future_arrivals='step_median_jobs', per_job=True,
                                           time_limit=args.time_limit, workers=args.workers, **kw)
    m = re.fullmatch(r'mpc_fc_(step_med|med|q\d+)(_jobs)?', name)
    if m:   # forecasts only: CI forecaster, yesterday's weather, workload forecaster; _jobs: every job on its own
        from geo_mpc_forecast import ForecastMPCPolicy
        fut = {'med': 'median', 'step_med': 'step_median'}.get(m.group(1), m.group(1))
        return 'policy', ForecastMPCPolicy(future_arrivals=fut, per_job=bool(m.group(2)), time_limit=args.time_limit,
                                           arrival_model=args.arrival_model, workers=args.workers, **kw)
    m = re.fullmatch(r'mpc_region_fc_(class_med|step_med|med|q\d+)(_merit)?', name)
    if m:   # regional MPC: joint LP over regions, per-site execution
        from geo_mpc_regional import RegionalMPCPolicy
        fut = {'med': 'median', 'step_med': 'step_median', 'class_med': 'step_median_class'}.get(m.group(1), m.group(1))
        return 'policy', RegionalMPCPolicy(future_arrivals=fut, within='merit' if m.group(2) else 'share',
                                           time_limit=args.time_limit, arrival_model=args.arrival_model,
                                           workers=args.workers, **kw)
    if name == 'dual_fc':
        from geo_dual_fc import DualForecastPolicy
        return 'policy', DualForecastPolicy(time_limit=args.time_limit, **fc, **kw)
    if name in ('dual_screen', 'dual_full'):
        from sufficiency.dual_screen import DualScreenPolicy
        return 'policy', DualScreenPolicy(mode=name.split('_')[1], time_limit=args.time_limit, **fc, **kw)
    m = re.fullmatch(r'dual(?:_w(last|index|both))?(?:_r(\d+))?', name)
    if m:
        from geo_dual import DualPolicy
        extra = {'warm': m.group(1) or 'none'}
        if m.group(2):
            extra['max_rounds'] = int(m.group(2))
        return 'policy', DualPolicy(time_limit=args.time_limit, **fc, **kw, **extra)
    if name.startswith('ppo:'):
        from geo_rl_jobs import PPORouter
        return 'router', PPORouter.load(name[4:], sigma24=args.sigma24, rho=args.rho, fc_seed=args.seed)
    raise ValueError(f'Unknown method {name!r}')


def run_method(geo, name, args):
    from geo_index import run_index_episode
    from geo_job_baselines import run_queue_episode
    from sufficiency.screen import screen_summary
    kind, m = make_method(name, args)
    t0 = time.time()
    if kind == 'router':
        out = run_queue_episode(geo, m, args.seed)
        d = np.array(getattr(m, 'decision_seconds', []) or [np.nan])
        out.update({'decision_s_mean': float(np.nanmean(d)), 'decision_s_max': float(np.nanmax(d))})
    else:
        out = run_index_episode(geo, m, args.seed)
        out.update(screen_summary(m))
        from sufficiency.dual_screen import dscreen_summary
        out.update(dscreen_summary(m))
        if m.stats.get('dw_rounds'):
            st = m.stats
            out.update({'dw_rounds_mean': float(np.mean(st['dw_rounds'])), 'dw_rounds_max': int(np.max(st['dw_rounds'])),
                        'dw_gap_max': float(np.max(st['dw_gap'])), 'dw_unrouted_max': float(np.max(st['dw_unrouted'])),
                        'dw_parallel_s_mean': float(np.mean(st['dw_site_s'])) + float(np.mean(st['dw_master_s'])),
                        'dw_total_s_mean': float(np.mean(st['dw_total_s']))})
            if st.get('dw_site_lps'):
                out.update({'dw_site_lps_per_hour': float(np.mean(st['dw_site_lps'])),
                            'dw_warm_s_mean': float(np.mean(st['dw_warm_s'])),
                            'dw_converged_frac': float(np.mean(st['dw_converged'])),
                            'dw_master_fail': int(st['dw_master_fail']), 'dw_master_msg': st['dw_master_msg']})
        if 'joint_s' in m.stats:
            js = np.array(m.stats['joint_s'] or [np.nan])
            out.update({'joint_vars_max': int(max(m.stats['joint_vars'] or [0])), 'joint_s_mean': float(np.nanmean(js)),
                        'joint_s_max': float(np.nanmax(js)), 'timeouts': m.stats['timeouts']})
        # per-step timings (for the scaling figure): whole decision, stage 1 (routing), stage 2 (site LPs), and the
        # dual's coordination (computed ideal parallel time, measured wall time, rounds)
        st = m.stats
        out['timing'] = {k: [float(v) for v in st[k]] for k in
                         ('decision_seconds', 'stage1_s', 'stage2_s', 'joint_s', 'dw_site_s', 'dw_master_s',
                          'dw_wall_s', 'dw_rounds', 'joint_vars') if st.get(k)}
        out['timing']['setup_lines_s'] = st.get('setup_lines_s')
        out['workers'] = int(getattr(m, 'workers', 1))
    log = geo.step_log()
    if log is not None and getattr(args, 'trace_dir', None):
        os.makedirs(args.trace_dir, exist_ok=True)
        np.savez_compressed(os.path.join(args.trace_dir, f'trace_{args.scenario}_s{args.seed}_{name}.npz'), **log)
    out['seconds'] = time.time() - t0
    return out


def run_bound(geo, args):
    from geo_lp_oracle import solve_bound
    random.seed(args.seed)
    np.random.seed(args.seed)
    geo.reset()
    r = solve_bound(geo, 'geo_time', verbose=False, site_flex='battery+cooling')
    r.pop('util', None)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenario', default='dccluster5', help='geo_scenarios name: dccluster5, dcc15, n50, n200s1, ...')
    p.add_argument('--methods', default='origin,merit,index,screen')
    p.add_argument('--month', type=int, default=6)
    p.add_argument('--util', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--days', type=int, default=7)
    p.add_argument('--year', type=int, default=2023)
    p.add_argument('--sla_multiplier', type=float, default=1.5)
    p.add_argument('--rigid_fraction', type=float, default=0.0)
    p.add_argument('--sigma24', type=float, default=0.0, help='CI forecast error (log sd) at 24 h lead')
    p.add_argument('--rho', type=float, default=0.3, help='refined forecast error / nominal')
    p.add_argument('--window_h', type=float, default=24)
    p.add_argument('--levels', type=int, default=4)
    p.add_argument('--levels_fine', type=int, default=8)
    p.add_argument('--n_samples', type=int, default=0, help='extra random CI draws per site for the index intervals')
    p.add_argument('--admission', default='latest', choices=('plan', 'latest'),
                   help="routing admission of the LP methods (geo_index.IndexPolicy); 'latest' meets deadlines")
    p.add_argument('--time_limit', type=float, default=None, help='seconds per hourly joint LP (mpc)')
    p.add_argument('--bound', action='store_true')
    p.add_argument('--arrival_model', default=None,
                   help='window workload forecaster for the mpc_arr_* methods (default trained_models/forecast/'
                        'workload_windows; must hold the quantiles the methods ask for)')
    p.add_argument('--workers', type=int, default=1,
                   help='forecast planners (mpc_fc_*, dual_fc_*): processes for the per-site LPs (stage 2, setup, '
                        'and the dual\'s pricing); set OMP_NUM_THREADS=1')
    p.add_argument('--trace', action='store_true',
                   help='save a per-step log (CI, load, battery, setpoint, CO2, routing) as <out_dir>/traces/*.npz')
    p.add_argument('--out_dir', default='')
    p.add_argument('--combine', default='')
    args = p.parse_args()
    if args.combine:
        return combine(args.combine)

    out_dir = args.out_dir or os.path.join('results', 'geo_scaling', datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    os.makedirs(out_dir, exist_ok=True)
    args.trace_dir = os.path.join(out_dir, 'traces') if args.trace else None
    name = f'case_{args.scenario}_m{args.month}_u{args.util}_n{args.sigma24}_s{args.seed}.json'
    path = os.path.join(out_dir, name)
    case = {'args': vars(args), 'methods': {}}
    if os.path.exists(path):                      # resume: keep the methods already done
        case = json.load(open(path))
    t0 = time.time()
    geo = make_geo(args)
    case['n_sites'], case['build_s'] = geo.n_sites, time.time() - t0
    tag = f'[{args.scenario} m{args.month} u{args.util} sigma{args.sigma24} s{args.seed}]'
    print(f'{tag} {geo.n_sites} sites, built in {case["build_s"]:.0f}s', flush=True)
    for meth in args.methods.split(','):
        if meth in case['methods']:
            continue
        m = run_method(geo, meth, args)
        case['methods'][meth] = m
        extra = ''.join(f', {k} {m[k]:.3g}' for k in ('boundary_site_frac', 'forecast_frac_refined', 'scalars_per_hour',
                                                      'forecast_values_per_hour', 'linear_item_frac', 'joint_s_max',
                                                      'dw_rounds_mean', 'dw_parallel_s_mean', 'dw_gap_max',
                                                      'ds_rounds_mean', 'ds_lps_per_site_hour', 'ds_parallel_s_mean')
                        if k in m)
        print(f"{tag} {meth:>12}: {m['co2_kg']:10.1f} kg, sla {m['sla_violations']}, decision "
              f"{m['decision_s_mean']:.3f}s mean / {m['decision_s_max']:.2f}s max, {m['seconds']:.0f}s{extra}", flush=True)
        json.dump(case, open(path, 'w'), indent=1)
    if args.bound and 'bound' not in case:
        case['bound'] = run_bound(geo, args)
        print(f"{tag} bound: {case['bound']['co2_kg']:.1f} kg ({case['bound']['solve_s']:.0f}s)", flush=True)
        json.dump(case, open(path, 'w'), indent=1)
    report(case)
    print(f'Saved {path}')


def report(case):
    ms = case['methods']
    if 'origin' not in ms:
        return
    base = ms['origin']['co2_kg']
    bound = case.get('bound', {}).get('co2_kg')
    for k, m in ms.items():
        cap = f", captured {(base - m['co2_kg']) / (base - bound):5.1%}" if bound and base > bound else ''
        print(f"  {k:>12}: {100 * (m['co2_kg'] / base - 1):+6.2f}% vs origin{cap}")


def combine(out_dir):
    cases = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out_dir, 'case_*.json')))]
    rows = []
    for c in cases:
        a = c['args']
        base = c['methods'].get('origin', {}).get('co2_kg')
        bound = c.get('bound', {}).get('co2_kg')
        for k, m in c['methods'].items():
            row = {'scenario': a['scenario'], 'n_sites': c['n_sites'], 'month': a['month'], 'util': a['util'],
                   'sigma24': a['sigma24'], 'seed': a['seed'], 'method': k, 'co2_kg': m['co2_kg'],
                   'sla_violations': m['sla_violations'], 'decision_s_mean': m['decision_s_mean'],
                   'decision_s_max': m['decision_s_max']}
            if base:
                row['pct_vs_origin'] = 100 * (m['co2_kg'] / base - 1)
            if base and bound and base > bound:
                row['captured'] = (base - m['co2_kg']) / (base - bound)
            for key in ('boundary_site_frac', 'boundary_item_frac', 'forecast_frac_refined', 'measurements_mean',
                        'joint_s_max', 'timeouts', 'coarse_site_s_max'):
                if key in m:
                    row[key] = m[key]
            rows.append(row)
    json.dump(rows, open(os.path.join(out_dir, 'rows.json'), 'w'), indent=1)
    keys = ['scenario', 'n_sites', 'sigma24', 'method', 'pct_vs_origin', 'captured', 'sla_violations',
            'decision_s_mean', 'boundary_site_frac', 'forecast_frac_refined']
    print(' '.join(f'{k[:12]:>12}' for k in keys))
    for r in sorted(rows, key=lambda r: (r['n_sites'], r['sigma24'], r['method'])):
        print(' '.join(f"{r[k]:>12.4g}" if isinstance(r.get(k), float) else f"{str(r.get(k, '')):>12}" for k in keys))
    print(f'Saved {out_dir}/rows.json ({len(rows)} rows from {len(cases)} cases)')


if __name__ == '__main__':
    main()
