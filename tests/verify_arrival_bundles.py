"""Checks for future arrivals as rolling-LP input (forecast/arrival_bundles.py, geo_mpc future_arrivals). Run from the
repo root:  python tests/verify_arrival_bundles.py   (~3 min)

  * no lookahead: changing the trace from the current hour on never changes the forecast bundles;
  * consistency: the forecast work over the next 12 h is the copy factor x (1 - rigid) x the window bounds' total
    (the rest of the current hour counted fractionally);
  * oracle bundles hold only jobs that have not arrived yet;
  * the leakage guard raises for forecast targets on the window model's training days;
  * forecast bundles route nothing: with an empty forecast, mpc_arr_q90 reproduces mpc exactly.
"""
import os
import random
import sys
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import numpy as np

results = []


def check(name, cond, detail=''):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''), flush=True)


def make_geo(days=1):
    from geo_jobs import GeoJobsDC
    from geo_scenarios import site_configs
    geo = GeoJobsDC({'sites': site_configs('dccluster5', year=2023), 'month': 6, 'days_per_episode': days,
                     'target_util': 0.5, 'routing': 'site_queue'})
    random.seed(1)
    np.random.seed(1)
    geo.reset()
    return geo


def main():
    from forecast.arrival_bundles import SEGMENTS, WINDOWS, ForecastBundles
    geo = make_geo(days=2)
    t = 10

    print('Forecast bundles')
    fb = ForecastBundles('q90')
    fb.reset(geo)
    geo.t = t
    h = fb.trace_hour(geo, t)
    b1 = fb.bundles(geo, t, 3)
    fb2 = ForecastBundles('q90')
    fb2.reset(geo)
    fb2.W = fb2.W.copy()
    fb2.W[:, h:] = np.random.default_rng(0).uniform(0, fb2.W.max(), fb2.W[:, h:].shape)   # the future, scrambled
    b2 = fb2.bundles(geo, t, 3)
    same = b1.keys() == b2.keys() and all(np.allclose(b1[k][f], b2[k][f]) for k in b1 for f in ('power_w', 'dur'))
    check('no lookahead (inputs and job shapes before the current hour)', same, f'{len(b1)} bundles')

    seg = fb.segment_work(geo, t)
    total = sum(v['work'] for v in b1.values())
    check('forecast work = copy factor x (1 - rigid) x window bounds', np.isclose(total, fb.factor * seg.sum(), rtol=1e-6),
          f'{total:.3e} vs {fb.factor * seg.sum():.3e} W x steps')
    rel = sorted({int(v['release'][0]) for v in b1.values()})
    check('releases are future steps, one per hour', rel[0] >= 1 and len(rel) <= max(WINDOWS), f'{rel}')

    fo = ForecastBundles('oracle')
    fo.reset(geo)
    bo = fo.bundles(geo, t, 3)
    n_jobs = sum(len(v['dur']) for v in bo.values())
    step = (geo.utc0 + t) % 4                       # the 12 hours are whole hours: up to the end of hour 11
    lo, hi = np.searchsorted(geo.arrival, [t + 1, t - step + 4 * 12])
    check('oracle bundles: only future, non-rigid jobs', n_jobs == int((~geo.rigid[lo:hi]).sum()) and n_jobs > 0,
          f'{n_jobs} jobs')

    try:
        bad = next(o for o in range(200, 2000) if fb._on_training_days(o))
        fb._raw(bad)
        check('leakage guard raises on training days', False)
    except ValueError:
        check('leakage guard raises on training days', True)

    print('Joint LP: forecast bundles route nothing')
    from geo_index import run_index_episode
    from geo_mpc import JointMPCPolicy
    kw = dict(window_h=24, levels=4, admission='latest', sigma24=0.1, fc_seed=1)
    g1 = make_geo(days=1)
    base = run_index_episode(g1, JointMPCPolicy(**kw), 1)['co2_kg']
    pol = JointMPCPolicy(future_arrivals='q90', **kw)
    pol.future.bundles = lambda geo, t, nb: {}
    empty = run_index_episode(g1, pol, 1)['co2_kg']
    check('empty forecast reproduces mpc', np.isclose(base, empty), f'{base:.1f} vs {empty:.1f} kg')

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
