"""Do weather forecasts improve the direct CI forecaster? Fit on 2022, report on 2023, per region.

Three versions of the direct median model (forecast/quantile.py), identical except for extra features at the target
time:
    none            the CI history only (as in forecast/eval_ci.py)
    gfs_temp        + the archived GFS day-ahead temperature forecast (Open-Meteo Previous Runs API), from the run
                    issued at least ceil(h / 1 day) days before the target, so always before the origin. Deployable:
                    the only day-ahead forecast archived for 2022-2023 in every region.
    weather_bound   + wind at 100 m, solar radiation, temperature and cloud cover at the target, from the latest
                    (short-lead, near-observed) runs. NOT deployable: it is as if the target's weather were known a
                    day ahead, an upper bound on what weather forecasts could add (wind and solar day-ahead forecasts
                    are only archived from 2024).
Features are standardized with their 2022 mean and std per region.

    python -m forecast.eval_ci_weather_features --out_dir <dir> [--workers 8]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecast.eval_ci import ANCHORS, EVAL, origins_of  # noqa: E402
from forecast.openmeteo import VARS, gfs_temperature_forecast, short_lead  # noqa: E402
from forecast.quantile import SeriesQuantileModel, history_steps, windows  # noqa: E402
from forecast.series import with_history  # noqa: E402

P = history_steps(96)
VERSIONS = ('none', 'gfs_temp', 'weather_bound')


def exog_builder(version, region, year, off, stats):
    """A function (target indices in the history-prefixed series, lead h) -> features, and its width."""
    if version == 'none':
        return None, 0
    if version == 'gfs_temp':
        F = gfs_temperature_forecast(region, year)                     # (2 runs back, 35040)
        mu, sd = stats['gfs']

        def f(idx, h):
            n = int(np.ceil(h / 96))                                    # run issued >= n days before the target
            return ((F[n - 1, idx - off] - mu) / sd)[:, None]
        return f, 1
    S = short_lead(region, year)
    M = np.stack([(S[v] - stats[v][0]) / stats[v][1] for v in VARS], axis=1)   # (35040, 4)

    def g(idx, h):
        return M[idx - off]
    return g, len(VARS)


def run_region(region):
    t0 = time.time()
    y22, off22 = with_history(region, 2022, 'ci')
    y23, off23 = with_history(region, 2023, 'ci')
    s = 1.25 * float(y22[off22:].max())
    n22, n23 = y22 / s, y23 / s
    g22 = gfs_temperature_forecast(region, 2022)[0]
    sl22 = short_lead(region, 2022)
    stats = {'gfs': (float(g22.mean()), float(g22.std()) or 1.0)}
    stats.update({v: (float(sl22[v].mean()), float(sl22[v].std()) or 1.0) for v in VARS})
    t23 = origins_of(n23, off23)
    W23 = windows(n23, t23, 96)
    mean_ci = float(y23[off23:].mean())
    out = {}
    for ver in VERSIONS:
        ex22, k = exog_builder(ver, region, 2022, off22, stats)
        ex23, _ = exog_builder(ver, region, 2023, off23, stats)
        m = SeriesQuantileModel(ANCHORS, (0.5,), spd=96, clip=(0.0, 1.0), n_exog=k)
        m.fit([(n22, np.arange(P, len(n22), 4), (off22, len(n22)), ex22)])
        D = m.predict_windows(W23, t23, ex23)[:, :, 0]
        out[ver] = {name: 100 * float(np.mean(np.abs(D[:, ANCHORS.index(h)] * s - y23[t23 + h]))) / mean_ci
                    for name, h in EVAL.items()}
    print(f'  {region}: {time.time() - t0:.0f}s; 24 h err none {out["none"]["24h"]:.1f}%, gfs_temp '
          f'{out["gfs_temp"]["24h"]:.1f}%, weather_bound {out["weather_bound"]["24h"]:.1f}%', flush=True)
    return region, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--regions', default=None)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    from geo_scenarios import dcc_regions
    regions = args.regions.split(',') if args.regions else dcc_regions(2023)
    if args.workers > 1:
        with Pool(args.workers) as pool:
            res = dict(pool.map(run_region, regions))
    else:
        res = dict(map(run_region, regions))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'ci_weather_features.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f'\nDirect CI median error on 2023 (% of mean CI), mean over {len(res)} regions [min - max]')
    print(f'{"lead":>5} | ' + ' | '.join(f'{v:>22}' for v in VERSIONS))
    for k in EVAL:
        cells = []
        for v in VERSIONS:
            e = np.array([res[r][v][k] for r in res])
            cells.append(f'{e.mean():6.2f} [{e.min():4.1f} - {e.max():5.1f}]')
        print(f'{k:>5} | ' + ' | '.join(f'{c:>22}' for c in cells))
    print('\n24 h, by region (none / gfs_temp / weather_bound): ' + ', '.join(
        f'{r} {res[r]["none"]["24h"]:.1f}/{res[r]["gfs_temp"]["24h"]:.1f}/{res[r]["weather_bound"]["24h"]:.1f}'
        for r in res))
    print(f'Saved {args.out_dir}/ci_weather_features.json')


if __name__ == '__main__':
    main()
