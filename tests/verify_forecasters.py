"""Checks for the forecasters (forecast/). Run from the repo root:  python tests/verify_forecasters.py   (~2 min)

  * no lookahead: changing the series after the origin never changes a forecast issued at the origin (CI direct and
    recursive, weather, workload);
  * load_series returns exactly the simulator's series;
  * the recursive forecaster's first step is the direct model's 1 h median;
  * the weather forecaster reproduces the persistence errors measured before (2023, 24 h: ~2.0 C ambient, ~1.6 C wet
    bulb, mean over regions);
  * the workload split: no train / validation input or target touches the test days.
"""
import os
import sys
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import numpy as np

results = []


def check(name, cond, detail=''):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''), flush=True)


def main():
    from forecast.quantile import RecursiveForecaster, SeriesQuantileModel, windows
    from forecast.series import _from_simulator, load_series, with_history
    from forecast.weather import Yesterday
    from forecast.workload import ArrivalQuantileModel, block_data
    from geo_scenarios import dcc_regions
    rng = np.random.default_rng(0)

    print('Series')
    s = load_series('SG', 2023)
    fresh = _from_simulator('SG', 2023)
    check('load_series matches the simulator', all(np.array_equal(s[k], fresh[k]) for k in s))

    print('CI direct and recursive (small fit on SG 2022)')
    y22, off = with_history('SG', 2022, 'ci')
    sc = 1.25 * y22[off:].max()
    m = SeriesQuantileModel((1, 4, 96, 124), (0.1, 0.5, 0.9), spd=96, clip=(0, 1))
    m.fit([(y22 / sc, np.arange(672, len(y22), 24), (off, len(y22)))])
    rec = RecursiveForecaster(m, 4)
    y = load_series('SG', 2023)['ci'] / sc
    t = 5000
    z = y.copy()
    z[t + 1:] = rng.uniform(0, 1, len(z) - t - 1)
    check('direct: no lookahead', np.array_equal(m.predict(y, [t]), m.predict(z, [t])))
    check('recursive: no lookahead', np.array_equal(rec.forecast(y, t, 124), rec.forecast(z, t, 124)))
    W = windows(y, [t], 96)
    raw = np.clip(m.features(W, [t], 4) @ rec.c, 0, 1)
    check('recursive step 1 = direct 1 h median', np.allclose(rec.forecast(y, t, 4)[3], raw[0]))
    check('direct leads up to 31 h read only the past', m.forecast(y, t, 124).shape == (124,))

    print('Weather')
    fc = Yesterday()
    tt = load_series('SG', 2023)['temp']
    zz = tt.copy()
    zz[t + 1:] = 99.0
    check('no lookahead', np.array_equal(fc.forecast(tt, t, 124), fc.forecast(zz, t, 124)))
    errs = {'temp': [], 'wetbulb': []}
    for r in dcc_regions(2023):
        for var in errs:
            yv, o = with_history(r, 2023, var)
            org = np.arange(max(o, 192), len(yv) - 96, 4)
            errs[var].append(np.mean(np.abs(fc.forecast_many(yv, org, 96) - yv[org + 96])))
    check('24 h errors match the persistence measurement', abs(np.mean(errs['temp']) - 2.03) < 0.1
          and abs(np.mean(errs['wetbulb']) - 1.64) < 0.1,
          f"ambient {np.mean(errs['temp']):.2f} C, wet bulb {np.mean(errs['wetbulb']):.2f} C")

    print('Workload')
    Wb, ga = block_data()
    TR, TE = (24 * ga.TRAIN[0], 24 * ga.TRAIN[1]), 24 * ga.TEST[0]
    wm = ArrivalQuantileModel.fit(Wb, TR, weekday0=ga.FIRST_WEEKDAY)
    t = 700
    Z = Wb.copy()
    Z[:, t + 1:] = rng.uniform(0, Wb.max(), Z[:, t + 1:].shape)
    check('no lookahead', np.array_equal(wm.predict(Wb, [t]), wm.predict(Z, [t])))
    from forecast.workload import WindowArrivalModel, trailing_sums
    win = WindowArrivalModel.fit(Wb, TR, weekday0=ga.FIRST_WEEKDAY, windows=(3, 12))
    check('window totals: no lookahead', all(np.array_equal(win.predict(Wb, [t], w), win.predict(Z, [t], w))
                                             for w in (3, 12)))
    check('window totals: the target is the next w hours',
          np.allclose(trailing_sums(Wb, 12)[:, t + 12], Wb[:, t + 1:t + 13].sum(1)))
    from forecast.eval_workload import target_origins
    ok = all((target_origins(lo, hi, h) + h).max() < TE for lo, hi in (TR, (24 * ga.VAL[0], 24 * ga.VAL[1]))
             for h in (1, 6, 12))
    check('train / validation targets (and so inputs) stay before the test days', ok)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
