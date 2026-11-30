"""Fit and evaluate the window-total workload forecaster (forecast/workload.py: WindowArrivalModel): the total work
arriving over the next 1, 3, 6 and 12 hours, per slack class.

Same split as forecast/eval_workload.py (train targets in block days 7-23, conformal step chosen on 24-27, report on
28-41); a window counts in a split only if all its hours do. Reported per window, on the test days:
    median error    mean |median - actual| / mean actual window total, all classes summed (as geo_arrivals.errors)
                    and per class; next to it, the same for the hourly model (eval_workload.py) summed over the window
    coverage        of the 0.9 bound per class (target 0.90), without and with the conformal margin

    python -m forecast.eval_workload_windows --out_dir <dir> [--model_dir trained_models/forecast/workload_windows]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecast.quantile import conformal_bounds  # noqa: E402
from forecast.workload import HOURS, WINDOWS, ArrivalQuantileModel, WindowArrivalModel, block_data, \
    trailing_sums  # noqa: E402

GAMMAS = (0.01, 0.05, 0.1, 0.2)


def window_origins(lo, hi, w, first=7 * 24):
    """Origins t whose window t + 1 .. t + w lies in [lo, hi)."""
    t = np.arange(lo - 1, hi - w)
    return t[t >= first]


def hourly_sum(model, W, t, w):
    """The hourly model's medians summed over the next w hours (leads between its anchors interpolated)."""
    P = model.to_work(model.predict(W, t)[:, :, :, 0])            # (n, 3, len(HOURS))
    hs = np.arange(1, w + 1)
    return np.stack([np.stack([np.interp(hs, HOURS, P[k, c]).sum() for c in range(3)]) for k in range(len(t))])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--model_dir', default='trained_models/forecast/workload_windows')
    p.add_argument('--hourly_model', default='trained_models/forecast/workload')
    p.add_argument('--quantiles', default='0.5,0.9', help='fitted quantiles (must include 0.5 and 0.9)')
    args = p.parse_args()
    W, ga = block_data()
    TR = (24 * ga.TRAIN[0], 24 * ga.TRAIN[1])
    VA = (24 * ga.VAL[0], 24 * ga.VAL[1])
    TE = (24 * ga.TEST[0], 24 * ga.TEST[1])
    qs = tuple(float(q) for q in args.quantiles.split(','))
    model = WindowArrivalModel.fit(W, TR, weekday0=ga.FIRST_WEEKDAY, quantiles=qs)
    q5, q9 = qs.index(0.5), qs.index(0.9)
    hourly = ArrivalQuantileModel.load(args.hourly_model)
    rep = {'windows': {}}
    print(f'{"window":>7} | {"median error, total":>20} | {"per class":>10} | {"hourly model summed":>20} | '
          f'coverage of q0.9 raw / conformal (per class)')
    for w in WINDOWS:
        for lo, hi in (TR, VA):        # leakage guard: train / validation windows end before the test days
            assert (window_origins(lo, hi, w) + w).max() < TE[0]
        Z = model.series(W, w)
        S = trailing_sums(W, w)
        tv = window_origins(VA[0], VA[1], w)
        tt = window_origins(TE[0], TE[1], w)
        tvt = np.unique(np.r_[tv, tt])
        P = model.predict(W, tvt, w)                                  # (n, 3, Q) log
        te = np.isin(tvt, tt)
        va = np.isin(tvt, tv)
        # conformal step chosen on validation, then the tracker runs from the start of validation through the test
        best = None
        for g in GAMMAS:
            cov = np.mean([np.mean((Z[c, tvt + w] <= conformal_bounds(P[:, c, q9], Z[c, tvt + w], tvt, w, 0.9,
                                                                      model.models[(c, w)].scale[0], g))[va])
                           for c in range(3)])
            if best is None or abs(cov - 0.9) < abs(best[1] - 0.9):
                best = (g, cov)
        gamma = best[0]
        T = S[:, tvt[te] + w].T                                        # (n, 3) actual window totals
        med = model.to_work(P[te, :, q5], w)
        err_total, err_class = ga.errors(med, T)
        hs_total, hs_class = ga.errors(hourly_sum(hourly, W, tvt[te], w), T)
        cov_raw, cov_cf = [], []
        for c in range(3):
            z = Z[c, tvt + w]
            cf = conformal_bounds(P[:, c, q9], z, tvt, w, 0.9, model.models[(c, w)].scale[0], gamma)
            cov_raw.append(float(np.mean(z[te] <= P[te, c, q9])))
            cov_cf.append(float(np.mean(z[te] <= cf[te])))
        rep['windows'][w] = {'median_error_total': err_total, 'median_error_per_class': err_class,
                             'hourly_model_summed_error_total': hs_total,
                             'hourly_model_summed_error_per_class': hs_class,
                             'coverage_q90_raw': cov_raw, 'coverage_q90_conformal': cov_cf, 'gamma': gamma,
                             'n_test_windows': int(te.sum())}
        print(f'{w:5d} h | {err_total:20.3f} | {err_class:10.3f} | {hs_total:9.3f} / {hs_class:8.3f} | '
              f'{np.mean(cov_raw):.3f} / {np.mean(cov_cf):.3f} ({", ".join(f"{v:.2f}" for v in cov_cf)}; gamma {gamma})',
              flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'workload_windows_report.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    model.save(args.model_dir)
    print(f'\nSaved {args.out_dir}/workload_windows_report.json and the models in {args.model_dir}/')


if __name__ == '__main__':
    main()
