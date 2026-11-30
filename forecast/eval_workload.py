"""Fit and evaluate the fleet-level workload forecaster (forecast/workload.py).

Train targets in block days 7-23, choose the conformal step on days 24-27, report on days 28-41 (geo_arrivals' split).
Reported per lead (1-12 h): the median's error (geo_arrivals.errors: mean |error| / mean actual, total work and per
class), the pinball losses, and the coverage of the 0.9 bound (fraction of hours whose actual work is below it), without
and with the conformal margin.

    python -m forecast.eval_workload --out_dir <dir> [--model_dir trained_models/forecast/workload]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecast.quantile import conformal_bounds, pinball  # noqa: E402
from forecast.workload import HOURS, ArrivalQuantileModel, block_data  # noqa: E402

GAMMAS = (0.01, 0.05, 0.1)


def target_origins(lo, hi, h, first=7 * 24):
    t = np.arange(lo - h, hi - h)
    return t[t >= first]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--model_dir', default='trained_models/forecast/workload')
    args = p.parse_args()
    W, ga = block_data()
    TR = (24 * ga.TRAIN[0], 24 * ga.TRAIN[1])
    VA = (24 * ga.VAL[0], 24 * ga.VAL[1])
    TE = (24 * ga.TEST[0], 24 * ga.TEST[1])
    model = ArrivalQuantileModel.fit(W, TR, weekday0=ga.FIRST_WEEKDAY, verbose=True)
    L = model.log_series(W)
    rep = {'hours': {'train': TR, 'val': VA, 'test': TE}, 'scale': model.scale, 'leads': {}}
    print(f'\n{"lead":>5} | {"median error":>22} | {"pinball q0.5 / q0.9 (log)":>26} | coverage of q0.9 (target 0.90)')
    print(f'{"":>5} | {"total":>8} {"per class":>13} | {"":>26} | {"raw":>6} {"conformal":>10}  (per class, conformal)')
    for i, h in enumerate(HOURS):
        # leakage guard: no train / validation input or target touches the test days
        for lo, hi in (TR, VA):
            t = target_origins(lo, hi, h)
            assert t.min() - 7 * 24 >= 0 and (t + h).max() < TE[0], 'train / validation touches the test days'
        # conformal step per lead, chosen on validation (tracker run from the start of validation)
        tv = target_origins(VA[0], VA[1], h)
        Pv = model.predict(W, tv)[:, :, i, :]                      # (n, 3, Q)
        best = None
        for g in GAMMAS:
            cov = np.mean([np.mean(L[c, tv + h] <= conformal_bounds(Pv[:, c, 1], L[c, tv + h], tv, h, 0.9,
                                                                    model.models[c].scale[i], g)) for c in range(3)])
            if best is None or abs(cov - 0.9) < abs(best[1] - 0.9):
                best = (g, cov)
        gamma = best[0]
        # test: the tracker runs from the start of validation through the test days (no cold start)
        tvt = np.r_[tv, target_origins(TE[0], TE[1], h)]
        tvt = np.unique(tvt)
        P = model.predict(W, tvt)[:, :, i, :]
        te = (tvt + h >= TE[0]) & (tvt + h < TE[1])
        T = W[:, tvt[te] + h].T                                      # (n, 3) work
        med = model.to_work(P[te, :, 0])
        err_total, err_class = ga.errors(med, T)
        cov_raw, cov_cf = [], []
        for c in range(3):
            yv = L[c, tvt + h]
            cf = conformal_bounds(P[:, c, 1], yv, tvt, h, 0.9, model.models[c].scale[i], gamma)
            cov_raw.append(float(np.mean(yv[te] <= P[te, c, 1])))
            cov_cf.append(float(np.mean(yv[te] <= cf[te])))
        pin50 = float(np.mean([pinball(L[c, tvt[te] + h], P[te, c, 0], 0.5) for c in range(3)]))
        pin90 = float(np.mean([pinball(L[c, tvt[te] + h], P[te, c, 1], 0.9) for c in range(3)]))
        rep['leads'][h] = {'median_error_total': err_total, 'median_error_per_class': err_class,
                           'pinball_q50_log': pin50, 'pinball_q90_log': pin90, 'coverage_q90_raw': cov_raw,
                           'coverage_q90_conformal': cov_cf, 'gamma': gamma, 'n_test_hours': int(te.sum())}
        print(f'{h:4d}h | {err_total:8.3f} {err_class:13.3f} | {pin50:12.4f} / {pin90:11.4f} | '
              f'{np.mean(cov_raw):6.3f} {np.mean(cov_cf):10.3f}  ({", ".join(f"{v:.2f}" for v in cov_cf)}; '
              f'gamma {gamma})', flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'workload_report.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    model.save(args.model_dir)
    print(f'\nSaved {args.out_dir}/workload_report.json and the model in {args.model_dir}/')


if __name__ == '__main__':
    main()
