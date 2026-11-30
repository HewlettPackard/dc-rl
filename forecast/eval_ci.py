"""Fit and compare the two CI forecasters, per region: (A) direct (one quantile model per lead) and (B) recursive (the
direct model's 1 h median applied repeatedly). Fit on 2022, choose on 2021, report on 2023.

Per region:
  * CI is normalized by 1.25 x its 2022 maximum (the models clip to [0, 1]).
  * (A) SeriesQuantileModel, leads ANCHORS (15-min steps, up to 31 h), quantiles 0.1 / 0.5 / 0.9, origins every hour.
  * (B) RecursiveForecaster over (A)'s lead-4 (1 h) median; its 0.1 / 0.9 bounds are the median + the 0.1 / 0.9
    quantiles of its 2021 residuals at each lead.
  * Conformal margin (each of the 0.1 and 0.9 bounds, each lead): step gamma chosen on 2021 per method, then run on
    2023 from the start of the year.
Reported on 2023, forecasts issued every hour, per lead (1, 4, 12, 24, 31 h):
    err %      mean |median - truth| / the region's mean CI
    pinball    for q = 0.1 and 0.9 (g/kWh)
    coverage   of [q0.1, q0.9] (target 0.8) and its mean width (g/kWh), without and with the conformal margin

    python -m forecast.eval_ci --out_dir <dir> [--regions DE-LU,SG] [--workers 8]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecast.quantile import RecursiveForecaster, SeriesQuantileModel, conformal_bounds, history_steps, \
    pinball, windows  # noqa: E402
from forecast.series import with_history  # noqa: E402

ANCHORS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 124)
QUANTILES = (0.1, 0.5, 0.9)
EVAL = {'1h': 4, '4h': 16, '12h': 48, '24h': 96, '31h': 124}
GAMMAS = (0.01, 0.05, 0.1)
STEP = 4                  # the recursive model's step: 1 h
P = history_steps(96)


def origins_of(y, off, max_lead=max(ANCHORS)):
    return np.arange(max(off, P), len(y) - max_lead, 4)


def predict_both(model, rec, y, t):
    """Direct (n, anchors, Q) and recursive median (n, 124), normalized units."""
    W = windows(y, t, 96)
    return model.predict_windows(W, t), rec.forecast_windows(W, t, max(ANCHORS))


def interval_coverage(lo, hi, truth):
    return float(np.mean((truth >= lo) & (truth <= hi))), float(np.mean(hi - lo))


def choose_gamma(lo_raw, hi_raw, truth, t, scales):
    """gamma whose conformal interval coverage (mean over the EVAL leads) is closest to 0.8 on the given year."""
    best = None
    for g in GAMMAS:
        covs = []
        for k, h in enumerate(EVAL.values()):
            lo = conformal_bounds(lo_raw[k], truth[k], t, h, 0.1, scales[k], g)
            hi = conformal_bounds(hi_raw[k], truth[k], t, h, 0.9, scales[k], g)
            covs.append(interval_coverage(lo, hi, truth[k])[0])
        err = float(np.mean(np.abs(np.array(covs) - 0.8)))
        if best is None or err < best[1]:
            best = (g, err)
    return best[0]


def run_region(args):
    region, model_dir = args
    t0 = time.time()
    y22, off22 = with_history(region, 2022, 'ci')
    y21, off21 = with_history(region, 2021, 'ci')
    y23, off23 = with_history(region, 2023, 'ci')
    s = 1.25 * float(y22[off22:].max())
    n22, n21, n23 = y22 / s, y21 / s, y23 / s
    model = SeriesQuantileModel(ANCHORS, QUANTILES, spd=96, clip=(0.0, 1.0))
    model.fit([(n22, np.arange(P, len(n22), 4), (off22, len(n22)))])
    rec = RecursiveForecaster(model, STEP)
    ai = [ANCHORS.index(h) for h in EVAL.values()]
    qi = {q: model.quantile_index(q) for q in QUANTILES}

    # --- 2021: recursive residual quantiles, conformal steps
    t21 = origins_of(n21, off21)
    D21, R21 = predict_both(model, rec, n21, t21)
    truth21 = [n21[t21 + h] for h in EVAL.values()]
    res_q, rec_mae = {}, {}
    for h in ANCHORS:
        r = n21[t21 + h] - R21[:, h - 1]
        res_q[h] = (float(np.quantile(r, 0.1)), float(np.quantile(r, 0.9)))
        rec_mae[h] = max(float(np.mean(np.abs(r))), 1e-6)
    d_lo = [D21[:, i, qi[0.1]] for i in ai]
    d_hi = [D21[:, i, qi[0.9]] for i in ai]
    r_lo = [R21[:, h - 1] + res_q[h][0] for h in EVAL.values()]
    r_hi = [R21[:, h - 1] + res_q[h][1] for h in EVAL.values()]
    g_direct = choose_gamma(d_lo, d_hi, truth21, t21, [model.scale[i] for i in ai])
    g_rec = choose_gamma(r_lo, r_hi, truth21, t21, [rec_mae[h] for h in EVAL.values()])

    # --- 2023: report
    t23 = origins_of(n23, off23)
    D, R = predict_both(model, rec, n23, t23)
    mean_ci = float(y23[off23:].mean())
    out = {'norm': s, 'mean_ci_2023': mean_ci, 'gamma': {'direct': g_direct, 'recursive': g_rec}, 'leads': {}}
    for (name, h), i in zip(EVAL.items(), ai):
        truth = y23[t23 + h]
        meth = {
            'direct': (D[:, i, qi[0.5]], D[:, i, qi[0.1]], D[:, i, qi[0.9]], model.scale[i], g_direct),
            'recursive': (R[:, h - 1], R[:, h - 1] + res_q[h][0], R[:, h - 1] + res_q[h][1], rec_mae[h], g_rec),
        }
        out['leads'][name] = {}
        for m, (med, lo, hi, sc, g) in meth.items():
            lo_c = conformal_bounds(lo, truth / s, t23, h, 0.1, sc, g)
            hi_c = conformal_bounds(hi, truth / s, t23, h, 0.9, sc, g)
            cov, width = interval_coverage(lo * s, hi * s, truth)
            cov_c, width_c = interval_coverage(lo_c * s, hi_c * s, truth)
            out['leads'][name][m] = {
                'err_pct': 100 * float(np.mean(np.abs(med * s - truth))) / mean_ci,
                'pinball_q10': pinball(truth, lo * s, 0.1), 'pinball_q90': pinball(truth, hi * s, 0.9),
                'coverage': cov, 'width': width, 'coverage_conformal': cov_c, 'width_conformal': width_c}
    # step 1 of the recursion is the direct 1 h median model (same weights, same window), before the direct model's
    # sorting of its quantiles (which only changes samples where the fitted quantiles cross)
    W23 = windows(n23, t23, 96)
    raw_med = np.clip(model.features(W23, t23, STEP) @ rec.c, 0.0, 1.0)
    out['check_recursive_step1_equals_direct'] = bool(np.allclose(R[:, STEP - 1], raw_med))
    out['direct_step1_crossing_frac'] = float(np.mean(~np.isclose(raw_med, D[:, ANCHORS.index(STEP), qi[0.5]])))
    if model_dir:
        model.save(os.path.join(model_dir, f'{region}_direct.npz'), norm=np.array(s), gamma=np.array(g_direct))
        np.savez(os.path.join(model_dir, f'{region}_recursive.npz'), step=np.array(STEP), norm=np.array(s),
                 gamma=np.array(g_rec), leads=np.array(ANCHORS),
                 resid_q=np.array([res_q[h] for h in ANCHORS]), mae=np.array([rec_mae[h] for h in ANCHORS]),
                 direct=np.array(f'{region}_direct.npz'))
    out['seconds'] = time.time() - t0
    print(f'  {region}: done in {out["seconds"]:.0f}s; 24 h err direct {out["leads"]["24h"]["direct"]["err_pct"]:.1f}%'
          f' recursive {out["leads"]["24h"]["recursive"]["err_pct"]:.1f}%', flush=True)
    return region, out


def plot(rep, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    regions = list(rep['regions'])
    cols = 5
    fig, axes = plt.subplots(int(np.ceil(len(regions) / cols)), cols, figsize=(3.2 * cols, 2.4 * np.ceil(len(regions) / cols)),
                             sharex=True)
    x = [h / 4 for h in EVAL.values()]
    for ax, r in zip(axes.flat, regions):
        for m, c in (('direct', 'C0'), ('recursive', 'C1')):
            ax.plot(x, [rep['regions'][r]['leads'][k][m]['err_pct'] for k in EVAL], 'o-', color=c, label=m, ms=3)
        ax.set_title(r, fontsize=9)
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(regions):]:
        ax.axis('off')
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel('lead (h)')
    fig.supylabel('mean |error| / mean CI (%)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--regions', default=None)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--model_dir', default='trained_models/forecast/ci')
    args = p.parse_args()
    from geo_scenarios import dcc_regions
    regions = args.regions.split(',') if args.regions else [r for r in dcc_regions(2023)
                                                            if r in dcc_regions(2022) and r in dcc_regions(2021)]
    os.makedirs(args.model_dir, exist_ok=True)
    jobs = [(r, args.model_dir) for r in regions]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            results = pool.map(run_region, jobs)
    else:
        results = [run_region(j) for j in jobs]
    rep = {'eval_leads_h': {k: h / 4 for k, h in EVAL.items()}, 'regions': dict(results)}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'ci_report.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    plot(rep, os.path.join(args.out_dir, 'ci_error_by_lead.png'))
    R = rep['regions']
    print(f'\nCI forecasts on 2023, mean over {len(R)} regions [min - max]')
    for m in ('direct', 'recursive'):
        print(f'\n  {m}')
        print(f'  {"lead":>5} | {"err % of mean CI":>20} | {"coverage [q0.1, q0.9] raw / conformal":>38} | width raw / conf (g/kWh)')
        for k in EVAL:
            e = np.array([R[r]['leads'][k][m]['err_pct'] for r in R])
            c = np.mean([R[r]['leads'][k][m]['coverage'] for r in R])
            cc = np.mean([R[r]['leads'][k][m]['coverage_conformal'] for r in R])
            w = np.mean([R[r]['leads'][k][m]['width'] for r in R])
            wc = np.mean([R[r]['leads'][k][m]['width_conformal'] for r in R])
            print(f'  {k:>5} | {e.mean():6.1f} [{e.min():4.1f} - {e.max():5.1f}] | {c:17.3f} / {cc:6.3f}{"":>11} | '
                  f'{w:6.0f} / {wc:6.0f}')
    print('\n  24 h error by region (direct / recursive): ' + ', '.join(
        f'{r} {R[r]["leads"]["24h"]["direct"]["err_pct"]:.0f}/{R[r]["leads"]["24h"]["recursive"]["err_pct"]:.0f}'
        for r in R))
    print(f'  recursive step 1 == direct 1 h median in every region: '
          f'{all(R[r]["check_recursive_step1_equals_direct"] for r in R)}')
    print(f'\nSaved {args.out_dir}/ci_report.json, ci_error_by_lead.png; models in {args.model_dir}/')


if __name__ == '__main__':
    main()
