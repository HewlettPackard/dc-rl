"""Figures for the poster and the website: forecast-only planners across fleet sizes.

Reads every case_*.json (geo_scaling.py) and trace_*.npz under --runs (recursively; methods of the same
(scenario, seed) found in several folders are merged), the small-instance MILP comparison, and writes to --out:
    scaling.png/.pdf/.html     decision time per 15-min step vs number of sites (log-log), one line per planner,
                               the 15-min budget, X where a planner does not fit (out of memory / time limit)
    results_table.md/.csv      per size and planner: CO2, CO2 saved vs origin, late jobs, decision time, timeouts
    co2_vs_late.png/.pdf       CO2 saved vs late jobs, one panel per size (mean +- spread over seeds)
    milp_gap.png/.pdf          small instance (5 x 20 kW): CO2 above the MILP schedule, late jobs on top
    day_in_life.png/.pdf       one episode (default n20, dual, seed 1): CI per region, work routed to each region per
                               hour, load per region, battery state of charge per region
    map.html (+ map.png)       regions coloured by mean CI and sized by work received, arrows for net work shifted

    python scripts/plot_scaling_results.py --runs <root> --out <dir>
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(os.environ.get('SCRATCH', REPO), 'sustaindc-rl_results')
PLANNERS = {   # name in the results: (label, colour, marker)
    'mpc_fc_step_med': ('MPC, bundled', '#1f77b4', 'o'),
    'mpc_fc_step_med_nobundle': ('MPC, unbundled', '#d62728', 's'),
    'mpc_fc_class_med': ('MPC, option 1', '#ff7f0e', '^'),
    'dual_fc_class_med': ('Dual, option 1 (parallel)', '#2ca02c', 'D'),
    'mpc_region_fc_class_med': ('Regional MPC, option 1', '#8c564b', 'P'),
}
REFS = {'origin': ('origin (no shifting)', '#7f7f7f', 'x'), 'merit': ('merit heuristic', '#9467bd', 'v'),
        'milp_replay': ('MILP (perfect foresight)', '#000000', '*')}
# where a planner does not fit (from the one-step timings, scripts/one_step_timing.py)
DOES_NOT_FIT = {
    ('mpc_fc_step_med_nobundle', 20): 'out of memory (9 GB); joint LP > 30 min with 64 GB',
    ('mpc_fc_step_med_nobundle', 100): 'not run: fails from 20 sites',
    ('mpc_fc_step_med_nobundle', 500): 'not run: fails from 20 sites',
    ('mpc_fc_step_med', 500): 'joint LP hit the 15-min limit (905 s)',
    ('mpc_fc_class_med', 500): 'joint LP hit the 15-min limit (901 s)',
}
BUDGET_S = 900.0


def n_of(scenario):
    m = re.fullmatch(r'n(\d+).*', scenario)
    return int(m.group(1)) if m else None


def load_runs(root):
    """{(N, seed): {method: metrics}}, merged over every case file under root."""
    runs = defaultdict(dict)
    for f in glob.glob(os.path.join(root, '**', 'case_*.json'), recursive=True):
        c = json.load(open(f))
        a = c['args']
        n = n_of(a['scenario'])
        if n is None:
            continue
        runs[(n, int(a['seed']))].update(c['methods'])
    return runs


def summarize(runs):
    """{(N, method): dict of mean / spread over seeds}."""
    by = defaultdict(list)
    for (n, seed), ms in runs.items():
        for meth, m in ms.items():
            by[(n, meth)].append((seed, m, ms.get('origin')))
    out = {}
    for (n, meth), rows in by.items():
        co2 = np.array([m['co2_kg'] for _, m, _ in rows])
        late = np.array([100 * m['sla_violation_rate'] for _, m, _ in rows])
        saved = np.array([100 * (1 - m['co2_kg'] / o['co2_kg']) for _, m, o in rows if o is not None])
        dec = np.concatenate([np.asarray(m.get('timing', {}).get('decision_seconds', [m.get('decision_s_mean', np.nan)]))
                              for _, m, _ in rows])
        dual_par = [np.asarray(m['timing']['dw_site_s']) + np.asarray(m['timing']['dw_master_s'])
                    for _, m, _ in rows if 'dw_site_s' in m.get('timing', {})]
        out[(n, meth)] = {
            'seeds': len(rows), 'co2_mean': co2.mean(), 'co2_sd': co2.std(),
            'saved_mean': saved.mean() if len(saved) else np.nan, 'saved_sd': saved.std() if len(saved) else np.nan,
            'late_mean': late.mean(), 'late_sd': late.std(),
            'late_jobs_mean': float(np.mean([m['sla_violations'] for _, m, _ in rows])),
            'dec_mean': np.nanmean(dec), 'dec_min': np.nanmin(dec), 'dec_max': np.nanmax(dec),
            'dual_par_mean': float(np.mean(np.concatenate(dual_par))) if dual_par else np.nan,
            'timeouts': int(sum(m.get('timeouts', 0) or 0 for _, m, _ in rows)),
        }
    return out


def savefig(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=200, bbox_inches='tight')


# ---------------------------------------------------------------------------------------------------------------------
def fig_scaling(S, out, plt):
    Ns = sorted({n for n, _ in S})
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for meth, (lab, col, mk) in PLANNERS.items():
        pts = [(n, S[(n, meth)]) for n in Ns if (n, meth) in S]
        if pts:
            x = [n for n, _ in pts]
            ax.plot(x, [s['dec_mean'] for _, s in pts], marker=mk, color=col, label=lab, lw=2)
            ax.fill_between(x, [s['dec_min'] for _, s in pts], [s['dec_max'] for _, s in pts], color=col, alpha=0.12)
        if meth.startswith('dual'):
            par = [(n, S[(n, meth)]['dual_par_mean']) for n in Ns if (n, meth) in S]
            if par:
                ax.plot([n for n, _ in par], [v for _, v in par], ls='--', color=col, lw=1.5,
                        label='Dual: coordination, one core per site (computed)')
        for n in [5, 20, 100, 500]:
            if (meth, n) in DOES_NOT_FIT:
                ax.scatter([n], [BUDGET_S * 2.2], marker='X', s=110, color=col, edgecolor='k', zorder=5)
    ax.axhline(BUDGET_S, color='k', ls=':', lw=1.2)
    ax.text(5, BUDGET_S * 1.12, '15-min decision budget', fontsize=8)
    ax.text(5, BUDGET_S * 2.6, 'X: does not fit (memory / time limit)', fontsize=8)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks([5, 20, 100, 500])
    ax.set_xticklabels(['5', '20', '100', '500'])
    ax.set_xlabel('data centers')
    ax.set_ylabel('time per decision (s), every 15 min')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(0, 0.93))
    savefig(fig, out, 'scaling')
    try:
        import plotly.graph_objects as go
        f = go.Figure()
        for meth, (lab, col, mk) in PLANNERS.items():
            pts = [(n, S[(n, meth)]) for n in Ns if (n, meth) in S]
            if pts:
                f.add_trace(go.Scatter(x=[n for n, _ in pts], y=[s['dec_mean'] for _, s in pts], name=lab,
                                       mode='lines+markers', line=dict(color=col),
                                       error_y=dict(type='data', symmetric=False,
                                                    array=[s['dec_max'] - s['dec_mean'] for _, s in pts],
                                                    arrayminus=[s['dec_mean'] - s['dec_min'] for _, s in pts])))
        f.add_hline(y=BUDGET_S, line_dash='dot', annotation_text='15-min budget')
        f.update_xaxes(type='log', title='data centers')
        f.update_yaxes(type='log', title='time per decision (s)')
        f.write_html(os.path.join(out, 'scaling.html'), include_plotlyjs='cdn')
    except ImportError:
        pass


def table(S, out):
    rows = []
    for (n, meth), s in sorted(S.items()):
        rows.append({'sites': n, 'planner': {**PLANNERS, **REFS}.get(meth, (meth,))[0], 'seeds': s['seeds'],
                     'co2_t': f"{s['co2_mean'] / 1e3:.1f} ± {s['co2_sd'] / 1e3:.1f}",
                     'co2_saved_vs_origin_%': f"{s['saved_mean']:.1f} ± {s['saved_sd']:.1f}",
                     'late_jobs_%': f"{s['late_mean']:.2f} ± {s['late_sd']:.2f}",
                     'decision_s_mean': f"{s['dec_mean']:.2f}", 'decision_s_max': f"{s['dec_max']:.1f}",
                     'mpc_timeouts': s['timeouts']})
    for (meth, n), why in sorted(DOES_NOT_FIT.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rows.append({'sites': n, 'planner': PLANNERS[meth][0], 'seeds': 0, 'co2_t': '—', 'co2_saved_vs_origin_%': '—',
                     'late_jobs_%': '—', 'decision_s_mean': why, 'decision_s_max': '—', 'mpc_timeouts': '—'})
    rows.sort(key=lambda r: (r['sites'], r['planner']))
    if not rows:
        return
    with open(os.path.join(out, 'results_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, 'results_table.md'), 'w') as f:
        f.write('| ' + ' | '.join(rows[0]) + ' |\n|' + '---|' * len(rows[0]) + '\n')
        for r in rows:
            f.write('| ' + ' | '.join(str(v) for v in r.values()) + ' |\n')


def fig_co2_vs_late(S, out, plt):
    Ns = sorted({n for n, _ in S})
    if not Ns:
        return
    fig, axes = plt.subplots(1, len(Ns), figsize=(3.6 * len(Ns), 3.4), squeeze=False)
    for ax, n in zip(axes[0], Ns):
        for meth, (lab, col, mk) in {**PLANNERS, 'origin': REFS['origin']}.items():
            if (n, meth) not in S:
                continue
            s = S[(n, meth)]
            y, ye = (0.0, 0.0) if meth == 'origin' else (s['saved_mean'], s['saved_sd'])
            ax.errorbar(s['late_mean'], y, xerr=s['late_sd'], yerr=ye, fmt=mk, color=col, ms=8, capsize=3,
                        label=lab)
        ax.set_title(f'{n} data centers', fontsize=10)
        ax.set_xlabel('jobs finishing late (%)')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('CO2 saved vs origin (%)')
    axes[0][-1].legend(fontsize=7, loc='lower right')
    fig.suptitle('Better: up and to the left', fontsize=9)
    fig.tight_layout()
    savefig(fig, out, 'co2_vs_late')


def fig_milp_gap(out, plt, tiny_dirs):
    rows = defaultdict(list)                          # method -> [(co2, late, milp co2)]
    for s in (1, 2, 3):
        base = os.path.join(RES, 'geo_milp_vs_lp', 'v1', f'milp_vs_lp_s{s}.json')
        if not os.path.exists(base):
            continue
        res = json.load(open(base))['results']
        merged = dict(res)
        for d in tiny_dirs:
            f = os.path.join(d, f'milp_vs_lp_s{s}.json')
            if os.path.exists(f):
                merged.update({k: v for k, v in json.load(open(f))['results'].items() if k in PLANNERS})
        ref = res['milp_replay']['co2_kg']
        for meth in ['milp_replay', *PLANNERS, 'merit', 'origin']:
            if meth in merged and 'co2_kg' in merged[meth]:
                rows[meth].append((merged[meth]['co2_kg'], merged[meth]['sla_violations'], ref))
    if not rows:
        return
    meths = [m for m in ['milp_replay', *PLANNERS, 'merit', 'origin'] if m in rows]
    gap = [np.mean([100 * (c / r - 1) for c, _, r in rows[m]]) for m in meths]
    gsd = [np.std([100 * (c / r - 1) for c, _, r in rows[m]]) for m in meths]
    late = [np.mean([l for _, l, _ in rows[m]]) for m in meths]
    info = {**PLANNERS, **REFS}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bars = ax.bar(range(len(meths)), gap, yerr=gsd, capsize=3, color=[info[m][1] for m in meths])
    for b, l, m in zip(bars, late, meths):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f'{l:.1f} late', ha='center', fontsize=7)
    ax.set_xticks(range(len(meths)))
    ax.set_xticklabels([info[m][0] for m in meths], rotation=25, ha='right', fontsize=8)
    ax.set_ylabel('CO2 above the MILP schedule (%)')
    ax.set_title(f'Small instance: 5 data centers x 20 kW, 1 day, {len(rows["milp_replay"])} seeds', fontsize=9)
    ax.grid(alpha=0.3, axis='y')
    savefig(fig, out, 'milp_gap')


def find_trace(root, scenario, seed, method):
    hits = glob.glob(os.path.join(root, '**', f'trace_{scenario}_s{seed}_{method}.npz'), recursive=True)
    return np.load(hits[0]) if hits else None


def fig_day(tr, out, plt, title):
    regions = [str(r) for r in tr['regions']]
    sr = tr['site_region']
    R, T = len(regions), tr['ci'].shape[0]
    hours = np.arange(T) / 4
    per_region = lambda a: np.stack([a[:, sr == r].mean(1) for r in range(R)], 1)  # noqa: E731
    ci = per_region(tr['ci'])
    util = per_region(tr['util'])
    soc = per_region(tr['soc'])
    received = tr['routed'].sum(1)                                     # (T, dest region)
    hourly = received[: T // 4 * 4].reshape(T // 4, 4, R).sum(1)        # (hours, R)
    order = np.argsort(ci.mean(0))
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=False, gridspec_kw={'height_ratios': [1.1, 1.3, 1, 1]})
    cmap = plt.get_cmap('viridis', R)
    for k, r in enumerate(order):
        axes[0].plot(hours, ci[:, r], color=cmap(k), lw=1.2, label=regions[r])
        axes[2].plot(hours, 100 * util[:, r], color=cmap(k), lw=1.0)
        axes[3].plot(hours, 100 * soc[:, r] if np.nanmax(soc) <= 1.01 else soc[:, r], color=cmap(k), lw=1.0)
    axes[0].set_ylabel('carbon intensity\n(g/kWh)')
    axes[0].legend(fontsize=6, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.35))
    im = axes[1].imshow((hourly[:, order] / max(hourly.max(), 1e-9)).T, aspect='auto', cmap='magma_r',
                        extent=[0, T / 4, R - 0.5, -0.5])
    axes[1].set_yticks(range(R))
    axes[1].set_yticklabels([regions[r] for r in order], fontsize=6)
    axes[1].set_ylabel('work routed to\n(cleanest at top)')
    fig.colorbar(im, ax=axes[1], fraction=0.02, pad=0.01, label='relative')
    axes[2].set_ylabel('mean load\n(% of capacity)')
    axes[3].set_ylabel('battery state\nof charge (%)')
    axes[3].set_xlabel('hour of the day (local time of the first site)')
    arriving = np.nonzero(received.sum(1) > 0)[0]
    drain_h = (arriving[-1] + 1) / 4 if len(arriving) else T / 4   # geo_jobs stops arrivals drain_steps before the end
    for a in axes:
        a.set_xlim(0, T / 4)
        a.grid(alpha=0.25)
        if drain_h < T / 4:
            a.axvspan(drain_h, T / 4, color='0.85', alpha=0.5, zorder=0)
    axes[2].text(drain_h + 0.2, 90, 'no new arrivals\n(jobs finish before the episode ends)', fontsize=7, va='top')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    savefig(fig, out, 'day_in_life')


def region_coords(regions, year=2023):
    out = {}
    for r in regions:
        f = os.path.join(REPO, 'data', 'Weather', f'DCC_{r}_{year}.epw')
        if os.path.exists(f):
            p = open(f).readline().strip().split(',')
            out[r] = (float(p[6]), float(p[7]))
    return out


def fig_map(tr, out, plt, title, top_flows=12):
    regions = [str(r) for r in tr['regions']]
    sr = tr['site_region']
    R = len(regions)
    coords = region_coords(regions)
    ci = np.array([tr['ci'][:, sr == r].mean() for r in range(R)])
    flows = tr['routed'].sum(0)                               # (origin, dest)
    received = flows.sum(0)
    net = flows - flows.T
    pairs = sorted(((net[a, b], a, b) for a in range(R) for b in range(R) if net[a, b] > 0), reverse=True)[:top_flows]
    lat = [coords[r][0] for r in regions]
    lon = [coords[r][1] for r in regions]
    size = 10 + 40 * np.sqrt(received / max(received.max(), 1e-9))
    try:
        import plotly.graph_objects as go
        f = go.Figure()
        wmax = max([p[0] for p in pairs] or [1.0])
        for w, a, b in pairs:
            f.add_trace(go.Scattergeo(lon=[lon[a], lon[b]], lat=[lat[a], lat[b]], mode='lines',
                                      line=dict(width=1 + 6 * w / wmax, color='rgba(30,30,30,0.5)'),
                                      hoverinfo='text', text=f'{regions[a]} → {regions[b]}', showlegend=False))
        f.add_trace(go.Scattergeo(lon=lon, lat=lat, text=[f'{r}: {c:.0f} g/kWh' for r, c in zip(regions, ci)],
                                  mode='markers+text', textposition='top center',
                                  marker=dict(size=size, color=ci, colorscale='RdYlGn_r', showscale=True,
                                              colorbar=dict(title='mean CI<br>(g/kWh)'), line=dict(width=1))))
        f.update_layout(title=title, geo=dict(projection_type='natural earth', showcountries=True,
                                              landcolor='rgb(240,240,240)'), margin=dict(l=0, r=0, t=40, b=0))
        f.write_html(os.path.join(out, 'map.html'), include_plotlyjs='cdn')
        try:
            f.write_image(os.path.join(out, 'map.png'), width=1400, height=750, scale=2)
            return
        except Exception:
            pass                                               # no kaleido: matplotlib fallback for the PNG
    except ImportError:
        pass
    fig, ax = plt.subplots(figsize=(10, 5))
    wmax = max([p[0] for p in pairs] or [1.0])
    for w, a, b in pairs:
        ax.annotate('', xy=(lon[b], lat[b]), xytext=(lon[a], lat[a]),
                    arrowprops=dict(arrowstyle='->', lw=0.5 + 4 * w / wmax, color='0.3', alpha=0.6))
    sc = ax.scatter(lon, lat, s=size ** 2 / 4, c=ci, cmap='RdYlGn_r', edgecolor='k', zorder=3)
    for r, x, y in zip(regions, lon, lat):
        ax.text(x, y + 4, r, fontsize=7, ha='center')
    fig.colorbar(sc, ax=ax, label='mean CI (g/kWh)')
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 75)
    ax.set_xlabel('longitude')
    ax.set_ylabel('latitude')
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    savefig(fig, out, 'map')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', default=os.path.join(RES, 'geo_scaling_runs', 'v1'))
    p.add_argument('--out', required=True)
    p.add_argument('--tiny', default=','.join(os.path.join(RES, 'geo_forecast_mpc', d) for d in
                                              ('A_tiny_step', 'A_tiny_nobundle', 'A_tiny_class')))
    p.add_argument('--day', default='n20,1,dual_fc_class_med', help='scenario,seed,method of the episode figures')
    args = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(args.out, exist_ok=True)
    S = summarize(load_runs(args.runs))
    fig_scaling(S, args.out, plt)
    table(S, args.out)
    fig_co2_vs_late(S, args.out, plt)
    fig_milp_gap(args.out, plt, [d for d in args.tiny.split(',') if d])
    scen, seed, meth = args.day.split(',')
    tr = find_trace(args.runs, scen, int(seed), meth)
    if tr is not None:
        label = PLANNERS.get(meth, REFS.get(meth, (meth,)))[0]
        title = f'One day, {n_of(scen)} data centers, {label}, seed {seed}'
        fig_day(tr, args.out, plt, title)
        fig_map(tr, args.out, plt, title)
    print('wrote', sorted(os.listdir(args.out)))


if __name__ == '__main__':
    main()
