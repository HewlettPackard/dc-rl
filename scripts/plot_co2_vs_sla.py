"""CO2 vs missed deadlines for the rolling LP with and without future arrivals as input (geo_mpc future_arrivals).

Reads geo_scaling.py case files and draws one point per method:
    x = jobs finishing after their deadline (% of jobs),  y = CO2 change vs `mpc` without future arrivals (%)
left: every episode (colour = episode); right: the mean over episodes. Lower-left is better.

    python scripts/plot_co2_vs_sla.py <dir> --out <png>
"""
import argparse
import glob
import json
import os

import numpy as np

METHODS = {  # name: (label, marker)
    'mpc': ('mpc (no future arrivals)', 'o'),
    'mpc_arr_med': ('forecast median as input', 's'),
    'mpc_arr_q90': ('forecast q0.9 as input (conservative)', '^'),
    'mpc_arr_oracle': ('true future arrivals as input', '*'),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dir')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = {}
    for f in sorted(glob.glob(os.path.join(args.dir, 'case_*.json'))):
        m = json.load(open(f))['methods']
        base = m['mpc']['co2_kg']
        seed = os.path.basename(f).rsplit('_s', 1)[-1].split('.')[0]
        rows[f'seed {seed}'] = {k: (100 * v['sla_violation_rate'], 100 * (v['co2_kg'] / base - 1))
                                for k, v in m.items() if k in METHODS}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for e, (ep, r) in enumerate(rows.items()):
        for k, (lab, mk) in METHODS.items():
            if k in r:
                axes[0].scatter(*r[k], marker=mk, s=150 if mk == '*' else 70, color=f'C{e}', edgecolor='k',
                                linewidth=0.5, label=ep if k == 'mpc' else None, zorder=3)
    handles = [plt.Line2D([], [], marker=mk, ls='', color='0.4', markersize=11 if mk == '*' else 8, label=lab)
               for lab, mk in METHODS.values()]
    leg1 = axes[0].legend(handles=handles, fontsize=7, loc='upper left')
    axes[0].add_artist(leg1)
    axes[0].legend(fontsize=7, loc='center right', title='colour', title_fontsize=7)
    axes[0].set_title('per episode')

    mean = {k: np.mean([r[k] for r in rows.values()], axis=0) for k in METHODS
            if all(k in r for r in rows.values())}
    for i, (k, (lab, mk)) in enumerate(METHODS.items()):
        if k in mean:
            axes[1].scatter(*mean[k], marker=mk, s=220 if mk == '*' else 100, color=f'C{i + 3}', edgecolor='k',
                            linewidth=0.6, label=lab, zorder=3)
            axes[1].annotate(f'{mean[k][0]:.2f}% late, {mean[k][1]:+.1f}% CO2', mean[k], textcoords='offset points',
                             xytext=(8, -4), fontsize=8)
    axes[1].legend(fontsize=7)
    axes[1].set_title(f'mean over {len(rows)} episodes')
    for ax in axes:
        ax.axhline(0, color='0.6', lw=0.8)
        ax.set_xlabel('jobs finishing late (% of jobs)')
        ax.set_ylabel('CO2 change vs mpc (%)')
        ax.grid(alpha=0.3)
    fig.suptitle('Rolling LP, 5 sites, 7 days, July 2021: CO2 vs missed deadlines (lower-left is better)')
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)

    print(f'{"method":>16} | ' + ' | '.join(f'{ep:>17}' for ep in rows) + ' |   mean (late %, CO2 %)')
    for k in METHODS:
        if k in mean:
            cells = ' | '.join(f'{rows[ep][k][0]:5.2f}%  {rows[ep][k][1]:+6.1f}%' for ep in rows)
            print(f'{k:>16} | {cells} | {mean[k][0]:5.2f}%  {mean[k][1]:+5.1f}%')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
