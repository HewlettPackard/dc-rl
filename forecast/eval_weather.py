"""Evaluate the weather forecaster (forecast/weather.py: same time on the previous day) on 2023, every region.

Forecasts are issued every hour; reported per lead: mean absolute error in deg C for ambient and wet-bulb temperature.

    python -m forecast.eval_weather --out_dir <dir>
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecast.series import with_history  # noqa: E402
from forecast.weather import Yesterday  # noqa: E402

LEADS = {'1h': 4, '4h': 16, '12h': 48, '24h': 96, '31h': 124}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--year', type=int, default=2023)
    args = p.parse_args()
    from geo_scenarios import dcc_regions
    regions = dcc_regions(args.year)
    fc = Yesterday()
    rep = {'year': args.year, 'unit': 'mean absolute error, deg C', 'regions': {}}
    for r in regions:
        rep['regions'][r] = {}
        for var in ('temp', 'wetbulb'):
            y, off = with_history(r, args.year, var)
            t = np.arange(max(off, 2 * 96), len(y) - max(LEADS.values()), 4)
            rep['regions'][r][var] = {k: float(np.mean(np.abs(fc.forecast_many(y, t, h) - y[t + h])))
                                      for k, h in LEADS.items()}
    for var, name in (('temp', 'ambient temperature'), ('wetbulb', 'wet-bulb temperature')):
        print(f'\n{name} ({rep["unit"]}, {args.year}): mean over {len(regions)} regions [min - max]')
        for k in LEADS:
            v = np.array([rep['regions'][r][var][k] for r in regions])
            print(f'  {k:>4}: {v.mean():5.2f} [{v.min():4.2f} - {v.max():4.2f}]')
        print('  24 h, per region: ' + ', '.join(f'{r} {rep["regions"][r][var]["24h"]:.1f}' for r in regions))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'weather_report.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    print(f'\nSaved {args.out_dir}/weather_report.json')


if __name__ == '__main__':
    main()
