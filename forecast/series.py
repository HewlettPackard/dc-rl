"""CI and weather series of a DCcluster-Opt region and year, exactly as the simulator plays them.

They are read from a one-site GeoJobsDC (utils/managers.py: CI_Manager.carbon_smooth, Weather_Manager
.temperature_data / .wet_bulb_data: hourly data interpolated to 15 minutes and rolled by the time zone), so a
forecaster sees the same numbers the planners will be scored on. 35040 steps (365 days x 96).

    from forecast.series import load_series, with_history
    s = load_series('DE-LU', 2023)           # {'ci', 'temp', 'wetbulb'}: (35040,) each
    y, off = with_history('DE-LU', 2023, 'ci')  # the previous year's last 8 days prepended (off = their length)
"""
import os
import random
import warnings

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get('FORECAST_CACHE',
                       os.path.join(os.environ.get('SCRATCH', REPO), 'sustaindc-rl_results', 'forecasters', 'series_cache'))
VARIABLES = ('ci', 'temp', 'wetbulb')
DAY = 96
HIST_DAYS = 8          # history prepended from the previous year (features read up to 8 days back)


def _from_simulator(region, year):
    import sys
    sys.path.insert(0, REPO)
    warnings.filterwarnings('ignore')
    from geo_jobs import GeoJobsDC
    geo = GeoJobsDC({'sites': [{'location': f'dcc:{region}:{year}'}], 'month': 0, 'days_per_episode': 2,
                     'routing': 'site_queue'})
    random.seed(0)
    np.random.seed(0)
    geo.reset()
    s = geo.sites[0]
    return {'ci': np.asarray(s.ci_m.carbon_smooth, dtype=float).copy(),
            'temp': np.asarray(s.weather_m.temperature_data, dtype=float).copy(),
            'wetbulb': np.asarray(s.weather_m.wet_bulb_data, dtype=float).copy()}


def load_series(region, year, cache=CACHE, refresh=False):
    """{'ci', 'temp', 'wetbulb'} for one region and year (15-min steps), cached as npz."""
    path = os.path.join(cache, f'{region}_{year}.npz')
    if not refresh and os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in VARIABLES}
    out = _from_simulator(region, year)
    os.makedirs(cache, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def available_years(region):
    return [y for y in (2021, 2022, 2023) if os.path.exists(os.path.join(REPO, 'data', 'CarbonIntensity',
                                                                         f'DCC_{region}_{y}_NG_&_avgCI.csv'))]


def with_history(region, year, var):
    """(series, offset): the year's series with the previous year's last HIST_DAYS days prepended when that year is
    imported (offset = number of prepended steps; 0 otherwise). Origins in the year itself start at index offset."""
    y = load_series(region, year)[var]
    if (year - 1) in available_years(region):
        prev = load_series(region, year - 1)[var][-HIST_DAYS * DAY:]
        return np.concatenate([prev, y]), len(prev)
    return y, 0
