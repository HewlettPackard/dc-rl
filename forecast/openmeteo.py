"""Archived day-ahead weather forecasts from Open-Meteo's Previous Model Runs API, at each DCC site, as features for
the CI forecaster (and a reference for the weather forecaster).

For every hour, `<var>_previous_dayN` is the value forecast by the model run N days before (N = 1, 2), so a feature for
a target t + h may only use N >= ceil(h / 1 day): issued before the origin t, never after (same rule as the
yesterday forecaster). The API's day-ahead archive covers 2022-2023 fully and 2021 partly.

The series are fetched in UTC and put on the DCC series' clock: the lag that best aligns the API's temperature with
the DCC temperature (whose source is also Open-Meteo, see the .epw header) is applied, and hourly values are
interpolated to 15 minutes. Cached as npz (no network needed afterwards, e.g. on compute nodes).

    from forecast.openmeteo import forecast_features
    F = forecast_features('DE-LU', 2023)     # {'wind_speed_100m': (2, 35040), ...}: rows = previous_day1, _day2
"""
import json
import os
import time
import urllib.request

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get('OPENMETEO_CACHE',
                       os.path.join(os.environ.get('SCRATCH', REPO), 'sustaindc-rl_results', 'forecasters', 'openmeteo_cache'))
VARS = ('wind_speed_100m', 'shortwave_radiation', 'temperature_2m', 'cloud_cover')
DAYS = (1, 2)
URL = 'https://previous-runs-api.open-meteo.com/v1/forecast'


def site(region, year):
    """(lat, lon) of the DCC site, from the .epw header."""
    with open(os.path.join(REPO, 'data', 'Weather', f'DCC_{region}_{year}.epw')) as f:
        parts = f.readline().strip().split(',')
    return float(parts[6]), float(parts[7])


def _fetch(region, year, variables=VARS, model=None):
    lat, lon = site(region, year)
    hourly = ','.join(list(variables) + [f'{v}_previous_day{d}' for v in variables for d in DAYS])
    url = (f'{URL}?latitude={lat}&longitude={lon}&start_date={year}-01-01&end_date={year}-12-31'
           f'&hourly={hourly}&timezone=UTC' + (f'&models={model}' if model else ''))
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                h = json.load(r)['hourly']
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
    return {k: np.array([np.nan if x is None else x for x in v], dtype=float) for k, v in h.items() if k != 'time'}


def raw(region, year, cache=CACHE, model=None, variables=VARS):
    """Hourly UTC series: <var> (the latest run, short lead) and <var>_previous_day<N>. model=None: Open-Meteo's best
    match for the location; e.g. 'gfs_seamless' (the only model whose day-ahead temperature is archived for 2022-2023
    everywhere, GB included)."""
    path = os.path.join(cache, f'{region}_{year}' + (f'_{model}' if model else '') + '.npz')
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    out = _fetch(region, year, variables, model)
    os.makedirs(cache, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def hourly_to_clock(x, lag):
    """An hourly UTC series (8760) on the DCC clock at 15-min steps (35040); NaN gaps interpolated in time."""
    x = np.roll(np.asarray(x, float)[:8760], lag)
    ok = ~np.isnan(x)
    if ok.sum() > 1:
        x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    return np.interp(np.arange(8760 * 4) / 4.0, np.arange(len(x)), x)


def clock_lag(region, year=2022):
    """Hours to roll the API's UTC series by so they line up with the DCC series: the .epw time-zone field (the DCC
    series run in local standard time). Matching the API's temperature against the DCC temperature agrees in 11 of
    15 regions and is within 1 h in the others."""
    import sys
    sys.path.insert(0, REPO)
    from utils.managers import epw_utc_offset
    return int(round(epw_utc_offset(f'DCC_{region}_{year}.epw')))


def forecast_features(region, year, lag=None):
    """{var: (len(DAYS), 35040)} day-ahead forecasts on the DCC clock, 15-min steps (missing hours filled by
    interpolation in time; fully missing series stay NaN)."""
    r = raw(region, year)
    lag = clock_lag(region, year) if lag is None else lag
    return {v: np.stack([hourly_to_clock(r[f'{v}_previous_day{d}'], lag) for d in DAYS]) for v in VARS}


def gfs_temperature_forecast(region, year):
    """(len(DAYS), 35040) GFS day-ahead temperature (previous_day1, previous_day2) on the DCC clock: the only day-ahead
    forecast archived for 2022-2023 in every region."""
    r = raw(region, year, model='gfs_seamless', variables=('temperature_2m',))
    lag = clock_lag(region, year)
    return np.stack([hourly_to_clock(r[f'temperature_2m_previous_day{d}'], lag) for d in DAYS])


def short_lead(region, year, variables=VARS):
    """{var: (35040,)} the latest-run (short-lead, near-observed) values on the DCC clock. NOT a day-ahead forecast:
    used only as an upper bound on what weather information could add."""
    r = raw(region, year)
    lag = clock_lag(region, year)
    return {v: hourly_to_clock(r[v], lag) for v in variables}


def missing_fraction(region, year):
    r = raw(region, year)
    return float(np.mean([np.isnan(r[f'{v}_previous_day{d}']).mean() for v in VARS for d in DAYS]))


if __name__ == '__main__':
    import sys
    sys.path.insert(0, REPO)
    from geo_scenarios import dcc_regions
    for y in (2021, 2022, 2023):
        for reg in dcc_regions(y):
            raw(reg, y)
            print(f'{reg} {y}: missing {missing_fraction(reg, y):.1%}', flush=True)
            time.sleep(1)
