"""Direct multi-horizon linear quantile regression, its recursive (iterated one-step) use, and an online conformal
margin. Generic over the series' resolution (`spd` = steps per day: 96 for 15-min CI, 24 for hourly arrivals).

Model (one per anchor lead h and quantile q):   y[t + h] ~ x(t, h) . w[h, q]
fitted with the pinball loss, which is an LP (workload_forecast.quantile_regression, HiGHS). Quantiles are sorted at
prediction so they never cross. Leads between the anchors are interpolated (lead 0 = the value at the origin).

Features x(t, h) read only y[:t + 1] (a window of the last 7 days ending at the origin):
    bias, y_t, 1 h and 4 h slopes, |1 h slope|, 24 h mean, y 1 day before t,
    y at the target's time of day on the most recent past day (t + h - spd * ceil(h / spd)) and the day before that,
    y at the target's time of week on the most recent past week, y 1 week before t, |y_t - y 1 week before|,
    time of day of the target (sin / cos, 1st and 2nd harmonics),
    optionally the last `lags` values and the target's day of week (sin / cos).
This is workload_forecast.features (Renaud's), extended to leads beyond 1 day (up to 1 week) by always reading the
most recent past day / week instead of exactly one day / week back.

Recursive use (RecursiveForecaster): the model at one lead (e.g. 1 h), median only, applied repeatedly: predict, write
the prediction into a copy of the window (linear in between), recompute the features, predict again.

Conformal margin (conformal_bounds): the quantile tracker of Renaud's WorkloadForecaster (Angelopoulos, Candes &
Tibshirani 2023), written for any resolution: once the value a bound was issued for is known,
    m <- m + gamma * scale * (1[y > issued bound] - (1 - q)),
and every bound is issued as the model's quantile + the current m, so the miss rate tends to 1 - q.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from workload_forecast import quantile_regression  # noqa: E402  (Renaud's pinball-loss LP)

BASE_FEATURES = ('bias', 'y_t', 'slope_1h', 'slope_4h', 'abs_slope_1h', 'mean_24h', 'y_t_minus_day',
                 'y_target_last_day', 'y_target_two_days', 'y_target_last_week', 'y_t_minus_week', 'abs_dev_week',
                 'sin_tod', 'cos_tod', 'sin_2tod', 'cos_2tod')


def history_steps(spd):
    """Steps of history (before the origin) a feature vector reads."""
    return 7 * spd


def windows(y, origins, spd):
    """(len(origins), P + 1) windows y[t - P .. t]; every origin needs t >= P."""
    P = history_steps(spd)
    t = np.asarray(origins, dtype=np.int64)
    if np.any(t < P) or np.any(t >= len(y)):
        raise IndexError(f'origins need {P} steps of history and must lie in the series')
    return np.asarray(y, dtype=float)[t[:, None] + np.arange(-P, 1)[None, :]]


class SeriesQuantileModel:
    def __init__(self, horizons, quantiles, spd=96, lags=0, dow=False, weekday0=0, clip=None, coef=None, scale=None,
                 meta=None, n_exog=0):
        self.n_exog = int(n_exog)   # extra (exogenous) features: exog(target_index, h) -> (n, n_exog), see features
        self.horizons = tuple(int(h) for h in horizons)
        self.quantiles = tuple(float(q) for q in quantiles)
        self.spd, self.lags, self.dow, self.weekday0 = int(spd), int(lags), bool(dow), int(weekday0)
        if max(self.horizons) > 7 * self.spd or min(self.horizons) < 1:
            raise ValueError('leads must be in [1, 1 week]')
        self.clip = None if clip is None else (float(clip[0]), float(clip[1]))
        self.coef = None if coef is None else np.asarray(coef, dtype=float)
        self.scale = None if scale is None else np.asarray(scale, dtype=float)
        self.meta = dict(meta or {})

    @property
    def n_features(self):
        return len(BASE_FEATURES) + self.lags + (2 if self.dow else 0) + self.n_exog

    def features(self, W, t_abs, h, exog=None):
        """Feature matrix (n, n_features) for windows W (n, P + 1) whose last column is the origin t_abs (n,).
        exog: with n_exog > 0, a function (target indices (n,), lead h) -> (n, n_exog) of values known at the origin
        (e.g. a weather forecast for the target time issued before the origin); its caller guarantees that."""
        spd, P = self.spd, W.shape[1] - 1
        col = lambda k: W[:, P - k]  # noqa: E731  (value k steps before the origin)
        a = spd * int(np.ceil(h / spd)) - h              # target time of day, most recent past day
        wk = 7 * spd * int(np.ceil(h / (7 * spd))) - h   # target time of week, most recent past week
        y_t = col(0)
        s1, s4 = y_t - col(max(spd // 24, 1)), y_t - col(max(spd // 6, 1))
        tod = 2 * np.pi * ((np.asarray(t_abs) + h) % spd) / spd
        cols = [np.ones_like(y_t), y_t, s1, s4, np.abs(s1), W[:, P - spd + 1:].mean(1), col(spd), col(a),
                col(a + spd), col(wk), col(7 * spd), np.abs(y_t - col(7 * spd)),
                np.sin(tod), np.cos(tod), np.sin(2 * tod), np.cos(2 * tod)]
        cols += [col(k) for k in range(1, self.lags + 1)]
        if self.dow:
            dw = 2 * np.pi * (((np.asarray(t_abs) + h) // spd + self.weekday0) % 7) / 7
            cols += [np.sin(dw), np.cos(dw)]
        X = np.stack(cols, axis=1)
        if self.n_exog:
            if exog is None:
                raise ValueError('this model needs exog features')
            X = np.concatenate([X, np.asarray(exog(np.asarray(t_abs) + h, h), dtype=float).reshape(len(X), -1)], 1)
        return X

    def fit(self, data, verbose=False):
        """data: list of (y, origins) or (y, origins, (lo, hi)): at each lead h, only the origins whose target t + h
        lies in [lo, hi) (default: inside y) are used. Fits every (lead, quantile)."""
        H, Q = len(self.horizons), len(self.quantiles)
        self.coef = np.zeros((H, Q, self.n_features))
        self.scale = np.zeros(H)
        n_samples = []
        j50 = int(np.argmin(np.abs(np.asarray(self.quantiles) - 0.5)))
        for i, h in enumerate(self.horizons):
            Xs, Ys = [], []
            for item in data:
                y, origins = item[0], item[1]
                lo, hi = item[2] if len(item) > 2 and item[2] is not None else (0, len(y))
                exog = item[3] if len(item) > 3 else None
                t = np.asarray(origins, dtype=np.int64)
                t = t[(t + h >= lo) & (t + h < min(hi, len(y)))]
                Xs.append(self.features(windows(y, t, self.spd), t, h, exog))
                Ys.append(np.asarray(y, dtype=float)[t + h])
            X, Y = np.concatenate(Xs), np.concatenate(Ys)
            t0 = time.time()
            for j, q in enumerate(self.quantiles):
                self.coef[i, j] = quantile_regression(X, Y, q)
            self.scale[i] = max(float(np.mean(np.abs(Y - X @ self.coef[i, j50]))), 1e-6)
            n_samples.append(len(Y))
            if verbose:
                print(f'    lead {h:4d}: {len(Y)} samples, median MAE {self.scale[i]:.4f}, {time.time() - t0:.1f}s',
                      flush=True)
        self.meta['n_samples'] = n_samples
        return self

    def _finish(self, out):
        out = np.sort(out, axis=-1)
        return out if self.clip is None else np.clip(out, *self.clip)

    def predict_windows(self, W, t_abs, exog=None):
        """Quantile forecasts (n, n_leads, n_quantiles) at the anchor leads."""
        return self._finish(np.stack([self.features(W, t_abs, h, exog) @ self.coef[i].T
                                      for i, h in enumerate(self.horizons)], axis=1))

    def predict(self, y, origins):
        origins = np.atleast_1d(np.asarray(origins, dtype=np.int64))
        return self.predict_windows(windows(y, origins, self.spd), origins)

    def quantile_index(self, q):
        i = int(np.argmin(np.abs(np.asarray(self.quantiles) - q)))
        if abs(self.quantiles[i] - q) > 1e-9:
            raise ValueError(f'quantile {q} not fitted; available: {self.quantiles}')
        return i

    def forecast(self, y, t, n, q=0.5):
        """Forecast of y[t + 1 .. t + n] (n <= the last anchor) from y[:t + 1]: the q-quantile, interpolated between
        the anchor leads."""
        n = min(int(n), max(self.horizons))
        vals = self.predict(y, [t])[0, :, self.quantile_index(q)]
        return np.interp(np.arange(1, n + 1), np.r_[0, self.horizons], np.r_[float(y[t]), vals])

    def save(self, path, **extra):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, coef=self.coef, scale=self.scale, horizons=np.array(self.horizons),
                 quantiles=np.array(self.quantiles),
                 cfg=np.array([self.spd, self.lags, int(self.dow), self.weekday0]),
                 clip=np.array(self.clip if self.clip is not None else [np.nan, np.nan]),
                 n_exog=np.array(self.n_exog), **extra)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        spd, lags, dow, wd0 = (int(v) for v in z['cfg'])
        clip = None if np.isnan(z['clip']).any() else tuple(z['clip'])
        m = cls(z['horizons'], z['quantiles'], spd, lags, bool(dow), wd0, clip, z['coef'], z['scale'],
                n_exog=int(z['n_exog']) if 'n_exog' in z.files else 0)
        m.extra = {k: z[k] for k in z.files
                   if k not in ('coef', 'scale', 'horizons', 'quantiles', 'cfg', 'clip', 'n_exog')}
        return m


class RecursiveForecaster:
    """Iterate the median model at one lead `step` (e.g. 4 steps = 1 h for 15-min CI): predict t + step, write it into
    the window (linear in between), recompute the features from the extended window, and repeat."""

    def __init__(self, model, step):
        self.model, self.step = model, int(step)
        i = model.horizons.index(self.step)
        self.c = model.coef[i, model.quantile_index(0.5)]

    def forecast_windows(self, W, t_abs, n):
        """Median forecasts (len(W), n) of the n steps after each window's origin."""
        m, step = self.model, self.step
        ext = np.array(W, dtype=float)
        t = np.asarray(t_abs, dtype=np.int64).copy()
        out = []
        frac = np.arange(1, step + 1) / step
        while sum(o.shape[1] for o in out) < n:
            f = m.features(ext, t, step) @ self.c
            if m.clip is not None:
                f = np.clip(f, *m.clip)
            last = ext[:, -1]
            seg = last[:, None] + (f - last)[:, None] * frac[None, :]
            out.append(seg)
            ext = np.concatenate([ext[:, step:], seg], axis=1)    # the window moves to the new origin t + step
            t = t + step
        return np.concatenate(out, axis=1)[:, :n]

    def forecast(self, y, t, n):
        return self.forecast_windows(windows(y, [t], self.model.spd), [t], n)[0]


def conformal_bounds(raw, y_true, issue_t, lead, q, scale, gamma):
    """Online conformal margin for one lead: bounds raw[k] issued at issue_t[k] (increasing) for the values y_true[k]
    known at issue_t[k] + lead. Each bound is issued as raw + the current margin; the margin is updated with every
    bound whose value has become known by then (delayed feedback). Returns the issued bounds."""
    raw, y_true = np.asarray(raw, float), np.asarray(y_true, float)
    issue_t = np.asarray(issue_t, dtype=np.int64)
    n = len(raw)
    issued = np.empty(n)
    m, ptr = 0.0, 0
    step = float(gamma) * float(scale)
    for k in range(n):
        while ptr < k and issue_t[ptr] + lead <= issue_t[k]:
            m += step * (float(y_true[ptr] > issued[ptr]) - (1.0 - q))
            ptr += 1
        issued[k] = raw[k] + m
    return issued


def pinball(y, f, q):
    d = np.asarray(y, float) - np.asarray(f, float)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))
