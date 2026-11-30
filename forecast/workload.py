"""Fleet-level workload forecaster: the job work (power x duration) arriving in each future hour, per slack class.

All sites draw their jobs from one trace (the Alibaba 2020 GPU block of 49 unique days, geo_arrivals.block_series),
origins do not matter for routing (free migration), and a fleet of N sites only multiplies the trace by a known copy
factor. So one forecaster serves the whole fleet. The slack classes (geo_arrivals.EDGES: < 1 h, 1-2 h, > 2 h of slack)
are also duration buckets (slack = 0.5 x duration: jobs < 2 h, 2-4 h, > 4 h), which is what reserving capacity needs.

Model: per class, a direct linear quantile regression (forecast.quantile.SeriesQuantileModel) on the hourly series
log(1 + work / scale), leads 1-12 h, quantiles 0.5 and 0.9, features of the past only (last 6 hours, same hour of the
most recent day / two days / week, 24 h mean, hour of day and day of week of the target). Quantiles of the log are the
logs of the quantiles. The 0.9 forecast is what a planner would reserve capacity for; an online conformal margin
keeps its miss rate near 10%.

Split (geo_arrivals' block days): days 0-6 history only, train targets in days 7-23, validation 24-27, test 28-41.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecast.quantile import SeriesQuantileModel  # noqa: E402

HOURS = (1, 2, 3, 4, 6, 8, 10, 12)
QUANTILES = (0.5, 0.9)
SPD = 24


def block_data():
    """(W (3, hours) work per slack class and block hour, geo_arrivals constants)."""
    import geo_arrivals as ga
    from geo_jobs import load_trace
    return ga.block_series(load_trace()), ga


class ArrivalQuantileModel:
    def __init__(self, scale, models):
        self.scale, self.models = float(scale), list(models)

    @classmethod
    def fit(cls, W, train_targets, weekday0, verbose=False):
        """W: (3, hours); train_targets: (lo, hi) block hours whose values are training targets."""
        lo, hi = train_targets
        scale = float(W[:, lo:hi].mean())
        models = []
        for c in range(W.shape[0]):
            y = np.log1p(W[c] / scale)
            m = SeriesQuantileModel(HOURS, QUANTILES, spd=SPD, lags=6, dow=True, weekday0=weekday0, clip=(0.0, np.inf))
            origins = np.arange(7 * SPD, hi)
            m.fit([(y, origins, (lo, hi))], verbose=verbose)
            models.append(m)
        return cls(scale, models)

    def log_series(self, W):
        return np.log1p(np.asarray(W, float) / self.scale)

    def predict(self, W, origins):
        """(len(origins), 3 classes, leads, quantiles) in log space."""
        L = self.log_series(W)
        return np.stack([m.predict(L[c], origins) for c, m in enumerate(self.models)], axis=1)

    def to_work(self, logv):
        return np.expm1(np.asarray(logv)).clip(0) * self.scale

    def forecast(self, W, t, n_hours, q=0.9):
        """Work per class arriving in hours t + 1 .. t + n_hours (n_hours <= 12), trace scale: (3, n_hours)."""
        L = self.log_series(W)
        return np.stack([self.to_work(m.forecast(L[c], t, n_hours, q)) for c, m in enumerate(self.models)])

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        for c, m in enumerate(self.models):
            m.save(os.path.join(path, f'class{c}.npz'), work_scale=np.array(self.scale))

    @classmethod
    def load(cls, path):
        models = [SeriesQuantileModel.load(os.path.join(path, f'class{c}.npz')) for c in range(3)]
        return cls(float(models[0].extra['work_scale']), models)


# ---------------------------------------------------------------------------------------------------------------------
WINDOWS = (1, 3, 6, 12)


def trailing_sums(W, w):
    """(3, hours): work per class summed over the w hours ending at each hour (the first w - 1 hours are partial)."""
    c = np.cumsum(np.asarray(W, float), axis=1)
    out = c.copy()
    out[:, w:] = c[:, w:] - c[:, :-w]
    return out


class WindowArrivalModel:
    """Forecasts of the TOTAL work arriving over the next w hours, per slack class, for w in WINDOWS: what a planner
    reserving capacity needs, and much less noisy than hour-by-hour arrivals.

    For each window w, the series Z_w[tau] = log(1 + sum of work in hours tau - w + 1 .. tau / scale_w) is the total of
    the w hours ending at tau, so Z_w[t + w] is the total of the next w hours after the origin t, while every past
    Z_w[tau], tau <= t, is known at t. One direct quantile model per (class, window) at lead w, with the same features
    as ArrivalQuantileModel (computed on Z_w), quantiles 0.5 and 0.9."""

    def __init__(self, scales, models):
        self.scales = dict(scales)      # w -> scale_w (mean training window total, all classes)
        self.models = dict(models)      # (class, w) -> SeriesQuantileModel

    @classmethod
    def fit(cls, W, train_targets, weekday0, windows=WINDOWS, verbose=False, quantiles=QUANTILES):
        lo, hi = train_targets
        scales, models = {}, {}
        for w in windows:
            S = trailing_sums(W, w)
            scales[w] = float(S[:, lo + w - 1:hi].mean())
            for c in range(W.shape[0]):
                z = np.log1p(S[c] / scales[w])
                m = SeriesQuantileModel((w,), quantiles, spd=SPD, lags=6, dow=True, weekday0=weekday0,
                                        clip=(0.0, np.inf))
                # a target Z[t + w] covers hours t + 1 .. t + w: all of them must be training hours
                m.fit([(z, np.arange(7 * SPD + w, hi), (lo + w, hi))], verbose=verbose)
                models[(c, w)] = m
        return cls(scales, models)

    def series(self, W, w):
        return np.log1p(trailing_sums(W, w) / self.scales[w])

    def predict(self, W, origins, w):
        """(len(origins), 3 classes, quantiles) in log space, for the total of the next w hours."""
        Z = self.series(W, w)
        return np.stack([self.models[(c, w)].predict(Z[c], origins)[:, 0, :] for c in range(Z.shape[0])], axis=1)

    def to_work(self, logv, w):
        return np.expm1(np.asarray(logv)).clip(0) * self.scales[w]

    def forecast(self, W, t, w, q=0.9):
        """Work per class arriving in hours t + 1 .. t + w (trace scale): (3,)."""
        qi = self.models[(0, w)].quantile_index(q)
        return self.to_work(self.predict(W, [t], w)[0, :, qi], w)

    @property
    def quantiles(self):
        return next(iter(self.models.values())).quantiles

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        for (c, w), m in self.models.items():
            m.save(os.path.join(path, f'class{c}_w{w}.npz'), work_scale=np.array(self.scales[w]))

    @classmethod
    def load(cls, path, windows=WINDOWS):
        models = {(c, w): SeriesQuantileModel.load(os.path.join(path, f'class{c}_w{w}.npz'))
                  for w in windows for c in range(3)}
        scales = {w: float(models[(0, w)].extra['work_scale']) for w in windows}
        return cls(scales, models)
