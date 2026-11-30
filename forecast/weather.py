"""Weather forecaster: the value at the same time of day on the most recent past day.

    y_hat[t + h] = y[t + h - 96 * ceil(h / 96)]       (15-min steps; for h <= 1 day: the same time yesterday)

Used for ambient and wet-bulb temperature. Nothing to fit; reads only y[:t + 1].
"""
import numpy as np

DAY = 96


class Yesterday:
    def __init__(self, spd=DAY):
        self.spd = int(spd)

    def lag(self, h):
        return self.spd * np.ceil(np.asarray(h) / self.spd).astype(np.int64)

    def forecast(self, y, t, n):
        """Forecast of y[t + 1 .. t + n] from y[:t + 1]."""
        h = np.arange(1, int(n) + 1)
        idx = t + h - self.lag(h)
        if idx.min() < 0:
            raise IndexError('not enough history before the origin')
        return np.asarray(y, dtype=float)[idx]

    def forecast_many(self, y, origins, h):
        """Forecasts of y[t + h] for many origins t at one lead h."""
        return np.asarray(y, dtype=float)[np.asarray(origins, dtype=np.int64) + h - int(self.lag(h))]
