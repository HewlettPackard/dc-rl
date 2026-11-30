"""Future arrivals as input to the rolling LP (geo_mpc.JointMPCPolicy, option future_arrivals).

At each solve (episode step t), ForecastBundles.bundles(geo, t, nb) returns bundles {id >= nb: bundle} describing the
work expected to arrive in the next 12 hours: one bundle per (slack class, segment), segments = hour 0 (the rest of
the current hour), hours 1-2, 3-5 and 6-11. Each bundle is in SiteLP's power_w / dur / slack / release format, with a
single release step (the segment's first step after t) and a single slack (the median of its jobs), so it is ONE LP
class per site. The joint LP gives it routing shares across sites like a real bundle, but those shares route nothing:
they only make the plan account for the work to come.

Modes:
    q90      conservative: the window model's 0.9 bounds (forecast/workload.py: WindowArrivalModel, total work over
             the next 1, 3, 6, 12 h per class) + an online conformal margin per (class, window); the work of a segment
             is the increase of the bound from one window to the next (clipped at 0)
    median   the same with the medians (no margin)
    oracle   the TRUE future jobs of the next 12 h, aggregated the same way (upper bound, never deployable)

Forecast work (trace scale) x the fleet's copy factor x (1 - rigid fraction) is spread over jobs shaped like the trace
jobs of that class that arrived in the same hours on the previous 7 days (past only), as geo_arrivals.ArrivalForecaster
does. The forecaster's inputs are the trace's hourly work before the current hour: the episode's own past.

Leakage guard: the window model was trained on block days 7-23 of the 49-day block; a forecast whose target hours fall
on those days raises (July episodes are on block days >= 27).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

WINDOWS = (1, 3, 6, 12)                         # segments: [0], [1, 2], [3, 4, 5], [6 .. 11] (hours after now)
SEGMENTS = ((0, 1), (1, 3), (3, 6), (6, 12))
BLOCK_H = 49 * 24
TRAIN_BLOCK_DAYS = (7, 24)
MODES = ('q90', 'median', 'oracle', 'step_median', 'step_median_jobs', 'step_median_class')
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'trained_models', 'forecast', 'workload_windows')
HOURLY_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'trained_models', 'forecast', 'workload')


class ForecastBundles:
    def __init__(self, mode='q90', model_dir=MODEL_DIR, q=0.9, gamma=0.2, mix_days=7, warm_days=7,
                 edges=(4, 8)):
        # 'q<NN>' (e.g. q70, q90, q95): the NN-th percentile bound + conformal margin; 'median'; 'oracle'
        if mode not in MODES and not (mode.startswith('q') and mode[1:].isdigit()):
            raise ValueError(f'mode must be one of {MODES} or q<percentile>, got {mode!r}')
        if mode.startswith('q'):
            q = int(mode[1:]) / 100.0
        self.conservative = mode.startswith('q')
        self.mode, self.q, self.gamma = mode, float(q), float(gamma)
        self.mix_days, self.warm_days = int(mix_days), int(warm_days)
        self.edges = np.asarray(edges, dtype=float)
        self.model = None
        self.hourly = None
        if mode in ('step_median', 'step_median_jobs', 'step_median_class'):
            # the hourly forecaster's median for each of the next 12 hours, given step by step (no window model);
            # step_median_jobs: as individual forecast jobs instead of one bundle per (step, class)
            from forecast.workload import ArrivalQuantileModel
            self.hourly = ArrivalQuantileModel.load(HOURLY_MODEL_DIR)
            self.conservative = False
        elif mode != 'oracle':
            from forecast.workload import WindowArrivalModel
            self.model = WindowArrivalModel.load(model_dir, WINDOWS)
            m0 = self.model.models[(0, WINDOWS[0])]
            self.q50 = m0.quantile_index(0.5)
            self.qi = m0.quantile_index(self.q) if self.conservative else self.q50

    # ----------------------------------------------------------------------------------------------------------------
    def reset(self, geo):
        import geo_arrivals as ga
        self.trace = geo.trace
        self.W, self.cls = ga.hourly_work(self.trace)       # (3, trace hours) work per class; class of each trace job
        self.n_h = self.W.shape[1]
        self.hour = self.trace['arrival'] // 4
        self.sla = float(geo.job_cfg['sla_multiplier'])
        self.factor = (geo.job_cfg['target_util'] * float(geo.cap_w.sum()) / self.trace['mean_running_w']
                       * (1.0 - geo.job_cfg['rigid_fraction']))
        self.margin = {(c, w): 0.0 for c in range(3) for w in WINDOWS}
        self.issued = {}                                   # origin hour -> {(c, w): issued log bound}
        self.scored = set()
        self.last_hour = None
        self.stats = {'bundles': 0, 'work_total': 0.0}
        if self.model is not None:
            h0 = self.trace_hour(geo, 0)
            for h in range(h0 - 24 * self.warm_days, h0):         # warm the margins on the days before the episode
                self._observe_hour(h, warmup=True)

    def trace_hour(self, geo, t):
        return int(((geo.utc0 + t) % self.trace['n_steps']) // 4)

    def _alias(self, o):
        """An origin with the same block position whose 7-day history and 12 h targets lie inside the trace."""
        while o < 7 * 24:
            o += BLOCK_H
        while o + max(WINDOWS) >= self.n_h:
            o -= BLOCK_H
        return o

    def _on_training_days(self, o):
        bd = ((self._alias(o) + np.arange(1, max(WINDOWS) + 1)) // 24) % 49
        return bool(np.any((bd >= TRAIN_BLOCK_DAYS[0]) & (bd < TRAIN_BLOCK_DAYS[1])))

    def _raw(self, o):
        """{(c, w): (log median, log 0.9 bound)} issued at origin hour o (reads hours <= o)."""
        oa = self._alias(o)
        if self._on_training_days(o):
            raise ValueError(f'forecast targets of origin hour {o} fall on training block days: the window model '
                             f'was fitted on block days {TRAIN_BLOCK_DAYS}')
        out = {}
        for w in WINDOWS:
            P = self.model.predict(self.W, [oa], w)[0]       # (3, Q) log
            for c in range(3):
                out[(c, w)] = (float(P[c, self.q50]), float(P[c, self.qi]))
        return out

    def _observe_hour(self, h, warmup=False):
        """Hour h has started: issue the forecasts of origin h - 1 and score every window that is now complete.
        During the warm-up, origins whose targets fall on the model's training days are skipped (in-sample
        forecasts would make the margin too small); for planning, such an origin raises (leakage guard)."""
        o = h - 1
        if o in self.issued:
            return
        if warmup and self._on_training_days(o):
            return
        raw = self._raw(o)
        self.issued[o] = {k: raw[k][1] + (self.margin[k] if self.conservative else 0.0) for k in raw}
        self.issued[o]['_raw'] = raw
        for oo in sorted(self.issued):
            for w in WINDOWS:
                if (oo, w) in self.scored or oo + w > o:          # window oo+1 .. oo+w not complete before h
                    continue
                Z = self.model.series(self.W, w)
                oa = self._alias(oo)
                for c in range(3):
                    miss = float(Z[c, oa + w] > self.issued[oo][(c, w)])
                    sc = self.model.models[(c, w)].scale[0]
                    self.margin[(c, w)] += self.gamma * sc * (miss - (1.0 - self.q))
                self.scored.add((oo, w))
        for oo in [k for k in self.issued if k < o - max(WINDOWS) - 1]:   # forget fully scored origins
            del self.issued[oo]

    def observe(self, geo, t):
        """Call every step: keeps the conformal margins up to date (online, past data only)."""
        if self.model is None:
            return
        h = self.trace_hour(geo, t)
        if h != self.last_hour:
            self._observe_hour(h)
            self.last_hour = h

    # ----------------------------------------------------------------------------------------------------------------
    def segment_work(self, geo, t):
        """(3, 4) forecast work (trace scale) arriving in the rest of the current hour and in hours 1-2, 3-5, 6-11."""
        h = self.trace_hour(geo, t)
        self._observe_hour(h)
        rec = self.issued[h - 1]
        raw = rec['_raw']
        out = np.zeros((3, len(SEGMENTS)))
        for c in range(3):
            prev = 0.0
            for k, w in enumerate(WINDOWS):
                logb = rec[(c, w)] if self.conservative else raw[(c, w)][0]
                B = float(self.model.to_work(logb, w))
                out[c, k] = max(B - prev, 0.0)
                prev = max(prev, B)
        step = (geo.utc0 + t) % 4                              # this step's arrivals are real: drop them and earlier
        out[:, 0] *= (3 - step) / 4.0
        return out

    def _bundle(self, power, dur, slack, release, work):
        return {'power_w': np.asarray(power, float), 'dur': np.asarray(dur, float),
                'slack': np.full(len(dur), float(np.floor(np.median(slack)))),
                'release': np.full(len(dur), float(release)), 'work': float(work)}

    def hour_steps(self, geo, t, a):
        """Episode steps of hour a after the current one (a = 0: the rest of the current hour after this step) at
        which jobs can still arrive: the episode stops arrivals `drain_steps` before its end (a fixed property of the
        evaluation, not information about the future), so forecast work is not planned for after that."""
        step = (geo.utc0 + t) % 4
        start = t - step + 4 * a
        n_arr = geo.horizon - geo.drain_steps
        return [s for s in range(max(start, t + 1), start + 4) if s < n_arr]

    def bundles(self, geo, t, nb):
        """{nb + 3 * a + c: bundle} for hour a (0 = the rest of the current hour .. 11) and slack class c: one bundle
        per hour, so the LP sees when the work comes (empty bundles omitted)."""
        step = (geo.utc0 + t) % 4
        h = self.trace_hour(geo, t)
        n_hours = max(WINDOWS)
        out = {}
        if self.mode == 'step_median':
            return self._step_bundles(geo, t, nb, h)
        if self.mode == 'step_median_jobs':
            return self._step_jobs(geo, t, nb, h)
        if self.mode == 'step_median_class':
            return self._class_bundles(geo, t, nb, h)
        if self.mode == 'oracle':
            lo, hi = np.searchsorted(geo.arrival, [t + 1, t - step + 4 * n_hours])
            jobs = np.arange(lo, hi)
            jobs = jobs[~geo.rigid[jobs]]
            slack = geo.latest_start - geo.arrival
            cls = np.searchsorted(self.edges, slack[jobs], side='right')
            dh = (geo.arrival[jobs] - t + step) // 4                  # 0 = the rest of the current hour
            for a in range(n_hours):
                for c in range(3):
                    j = jobs[(cls == c) & (dh == a)]
                    if not len(j):
                        continue
                    rel = max(int(geo.arrival[j].min()) - t, 1)
                    out[nb + 3 * a + c] = self._bundle(geo.power_w[j], geo.dur[j], slack[j], rel,
                                                       np.sum(geo.power_w[j] * geo.dur[j]))
        else:
            seg_work = self.segment_work(geo, t) * self.factor       # (3, segments), hour 0 already partial
            tr = self.trace
            for k, (a0, a1) in enumerate(SEGMENTS):
                for a in range(a0, a1):
                    steps = self.hour_steps(geo, t, a)
                    if not steps:
                        continue
                    full = 3 - step if a == 0 else 4                  # steps the segment's work was counted for
                    keep = len(steps) / full if full else 0.0
                    rel = steps[0] - t
                    idx_h = np.flatnonzero(np.isin(self.hour, [h + a - 24 * d for d in range(1, self.mix_days + 1)]))
                    for c in range(3):
                        w = seg_work[c, k] / (a1 - a0) * keep            # the segment's work split evenly
                        if w <= 0:
                            continue
                        idx = idx_h[self.cls[idx_h] == c]
                        if not len(idx):
                            continue
                        assert np.all(self.hour[idx] < h), 'forecast job shapes must come from the past'
                        p, d = tr['power_w'][idx], tr['dur_steps'][idx]
                        alpha = w / float(np.sum(p * d))
                        out[nb + 3 * a + c] = self._bundle(p * alpha, d, (self.sla - 1.0) * d, rel, w)
        self.stats['bundles'] += len(out)
        self.stats['work_total'] += float(sum(b['work'] for b in out.values()))
        return out

    def hourly_median(self, h):
        """(3, 12) median work (trace scale) per class arriving in hours h .. h + 11, from the hourly forecaster issued
        at the last full hour h - 1 (leads 1..12; leads between its anchors interpolated)."""
        from forecast.workload import HOURS
        o = h - 1
        if self._on_training_days(o):
            raise ValueError(f'forecast targets of origin hour {o} fall on the forecaster\'s training block days')
        P = self.hourly.predict(self.W, [self._alias(o)])[0]            # (3, leads, Q) log
        work = self.hourly.to_work(P[:, :, self.hourly.models[0].quantile_index(0.5)])  # (3, leads)
        leads = np.arange(1, max(WINDOWS) + 1)
        return np.stack([np.interp(leads, HOURS, work[c]) for c in range(3)])

    def _step_bundles(self, geo, t, nb, h):
        """One bundle per future step and class: the hour's median work / 4 at each of its steps (x the copy factor),
        shaped like the jobs of that class and hour on the previous days, released at that step."""
        hw = self.hourly_median(h) * self.factor
        tr = self.trace
        out = {}
        for a in range(max(WINDOWS)):
            steps = self.hour_steps(geo, t, a)
            if not steps:
                continue
            idx_h = np.flatnonzero(np.isin(self.hour, [h + a - 24 * d for d in range(1, self.mix_days + 1)]))
            for c in range(3):
                w = hw[c, a] / 4.0
                idx = idx_h[self.cls[idx_h] == c]
                if w <= 0 or not len(idx):
                    continue
                assert np.all(self.hour[idx] < h), 'forecast job shapes must come from the past'
                p, d = tr['power_w'][idx], tr['dur_steps'][idx]
                alpha = w / float(np.sum(p * d))
                for s in steps:
                    out[nb + 3 * (s - t) + c] = self._bundle(p * alpha, d, (self.sla - 1.0) * d, s - t, w)
        self.stats['bundles'] += len(out)
        self.stats['work_total'] += float(sum(b['work'] for b in out.values()))
        return out

    def _class_bundles(self, geo, t, nb, h):
        """Option 1: the per-step forecast of a slack class over the whole 12 h as ONE bundle (id nb + c): its jobs
        keep their step's release and slack, so the LP still sees when the work comes (one class per release step
        inside the site LPs), but the class has a single share per site, so the joint LP / the dual price it once."""
        steps = self._step_bundles(geo, t, nb, h)               # {nb + 3 * offset + c: bundle}
        out = {}
        for c in range(3):
            parts = [b for k, b in sorted(steps.items()) if (k - nb) % 3 == c]
            if not parts:
                continue
            out[nb + c] = {f: np.concatenate([p[f] for p in parts]) for f in ('power_w', 'dur', 'slack', 'release')}
            out[nb + c]['work'] = float(sum(p['work'] for p in parts))
        self.stats['bundles'] += len(out) - len(steps)          # count the class bundles, not the per-step ones
        return out

    def _step_jobs(self, geo, t, nb, h):
        """No bundling: the same per-step median work, realized as INDIVIDUAL forecast jobs. For each future step
        and class, real jobs of that class and hour on the previous 7 days are drawn (without replacement, a fixed
        random order per (episode step, step, class), independent of the simulator's random state) until their work
        reaches the step's forecast; each is one bundle (its own class and routing shares in the joint LP) with its
        own power, duration, slack and release."""
        hw = self.hourly_median(h) * self.factor
        tr = self.trace
        out = {}
        n = 0
        for c in range(3):
            # a running balance of forecast work along the steps: a job is placed at a step once the balance covers at
            # least half of it, so the jobs' total follows the forecast even when one step's work is smaller than a job
            balance, drawn, order = 0.0, 0, None
            for a in range(max(WINDOWS)):
                steps = self.hour_steps(geo, t, a)
                if not steps:
                    continue
                idx_h = np.flatnonzero(np.isin(self.hour, [h + a - 24 * d for d in range(1, self.mix_days + 1)]))
                idx = idx_h[self.cls[idx_h] == c]
                if not len(idx):
                    continue
                assert np.all(self.hour[idx] < h), 'forecast job shapes must come from the past'
                order = np.random.default_rng([int(geo.utc0 + t), a, c]).permutation(idx)   # this hour's job mix
                drawn = 0
                for s in steps:
                    balance += hw[c, a] / 4.0
                    while True:
                        j = order[drawn % len(order)]
                        wj = tr['power_w'][j] * tr['dur_steps'][j]
                        if balance < 0.5 * wj:
                            break
                        d = tr['dur_steps'][j]
                        out[nb + n] = self._bundle([tr['power_w'][j]], [d], [(self.sla - 1.0) * d], s - t, wj)
                        balance -= wj
                        drawn += 1
                        n += 1
        self.stats['bundles'] += len(out)
        self.stats['work_total'] += float(sum(b['work'] for b in out.values()))
        return out
