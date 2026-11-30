"""The rolling LP (geo_mpc.JointMPCPolicy) planning on FORECASTS ONLY: no future carbon intensity, weather or arrivals
are read from the simulator.

    carbon intensity   per site, its region's direct CI forecaster (forecast/quantile.py SeriesQuantileModel, fitted on
                       2022: trained_models/forecast/ci/<region>_direct.npz), median, fed with the CI observed up to now;
                       the current step's CI is the measured one
    weather            the energy lines (IT + cooling energy vs load at the best setpoint) of a future step are those of
                       the weather at the same time on the most recent past day (forecast/weather.py Yesterday); the
                       current step uses the measured weather
    arrivals           future_arrivals = 'median' / 'q90' / ...: the workload forecaster (forecast/arrival_bundles.py)
    (job durations     still exact when a job arrives: no duration forecaster yet)

per_job=True plans every job on its own instead of in classes: each arriving job gets its own routing share at every
site (one LP bundle per job) and goes to the site with its largest share among those where it fits in time; each
queued job has its own start variables in the site LPs (SiteLP per_job).
"""
import os
import time

import numpy as np

from geo_index import LOADS_FAST, SiteLP
from geo_lp_oracle import envelope_lines
from geo_mpc import JointMPCPolicy

REPO = os.path.dirname(os.path.abspath(__file__))
CI_MODEL_DIR = os.path.join(REPO, 'trained_models', 'forecast', 'ci')
DAY = 96
HIST = 2 * DAY          # weather history kept before the episode (a 31 h window reaches back up to 2 days)


class ForecastInputs:
    """Mixin: the site LPs of an IndexPolicy-based planner are built from forecasts only (CI forecaster median,
    yesterday's weather for the energy lines). The planner calls _init_forecast in __init__ and _forecast_reset
    after its own reset; _site_lp and _ci_for replace the planner's."""

    def _init_forecast(self, ci_model_dir=CI_MODEL_DIR, per_job=False, workers=1):
        """workers > 1: per-site work in parallel (forked processes): the setup's energy lines, every step's site
        execution LPs (stage 2) and, for the dual, its per-site pricing LPs."""
        self.ci_model_dir, self.per_job, self.workers = ci_model_dir, bool(per_job), int(workers)

    def _ext_traces(self, geo):
        """Per site, CI / ambient / wet bulb from HIST steps before the episode to its end (the past is observed;
        the episode part is only used for the current step and the lagged 'yesterday' forecast)."""
        T = geo.horizon
        out = []
        for s in geo.sites:
            year = np.asarray(s.ci_m.carbon_smooth, dtype=float)
            t0c, t0w = s.ci_m.time_step, s.weather_m.time_step
            if t0c < 7 * DAY or t0w < HIST:
                raise ValueError('episode starts too early in the year for the forecasters\' history')
            out.append({'ci': year[t0c - HIST:t0c + T],
                        'amb': np.asarray(s.weather_m.temperature_data[t0w - HIST:t0w + T], dtype=float),
                        'wb': np.asarray(s.weather_m.wet_bulb_data[t0w - HIST:t0w + T], dtype=float),
                        'stpt': float(s.dc_env.raw_curr_stpt)})
        return out

    def _energy_lines(self, geo, traces):
        """Called by IndexPolicy.reset for the episode: computes the lines once for the extended span (HIST steps
        of past + the episode), per site in parallel, keeps them for the 'yesterday' forecast (lines_ext) and
        returns the episode part (its current step is what execution uses: the measured weather)."""
        import time
        from geo_index import IndexPolicy
        from geo_parallel import fork_map
        t0 = time.time()
        ext = self._ext_traces(geo)

        class _OneSite:
            def __init__(self, s):
                self.sites, self.n_sites = [s], 1

        def one(i):
            return IndexPolicy._energy_lines(self, _OneSite(geo.sites[i]), [ext[i]])

        res = fork_map(one, range(geo.n_sites), getattr(self, 'workers', 1))
        sl = np.stack([r[0][0] for r in res])
        ic = np.stack([r[1][0] for r in res])
        best = None if res[0][2] is None else np.stack([r[2][0] for r in res])
        self.lines_ext = (sl, ic)
        self.setup_lines_s = time.time() - t0
        return sl[:, HIST:], ic[:, HIST:], (None if best is None else best[:, HIST:])

    def _plan_only(self, geo):
        """Stage 2: every site's own LP (starts, battery, setpoint), in parallel when workers > 1."""
        import time
        from geo_index import IndexPolicy
        from geo_parallel import fork_map
        t0 = time.time()
        if getattr(self, 'workers', 1) <= 1:
            IndexPolicy._plan_only(self, geo)
        else:
            def one(i):
                lp = self._site_lp(geo, i)
                _, x = lp.solve(0.0, None)
                return self._make_plan(lp, x, geo.t) if x is not None else None
            self.plans = fork_map(one, range(geo.n_sites), self.workers)
            self.stats['lp_solves'] += geo.n_sites
        self.stats.setdefault('stage2_s', []).append(time.time() - t0)

    def _current_bundles(self, geo):
        """This step's real (not yet routed, non-rigid) arrivals by slack bucket, slack counted from now."""
        arr = geo.arrivals()
        arr = arr[~geo.rigid[arr]]
        slack = geo.latest_start[arr] - geo.t
        groups = {}
        for b in range(len(self.edges) + 1):
            m = self._bundle_of(slack) == b
            if m.any():
                groups[b] = {'jobs': arr[m], 'slack': slack[m], 'work': float(np.sum(geo.power_w[arr[m]] * geo.dur[arr[m]]))}
        return groups

    # ---------------------------------------------------------------------------------------------------------------
    def _forecast_reset(self, geo):
        from forecast.quantile import SeriesQuantileModel
        T = geo.horizon
        self.T = T
        self.ci_models, self.norm, self.ci_year, self.t0c = [], [], [], []
        models = {}
        for s, cfg in zip(geo.sites, geo.site_configs):
            region = cfg['location'].split(':')[1]
            if region not in models:
                models[region] = SeriesQuantileModel.load(os.path.join(self.ci_model_dir, f'{region}_direct.npz'))
            m = models[region]
            self.ci_models.append(m)
            self.norm.append(float(m.extra['norm']))
            self.ci_year.append(np.asarray(s.ci_m.carbon_smooth, dtype=float))
            self.t0c.append(s.ci_m.time_step)
        # energy lines of every step from HIST steps before the episode to its end (computed once in
        # _energy_lines, called by the planner's reset): a forecast for a future step reuses the lines of the same
        # time on the most recent past day
        assert hasattr(self, 'lines_ext'), '_energy_lines must have run in the planner reset'
        self.stats.update({'ci_forecast_s': 0.0, 'setup_lines_s': getattr(self, 'setup_lines_s', None)})
        self._ci_cache = {}

    def _ci_window(self, i, t, W, q=0.5):
        """(W,) CI at site i from episode step t: measured now, the forecaster's q-quantile after (g/kWh)."""
        import time
        key = (i, t, W, q)
        if key in self._ci_cache:
            return self._ci_cache[key]
        if len(self._ci_cache) > 50 * len(self.ci_models):
            self._ci_cache = {}
        t0 = time.time()
        idx = self.t0c[i] + t
        y = self.ci_year[i]
        m = self.ci_models[i]
        out = np.empty(W)
        out[0] = y[idx]
        if W > 1:
            out[1:] = m.forecast(y[:idx + 1] / self.norm[i], idx, W - 1, q=q) * self.norm[i]   # past only
        self.stats['ci_forecast_s'] += time.time() - t0
        self._ci_cache[key] = out
        return out

    def _lines_window(self, i, t, W):
        """(W, K) slopes and intercepts for steps t .. t + W - 1 from yesterday's weather (now: measured)."""
        tau = np.arange(W)
        lag = DAY * np.ceil(tau / DAY).astype(int)
        idx = HIST + t + tau - lag
        return self.lines_ext[0][i, idx], self.lines_ext[1][i, idx]

    def _site_lp(self, geo, i, bundle=None):
        t = geo.t
        span = int(np.ceil(geo.trace['max_dur_steps'])) + 1
        W = int(min(self.H + span, self.T - t))
        ci = self.ci[i].copy()                           # the episode's CI; only the window [t, t + W) is read,
        ci[t:t + W] = self._ci_window(i, t, W)           # and it is replaced by the forecast
        sl, ic = self.lines[0][i].copy(), self.lines[1][i].copy()
        sl[t:t + W], ic[t:t + W] = self._lines_window(i, t, W)
        return SiteLP(geo, i, t, self.H, ci, (sl, ic), geo.cap - self.cap_margin, bundle=bundle,
                      per_job=self.per_job)

    def _ci_for(self, geo, i, lp):
        return None                                      # the site LP already holds the forecast CI


class ForecastMPCPolicy(ForecastInputs, JointMPCPolicy):
    """The bundled (or per_job) rolling LP on forecasts only."""

    def __init__(self, ci_model_dir=CI_MODEL_DIR, per_job=False, workers=1, **kw):
        kw.setdefault('sigma24', 0.0)               # the noise model of JointMPCPolicy is not used
        JointMPCPolicy.__init__(self, **kw)
        self._init_forecast(ci_model_dir, per_job, workers)

    def reset(self, geo):
        JointMPCPolicy.reset(self, geo)
        self._forecast_reset(geo)

    # ---------------------------------------------------------------------------------------------------------------
    def _bundles(self, geo):
        if not self.per_job:
            return super()._bundles(geo)
        arr = geo.arrivals()
        arr = arr[~geo.rigid[arr]]
        return {('job', int(j)): {'jobs': np.array([j]), 'slack': np.array([geo.latest_start[j] - geo.t]),
                                  'work': float(geo.power_w[j] * geo.dur[j])} for j in arr}

    def _replan(self, geo):
        """Stage 1 (routing: the joint LP, one serial solve), timed as a whole (build + solve)."""
        t0 = time.time()
        out = super()._replan(geo) if not self.per_job else self._replan_per_job(geo)
        self.stats.setdefault('stage1_s', []).append(time.time() - t0)
        return out

    def _replan_per_job(self, geo):
        import time
        from scipy.optimize import linprog
        t = geo.t
        self.stats['replans'] += 1
        self.share = {}
        groups = self._bundles(geo)
        if not groups:
            return
        if self.future is not None:
            groups = {**groups, **self.future.bundles(geo, t, len(self.edges) + 1)}
        lps, bids, c, A_ub, b_ub, A_eq, b_eq, bounds, iphi, off = self.joint_lp(geo, groups)
        opts = {} if self.time_limit is None else {'time_limit': float(self.time_limit)}
        t0 = time.time()
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs', options=opts)
        dt = time.time() - t0
        self.stats['lp_solves'] += 1
        self.stats['lp_seconds'] += dt
        self.stats['joint_vars'].append(int(c.size))
        self.stats['joint_s'].append(dt)
        if res.status != 0:
            self.stats['timeouts'] += 1
            return
        phi = res.x[iphi]
        for k, b in enumerate(bids):
            if isinstance(b, tuple):                      # a real job: its planned share at every site
                self.share[b[1]] = phi[:, k]
        for i, lp in enumerate(lps):
            self.plans[i] = self._make_plan(lp, res.x[off[i]:off[i + 1]], t)

    def route(self, geo):
        """per_job: each arriving job (earliest latest start first) to the site with its largest planned share among
        the sites where it fits in time (as IndexPolicy.route checks it); merit if the LP gave it no share."""
        if not self.per_job:
            return super().route(geo)
        arr = geo.arrivals()
        out = np.full(len(arr), -1, dtype=np.int64)
        if len(arr) == 0:
            return out
        slack = geo.latest_start[arr] - geo.arrival[arr]
        n = int(np.ceil(slack.max() + geo.dur[arr].max())) + 2
        latest = self.admission == 'latest'
        load = np.stack([self._planned_load(geo, i, n) for i in range(geo.n_sites)])
        if latest:
            lat = np.stack([self._latest_profile(geo, i, n) for i in range(geo.n_sites)])
        share = getattr(self, 'share', {})
        for k in np.argsort(geo.latest_start[arr], kind='stable'):
            j = int(arr[k])
            last = int(max(np.floor(geo.latest_start[j] - geo.t + 1e-9), 0))
            span = int(np.ceil(geo.dur[j] - 1e-9))
            if geo.rigid[j]:
                i = int(geo.origin[j])
            else:
                fits = np.zeros(geo.n_sites, dtype=bool)
                for i in range(geo.n_sites):
                    if latest:
                        fits[i] = lat[i, last:last + span].max(initial=0.0) + geo.size[j, i] <= geo.cap + 1e-12
                    else:
                        win = np.lib.stride_tricks.sliding_window_view(load[i], span)[:last + 1].max(axis=1)
                        fits[i] = bool(np.any(win + geo.size[j, i] <= geo.cap + 1e-12))
                score = -share[j] if j in share else self.A[:, geo.t].copy()
                score = np.where(fits, score, np.inf)
                if np.isfinite(score).any():
                    i = int(np.argmin(score))
                elif latest:
                    i = int(np.argmin(lat[:, last:last + span].max(axis=1, initial=0.0)
                                      + geo.size[j, np.arange(geo.n_sites)]))
                else:
                    i = int(np.argmin(load[:, :last + 1].min(axis=1)))
            load[i, :span] += geo.size[j, i]
            if latest:
                lat[i, last:last + span] += geo.size[j, i]
            out[k] = i
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Decomposed planners on forecasts only
# ---------------------------------------------------------------------------------------------------------------------
from geo_dual import DualPolicy  # noqa: E402
from sufficiency.screen import ScreenedIndexPolicy  # noqa: E402


class ForecastDualPolicy(ForecastInputs, DualPolicy):
    """Price-coordinated routing (Dantzig-Wolfe, geo_dual.DualPolicy) on forecasts only, solving the SAME problem as
    ForecastMPCPolicy: every 15 min, this step's real arrivals + the per-step forecast bundles of the next 12 h; each
    site solves only its own LP (forecast CI and weather), a small master LP sets the prices. At convergence its
    routing is the joint LP's (ForecastMPCPolicy's). Forecast bundles get prices and shares but route nothing."""
    COORD_EVERY = 1
    ARRIVALS = 'current'

    def __init__(self, ci_model_dir=CI_MODEL_DIR, future_arrivals='step_median', warm='last', workers=1, **kw):
        kw.setdefault('sigma24', 0.0)
        DualPolicy.__init__(self, warm=warm, future_arrivals=future_arrivals, **kw)
        self._init_forecast(ci_model_dir, per_job=False, workers=workers)
        if self.workers > 1 and warm in ('index', 'both'):
            raise ValueError("the parallel dual supports warm='none' or 'last'")

    def reset(self, geo):
        DualPolicy.reset(self, geo)
        self._forecast_reset(geo)
        self.stats.update({'dw_wall_s': []})

    def coordinate(self, geo, groups):
        if self.workers <= 1:
            return DualPolicy.coordinate(self, geo, groups)
        return self._coordinate_parallel(geo, groups)

    def _coordinate_parallel(self, geo, groups):
        """DualPolicy.coordinate with the site work in persistent forked workers (geo_parallel.SiteWorkers): each
        worker builds its sites' pricing LPs once and solves them every round; only prices, costs and shares cross
        processes. Same proposals, same master (geo_dual._master), so the same result as the serial version."""
        from geo_dual import _master
        from geo_parallel import SiteWorkers, max_time
        N, bids = geo.n_sites, list(groups)
        B = len(bids)
        _DUAL.update(p=self, geo=geo, groups=groups, bids=bids)
        info = {'rounds': 0, 'gap': np.inf, 'site_s': 0.0, 'warm_s': 0.0, 'master_s': 0.0, 'converged': False,
                'wall_s': 0.0}
        n_lps = 0
        with SiteWorkers(self.workers, range(N), _dual_build) as W:
            def solve_all(lam):
                nonlocal n_lps
                t0 = time.time()
                r = W.call(_dual_solve, {i: lam for i in range(N)})
                info['wall_s'] += time.time() - t0
                info['site_s'] += max_time(r)
                n_lps += N
                return {i: out for i, (out, _) in r.items()}

            cols = [[] for _ in range(N)]                               # per site: (cost, phi, proposal id)
            first = solve_all(np.full(B, -1e12))                         # "take nothing"
            for i in range(N):
                cols[i].append(first[i] if first[i] is not None else (0.0, np.zeros(B), None))
            if self.warm in ('last', 'both'):
                lam0 = self._fill({b: self.last_lam[b] for b in bids if b in self.last_lam}, bids)
                if lam0 is not None:
                    for i, out in solve_all(lam0).items():
                        if out is not None:
                            cols[i].append(out)
            over = max(v for v, _ in W.call(_dual_over).values())
            M = self.big_m or 10.0 * max(over, 1.0, max(abs(c[0][0]) for c in cols))
            mu = sizes = lam = None

            def master():
                nonlocal mu, sizes, lam
                t0 = time.time()
                res, cur = _master(cols, B, M)
                info['master_s'] += time.time() - t0
                if res is None or res.status != 0:
                    self.stats['dw_master_fail'] += 1
                    self.stats['dw_master_msg'] = f't={geo.t} round {info["rounds"]}: {getattr(res, "message", "")}'
                    return None
                mu, sizes, lam = res.x, cur, res.eqlin.marginals[N:]
                return res

            added = 0
            for r in range(self.max_rounds):
                res = master()
                if res is None:
                    break
                sigma = res.eqlin.marginals[:N]
                master_val = float(res.fun)
                outs = solve_all(lam)
                red_sum, added = 0.0, 0
                for i in range(N):
                    out = outs[i]
                    if out is None:
                        continue
                    red = out[0] - lam @ out[1] - sigma[i]
                    red_sum += min(0.0, red)
                    if red < -1e-7 * max(1.0, abs(out[0])):
                        cols[i].append(out)
                        added += 1
                info['rounds'] = r + 1
                info['gap'] = -red_sum / max(abs(master_val), 1e-9)
                if added == 0 or info['gap'] <= self.gap_tol:
                    info['converged'] = True
                    break
            if not info['converged'] and added and info['rounds'] == self.max_rounds:
                master()
            phi = np.zeros((N, B))
            pid = {}
            k = 0
            for i, cs in enumerate(cols):
                cs = cs[:sizes[i]] if sizes is not None else cs[:1]
                m_i = mu[k:k + len(cs)] if mu is not None else np.ones(1)
                phi[i] = sum(w * c[1] for w, c in zip(m_i, cs))
                pid[i] = cs[int(np.argmax(m_i))][2]
                k += len(cs)
            info['unrouted'] = float(mu[-B:].sum()) if mu is not None else float(B)
            info['plans'] = {i: p for i, (p, _) in W.call(_dual_plan, pid).items()}
        info['site_lps'] = n_lps
        if lam is not None:
            self.last_lam.update({b: float(lam[k]) for k, b in enumerate(bids)})
        return bids, phi, None, None, info

    def _replan(self, geo):
        t1 = time.time()
        self._replan_dual(geo)
        self.stats.setdefault('stage1_s', []).append(time.time() - t1)

    def _replan_dual(self, geo):
        t = geo.t
        self.stats['replans'] += 1
        self.acc[:] = 0.0
        self.curves = {}
        nb = len(self.edges) + 1
        groups = self._bundles(geo)
        if not groups:
            self.target = None
            return
        if self.future is not None:
            groups = {**groups, **self.future.bundles(geo, t, nb)}
        t0 = time.time()
        bids, phi, lps, xs, info = self.coordinate(geo, groups)
        for k, v in (('dw_rounds', info['rounds']), ('dw_gap', info['gap']), ('dw_site_s', info['site_s']),
                     ('dw_master_s', info['master_s']), ('dw_total_s', time.time() - t0),
                     ('dw_unrouted', info['unrouted']), ('dw_site_lps', info['site_lps']),
                     ('dw_warm_s', info['warm_s']), ('dw_converged', info['converged'])):
            self.stats[k].append(v)
        self.work = {b: groups[b]['work'] for b in bids if b < nb}
        self.target = np.zeros((geo.n_sites, nb))
        for k, b in enumerate(bids):
            if b >= nb:
                continue                                 # a forecast bundle: priced and planned, routes nothing
            self.target[:, b] = phi[:, k] * groups[b]['work']
            for i in range(geo.n_sites):
                self.curves[(i, b)] = True
        self.last_phi = {b: phi[:, k] for k, b in enumerate(bids)}
        if lps is None:                                  # parallel: the workers made the plans
            self.stats['dw_wall_s'].append(info['wall_s'])
            for i, p in info['plans'].items():
                if p is not None:
                    self.plans[i] = p
            return
        for i, (lp, x) in enumerate(zip(lps, xs)):
            if x is not None:
                self.plans[i] = self._make_plan(lp, x[:lp.c_obj.size], t)


# per-coordination state the forked dual workers inherit, and their site functions (module level: sent by reference)
_DUAL = {}


def _dual_build(i):
    from geo_dual import SitePricing
    p, geo, groups, bids = _DUAL['p'], _DUAL['geo'], _DUAL['groups'], _DUAL['bids']
    lp = p._site_lp(geo, i, bundle=[groups[b] for b in bids])
    over = float(sum(lp.c_obj[lp.iv[c]] for c in np.flatnonzero(lp.is_bundle)))
    return {'sp': SitePricing(lp, None, bids), 'xs': [], 'over': over}


def _dual_solve(i, obj, lam):
    out = obj['sp'].solve(lam)
    if out is None:
        return None
    cost, phi, x = out
    obj['xs'].append(x)
    return cost, phi, len(obj['xs']) - 1


def _dual_over(i, obj, _):
    return obj['over']


def _dual_plan(i, obj, pid):
    if pid is None:
        return None
    lp = obj['sp'].lp
    return _DUAL['p']._make_plan(lp, obj['xs'][pid][:lp.c_obj.size], _DUAL['geo'].t)


class ForecastCI:
    """The CI source of ScreenedIndexPolicy (its self.fc) from the CI forecaster instead of truth + noise:
    'nominal' = the median, 'low' / 'high' = the 0.1 / 0.9 quantiles (screening's box). There is no real 'refined'
    forecast (the synthetic model shrank the true error); asking for one raises."""

    def __init__(self, policy):
        self.p = policy

    def window(self, i, t, n, kind='nominal'):
        q = {'nominal': 0.5, 'low': 0.1, 'high': 0.9}.get(kind)
        if q is None:
            raise ValueError(f'forecast kind {kind!r} has no forecast-only source (no refined CI forecast exists)')
        return self.p._ci_window(i, t, n, q)

    def sample(self, rng, i_list, t, n, refined=False):
        """One draw in each site's [q0.1, q0.9] box, shared within a region (as ForecastModel.sample)."""
        if refined:
            raise ValueError('no refined CI forecast exists')
        out, per_region = {}, {}
        for i in i_list:
            r = self.p.regions[i]
            if r not in per_region:
                per_region[r] = rng.uniform(-1.0, 1.0, n)
            lo, hi = self.window(i, t, n, 'low'), self.window(i, t, n, 'high')
            u = per_region[r]
            out[i] = np.exp(np.log(lo) + (u + 1) / 2 * (np.log(hi) - np.log(lo)))
        return out


class ForecastIndexPolicy(ForecastInputs, ScreenedIndexPolicy):
    """The index policy on forecasts only, every 15 min with this step's real arrivals: each site's cost curves (G
    levels per bundle) from its own LP with forecast CI and weather; arrivals go to the lowest index. No future
    arrivals (there is no joint LP to share them out). mode='screen': the box comes from the CI forecaster's
    0.1 / 0.9 quantiles, but refining boundary sites needs a better CI forecast, which does not exist: it raises."""
    COORD_EVERY = 1

    def __init__(self, ci_model_dir=CI_MODEL_DIR, mode='nominal', workers=1, **kw):
        ScreenedIndexPolicy.__init__(self, mode=mode, **kw)
        self._init_forecast(ci_model_dir, per_job=False, workers=workers)

    def reset(self, geo):
        ScreenedIndexPolicy.reset(self, geo)
        self._forecast_reset(geo)
        self.fc = ForecastCI(self)

    def _bundles(self, geo):
        return self._current_bundles(geo)
