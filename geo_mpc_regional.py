"""Regional (hierarchical) rolling MPC on forecasts only: a scalable central baseline for the dual.

The central MPC (geo_mpc_forecast.ForecastMPCPolicy) routes with one joint LP over all N sites, so its size grows with
N. Sites in the same region share carbon intensity and weather (geo_scenarios: N sites go round R regions), so the
obvious way to make it scale is to plan over REGIONS instead of sites:

Stage 1 (routing), every 15 min: one joint LP over the R regions (R = 15 for the dcc scenarios, whatever N is).
    Each region is one virtual site (RegionView), built by pooling its sites:
        capacity      sum of the sites' IT capacities (W); a job's size is its power / that sum
        jobs          every running and queued job of every site of the region
        energy        lines = sum over the sites of each site's lines at the same anchor load (geo_lp_oracle
                      TANGENT_LOADS); a valid lower bound on the region's IT + cooling energy when its sites run at
                      the same utilization (exact at the anchors)
        battery       capacities, power limits, usable windows and stored energy summed
        CI, weather   the region's (shared by its sites); same forecasts as ForecastMPCPolicy (CI forecaster median,
                      yesterday's weather)
    plus this step's arrivals and the forecast future-arrival bundles (default 'step_median_class', as option 1),
    with routing shares phi[r, b], sum_r phi[r, b] = 1. The LP is ForecastMPCPolicy's with N replaced by R.

Disaggregation (inside a region): the region's target, phi[r, b] x work_b, is split among its sites in proportion to
their capacity (the pooled model assumes equal utilization). Each arrival goes to the region with the most target left,
and inside it (within='share', default) to the site with the most of its own share left, or (within='merit') to the
site with the lowest marginal CO2 now. Only sites where the job fits are eligible (the admission test of IndexPolicy),
so a full site's work spills to its neighbours; once every target is met, merit routing over all sites.

Stage 2 (execution): unchanged. Every site re-plans its own queue, battery and setpoint with its own LP (in parallel
with workers > 1), as for every other planner, so only routing differs.

What it gives up: the pooled region ignores packing and load imbalance between its sites, and sites of different
efficiency (variants) inside a region are averaged. Those are the losses the comparison with the site-level MPC and
the dual measures.
"""
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from geo_index import SiteLP
from geo_mpc_forecast import CI_MODEL_DIR, ForecastMPCPolicy

WITHIN = ('share', 'merit')


def site_regions(geo):
    """(region of each site (N,) as an index into `names`, names). Region = the location's middle field."""
    names, idx = [], []
    for cfg in geo.site_configs:
        reg = cfg['location'].split(':')[1]
        if reg not in names:
            names.append(reg)
        idx.append(names.index(reg))
    return np.array(idx, dtype=np.int64), names


class RegionView:
    """The parts of GeoJobsDC that SiteLP reads, for one region pooled into a single site (index 0)."""

    def __init__(self, geo, members):
        self._geo, self.members = geo, np.asarray(members, dtype=np.int64)
        self.trace, self.end_step, self.latest_start, self.dur = geo.trace, geo.end_step, geo.latest_start, geo.dur
        self.cap = geo.cap
        cap_w = float(geo.cap_w[self.members].sum())
        self.cap_w = np.array([cap_w])
        self.size = (np.asarray(geo.power_w, dtype=float) / cap_w)[:, None]      # (n_jobs, 1)
        bats = [geo.sites[i].bat_env.battery for i in self.members]
        cap_mwh = sum(b.capacity for b in bats)
        w = np.array([b.capacity for b in bats]) / max(cap_mwh, 1e-12)
        self.sites = [SimpleNamespace(bat_env=SimpleNamespace(battery=SimpleNamespace(
            capacity=cap_mwh, power_mw=sum(b.power_mw for b in bats),
            eff_charge=float(np.dot(w, [b.eff_charge for b in bats])),
            eff_discharge=float(np.dot(w, [b.eff_discharge for b in bats])),
            soc_min=float(np.dot(w, [b.soc_min for b in bats])), soc_max=float(np.dot(w, [b.soc_max for b in bats])),
            current_load=sum(b.current_load for b in bats))))]

    def running(self, i=0):
        return np.sort(np.concatenate([self._geo.running(int(k)) for k in self.members]))

    def queue(self, i=0):
        q = np.concatenate([self._geo.queue(int(k)) for k in self.members])
        return q[np.argsort(self.latest_start[q], kind='stable')]


class RegionalMPCPolicy(ForecastMPCPolicy):
    """Joint LP over regions (stage 1), per-site LPs (stage 2); see the module docstring."""

    def __init__(self, ci_model_dir=CI_MODEL_DIR, within='share', workers=1, **kw):
        kw.setdefault('future_arrivals', 'step_median_class')
        if within not in WITHIN:
            raise ValueError(f'within must be one of {WITHIN}, got {within!r}')
        self.within = within
        ForecastMPCPolicy.__init__(self, ci_model_dir=ci_model_dir, per_job=False, workers=workers, **kw)

    def reset(self, geo):
        ForecastMPCPolicy.reset(self, geo)
        self.region, self.region_names = site_regions(geo)
        R = len(self.region_names)
        self.members = [np.flatnonzero(self.region == r) for r in range(R)]
        cap_r = np.array([geo.cap_w[m].sum() for m in self.members])
        self.cap_frac = geo.cap_w / cap_r[self.region]           # a site's part of its region's capacity
        self.target_r = None
        self.stats.update({'n_regions': R, 'region_lp_build_s': []})

    # ---------------------------------------------------------------------------------------------------------------
    def _region_lp(self, geo, r, bundle=None):
        """Region r pooled into one SiteLP (forecast CI of the region, summed forecast energy lines)."""
        t = geo.t
        m = self.members[r]
        span = int(np.ceil(geo.trace['max_dur_steps'])) + 1
        W = int(min(self.H + span, self.T - t))
        i0 = int(m[0])                                             # sites of a region share CI and weather
        ci = self.ci[i0].copy()
        ci[t:t + W] = self._ci_window(i0, t, W)
        sl, ic = self.lines[0][m].sum(axis=0), self.lines[1][m].sum(axis=0)
        win = [self._lines_window(int(i), t, W) for i in m]
        sl[t:t + W] = np.sum([w[0] for w in win], axis=0)
        ic[t:t + W] = np.sum([w[1] for w in win], axis=0)
        return SiteLP(RegionView(geo, m), 0, t, self.H, ci, (sl, ic), geo.cap - self.cap_margin, bundle=bundle)

    def joint_lp(self, geo, groups):
        """JointMPCPolicy.joint_lp over regions: (region lps, bundle ids, c, A_ub, b_ub, A_eq, b_eq, bounds, iphi,
        offsets), iphi (R, B)."""
        R, bids = len(self.members), list(groups)
        B = len(bids)
        t0 = time.time()
        lps = [self._region_lp(geo, r, bundle=[groups[b] for b in bids]) for r in range(R)]
        self.stats['region_lp_build_s'].append(time.time() - t0)
        off = np.cumsum([0] + [lp.c_obj.size for lp in lps])
        nphi = R * B
        nvar = off[-1] + nphi
        iphi = off[-1] + np.arange(nphi).reshape(R, B)
        c = np.zeros(nvar)
        eq_blocks, ub_blocks, b_eq, b_ub, bounds = [], [], [], [], []
        phi_rows, phi_cols = [], []
        row = 0
        for r, lp in enumerate(lps):
            c[off[r]:off[r + 1]] = lp.objective(None)
            eq_blocks.append(lp.A_eq)
            ub_blocks.append(lp.A_ub)
            b_eq.append(lp.rhs(0.0))
            b_ub.append(lp.b_ub)
            bounds.append(lp.bounds)
            for c_idx in np.flatnonzero(lp.is_bundle):
                phi_rows.append(row + c_idx)
                phi_cols.append(iphi[r, lp.bid[c_idx]])
            row += lp.A_eq.shape[0]
        A_eq = sp.block_diag(eq_blocks, format='csr')
        A_eq = sp.hstack([A_eq, sp.csr_matrix((A_eq.shape[0], nphi))], format='csr')
        A_eq = A_eq + sp.csr_matrix((-np.ones(len(phi_rows)), (phi_rows, phi_cols)), shape=A_eq.shape)
        link = sp.csr_matrix((np.ones(nphi), (np.tile(np.arange(B), R), iphi.reshape(-1))), shape=(B, nvar))
        A_eq = sp.vstack([A_eq, link], format='csr')
        b_eq = np.concatenate(b_eq + [np.ones(B)])
        A_ub = sp.block_diag(ub_blocks, format='csr')
        A_ub = sp.hstack([A_ub, sp.csr_matrix((A_ub.shape[0], nphi))], format='csr')
        bounds = np.vstack(bounds + [np.c_[np.zeros(nphi), np.ones(nphi)]])
        return lps, bids, c, A_ub, np.concatenate(b_ub), A_eq, b_eq, bounds, iphi, off

    def _replan(self, geo):
        t0 = time.time()
        self._replan_regional(geo)
        self.stats.setdefault('stage1_s', []).append(time.time() - t0)

    def _replan_regional(self, geo):
        """Stage 1: the regional joint LP; sets the per-region targets of this step's arrivals. The site plans are
        not taken from it (no per-site solution): stage 2 re-plans every site after routing."""
        t = geo.t
        self.stats['replans'] += 1
        self.acc[:] = 0.0
        self.curves = {}
        groups = self._bundles(geo)
        if not groups:
            self.target_r = None
            return
        nb = len(self.edges) + 1
        if self.future is not None:
            groups = {**groups, **self.future.bundles(geo, t, nb)}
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
            self.target_r = None                     # this step's jobs are new: no stale target applies; merit
            return
        phi = res.x[iphi]
        self.work = {b: groups[b]['work'] for b in bids if b < nb}
        self.target_r = np.zeros((len(self.members), nb))
        for k, b in enumerate(bids):
            if b >= nb:
                continue                             # a forecast bundle: shapes the plan, routes nothing
            self.target_r[:, b] = phi[:, k] * groups[b]['work']
            for i in range(geo.n_sites):
                self.curves[(i, b)] = True           # so that route() counts the work it sends (self.acc)
        self.last_phi = {b: phi[:, k] for k, b in enumerate(bids)}
        self.last_duals = {b: float(res.eqlin.marginals[-len(bids) + k]) for k, b in enumerate(bids)}

    def _index(self, i, b, extra_work):
        """Routing key (lower first): the region's remaining target share, then, inside the region, the site's
        remaining share of it (within='share') or its marginal CO2 now (within='merit'); past the region's target,
        merit over all sites."""
        if self.target_r is None or b not in self.work:
            return None
        r = self.region[i]
        w = self.work[b]
        rem_r = self.target_r[r, b] - self.acc[self.members[r], b].sum() - extra_work
        if rem_r < 0:
            return 1e6 + self.A[i, self._t]
        if self.within == 'share':
            tie = -(self.target_r[r, b] * self.cap_frac[i] - self.acc[i, b]) / w
        else:
            a = self.A[:, self._t]
            tie = a[i] / max(float(np.abs(a).max()), 1e-30)
        return -rem_r / w + 1e-6 * tie
