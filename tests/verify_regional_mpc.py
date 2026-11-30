"""Checks for the regional MPC (geo_mpc_regional.py), after 8 warm-up steps of merit routing:

1. n5 (one site per region): the regional joint LP has the same optimal value as the site-level joint LP of
   ForecastMPCPolicy (option 1), and the regional routing shares equal the site-level ones.
2. n20 (some regions pool 2 sites): every region's pooled view keeps the region's capacity, battery and jobs (running
   and queued), and its pooled energy lines are the sum of its sites' lines.

    python tests/verify_regional_mpc.py
"""
import os
import random
import sys
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.optimize import linprog

from geo_job_baselines import JobRouter
from geo_jobs import GeoJobsDC
from geo_lp_oracle import battery_params
from geo_mpc_forecast import ForecastMPCPolicy
from geo_mpc_regional import RegionalMPCPolicy, RegionView
from geo_scenarios import site_configs


def warm_geo(scenario, steps=8, seed=1):
    geo = GeoJobsDC({'sites': site_configs(scenario, year=2023), 'month': 6, 'days_per_episode': 1,
                     'target_util': 0.5, 'routing': 'site_queue'})
    random.seed(seed)
    np.random.seed(seed)
    geo.reset()
    r = JobRouter('merit')
    r.reset(geo)
    for _ in range(steps):
        geo.step({'route': r.route(geo), 'starts': None, 'sites': None})
    return geo


def solve_joint(pol, geo):
    groups = pol._bundles(geo)
    groups = {**groups, **pol.future.bundles(geo, geo.t, len(pol.edges) + 1)}
    lps, bids, c, A_ub, b_ub, A_eq, b_eq, bounds, iphi, off = pol.joint_lp(geo, groups)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    assert res.status == 0, res.message
    return res.fun, res.x[iphi]


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    return ok


def main():
    kw = dict(window_h=24, levels=4, admission='latest', future_arrivals='step_median_class')
    ok = True

    geo = warm_geo('n5')
    site, reg = ForecastMPCPolicy(**kw), RegionalMPCPolicy(**kw)
    site.reset(geo)
    reg.reset(geo)
    assert len(reg.members) == geo.n_sites
    v_site, phi_site = solve_joint(site, geo)
    v_reg, phi_reg = solve_joint(reg, geo)
    ok &= check('n5: regional LP value = site LP value', abs(v_reg - v_site) <= 1e-6 * max(1.0, abs(v_site)),
                f'{v_reg:.6g} vs {v_site:.6g}')
    order = reg.region[np.arange(geo.n_sites)]          # region index of each site
    ok &= check('n5: regional routing shares = site shares', np.allclose(phi_reg[order], phi_site, atol=1e-6))

    geo = warm_geo('n20')
    reg = RegionalMPCPolicy(**kw)
    reg.reset(geo)
    bp = battery_params(geo)
    for r, m in enumerate(reg.members):
        if len(m) < 2:
            continue
        view = RegionView(geo, m)
        vb = battery_params(view)[0]
        good = (np.isclose(view.cap_w[0], geo.cap_w[m].sum())
                and all(np.isclose(vb[k], sum(bp[i][k] for i in m)) for k in ('cap_kwh', 'p_kwh', 'lo_kwh', 'hi_kwh',
                                                                               'soc0_kwh'))
                and set(view.running().tolist()) == set(np.concatenate([geo.running(int(i)) for i in m]).tolist())
                and set(view.queue().tolist()) == set(np.concatenate([geo.queue(int(i)) for i in m]).tolist()))
        lp = reg._region_lp(geo, r)
        W, t = lp.W, geo.t
        lines = np.sum([reg._lines_window(int(i), t, W)[0] for i in m], axis=0)
        good &= np.allclose(lp.l_slope, lines)
        # pooled committed load (W) = sum of the sites' committed loads
        site_w = sum(reg._site_lp(geo, int(i)).R_util * geo.cap_w[i] for i in m)
        good &= np.allclose(lp.R_util * view.cap_w[0], site_w)
        ok &= check(f'n20: region {reg.region_names[r]} ({len(m)} sites) pooled correctly', good)
    print('ALL PASS' if ok else 'SOME CHECKS FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
