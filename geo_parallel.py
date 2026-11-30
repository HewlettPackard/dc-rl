"""Parallel per-site work for the geo planners, with forked worker processes.

Workers are forked at the point of use, so they inherit the planner and simulator state (nothing large is pickled);
only small results come back. Each process should run single-threaded (OMP_NUM_THREADS=1).

    fork_map(fn, items, workers)    [fn(i) for i in items], in a fork pool (in order); serial if workers <= 1
    SiteWorkers(workers, sites, build)
        persistent workers, each owning a fixed block of sites: build(i) runs once per site in its worker and the
        object stays there; solve(arg_per_site) / call(...) run methods on those objects and return small results.
        Used by the price-coordinated dual: the site LPs are built once per coordination and solved every round.
"""
import multiprocessing as mp
import time
import traceback

import numpy as np

_G = {}


def _call(i):
    return _G['fn'](i)


MIN_ITEMS = 8   # below this, forking costs more than it saves (the site LPs are small): run serially


def fork_map(fn, items, workers):
    items = list(items)
    if workers <= 1 or len(items) < MIN_ITEMS:
        return [fn(i) for i in items]
    _G['fn'] = fn
    ctx = mp.get_context('fork')
    n = min(int(workers), len(items))
    with ctx.Pool(n) as pool:
        return pool.map(_call, items, chunksize=max(1, len(items) // (4 * n)))


def _worker_loop(conn, block, build):
    try:
        objs, info = {}, {}
        for i in block:
            objs[i] = build(i)
        conn.send(('ok', None))
        while True:
            cmd, arg = conn.recv()
            if cmd == 'exit':
                break
            if cmd == 'call':                   # arg = (fn, per-site args or None): fn(i, obj, a) for each site
                fn, per = arg
                out = {}
                for i in block:
                    t0 = time.time()
                    r = fn(i, objs[i], None if per is None else per.get(i))
                    out[i] = (r, time.time() - t0)
                conn.send(('ok', out))
    except Exception:
        conn.send(('error', traceback.format_exc()))
    finally:
        conn.close()


class SiteWorkers:
    def __init__(self, workers, sites, build):
        sites = list(sites)
        n = max(1, min(int(workers), len(sites)))
        self.blocks = [sites[k::n] for k in range(n)]
        ctx = mp.get_context('fork')
        self.procs, self.conns = [], []
        for block in self.blocks:
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child, block, build), daemon=True)
            p.start()
            child.close()
            self.procs.append(p)
            self.conns.append(parent)
        for c in self.conns:
            self._recv(c)

    @staticmethod
    def _recv(conn):
        status, val = conn.recv()
        if status != 'ok':
            raise RuntimeError(f'site worker failed:\n{val}')
        return val

    def call(self, fn, per_site=None):
        """{site: (fn(site, obj, per_site[site]), seconds)} over every site, run in the workers in parallel.
        fn must be a module-level function (it is sent by pickling its reference)."""
        for c, block in zip(self.conns, self.blocks):
            c.send(('call', (fn, None if per_site is None else {i: per_site[i] for i in block if i in per_site})))
        out = {}
        for c in self.conns:
            out.update(self._recv(c))
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(('exit', None))
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def max_time(results):
    """Slowest site's time in a SiteWorkers.call result (the ideal parallel time with one core per site)."""
    return max((t for _, t in results.values()), default=0.0)


def site_time_sum(results):
    return float(np.sum([t for _, t in results.values()]))
