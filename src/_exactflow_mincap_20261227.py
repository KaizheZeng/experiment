# -*- coding: utf-8 -*-
"""Min-cap 版本 of exactflow SP/EP cell-lock completion (20261227).

Difference from `_exactflow_sp_ep_20261223.py`: the rule quota vector is capped by the
original slot quota, b <- min(Lk, b), so the baseline constraints of Definition 10 stay in
force (review 10.0 priority 3).  The rule's own Qbar fill also uses the capped quotas.

Output: results_exactflow_mincap_20261227/all_configs.csv
Columns: seed, m, config, iteration, sp_cflow, sp_cflow_alloc, ep_cflow, ep_cflow_alloc, elapsed_s
Coverage: multiseed (5 seeds x 8 layouts x 14 points, m=100) + fleet (6 m x 8 layouts x 14 points, seed 2222)
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np

os.environ.update(dict(
    LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
    LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))

HERE = Path(__file__).resolve().parent
GRID = list(range(0, 50, 4)) + [49]
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']
MS = [10, 20, 40, 60, 80, 100]
SEEDS = [2222, 3333, 4444, 5555, 6666]
COLS = ['seed', 'm', 'config', 'iteration',
        'sp_cflow', 'sp_cflow_alloc', 'ep_cflow', 'ep_cflow_alloc', 'elapsed_s']


def build(fam, m):
    if fam == 'uniform':
        from morph import at_knob
        w, _ = at_knob(m=m, family='uniform')
        return w, 'custom'
    from morph_std import make_std
    w, _ = make_std(fam, m)
    return w, fam


def complete_fixed(Q, T0, L, La, TB, TC, it):
    from scale_solvers import solve_flow
    rem_TB = TB.astype(int) - T0.sum(axis=(0, 2)).astype(int)
    rem_L = np.maximum(L.astype(int) - T0.sum(axis=0).astype(int), 0)
    rem_La = La.astype(int) - T0.sum(axis=1).astype(int)
    rem_TC = TC.astype(int) - T0.sum(axis=(1, 2)).astype(int)
    assert rem_TB.min() >= 0 and rem_La.min() >= 0 and rem_TC.min() >= 0
    Q2 = Q.copy()
    Q2[T0 == 1] = 0.0
    r = solve_flow(Q2, rem_L, rem_La, rem_TB, rem_TC, it)
    return float((T0 * Q).sum() + r['sigma']), int(T0.sum() + r['alloc'])


def one(payload):
    seed, m, fam, it = payload
    from scale_common import build_dataset, generate_La_ik_iterative
    from run_commit_control import _ratecard_quota, _even_quota
    from sp_solver import _contract_fill
    from ep_solver import _fill_by_history

    w, shape = build(fam, m)
    ds = build_dataset(m, shape, 0.0, custom_w=w, seed=seed, verbose=False)
    Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
    Qbar = Q.mean(axis=2)
    buy = np.minimum(L, _ratecard_quota(TB, Q.mean(axis=0), 8))
    ev = np.minimum(L, _even_quota(TB, 8))
    La, _ = generate_La_ik_iterative(
        it, ds['play_ratios'], ds['role_num'], 8, seed,
        min_per_slot=0, allnum_mode='big')
    TC = np.maximum(np.floor(La.sum(axis=1) * 1.0).astype(int), 1)

    t0 = time.time()
    T_sp_c = _contract_fill(buy, La, TC, Qbar_ij=Qbar)
    T_ep_c = _fill_by_history(Qbar, ev, TB, La, TC)
    sp_c, sp_ca = complete_fixed(Q, T_sp_c, L, La, TB, TC, it)
    ep_c, ep_ca = complete_fixed(Q, T_ep_c, L, La, TB, TC, it)
    return dict(seed=seed, m=m, config=fam, iteration=it + 1,
                sp_cflow=sp_c, sp_cflow_alloc=sp_ca,
                ep_cflow=ep_c, ep_cflow_alloc=ep_ca,
                elapsed_s=time.time() - t0)


def load_done(path):
    import pandas as pd
    if not path.exists():
        return set(), []
    d = pd.read_csv(path, encoding='utf-8-sig')
    if d.empty:
        return set(), []
    done = {(int(a), int(b), str(c), int(e) - 1)
            for a, b, c, e in zip(d['seed'], d['m'], d['config'], d['iteration'])}
    return done, d.to_dict('records')


def save(path, recs):
    import pandas as pd
    df = pd.DataFrame(recs)
    for c in COLS:
        if c not in df:
            df[c] = float('nan')
    df = df[COLS].sort_values(['seed', 'm', 'config', 'iteration'])
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    os.replace(tmp, path)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-seconds', type=float, default=3000)
    args = ap.parse_args()
    keys = set()
    for s in SEEDS:
        for fam in FAMS:
            for it in GRID:
                keys.add((s, 100, fam, it))
    for m in MS:
        for fam in FAMS:
            for it in GRID:
                keys.add((2222, m, fam, it))
    path = HERE.parent / 'results' / 'exactflow_mincap_20261227' / 'all_configs.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    done, recs = load_done(path)
    tasks = sorted(k for k in keys if k not in done)
    print('[mincap] total %d, done %d, todo %d, %d workers' %
          (len(keys), len(keys & done), len(tasks), args.workers), flush=True)
    if not tasks:
        print('[mincap] all done')
        return 0
    import multiprocessing as mp
    t0 = time.time()
    n_done = 0
    pool = mp.Pool(processes=args.workers)
    try:
        for rec in pool.imap_unordered(one, tasks, chunksize=1):
            recs.append(rec)
            n_done += 1
            if n_done % 16 == 0:
                save(path, recs)
                el = time.time() - t0
                print('  [%d/%d] %.0fs ETA %.0fs' %
                      (n_done, len(tasks), el, el / n_done * (len(tasks) - n_done)), flush=True)
            if (time.time() - t0) >= args.max_seconds:
                break
    finally:
        pool.terminate()
        pool.join()
    print('[mincap] saved %d rows, left %d' %
          (len(save(path, recs)), len(tasks) - n_done), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
