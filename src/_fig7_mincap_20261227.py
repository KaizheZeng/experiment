# -*- coding: utf-8 -*-
"""Fig. 7 score-construction sensitivity under the 10.2 min-cap exact-flow protocol.

Only SP/EP cells change: quotas b <- min(Lk, b); the rule fill uses Qbar; the rest of the
day is completed by exact flow on the original L (Cells + flow of Table III).  JOA and
CG/LR are unchanged and reused from exp_Q_sensitivity/{sensitivity,cglr}.csv.

Output: results_mincap_20261227/q_sensitivity_mincap.csv
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.update(dict(
    LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
    LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
GRID = list(range(0, 50, 4)) + [49]
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']
VARIANTS = ['base', 'random', 'reversed', 'equal', 'click', 'read', 'like']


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
    variant, fam = payload
    import scale_common as sc
    from exp_Q_sensitivity_20261207 import build_raw, variant_scores
    from run_commit_control import _ratecard_quota, _even_quota
    from sp_solver import _contract_fill
    from ep_solver import _fill_by_history
    from morph_std import make_std

    base, raw = build_raw()
    qs = variant_scores(variant, base, raw)
    orig = sc.load_base
    orig_qjk = sc.generate_ad_period_affinity_enhanced
    ref = {}

    def patched():
        data, pr, _ = orig()
        ref['data'] = data
        data = data.copy()
        data[[f'server_{i}_score_fed' for i in range(1, 11)]] = qs.T
        return data, pr, qs

    def patched_qjk(_data, *a, **kw):
        return orig_qjk(ref['data'], *a, **kw)

    sc.load_base = patched
    sc.generate_ad_period_affinity_enhanced = patched_qjk
    out = []
    try:
        if fam == 'uniform':
            from morph import at_knob
            w, shape = at_knob(m=100, family='uniform')
        else:
            w, shape = make_std(fam, 100)
        ds = sc.build_dataset(100, shape, 0.0, custom_w=w, seed=2222, verbose=False)
        Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
        Qbar = Q.mean(axis=2)
        bsp = np.minimum(L, _ratecard_quota(TB, Q.mean(axis=0), 8))
        bep = np.minimum(L, _even_quota(TB, 8))
        for it in GRID:
            La, _ = sc.generate_La_ik_iterative(it, ds['play_ratios'], ds['role_num'], 8,
                                                2222, min_per_slot=0, allnum_mode='big')
            TC = np.maximum(np.floor(La.sum(axis=1)).astype(int), 1)
            Tsp = _contract_fill(bsp, La, TC, Qbar_ij=Qbar)
            Tep = _fill_by_history(Qbar, bep, TB, La, TC)
            sp, spa = complete_fixed(Q, Tsp, L, La, TB, TC, it)
            ep, epa = complete_fixed(Q, Tep, L, La, TB, TC, it)
            out.append(dict(variant=variant, seed=2222, config=fam, iteration=it + 1,
                            sp_cflow=sp, ep_cflow=ep,
                            alloc_sp=spa, alloc_ep=epa))
    finally:
        sc.load_base = orig
        sc.generate_ad_period_affinity_enhanced = orig_qjk
    return out


def main():
    out_dir = HERE.parent / 'results' / 'mincap_20261227'
    out_dir.mkdir(exist_ok=True)
    path = out_dir / 'q_sensitivity_mincap.csv'
    tasks = [(v, f) for v in VARIANTS for f in FAMS]
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(one, t) for t in tasks]
        for k, fu in enumerate(as_completed(futs), 1):
            rows.extend(fu.result())
            print('[fig7] %d/%d' % (k, len(tasks)), flush=True)
    df = pd.DataFrame(rows).sort_values(['variant', 'config', 'iteration'])
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print('saved', path, df.shape)


if __name__ == '__main__':
    main()
