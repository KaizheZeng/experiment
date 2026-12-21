# -*- coding: utf-8 -*-
"""表 IV 的 V_fixed：固定 SP/EP 的 (j,k) 配额承诺，其余全部由精确流优化。
口径：uniform, m=100, seed 2222, 14 点网格，与 Table III/IV 同源。
输出 results_vfixed_20261218/*.csv
"""
import os, sys, json
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_flow, solve_jom
from run_commit_control import _ratecard_quota, _even_quota

m = 100
w, _ = at_knob(m=m, family='uniform')
ds = build_dataset(m, 'custom', 0.0, custom_w=w, verbose=True)
Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
buy = _ratecard_quota(TB, Q.mean(axis=0), 8)
ev = _even_quota(TB, 8)
print('TB sum', TB.sum(), 'buy sum', buy.sum(), 'ev sum', ev.sum(), 'L sum', L.sum())
recs = []
grid = list(range(0, 50, 4)) + [49]
for it in grid:
    La, all_num = generate_La_ik_iterative(it, ds['play_ratios'], ds['role_num'], 8, RANDOM_SEED,
                                           min_per_slot=0, allnum_mode='big')
    TC = np.maximum(np.floor(La.sum(axis=1) * 1.0).astype(int), 1)
    assert np.array_equal(La.sum(axis=1), TC)
    for tag, Luse in [('joa', L), ('sp_fixed', buy), ('ep_fixed', ev)]:
        r = solve_flow(Q, Luse, La, TB, TC, it)
        recs.append(dict(t=it + 1, arm=tag, sigma=r['sigma'], alloc=r['alloc'],
                         all_num=all_num, backend=r['backend'], elapsed=r['elapsed']))
        print('t=%2d %-9s sigma=%.4f alloc=%d' % (it + 1, tag, r['sigma'], r['alloc']), flush=True)
df = pd.DataFrame(recs)
out = HERE / 'results_vfixed_20261218'
out.mkdir(exist_ok=True)
df.to_csv(out / 'vfixed_uniform_m100.csv', index=False, encoding='utf-8-sig')
# trapezoid mean over t
for arm, g in df.groupby('arm'):
    g = g.sort_values('t'); t = g.t.values.astype(float); s = g.sigma.values
    print(arm, 'trap_mean %.4f' % (np.trapezoid(s, t) / (t[-1] - t[0])))
