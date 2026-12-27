# -*- coding: utf-8 -*-
"""Table VIII under the min-cap protocol, five-seed reporting (20261227).

Reads:
  results_multiseed/all_configs.csv        (jom, cg; seed 2222..6666)
  results_multiseed_lr3k/all_configs.csv   (lr 3000)
  results_exactflow_mincap_20261227/all_configs.csv (sp, ep cell-lock exact-flow completion)
Writes results_mincap_20261227/table8_5seed.csv and prints the table + per-seed losses.
"""
import os
import sys
from pathlib import Path

os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))

import numpy as np
import pandas as pd
from scipy import stats as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from morph import at_knob
from morph_std import make_std
from scale_common import build_dataset

SEEDS = [2222, 3333, 4444, 5555, 6666]
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']


def build(fam):
    if fam == 'uniform':
        w, _ = at_knob(m=100, family='uniform')
        return w, 'custom'
    w, shape = make_std(fam, 100)
    return w, fam


def trap(g, col):
    g = g.sort_values('iteration')
    t = g.iteration.values.astype(float)
    return float(np.trapezoid(g[col].values.astype(float), t) / (t[-1] - t[0]))


# ceilings D(seed, fam) = sum_j min(L_j, sum_k L_jk)
ceil = {}
for seed in SEEDS:
    for fam in FAMS:
        w, shape = build(fam)
        ds = build_dataset(100, shape, 0.0, custom_w=w, seed=seed, verbose=False)
        L, TB = ds['L_jk'], ds['TotalBudget_j']
        ceil[(seed, fam)] = int(np.minimum(TB, L.sum(axis=1)).sum())
print('ceilings distinct:', sorted(set(ceil.values())))

ms = pd.read_csv(HERE.parent / 'results' / 'multiseed' / 'all_configs.csv')
lr = pd.read_csv(HERE.parent / 'results' / 'multiseed_lr3k' / 'all_configs.csv')
ex = pd.read_csv(HERE.parent / 'results' / 'exactflow_mincap_20261227' / 'all_configs.csv')
ms = ms[ms.m == 100]; lr = lr[lr.m == 100]; ex = ex[ex.m == 100]

rows = []
for seed in SEEDS:
    for fam in FAMS:
        def pick(df, meth=None, col='sigma'):
            q = df[(df.seed == seed) & (df.config == fam)]
            if meth is not None:
                q = q[q.method == meth]
            return q
        r = dict(seed=seed, config=fam, ceiling=ceil[(seed, fam)])
        r['jom'] = trap(pick(ms, 'jom'), 'sigma')
        r['cg'] = trap(pick(ms, 'cg'), 'sigma')
        r['lr'] = trap(pick(lr, 'lr'), 'sigma')
        r['sp'] = trap(pick(ex), 'sp_cflow')
        r['ep'] = trap(pick(ex), 'ep_cflow')
        specs = {'jom': (ms, 'jom', 'alloc'), 'cg': (ms, 'cg', 'alloc'),
                 'lr': (lr, 'lr', 'alloc'), 'sp': (ex, None, 'sp_cflow_alloc'),
                 'ep': (ex, None, 'ep_cflow_alloc')}
        for k, (dfk, methk, colk) in specs.items():
            last = pick(dfk, methk, colk).sort_values('iteration').iloc[-1]
            r[k + '_ful'] = 100.0 * last[colk] / ceil[(seed, fam)]
        rows.append(r)
df = pd.DataFrame(rows)
for m in ['cg', 'lr', 'sp', 'ep']:
    df[m + '_loss'] = 100.0 * (1.0 - df[m] / df['jom'])

print('\n=== per-seed mean losses (8 layouts each) ===')
for m in ['cg', 'lr', 'sp', 'ep']:
    ps = df.groupby('seed')[m + '_loss'].mean()
    print(m, np.round(ps.values, 2), 'mean %.3f sd %.3f' % (ps.mean(), ps.std(ddof=1)))

print('\n=== five-seed table ===')
out = []
for name, m in [('JOA', None), ('CG', 'cg'), ('LR', 'lr'), ('SP', 'sp'), ('EP', 'ep')]:
    if m is None:
        sig = df['jom'].mean(); loss = 0.0; ci = np.nan; ful = df['jom_ful'].mean(); full = int((df['jom_ful'] >= 99.999).sum())
    else:
        sig = df[m].mean(); loss = df[m + '_loss'].mean()
        ps = df.groupby('seed')[m + '_loss'].mean()
        ci = st.t.ppf(0.975, 4) * ps.std(ddof=1) / np.sqrt(5)
        ful = df[m + '_ful'].mean(); full = int((df[m + '_ful'] >= 99.999).sum())
    out.append(dict(arch=name, mean_sigma=sig, loss=loss, ci=ci, ful=ful, n_full=full))
out = pd.DataFrame(out)
print(out.round(2).to_string(index=False))
out.to_csv(HERE.parent / 'results' / 'mincap_20261227' / 'table8_5seed.csv', index=False)
df.to_csv(HERE.parent / 'results' / 'mincap_20261227' / 'table8_instances.csv', index=False)
print('\nsaved')
