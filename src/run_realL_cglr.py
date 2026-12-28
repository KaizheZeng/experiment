# -*- coding: utf-8 -*-
"""Half-real L: CG (5 rounds) and LR (3000 steps) at the 14 ramp points, uniform m=100."""
import os, sys
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from morph import at_knob
import scale_common as sc
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_flow, solve_cg, solve_lr_price, greedy_fill

m = 100
w, _ = at_knob(m=m, family='uniform')
ds0 = build_dataset(m, 'custom', 0.0, custom_w=w, verbose=False)
TB0 = ds0['TotalBudget_j'].copy()
t = pd.read_csv(os.path.join(HERE, '..', 'data', 'topsis_scores', 'scores_pivot_table_fed.csv'))
cats = t['category_second'].astype(int).values
cd = pd.read_csv(os.environ.get('RAW_TENREC_CSV', os.path.join(HERE, '..', 'data', '_external', 'cold_data_0.3.csv')), usecols=['category_second'])
vc = cd['category_second'].value_counts()
freq = np.array([int(vc.get(c, 0)) for c in cats], dtype=float)
order = np.argsort(freq, kind='stable')
TB_real = np.empty(182, dtype=int); TB_real[order] = np.sort(TB0)
sc.AD_BUDGET_SCALE = 1.0
sc.load_L_ad = lambda data: TB_real.copy()
ds = build_dataset(m, 'custom', 0.0, custom_w=w, verbose=False)
Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']

rows = []
for it in list(range(0, 50, 4)) + [49]:
    La, _ = generate_La_ik_iterative(it, ds['play_ratios'], ds['role_num'], 8, RANDOM_SEED,
                                     min_per_slot=0, allnum_mode='big')
    TC = La.sum(axis=1).astype(int)
    j = solve_flow(Q, L, La, TB, TC, it)
    r = solve_cg(Q, L, La, TB, TC, it, max_rounds=5)
    T1 = greedy_fill(r['T'], Q, L, La, TB, TC)
    cg = float((T1 * Q).sum())
    r2 = solve_lr_price(Q, L, La, TB, TC, it, rounds=3000)
    T2 = greedy_fill(r2['T'], Q, L, La, TB, TC)
    lr = float((T2 * Q).sum())
    rows.append(dict(t=it + 1, joa=float(j['sigma']), cg=cg, lr=lr))
    print('t=%2d JOA %.2f CG5 %.2f LR3000 %.2f' % (it + 1, j['sigma'], cg, lr), flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, '..', 'results', 'realL_20261228', 'realL_cglr.csv'), index=False, encoding='utf-8-sig')
tt = df.t.values.astype(float)
tr = lambda y: float(np.trapezoid(y, tt) / (tt[-1] - tt[0]))
J = tr(df.joa.values); C = tr(df.cg.values); Lr = tr(df.lr.values)
print('JOA %.2f CG %.2f (loss %.2f%%) LR %.2f (loss %.2f%%)' % (J, C, 100 * (1 - C / J), Lr, 100 * (1 - Lr / J)))
