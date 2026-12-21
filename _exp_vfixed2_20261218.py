# -*- coding: utf-8 -*-
import os, sys
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_flow, greedy_fill
from run_commit_control import _ratecard_quota, _even_quota, _fill_by_day_sp, _fill_by_day_ep
from sp_solver import _contract_fill
from ep_solver import _fill_by_history

m = 100
w, _ = at_knob(m=m, family='uniform')
ds = build_dataset(m, 'custom', 0.0, custom_w=w, verbose=False)
Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
Q_jk = Q.mean(axis=0); Qbar = Q.mean(axis=2)
buy = _ratecard_quota(TB, Q_jk, 8); ev = _even_quota(TB, 8)
grid = list(range(0, 50, 4)) + [49]
rows = []
for it in grid:
    La, all_num = generate_La_ik_iterative(it, ds['play_ratios'], ds['role_num'], 8, RANDOM_SEED, min_per_slot=0, allnum_mode='big')
    TC = La.sum(axis=1).astype(int)
    # policies (contract-only and with deployed greedy top-up)
    T_sp_contract = _contract_fill(buy, La, TC, Qbar_ij=Qbar)
    T_sp_deploy = greedy_fill(T_sp_contract, Q, L, La, TB, TC)
    T_sp_q = _fill_by_day_sp(buy, La, TC, Q)
    T_sp_q_deploy = greedy_fill(T_sp_q, Q, L, La, TB, TC)
    T_ep_contract = _fill_by_history(Qbar, ev, TB, La, TC)
    T_ep_deploy = greedy_fill(T_ep_contract, Q, L, La, TB, TC)
    T_ep_q = _fill_by_day_ep(ev, La, TC, Q)
    T_ep_q_deploy = greedy_fill(T_ep_q, Q, L, La, TB, TC)
    # fixed exact flows
    f_sp = solve_flow(Q, buy, La, TB, TC, it)
    f_ep = solve_flow(Q, ev, La, TB, TC, it)
    f_joa = solve_flow(Q, L, La, TB, TC, it)
    rows.append(dict(t=it+1,
        joa=f_joa['sigma'],
        sp_contract=float((T_sp_contract*Q).sum()), sp_deploy=float((T_sp_deploy*Q).sum()),
        sp_q_contract=float((T_sp_q*Q).sum()), sp_q_deploy=float((T_sp_q_deploy*Q).sum()),
        ep_contract=float((T_ep_contract*Q).sum()), ep_deploy=float((T_ep_deploy*Q).sum()),
        ep_q_contract=float((T_ep_q*Q).sum()), ep_q_deploy=float((T_ep_q_deploy*Q).sum()),
        sp_fixed=f_sp['sigma'], ep_fixed=f_ep['sigma'],
        sp_fixed_alloc=f_sp['alloc'], ep_fixed_alloc=f_ep['alloc'], joa_alloc=f_joa['alloc']))
df = pd.DataFrame(rows)
def trap(s):
    t = df.t.values.astype(float); return float(np.trapezoid(s.values.astype(float), t)/(t[-1]-t[0]))
print(df.round(2).to_string(index=False))
print()
for c in df.columns:
    if c!='t': print('%-15s %.4f' % (c, trap(df[c])))
