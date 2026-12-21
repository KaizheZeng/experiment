# -*- coding: utf-8 -*-
"""Supplement S5: synthetic forecast-noise sensitivity at m=100,t=49 uniform (SP/EP and JOA)."""
import os
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
from pathlib import Path
HERE=Path(__file__).resolve().parent
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_flow, greedy_fill
from run_commit_control import _ratecard_quota, _even_quota, _fill_by_day_sp, _fill_by_day_ep

m=100; w,_=at_knob(m=m,family='uniform'); ds=build_dataset(m,'custom',0.0,custom_w=w,verbose=False)
Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']; it=49
La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,RANDOM_SEED,min_per_slot=0,allnum_mode='big')
TC=La.sum(axis=1).astype(int)
Q_jk=Q.mean(axis=0); buy=_ratecard_quota(TB,Q_jk,8); ev=_even_quota(TB,8)
rows=[]
for delta in [0.05,0.10,0.15]:
    for seed in [101,202]:
        rng=np.random.default_rng(seed)
        Qp=np.clip(Q*(1+rng.uniform(-delta,delta,Q.shape)),1e-6,1.0)
        # rebuild policies on Qp
        Qpbar=Qp.mean(axis=2); Qp_jk=Qp.mean(axis=0); buy=_ratecard_quota(TB,Qp_jk,8)
        Tsp=greedy_fill(_fill_by_day_sp(buy,La,TC,Qp),Qp,L,La,TB,TC)
        Tep=greedy_fill(_fill_by_day_ep(ev,La,TC,Qp),Qp,L,La,TB,TC)
        joa=solve_flow(Qp,L,La,TB,TC,it)['sigma']
        rows.append(dict(delta=delta, seed=seed, joa=joa, sp=float((Tsp*Qp).sum()), ep=float((Tep*Qp).sum()),
                         sp_loss_pct=100*(joa-(Tsp*Qp).sum())/joa, ep_loss_pct=100*(joa-(Tep*Qp).sum())/joa))
df=pd.DataFrame(rows)
print(df.round(2).to_string(index=False))
print(df.groupby('delta')[['sp_loss_pct','ep_loss_pct']].agg(['min','max','mean']).round(2))
df.to_csv(HERE/'results_vfixed_20261218/noise_uniform_m100_t49.csv',index=False,encoding='utf-8-sig')
