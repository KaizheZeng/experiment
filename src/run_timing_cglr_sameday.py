# -*- coding: utf-8 -*-
"""Supplement S8: same-batch CG/LR timing at m=100 uniform, t=25, 3 repeats."""
import os, time, json
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from pathlib import Path
HERE=Path(__file__).resolve().parent
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_cg, solve_lr_price, greedy_fill
import psutil
try:
    psutil.Process().cpu_affinity(list(range(12)))
except Exception:
    pass
print('affinity', psutil.Process().cpu_affinity(), flush=True)
m=100; w,_=at_knob(m=m,family='uniform'); ds=build_dataset(m,'custom',0.0,custom_w=w,verbose=False)
Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']; it=24
La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,RANDOM_SEED,min_per_slot=0,allnum_mode='big')
TC=La.sum(axis=1).astype(int)
recs=[]
for rep in range(3):
    for R in [1,5,10]:
        t0=time.perf_counter(); r=solve_cg(Q,L,La,TB,TC,it,max_rounds=R); dt=time.perf_counter()-t0
        T1=greedy_fill(r['T'],Q,L,La,TB,TC)
        recs.append(dict(rep=rep+1,method='cg',setting='R=%d'%R,sec=dt,sigma_raw=r['sigma'],sigma_after=float((T1*Q).sum()),alloc=int(T1.sum()),status=r.get('cg_finish','')))
        print('rep%d CG R=%d %.2fs raw %.2f after %.2f fin=%s'%(rep+1,R,dt,r['sigma'],float((T1*Q).sum()),r.get('cg_finish','')),flush=True)
    for rr in [300,3000]:
        t0=time.perf_counter(); r=solve_lr_price(Q,L,La,TB,TC,it,rounds=rr); dt=time.perf_counter()-t0
        T1=greedy_fill(r['T'],Q,L,La,TB,TC)
        recs.append(dict(rep=rep+1,method='lr',setting='%d'%rr,sec=dt,sigma_raw=r['sigma'],sigma_after=float((T1*Q).sum()),alloc=int(T1.sum()),status=''))
        print('rep%d LR %d %.2fs raw %.2f after %.2f'%(rep+1,rr,dt,r['sigma'],float((T1*Q).sum())),flush=True)
    pd.DataFrame(recs).to_csv(HERE/'..'/'results'/'timing_20261228'/'timing_cglr_20261228.csv',index=False,encoding='utf-8-sig')
print('DONE')
