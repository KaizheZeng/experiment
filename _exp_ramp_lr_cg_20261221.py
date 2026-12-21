# -*- coding: utf-8 -*-
"""Supplement S9: LR recovery protocols across all 14 ramp points (8-layout avg) + CG protocols on uniform ramp."""
import os, time
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
from pathlib import Path
HERE=Path(__file__).resolve().parent
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_lr, solve_cg, solve_flow
FAMS=['uniform','normal','lognormal','groups','gamma','tiered','kbig','zipf']
GRID=list(range(0,50,4))+[49]
def build(fam,m):
    if fam=='uniform':
        from morph import at_knob
        w,_=at_knob(m=m,family='uniform'); return w,'custom'
    from morph_std import make_std
    w,_=make_std(fam,m); return w,fam
# ---------- Part 1: LR seq fresh (fast, rounds=1; seq recovery uses raw Q) ----------
rows=[]
for fam in FAMS:
    w,shape=build(fam,100); ds=build_dataset(100,shape,0.0,custom_w=w,verbose=False)
    Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']
    for it in GRID:
        La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,RANDOM_SEED,min_per_slot=0,allnum_mode='big')
        TC=La.sum(axis=1).astype(int)
        r=solve_lr(Q,L,La,TB,TC,it,rounds=1,recover='seq')
        rows.append(dict(config=fam,t=it+1,sigma_seq=r['sigma']))
        print('LRseq t%2d %-9s %.2f'%(it+1,fam,r['sigma']),flush=True)
pd.DataFrame(rows).to_csv(HERE/'results_vfixed_20261218'/'lr_seq_ramp_20261221.csv',index=False,encoding='utf-8-sig')
print('LR seq done',flush=True)
# ---------- Part 2: CG protocols on uniform ramp ----------
recs=[]
w,_=build('uniform',100); ds=build_dataset(100,'custom',0.0,custom_w=w,verbose=False)
Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']
for it in GRID:
    La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,RANDOM_SEED,min_per_slot=0,allnum_mode='big')
    TC=La.sum(axis=1).astype(int)
    joa=solve_flow(Q,L,La,TB,TC,it)['sigma']
    t0=time.time(); r=solve_cg(Q,L,La,TB,TC,it,max_rounds=5); el=time.time()-t0
    sb=r.get('sigma_by_finish',{})
    row=dict(t=it+1,joa=joa,elapsed=el,best_finish=r.get('cg_finish'),sigma_best=r['sigma'])
    for k in ['price_dual','price_raw','pat_dual','pat_raw']:
        if k in sb: row[k]=sb[k]; row[k+'_loss']=100*(joa-sb[k])/joa
    recs.append(row)
    print('CG t%2d %.1fs joa %.1f best %s %.1f'%(it+1,el,joa,r.get('cg_finish'),r['sigma']), {k:round(row.get(k+'_loss',-1),1) for k in ['price_dual','price_raw','pat_dual','pat_raw']},flush=True)
pd.DataFrame(recs).to_csv(HERE/'results_vfixed_20261218'/'cg_protocols_uniform_ramp_20261221.csv',index=False,encoding='utf-8-sig')
print('DONE')
