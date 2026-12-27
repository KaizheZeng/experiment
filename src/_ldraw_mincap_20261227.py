# -*- coding: utf-8 -*-
"""2A: sensitivity to the budget-vector draw L, min-cap protocol.

Generates 5 alternative L vectors with the same generator as data/L_values.csv
(Beta(4,2) on [1,10] + N(0,0.8), clip/round, floor 3 at 1 and 2, x1.25, round),
plus the baseline seed 2222 (verified identical to L_values.csv), and solves
JOA (flow), SP/EP (min-cap cell-lock exact flow), CG (R=5, best-of-four freeze),
and LR (3000 price recovery) on uniform m=100, 14 ramp points.
"""
import os, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
SEEDS=[101,202,303,404,505]
GRID=list(range(0,50,4))+[49]
OUT=HERE.parent/'results'/'ldraw_20261227'; OUT.mkdir(exist_ok=True)

def gen_L0(seed,size=182):
    rng=np.random.default_rng(seed)
    _=rng.lognormal(mean=2.0,sigma=0.7,size=size)
    Lc=1.0+9.0*rng.beta(a=4,b=2,size=size)
    n=rng.normal(0.0,0.8,size=size)
    L=np.round(np.clip(Lc+n,1,10)).astype(int); L=np.clip(L,1,10)
    mc=max(3,int(0.005*size)); idx=np.argsort(np.clip(Lc+n,1,10))
    for val in (1,2):
        cnt=int((L==val).sum())
        if cnt<mc:
            for i in [i for i in idx if L[i]>val][:mc-cnt]: L[i]=val
    return L

def complete_fixed(Q,T0,L,La,TB,TC,it):
    from scale_solvers import solve_flow
    rem_TB=TB.astype(int)-T0.sum(axis=(0,2)).astype(int)
    rem_L=np.maximum(L.astype(int)-T0.sum(axis=0).astype(int),0)
    rem_La=La.astype(int)-T0.sum(axis=1).astype(int)
    rem_TC=TC.astype(int)-T0.sum(axis=(1,2)).astype(int)
    Q2=Q.copy(); Q2[T0==1]=0.0
    r=solve_flow(Q2,rem_L,rem_La,rem_TB,rem_TC,it)
    return float((T0*Q).sum()+r['sigma']), int(T0.sum()+r['alloc'])

def one(seed):
    import scale_common as sc
    from morph import at_knob
    from scale_common import generate_La_ik_iterative
    from scale_solvers import solve_flow, greedy_fill, SOLVERS, solve_lr
    from sp_solver import _ratecard_quota, _contract_fill
    from ep_solver import _fill_by_history
    from run_commit_control import _even_quota
    L0=gen_L0(seed)
    orig=sc.load_L_ad
    sc.load_L_ad=lambda data: L0.copy()
    try:
        w,_=at_knob(m=100,family='uniform')
        ds=sc.build_dataset(100,'custom',0.0,custom_w=w,verbose=False)
    finally:
        sc.load_L_ad=orig
    Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']; Qbar=Q.mean(axis=2)
    bsp=np.minimum(L,_ratecard_quota(TB,Q.mean(axis=0),8)); bep=np.minimum(L,_even_quota(TB,8))
    rows=[]
    for it in GRID:
        La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,2222,min_per_slot=0,allnum_mode='big')
        TC=La.sum(axis=1).astype(int)
        # JOA
        rj=solve_flow(Q,L,La,TB,TC,it); joa=float(rj['sigma'])
        # SP/EP mincap cell-lock
        Tsp=_contract_fill(bsp,La,TC,Qbar_ij=Qbar); ssp,asp=complete_fixed(Q,Tsp,L,La,TB,TC,it)
        Tep=_fill_by_history(Qbar,bep,TB,La,TC); sep,aep=complete_fixed(Q,Tep,L,La,TB,TC,it)
        # CG R=5 + greedy top-up freeze
        rc=SOLVERS['cg'](Q,L,La,TB,TC,it,max_rounds=5)
        Tc=greedy_fill(rc['T'],Q,L,La,TB,TC); cg=float((Tc*Q).sum())
        # LR 3000 price recovery
        rl=solve_lr(Q,L,La,TB,TC,it,rounds=3000,recover='price'); Tlr=greedy_fill(rl['T'],Q,L,La,TB,TC); lr=float((Tlr*Q).sum())
        rows.append(dict(ldraw=seed,iteration=it+1,joa=joa,sp=ssp,ep=sep,cg=cg,lr=lr,
                         alloc_joa=int(rj['alloc']),alloc_sp=asp,alloc_ep=aep))
        print('ldraw %d it %d joa %.1f cg %.1f lr %.1f sp %.1f ep %.1f'%(seed,it+1,joa,cg,lr,ssp,sep),flush=True)
    return rows

def main():
    allrows=[]
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs={ex.submit(one,s):s for s in SEEDS}
        for fu in as_completed(futs):
            rr=fu.result(); allrows.extend(rr)
            import pandas as pd
            df=pd.DataFrame(allrows).sort_values(['ldraw','iteration'])
            df.to_csv(OUT/'all_configs.csv',index=False,encoding='utf-8-sig')
            print('saved after',futs[fu],len(df),flush=True)
    print('done',len(allrows))

if __name__=='__main__':
    main()
