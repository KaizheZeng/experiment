# -*- coding: utf-8 -*-
"""2C: add 5 new seeds (7777, 8888, 9999, 11111, 12121) to the Table VIII
five-seed protocol, m=100, 8 layouts, 14 ramp points, min-cap exact-flow.

Methods: JOA (flow optimum), CG (R=5 + greedy top-up freeze), LR (3000, price
recovery), SP/EP (min-cap cell-lock exact flow).  Combined with the existing
five seeds via _tab8_mincap_20261227.py-style loader. Output:
results_seeds10_20261227/new_seeds.csv
"""
import os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
SEEDS=[7777,8888,9999,11111,12121]
FAMS=['uniform','normal','lognormal','groups','gamma','tiered','kbig','zipf']
GRID=list(range(0,50,4))+[49]
OUT=HERE.parent/'results'/'seeds10_20261227'; OUT.mkdir(exist_ok=True)

def build(fam,m=100):
    if fam=='uniform':
        from morph import at_knob
        w,_=at_knob(m=m,family='uniform'); return w,'custom'
    from morph_std import make_std
    w,s=make_std(fam,m); return w,fam

def complete_fixed(Q,T0,L,La,TB,TC,it):
    from scale_solvers import solve_flow
    rem_TB=TB.astype(int)-T0.sum(axis=(0,2)).astype(int)
    rem_L=np.maximum(L.astype(int)-T0.sum(axis=0).astype(int),0)
    rem_La=La.astype(int)-T0.sum(axis=1).astype(int)
    rem_TC=TC.astype(int)-T0.sum(axis=(1,2)).astype(int)
    Q2=Q.copy(); Q2[T0==1]=0.0
    r=solve_flow(Q2,rem_L,rem_La,rem_TB,rem_TC,it)
    return float((T0*Q).sum()+r['sigma']), int(T0.sum()+r['alloc'])

def one(payload):
    seed,fam=payload
    from scale_common import build_dataset, generate_La_ik_iterative
    from scale_solvers import solve_flow, greedy_fill, SOLVERS, solve_lr
    from sp_solver import _ratecard_quota, _contract_fill
    from ep_solver import _fill_by_history
    from run_commit_control import _even_quota
    w,shape=build(fam)
    ds=build_dataset(100,shape,0.0,custom_w=w,seed=seed,verbose=False)
    Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']; Qbar=Q.mean(axis=2)
    ceiling=int(np.minimum(TB,L.sum(axis=1)).sum())
    bsp=np.minimum(L,_ratecard_quota(TB,Q.mean(axis=0),8)); bep=np.minimum(L,_even_quota(TB,8))
    rows=[]
    for it in GRID:
        La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,seed,min_per_slot=0,allnum_mode='big')
        TC=La.sum(axis=1).astype(int)
        rj=solve_flow(Q,L,La,TB,TC,it)
        Tsp=_contract_fill(bsp,La,TC,Qbar_ij=Qbar); ssp,asp=complete_fixed(Q,Tsp,L,La,TB,TC,it)
        Tep=_fill_by_history(Qbar,bep,TB,La,TC); sep,aep=complete_fixed(Q,Tep,L,La,TB,TC,it)
        rc=SOLVERS['cg'](Q,L,La,TB,TC,it,max_rounds=5)
        Tc=greedy_fill(rc['T'],Q,L,La,TB,TC); cg=float((Tc*Q).sum()); acg=int(Tc.sum())
        rl=solve_lr(Q,L,La,TB,TC,it,rounds=3000,recover='price'); Tlr=greedy_fill(rl['T'],Q,L,La,TB,TC); lr=float((Tlr*Q).sum()); alr=int(Tlr.sum())
        rows.append(dict(seed=seed,m=100,config=fam,iteration=it+1,ceiling=ceiling,
                         jom=float(rj['sigma']),alloc_jom=int(rj['alloc']),
                         cg=cg,alloc_cg=acg,lr=lr,alloc_lr=alr,
                         sp_cflow=ssp,alloc_sp=asp,ep_cflow=sep,alloc_ep=aep))
    return seed,fam,rows

def main():
    import pandas as pd
    allrows=[]
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs=[ex.submit(one,(s,f)) for s in SEEDS for f in FAMS]
        done=0
        for fu in as_completed(futs):
            s,f,rr=fu.result(); allrows.extend(rr); done+=1
            df=pd.DataFrame(allrows).sort_values(['seed','config','iteration'])
            df.to_csv(OUT/'new_seeds.csv',index=False,encoding='utf-8-sig')
            print(f'[seeds10] {done}/40 last={s},{f} rows={len(df)}',flush=True)

if __name__=='__main__': main()
