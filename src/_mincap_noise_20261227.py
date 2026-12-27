import os, sys
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25', LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
from pathlib import Path
HEREOUT=Path(__file__).resolve().parent.parent/'results'/'mincap_20261227'
HEREOUT.mkdir(exist_ok=True)
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_flow
from run_commit_control import _ratecard_quota, _even_quota
from sp_solver import _contract_fill
from ep_solver import _fill_by_history
def complete_fixed(Q,T0,L,La,TB,TC,it):
    rem_TB=TB.astype(int)-T0.sum(axis=(0,2)).astype(int)
    rem_L=np.maximum(L.astype(int)-T0.sum(axis=0).astype(int),0)
    rem_La=La.astype(int)-T0.sum(axis=1).astype(int)
    rem_TC=TC.astype(int)-T0.sum(axis=(1,2)).astype(int)
    Q2=Q.copy(); Q2[T0==1]=0.0
    r=solve_flow(Q2,rem_L,rem_La,rem_TB,rem_TC,it)
    return float((T0*Q).sum()+r['sigma'])
m=100; w,_=at_knob(m=m,family='uniform'); ds=build_dataset(m,'custom',0.0,custom_w=w,verbose=False)
Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']; it=49
La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,RANDOM_SEED,min_per_slot=0,allnum_mode='big')
TC=La.sum(axis=1).astype(int)
rows=[]
for delta in [0.05,0.10,0.15]:
    for seed in [101,202]:
        rng=np.random.default_rng(seed)
        Qp=np.clip(Q*(1+rng.uniform(-delta,delta,Q.shape)),1e-6,1.0)
        Qbar=Qp.mean(axis=2)
        buy=np.minimum(L,_ratecard_quota(TB,Qp.mean(axis=0),8)); ev=np.minimum(L,_even_quota(TB,8))
        T0sp=_contract_fill(buy,La,TC,Qbar_ij=Qbar); T0ep=_fill_by_history(Qbar,ev,TB,La,TC)
        sp=complete_fixed(Qp,T0sp,L,La,TB,TC,it); ep=complete_fixed(Qp,T0ep,L,La,TB,TC,it)
        joa=solve_flow(Qp,L,La,TB,TC,it)['sigma']
        rows.append(dict(delta=delta,seed=seed,joa=joa,sp=sp,ep=ep,sp_loss=100*(joa-sp)/joa,ep_loss=100*(joa-ep)/joa))
df=pd.DataFrame(rows); df.to_csv(HEREOUT/'noise_mincap.csv',index=False); print(df.round(2).to_string(index=False))
for mth in ['sp_loss','ep_loss']: print(mth, 'min %.2f max %.2f'%(df[mth].min(),df[mth].max()))
