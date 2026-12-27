import os, sys
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25', LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))

import numpy as np, pandas as pd
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_flow
from sp_solver import _ratecard_quota, _contract_fill
from ep_solver import even_quota, _fill_by_history
from run_commit_control import _fill_by_day_sp, _fill_by_day_ep
def complete_fixed(Q,T0,L,La,TB,TC,it):
    rem_TB=TB.astype(int)-T0.sum(axis=(0,2)).astype(int)
    rem_L=np.maximum(L.astype(int)-T0.sum(axis=0).astype(int),0)
    rem_La=La.astype(int)-T0.sum(axis=1).astype(int)
    rem_TC=TC.astype(int)-T0.sum(axis=(1,2)).astype(int)
    Q2=Q.copy(); Q2[T0==1]=0.0
    r=solve_flow(Q2,rem_L,rem_La,rem_TB,rem_TC,it)
    return float((T0*Q).sum()+r['sigma']), int(T0.sum()+r['alloc'])
w,_=at_knob(m=100,family='uniform'); ds=build_dataset(100,'custom',0.0,custom_w=w,verbose=False)
Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']; Qbar=Q.mean(axis=2)
bsp=np.minimum(L,_ratecard_quota(TB,Q.mean(axis=0),8)); bep=np.minimum(L,even_quota(TB,8))
rows=[]
for it in list(range(0,50,4))+[49]:
    La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,RANDOM_SEED,min_per_slot=0,allnum_mode='big')
    TC=La.sum(axis=1).astype(int)
    for tag,T0 in [('sp_slot',_fill_by_day_sp(bsp,La,TC,Q)),('ep_slot',_fill_by_day_ep(bep,La,TC,Q)),
                   ('sp_qbar',_contract_fill(bsp,La,TC,Qbar_ij=Qbar)),('ep_qbar',_fill_by_history(Qbar,bep,TB,La,TC))]:
        s,a=complete_fixed(Q,T0,L,La,TB,TC,it)
        rows.append(dict(t=it+1,arm=tag,sigma=s,alloc=a))
df=pd.DataFrame(rows); df.to_csv(str(__import__('pathlib').Path(__file__).resolve().parent.parent/'results'/'mincap_20261227'/'s1b_cells.csv'),index=False)
t=df.t.unique().astype(float)
for arm,g in df.groupby('arm'):
    g=g.sort_values('t'); tr=np.trapezoid(g.sigma.values,t)/(t[-1]-t[0])
    print(arm,"trapz %.4f alloc50 %d loss %.2f%% commit %.2f"%(tr,g[g.t==50].alloc.iloc[0],100*(1-tr/985.5635),985.5635-tr))
