# -*- coding: utf-8 -*-
"""Supplement S1: fixed-placement (cells locked) exact completion numbers, same instance."""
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
from sp_solver import _contract_fill
from ep_solver import _fill_by_history

def complete_fixed(Q, T0, L, La, TB, TC, it):
    m,J,K=Q.shape
    rem_TB=TB.astype(int)-T0.sum(axis=(0,2)).astype(int)
    rem_L=np.maximum(L.astype(int)-T0.sum(axis=0).astype(int),0)
    rem_La=La.astype(int)-T0.sum(axis=1).astype(int)
    rem_TC=TC.astype(int)-T0.sum(axis=(1,2)).astype(int)
    assert rem_TB.min()>=0 and rem_La.min()>=0 and rem_TC.min()>=0
    Q2=Q.copy(); Q2[T0==1]=0.0
    r=solve_flow(Q2, rem_L, rem_La, rem_TB, rem_TC, it)
    return float((T0*Q).sum()+r['sigma']), int(T0.sum()+r['alloc'])

m=100
w,_=at_knob(m=m,family='uniform')
ds=build_dataset(m,'custom',0.0,custom_w=w,verbose=False)
Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']
Qbar=Q.mean(axis=2); Q_jk=Q.mean(axis=0)
buy=_ratecard_quota(TB,Q_jk,8); ev=_even_quota(TB,8)
grid=list(range(0,50,4))+[49]
rows=[]
for it in grid:
    La,allnum=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,RANDOM_SEED,min_per_slot=0,allnum_mode='big')
    TC=La.sum(axis=1).astype(int)
    T_sp_c=_contract_fill(buy,La,TC,Qbar_ij=Qbar)
    T_sp_cd=r'_dummy'
    sp_rule=greedy_fill(T_sp_c,Q,L,La,TB,TC)
    T_ep_c=_fill_by_history(Qbar,ev,TB,La,TC)
    ep_rule=greedy_fill(T_ep_c,Q,L,La,TB,TC)
    # slot-resolved initial fill variants
    T_sp_q=_fill_by_day_sp(buy,La,TC,Q); T_sp_qr=greedy_fill(T_sp_q,Q,L,La,TB,TC)
    T_ep_q=_fill_by_day_ep(ev,La,TC,Q); T_ep_qr=greedy_fill(T_ep_q,Q,L,La,TB,TC)
    spc,spa=complete_fixed(Q,T_sp_c,L,La,TB,TC,it)
    epc,epa=complete_fixed(Q,T_ep_c,L,La,TB,TC,it)
    spqc,spqa=complete_fixed(Q,T_sp_q,L,La,TB,TC,it)
    epqc,epqa=complete_fixed(Q,T_ep_q,L,La,TB,TC,it)
    rows.append(dict(t=it+1, sp_rule=float((sp_rule*Q).sum()), ep_rule=float((ep_rule*Q).sum()),
                     sp_q_rule=float((T_sp_qr*Q).sum()), ep_q_rule=float((T_ep_qr*Q).sum()),
                     sp_fixed_cells=spc, ep_fixed_cells=epc, sp_q_fixed_cells=spqc, ep_q_fixed_cells=epqc,
                     sp_fixed_alloc=spa, ep_fixed_alloc=epa))
    print('t=%2d sp_rule %.2f sp_cells %.2f | ep_rule %.2f ep_cells %.2f'%(it+1, rows[-1]['sp_rule'], spc, rows[-1]['ep_rule'], epc), flush=True)
df=pd.DataFrame(rows)
def trap(s):
    t=df.t.values.astype(float); return float(np.trapezoid(np.asarray(s,float),t)/(t[-1]-t[0]))
out=HERE/'results_vfixed_20261218'; out.mkdir(exist_ok=True)
df.to_csv(out/'fixed_cells_uniform_m100.csv',index=False,encoding='utf-8-sig')
print('\nTRAPEZOID MEANS')
for c in ['sp_rule','ep_rule','sp_q_rule','ep_q_rule','sp_fixed_cells','ep_fixed_cells','sp_q_fixed_cells','ep_q_fixed_cells']:
    print('%-20s %.4f'%(c,trap(df[c])))
