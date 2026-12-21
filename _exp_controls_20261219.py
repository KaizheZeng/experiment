# -*- coding: utf-8 -*-
"""Supplement S2: Corollary 1(b) controls.
A(theta=1 exact quota partition): joint flow with per-slot quotas partitioning L[j] vs 8 independent slot solves.
B(theta=1.5 actual): pass JOA optimal z*[j,k] to 8 independent slot solvers.
"""
import os
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
from pathlib import Path
HERE=Path(__file__).resolve().parent
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, generate_L_jk_from_L_ad, RANDOM_SEED
from scale_solvers import solve_flow

SCALE=10**9
def slot_solve(Qk, q, La_k, exact):
    # Qk: (m,J), q: (J,) upper (or exact), La_k: (m,) capacities
    m,J=Qk.shape
    from ortools.graph.python import min_cost_flow
    s=0; cat0=1; srv0=1+J; t=1+J+m
    sm=min_cost_flow.SimpleMinCostFlow()
    tails=[];heads=[];caps=[];costs=[]
    def add(u,v,c,w): tails.append(u);heads.append(v);caps.append(int(c));costs.append(int(w))
    D=int(min(q.sum(), La_k.sum()))
    for j in range(J):
        add(s,cat0+j,int(q[j]),0)
    for i in range(m):
        add(srv0+i,t,int(La_k[i]),0)
    for j in range(J):
        for i in range(m):
            w=-int(round(float(Qk[i,j])*SCALE))
            add(cat0+j,srv0+i,1,w)
    sm.add_arcs_with_capacity_and_unit_cost(tails,heads,caps,costs)
    for v in range(t+1): sm.set_node_supply(v,0)
    sm.set_node_supply(s,D); sm.set_node_supply(t,-D)
    st=sm.solve()
    if st!=sm.OPTIMAL: raise RuntimeError('status=%s D=%s'%(st,D))
    return -sm.optimal_cost()/SCALE, D

def independent(Q, quotas, La, exact=True):
    # quotas: (J,K) per-slot allowed counts; La (m,K)
    K=Q.shape[2]; tot=0; alloc=0
    for k in range(K):
        s,a=slot_solve(Q[:,:,k], quotas[:,k], La[:,k], exact)
        tot+=s; alloc+=a
    return tot, alloc

def exact_hamilton_quotas(TB, Q_jk, K=8, gamma=1.5):
    J=len(TB); out=np.zeros((J,K),dtype=int)
    for j in range(J):
        q=np.maximum(Q_jk[j],0.0)**gamma
        w=q/(q.sum()+1e-12)
        raw=TB[j]*w
        base=np.floor(raw).astype(int)
        rem=int(TB[j]-base.sum())
        if rem>0:
            order=np.argsort(-(raw-base))
            for kk in range(rem): base[order[kk%K]]+=1
        out[j]=base
    return out

m=100; w,_=at_knob(m=m,family='uniform'); ds=build_dataset(m,'custom',0.0,custom_w=w,verbose=False)
Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']
it=24  # t=25
La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,RANDOM_SEED,min_per_slot=0,allnum_mode='big')
TC=La.sum(axis=1).astype(int)

# Control B (actual theta=1.5, z* from JOA)
r=solve_flow(Q,L,La,TB,TC,it); T=r['T']; z=T.sum(axis=0); Z=z.sum()
ind_sig, ind_alloc = independent(Q,z,La,exact=False)
print('Control B (theta=1.5, t=%d): JOA %.6f alloc %d | independent %.6f alloc %d | diff %.3e'%(it+1,r['sigma'],r['alloc'],ind_sig,ind_alloc,ind_sig-r['sigma']))

# Control A: exact theta=1 partition quotas (largest remainder), joint vs independent
Q_jk=Q.mean(axis=0)
Lq=exact_hamilton_quotas(TB,Q_jk,8,1.5)
assert np.array_equal(Lq.sum(axis=1),TB.astype(int))
rA=solve_flow(Q,Lq,La,TB,TC,it)
indA,allocA=independent(Q,Lq,La,exact=False)
print('Control A (theta=1 exact partition, t=%d): joint %.6f alloc %d | independent %.6f alloc %d | diff %.3e'%(it+1,rA['sigma'],rA['alloc'],indA,allocA,indA-rA['sigma']))

# Also report naive round(theta=1) identity failure counts
L1=generate_L_jk_from_L_ad(TB,Q_jk,8,gamma=1.5,expand_ratio=1.0)
diff=L1.sum(axis=1)-TB
print('Naive round(theta=1) quota sum: identity holds for %d/%d categories; total quota sum %d vs sum TB %d'%((diff==0).sum(),len(TB),L1.sum(),TB.sum()))
out=HERE/'results_vfixed_20261218'
pd.DataFrame([dict(control='B_theta1.5_zstar', t=it+1, joint=r['sigma'], independent=ind_sig, diff=ind_sig-r['sigma'], joint_alloc=r['alloc'], ind_alloc=ind_alloc),
              dict(control='A_theta1_exact_partition', t=it+1, joint=rA['sigma'], independent=indA, diff=indA-rA['sigma'], joint_alloc=rA['alloc'], ind_alloc=allocA)]).to_csv(out/'controls_20261219.csv',index=False,encoding='utf-8-sig')
pd.DataFrame([dict(theta1_round_equal_categories=int((diff==0).sum()), n_categories=int(len(TB)), quota_sum=int(L1.sum()), TB_sum=int(TB.sum()))]).to_csv(out/'theta1_round_identity.csv',index=False,encoding='utf-8-sig')
