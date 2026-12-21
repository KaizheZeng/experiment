# -*- coding: utf-8 -*-
"""Supplement S3: no-bypass max-flow admission test across the 14 ramp points (uniform, m=100)."""
import os
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
from pathlib import Path
from collections import deque
HERE=Path(__file__).resolve().parent
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED

from ortools.graph.python import max_flow

def maxflow_admission(Q, L, Lk, Lak):
    m,J,K=Q.shape
    s=0; ad0=1; jk0=1+J; ik0=1+J+J*K; t=1+J+J*K+m*K
    n=t+1
    tails=[];heads=[];caps=[]
    def add(u,v,c): tails.append(u);heads.append(v);caps.append(int(c))
    for j in range(J): add(s,ad0+j,L[j])
    for j in range(J):
        for k in range(K): add(ad0+j,jk0+j*K+k,Lk[j,k])
    for i in range(m):
        for k in range(K):
            add(jk0+0, jk0+0, 0) if False else None
            add(ik0+i*K+k,t,Lak[i,k])
    for j in range(J):
        for k in range(K):
            for i in range(m):
                add(jk0+j*K+k, ik0+i*K+k,1)
    smf=max_flow.SimpleMaxFlow()
    smf.add_arcs_with_capacity(tails,heads,caps)
    st=smf.solve(s,t)
    Fmax=int(smf.optimal_flow())
    F=int(L.sum())
    # residual reachable from s => min cut
    fl=[int(smf.flows(a)) for a in range(len(tails))]
    adj=[[] for _ in range(n)]
    for a,(u,v,c) in enumerate(zip(tails,heads,caps)):
        if c - fl[a] > 0: adj[u].append(v)
        if fl[a] > 0: adj[v].append(u)
    seen=[False]*n; dq=deque([s]); seen[s]=True
    while dq:
        u=dq.popleft()
        for v in adj[u]:
            if not seen[v]: seen[v]=True; dq.append(v)
    cut_cap=sum(c for u,v,c in zip(tails,heads,caps) if seen[u] and not seen[v])
    # category shortfall at max flow
    short=np.zeros(J,dtype=int)
    for j in range(J):
        used=int(smf.flows(j)) if j < len(tails) else 0  # arcs s->ad are first J arcs
        short[j]=int(L[j])-used
    return F, Fmax, cut_cap, short

m=100; w,_=at_knob(m=m,family='uniform'); ds=build_dataset(m,'custom',0.0,custom_w=w,verbose=False)
Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']
grid=list(range(0,50,4))+[49]
rows=[]
for it in grid:
    La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,RANDOM_SEED,min_per_slot=0,allnum_mode='big')
    F,Fmax,cut,short=maxflow_admission(Q,TB,L,La)
    rows.append(dict(t=it+1, F=F, Fmax=Fmax, shortfall=F-Fmax, cut_cap=cut,
                     cats_short=int((short>0).sum()), max_cat_short=int(short.max())))
    print('t=%2d F=%d Fmax=%d short=%d cut=%d cats_short=%d maxcat=%d'%(
        it+1,F,Fmax,F-Fmax,cut,(short>0).sum(),short.max()), flush=True)
df=pd.DataFrame(rows)
out=HERE/'results_vfixed_20261218'
df.to_csv(out/'admission_ramp_20261219.csv',index=False,encoding='utf-8-sig')
print(df.to_string(index=False))
