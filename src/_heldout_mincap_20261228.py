# -*- coding: utf-8 -*-
"""2B step 2: held-out Q experiments (5 splits, uniform m=100, 14 points, min-cap).

For each split:
  train side: solve JOA/CG(R5+topup)/LR(3000+greedy+topup)/SP/EP(mincap cells+flow) on Q_train;
              also evaluate every T fixed on Q_test (sigma_test_fixed).
  test side : solve all five on Q_test (oracle upper control).
Output: results_heldout_20261228/all_configs.csv
"""
import os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
SEEDS=[2026,2027,2028,2029,2030]; GRID=list(range(0,50,4))+[49]
OUT=HERE.parent/'results'/'heldout_20261228'; OUT.mkdir(exist_ok=True)

def load_q(seed, side):
    d=pd.read_csv(ROOT/'data_heldout'/f'Q_{side}_s{seed}.csv')
    return d

def complete_fixed(Q,T0,L,La,TB,TC,it):
    from scale_solvers import solve_flow
    rem_TB=TB.astype(int)-T0.sum(axis=(0,2)).astype(int)
    rem_L=np.maximum(L.astype(int)-T0.sum(axis=0).astype(int),0)
    rem_La=La.astype(int)-T0.sum(axis=1).astype(int)
    rem_TC=TC.astype(int)-T0.sum(axis=(1,2)).astype(int)
    Q2=Q.copy(); Q2[T0==1]=0.0
    r=solve_flow(Q2,rem_L,rem_La,rem_TB,rem_TC,it)
    return float((T0*Q).sum()+r['sigma']), int(T0.sum()+r['alloc'])

def build_with_q(qdf, seed):
    import scale_common as sc
    from morph import at_knob
    orig=sc.load_base; orig_qjk=sc.generate_ad_period_affinity_enhanced; ref={}
    def patched():
        data,pr,_=orig(); ref['data']=data; data=data.copy()
        dd=qdf.set_index(['category_first','category_second'])
        keys=list(zip(data['category_first'].astype(int),data['category_second'].astype(int)))
        # align Q rows to data rows
        Qmat=np.zeros((10,len(keys)))
        for j,(a,b) in enumerate(keys):
            if (a,b) in dd.index:
                Qmat[:,j]=dd.loc[(a,b)].to_numpy()[:10]
        for i in range(1,11):
            data[f'server_{i}_score_fed']=Qmat[i-1]
        return data,pr,Qmat
    def patched_qjk(_data,*a,**kw): return orig_qjk(ref['data'],*a,**kw)
    sc.load_base=patched; sc.generate_ad_period_affinity_enhanced=patched_qjk
    try:
        w,_=at_knob(m=100,family='uniform')
        ds=sc.build_dataset(100,'custom',0.0,custom_w=w,verbose=False)
    finally:
        sc.load_base=orig; sc.generate_ad_period_affinity_enhanced=orig_qjk
    return ds

def solve_all(Q,L,La,TB,TC,it,need_T=False):
    from scale_solvers import solve_flow, greedy_fill, SOLVERS, solve_lr
    from sp_solver import _contract_fill
    from ep_solver import _fill_by_history
    from run_commit_control import _even_quota
    out={}
    rj=solve_flow(Q,L,La,TB,TC,it); out['joa']=(float(rj['sigma']),rj['T'])
    bsp=np.minimum(L,_ratecard_quota(TB,Q.mean(axis=0),8)); bep=np.minimum(L,_even_quota(TB,8))
    Tsp0=_contract_fill(bsp,La,TC,Qbar_ij=Q.mean(axis=2)); ssp,asp=complete_fixed(Q,Tsp0,L,La,TB,TC,it)
    Tep0=_fill_by_history(Q.mean(axis=2),bep,TB,La,TC); sep,sep_a=complete_fixed(Q,Tep0,L,La,TB,TC,it)
    # need T matrices for fixed evaluation? recompute T via constructing from complete? complete returns only score; get T hard; easiest implement helper returning T.
    rc=SOLVERS['cg'](Q,L,La,TB,TC,it,max_rounds=5); tc=greedy_fill(rc['T'],Q,L,La,TB,TC); cg=float((tc*Q).sum())
    rl=solve_lr(Q,L,La,TB,TC,it,rounds=3000,recover='price'); tl=greedy_fill(rl['T'],Q,L,La,TB,TC); lr=float((tl*Q).sum())
    return {'joa':(float(rj['sigma']),rj['T']),'cg':(cg,tc),'lr':(lr,tl),'sp':(ssp,None),'ep':(sep,None)}

# We need complete_fixed to return T for test scoring; implement version below instead of above placeholder.
def complete_fixed_T(Q,T0,L,La,TB,TC,it):
    from scale_solvers import solve_flow
    rem_TB=TB.astype(int)-T0.sum(axis=(0,2)).astype(int)
    rem_L=np.maximum(L.astype(int)-T0.sum(axis=0).astype(int),0)
    rem_La=La.astype(int)-T0.sum(axis=1).astype(int)
    rem_TC=TC.astype(int)-T0.sum(axis=(1,2)).astype(int)
    Q2=Q.copy(); Q2[T0==1]=0.0
    r=solve_flow(Q2,rem_L,rem_La,rem_TB,rem_TC,it)
    return r['T'].copy()+T0, float((T0*Q).sum()+r['sigma'])

from sp_solver import _ratecard_quota

def solve_all2(Q,L,La,TB,TC,it):
    from scale_solvers import solve_flow, greedy_fill, SOLVERS, solve_lr
    from sp_solver import _contract_fill
    from ep_solver import _fill_by_history
    from run_commit_control import _even_quota
    rj=solve_flow(Q,L,La,TB,TC,it); res={'joa':(float(rj['sigma']),rj['T'])}
    bsp=np.minimum(L,_ratecard_quota(TB,Q.mean(axis=0),8)); bep=np.minimum(L,_even_quota(TB,8))
    Qbar=Q.mean(axis=2)
    Ts,_=complete_fixed_T(Q,_contract_fill(bsp,La,TC,Qbar_ij=Qbar),L,La,TB,TC,it)
    ss=float((Ts*Q).sum()); res['sp']=(ss,Ts)
    Te,_=complete_fixed_T(Q,_fill_by_history(Qbar,bep,TB,La,TC),L,La,TB,TC,it)
    se=float((Te*Q).sum()); res['ep']=(se,Te)
    rc=SOLVERS['cg'](Q,L,La,TB,TC,it,max_rounds=5); tc=greedy_fill(rc['T'],Q,L,La,TB,TC)
    res['cg']=(float((tc*Q).sum()),tc)
    rl=solve_lr(Q,L,La,TB,TC,it,rounds=3000,recover='price'); tl=greedy_fill(rl['T'],Q,L,La,TB,TC)
    res['lr']=(float((tl*Q).sum()),tl)
    return res

def one(payload):
    seed,side=payload
    from scale_common import generate_La_ik_iterative
    qtr=load_q(seed,'train'); qte=load_q(seed,'test')
    if side=='train':
        ds=build_with_q(qtr,seed); ds2=build_with_q(qte,seed)
    else:
        ds=build_with_q(qte,seed); ds2=None
    Q,L,TB=ds['Q_ijk'],ds['L_jk'],ds['TotalBudget_j']
    rows=[]
    for it in GRID:
        La,_=generate_La_ik_iterative(it,ds['play_ratios'],ds['role_num'],8,2222,min_per_slot=0,allnum_mode='big')
        TC=La.sum(axis=1).astype(int)
        sol=solve_all2(Q,L,La,TB,TC,it)
        for m,(sig,Tm) in sol.items():
            r=dict(split=seed,side=side,iteration=it+1,method=m,sigma=sig,alloc=int(Tm.sum()))
            if side=='train':
                r['sigma_test_fixed']=float((Tm*ds2['Q_ijk']).sum())
            rows.append(r)
        print(f'[heldout] s{seed} {side} it{it+1} joa {sol["joa"][0]:.1f} cg {sol["cg"][0]:.1f} lr {sol["lr"][0]:.1f} sp {sol["sp"][0]:.1f}',flush=True)
    return rows

def main():
    allrows=[]
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs=[ex.submit(one,(s,side)) for s in SEEDS for side in ['train','test']]
        for fu in as_completed(futs):
            allrows.extend(fu.result())
            df=pd.DataFrame(allrows).sort_values(['split','side','iteration','method'])
            df.to_csv(OUT/'all_configs.csv',index=False,encoding='utf-8-sig')
            print('saved rows',len(df),flush=True)
    print('done',len(allrows))
if __name__=='__main__': main()
