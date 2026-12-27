# -*- coding: utf-8 -*-
"""Combine table8_instances.csv (5 seeds) and new_seeds.csv (5 seeds) into Table VIII ten-seed stats."""
import pandas as pd, numpy as np, scipy.stats as st
from pathlib import Path
HERE=Path(__file__).resolve().parent

def run(src_results=None):
    r=Path(src_results) if src_results else HERE.parent/'results'
    old=pd.read_csv(r/'mincap_20261227'/'table8_instances.csv')
    new=pd.read_csv(r/'seeds10_20261227'/'new_seeds.csv')
    def trap(g,col):
        g=g.sort_values('iteration'); t=g.iteration.values.astype(float)
        return float(np.trapezoid(g[col].values.astype(float),t)/(t[-1]-t[0]))
    rows=[]
    for (sd,cfg),g in new.groupby(['seed','config']):
        g=g.sort_values('iteration'); rec=dict(seed=sd,config=cfg,ceiling=int(g.ceiling.iloc[0]))
        for out in ['jom','cg','lr']:
            rec[out]=trap(g,out); rec[out+'_ful']=100*g[g.iteration==50]['alloc_'+out].iloc[0]/rec['ceiling']
        for out,src in [('sp','sp_cflow'),('ep','ep_cflow')]:
            rec[out]=trap(g,src); rec[out+'_ful']=100*g[g.iteration==50]['alloc_'+out].iloc[0]/rec['ceiling']
        rows.append(rec)
    keep=['seed','config','ceiling','jom','cg','lr','sp','ep','jom_ful','cg_ful','lr_ful','sp_ful','ep_ful']
    allx=pd.concat([old[keep],pd.DataFrame(rows)[keep]],ignore_index=True)
    for m in ['cg','lr','sp','ep']: allx[m+'_loss']=100*(1-allx[m]/allx['jom'])
    out=[]
    for name,m in [('JOA',None),('CG','cg'),('LR','lr'),('SP','sp'),('EP','ep')]:
        if m is None:
            out.append(dict(arch=name,mean_sigma=allx.jom.mean(),loss=0.,ci=np.nan,ful=allx.jom_ful.mean(),n_full=int((allx.jom_ful>=99.999).sum())))
        else:
            ps=allx.groupby('seed')[m+'_loss'].mean()
            out.append(dict(arch=name,mean_sigma=allx[m].mean(),loss=allx[m+'_loss'].mean(),
                            ci=st.t.ppf(0.975,len(ps)-1)*ps.std(ddof=1)/np.sqrt(len(ps)),
                            ful=allx[m+'_ful'].mean(),n_full=int((allx[m+'_ful']>=99.999).sum())))
    O=pd.DataFrame(out)
    O.to_csv(r/'seeds10_20261227'/'table8_10seed.csv',index=False)
    allx.to_csv(r/'seeds10_20261227'/'table8_instances_10seed.csv',index=False)
    print(O.round(2).to_string(index=False))

if __name__=='__main__': run()
