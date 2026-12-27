# -*- coding: utf-8 -*-
"""2B step 1: build held-out train/test Q_ij from Tenrec split_data rows.

5 stratified 70/30 row splits (seeds 2026..2030) per base server. Per server and split,
fit MinMax + entropy weights + TOPSIS (log1p-MinMax, train ideal/anti) on train only and
apply to test. Outputs data_heldout/Q_{train,test}_s<seed>.csv and summary.
"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
OUT=ROOT/'data_heldout'; OUT.mkdir(exist_ok=True)
SEEDS=[2026,2027,2028,2029,2030]
FEATS=['click_count','like_count','comment_count','read_time','like_ratio','comment_ratio']
valid=pd.read_csv(ROOT/'data'/'valid_categories.csv')
# order categories as main scores pivot table
ref=pd.read_csv(ROOT/'data'/'topsis_scores'/'scores_pivot_table_fed.csv')[['category_first','category_second']]
keys=list(map(tuple,ref.values))
print('categories',len(keys))

def agg(df):
    g=df.groupby(['category_first','category_second'],as_index=False).agg(
        click_count=('click_count','sum'),like_count=('like_count','sum'),
        comment_count=('comment_count','sum'),read_time=('read_time','sum'))
    g['like_ratio']=g['like_count']/(g['click_count']+1e-9)
    g['comment_ratio']=g['comment_count']/(g['click_count']+1e-9)
    g[['category_first','category_second']]=g[['category_first','category_second']].astype(int)
    idx=pd.MultiIndex.from_tuples(keys)
    g['_k']=list(zip(g.category_first,g.category_second)); g=g.set_index('_k')
    return g.reindex(idx).drop(columns=['category_first','category_second'],errors='ignore').fillna(0.0).reset_index(drop=True)

def fit_topsis(train_df,test_df):
    # weights from (2): MinMax on raw features -> entropy
    Xtr_raw=train_df[FEATS].replace([np.inf,-np.inf],np.nan).fillna(0.0).values
    Xte_raw=test_df[FEATS].replace([np.inf,-np.inf],np.nan).fillna(0.0).values
    sc1=MinMaxScaler().fit(Xtr_raw); Xs=sc1.transform(Xtr_raw)
    P=Xs/(Xs.sum(axis=0)+1e-9)
    E=-np.nansum(P*np.log(P+1e-9),axis=0)/np.log(len(Xs))
    w=1-E; w=w/w.sum()
    # TOPSIS from (3): log1p -> MinMax -> weighted; ideal/anti on train
    sc2=MinMaxScaler().fit(np.log1p(Xtr_raw))
    Wtr=sc2.transform(np.log1p(Xtr_raw))*w
    ideal=Wtr.max(axis=0); anti=Wtr.min(axis=0)
    def score(W):
        dp=np.sqrt(((W-ideal)**2).sum(axis=1)); dn=np.sqrt(((W-anti)**2).sum(axis=1))
        return dn/(dp+dn+1e-9)
    return score(Wtr), score(sc2.transform(np.log1p(Xte_raw))*w), w

# storage
store={s: {'train':{}, 'test':{}} for s in SEEDS}
for sid in range(1,11):
    fp=ROOT/'data'/'split_data'/f'split_data_part_{sid}.csv'
    df=pd.read_csv(fp,usecols=['category_first','category_second','click_count','like_count','comment_count','read_time','user_id','item_id'])
    df=df[(df.category_first!=0)&(df.click_count>=10)]
    df=df[df.set_index(['category_first','category_second']).index.isin(keys)]
    print('server',sid,'rows',len(df),'cats',df.category_second.nunique(),flush=True)
    for s in SEEDS:
        rng=np.random.default_rng(s*100+sid)
        # stratified by category_second: generate u per row, test if u<0.3 within each category
        u=rng.random(len(df)); df2=df.assign(_u=u)
        # category percentile of u within group
        df2['_p']=df2.groupby('category_second')['_u'].rank(pct=True,method='first')
        te=df2[df2['_p']<=0.30]; tr=df2[df2['_p']>0.30]
        at=agg(tr); ae=agg(te)
        qtr,qte,w=fit_topsis(at,ae)
        store[s]['train'][sid]=qtr; store[s]['test'][sid]=qte
    del df

rows=[]
from scipy.stats import spearmanr
for s in SEEDS:
    dtr=pd.DataFrame(store[s]['train']); dte=pd.DataFrame(store[s]['test'])
    dtr.insert(0,'category_first',[k[0] for k in keys]); dtr.insert(1,'category_second',[k[1] for k in keys])
    dte.insert(0,'category_first',[k[0] for k in keys]); dte.insert(1,'category_second',[k[1] for k in keys])
    dtr.to_csv(OUT/f'Q_train_s{s}.csv',index=False)
    dte.to_csv(OUT/f'Q_test_s{s}.csv',index=False)
    cors=[]
    for sid in range(1,11):
        rho=spearmanr(dtr[sid],dte[sid]).statistic
        corr=np.corrcoef(dtr[sid],dte[sid])[0,1]
        rows.append(dict(split=s,server=sid,spearman=rho,pearson=corr))
    print('split',s,'mean spearman %.3f'%np.mean([r['spearman'] for r in rows[-10:]]),flush=True)
pd.DataFrame(rows).to_csv(OUT/'q_correlation.csv',index=False)
print('saved',OUT)
