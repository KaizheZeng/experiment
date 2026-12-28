# -*- coding: utf-8 -*-
"""Half-real budget vector: TB[j] assigned by real Tenrec category frequency ranks.
Keeps the original TB marginal distribution (same sorted values, same sum) but
re-assigns which category gets which budget according to real interaction counts.
Runs the min-cap uniform m=100 chain (JOA, SP/EP rule/qfill/qflow/cflow).
"""
import os, sys, time
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from morph import at_knob
import scale_common as sc
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_flow
from sp_solver import _ratecard_quota, _contract_fill
from ep_solver import even_quota, _fill_by_history
from run_commit_control import _fill_by_day_sp, _fill_by_day_ep

# 1) original TB and category table
m = 100
w, _ = at_knob(m=m, family='uniform')
ds0 = build_dataset(m, 'custom', 0.0, custom_w=w, verbose=False)
TB0 = ds0['TotalBudget_j'].copy()
t = pd.read_csv(os.path.join(HERE, '..', 'data', 'topsis_scores', 'scores_pivot_table_fed.csv'))
cats = t['category_second'].astype(int).values
print('cats', len(cats), 'TB0 sum', TB0.sum(), 'TB0 range', TB0.min(), TB0.max())

# 2) real frequency of category_second in the article sample
cd = pd.read_csv(os.environ.get('RAW_TENREC_CSV', os.path.join(HERE, '..', 'data', '_external', 'cold_data_0.3.csv')),
                 usecols=['category_second'])
vc = cd['category_second'].value_counts()
freq = np.array([int(vc.get(c, 0)) for c in cats], dtype=float)
print('freq zero', int((freq == 0).sum()), 'min', freq.min(), 'max', freq.max(), 'sum', int(freq.sum()))

# 3) rank-match: lowest real frequency -> smallest TB, highest -> largest
order = np.argsort(freq, kind='stable')
TB_real = np.empty(182, dtype=int)
TB_real[order] = np.sort(TB0)
print('TB_real sum', TB_real.sum(), 'same multiset', sorted(TB_real.tolist()) == sorted(TB0.tolist()))

# 4) monkeypatch load_L_ad to return TB_real with AD_BUDGET_SCALE=1.0
sc.AD_BUDGET_SCALE = 1.0
sc.load_L_ad = lambda data: TB_real.copy()
ds = build_dataset(m, 'custom', 0.0, custom_w=w, verbose=False)
Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
assert int(TB.sum()) == int(TB_real.sum()) and (TB == TB_real).all()
Qbar = Q.mean(axis=2)
buy0 = _ratecard_quota(TB, Q.mean(axis=0), 8)
ev0 = even_quota(TB, 8)
bsp = np.minimum(L, buy0)
bep = np.minimum(L, ev0)

def complete_fixed(Q, T0, L, La, TB, TC, it):
    rem_TB = TB.astype(int) - T0.sum(axis=(0, 2)).astype(int)
    rem_L = np.maximum(L.astype(int) - T0.sum(axis=0).astype(int), 0)
    rem_La = La.astype(int) - T0.sum(axis=1).astype(int)
    rem_TC = TC.astype(int) - T0.sum(axis=(1, 2)).astype(int)
    assert rem_TB.min() >= 0 and rem_La.min() >= 0 and rem_TC.min() >= 0
    Q2 = Q.copy(); Q2[T0 == 1] = 0.0
    r = solve_flow(Q2, rem_L, rem_La, rem_TB, rem_TC, it)
    return float((T0 * Q).sum() + r['sigma']), int(T0.sum() + r['alloc'])

rows = []
for it in list(range(0, 50, 4)) + [49]:
    La, _ = generate_La_ik_iterative(it, ds['play_ratios'], ds['role_num'], 8, RANDOM_SEED,
                                     min_per_slot=0, allnum_mode='big')
    TC = La.sum(axis=1).astype(int)
    rj = solve_flow(Q, L, La, TB, TC, it)
    def one_arm(b, fill_fn):
        T0 = fill_fn()
        s_rule = float((T0 * Q).sum()); a_rule = int(T0.sum())
        Tq = _fill_by_day_sp(b, La, TC, Q) if fill_fn is sp_fill else _fill_by_day_ep(b, La, TC, Q)
        s_q = float((Tq * Q).sum()); a_q = int(Tq.sum())
        rq = solve_flow(Q, b, La, TB, TC, it)
        sc_, ac_ = complete_fixed(Q, T0, L, La, TB, TC, it)
        return dict(rule=s_rule, rule_alloc=a_rule, qfill=s_q, qfill_alloc=a_q,
                    qflow=float(rq['sigma']), qflow_alloc=int(rq['alloc']),
                    cflow=sc_, cflow_alloc=ac_)
    sp_fill = lambda: _contract_fill(bsp, La, TC, Qbar_ij=Qbar)
    ep_fill = lambda: _fill_by_history(Qbar, bep, TB, La, TC)
    sp = one_arm(bsp, sp_fill); ep = one_arm(bep, ep_fill)
    rows.append(dict(t=it + 1, joa=float(rj['sigma']), joa_alloc=int(rj['alloc']),
                     sp_rule=sp['rule'], sp_rule_alloc=sp['rule_alloc'], sp_qfill=sp['qfill'],
                     sp_qfill_alloc=sp['qfill_alloc'], sp_qflow=sp['qflow'], sp_qflow_alloc=sp['qflow_alloc'],
                     sp_cflow=sp['cflow'], sp_cflow_alloc=sp['cflow_alloc'],
                     ep_rule=ep['rule'], ep_rule_alloc=ep['rule_alloc'], ep_qfill=ep['qfill'],
                     ep_qfill_alloc=ep['qfill_alloc'], ep_qflow=ep['qflow'], ep_qflow_alloc=ep['qflow_alloc'],
                     ep_cflow=ep['cflow'], ep_cflow_alloc=ep['cflow_alloc']))
    print('t=%2d JOA %.2f | SP %.2f/%.2f/%.2f/%.2f | EP %.2f/%.2f/%.2f/%.2f' % (
        it + 1, rj['sigma'], sp['rule'], sp['qfill'], sp['qflow'], sp['cflow'],
        ep['rule'], ep['qfill'], ep['qflow'], ep['cflow']), flush=True)

df = pd.DataFrame(rows)
out = os.path.join(HERE, '..', 'results', 'realL_20261228', 'realL_chain.csv')
df.to_csv(out, index=False, encoding='utf-8-sig')
t_ = df.t.values.astype(float)
def trapz(y):
    return float(np.trapezoid(y, t_) / (t_[-1] - t_[0]))
J = trapz(df.joa.values)
print('\nJOA 14pt %.4f' % J)
for tag in ('sp', 'ep'):
    for c in ('rule', 'qfill', 'qflow', 'cflow'):
        v = trapz(df['%s_%s' % (tag, c)].values)
        print('%-8s %.2f loss %.2f%%' % ('%s_%s' % (tag, c), v, 100 * (1 - v / J)))
print('t50 alloc joa %d sp_rule %d sp_qflow %d sp_cflow %d ep_rule %d ep_qflow %d ep_cflow %d' % (
    df.joa_alloc.iloc[-1], df.sp_rule_alloc.iloc[-1], df.sp_qflow_alloc.iloc[-1], df.sp_cflow_alloc.iloc[-1],
    df.ep_rule_alloc.iloc[-1], df.ep_qflow_alloc.iloc[-1], df.ep_cflow_alloc.iloc[-1]))
print('saved', out)
