# -*- coding: utf-8 -*-
"""Min-cap 版 uniform m=100 全链（20261227）——Table III / IV / V(SP,EP) 的新数字。

b_sp = min(Lk, ratecard quota), b_ep = min(Lk, even quota); 规则自身填充也用 b。
输出 results_mincap_20261227/uniform_m100_chain.csv + summary.txt
"""
import os
import sys
from pathlib import Path

os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_flow, greedy_fill
from sp_solver import _ratecard_quota, _contract_fill
from ep_solver import even_quota, _fill_by_history
from run_commit_control import _fill_by_day_sp, _fill_by_day_ep


def complete_fixed(Q, T0, L, La, TB, TC, it):
    rem_TB = TB.astype(int) - T0.sum(axis=(0, 2)).astype(int)
    rem_L = np.maximum(L.astype(int) - T0.sum(axis=0).astype(int), 0)
    rem_La = La.astype(int) - T0.sum(axis=1).astype(int)
    rem_TC = TC.astype(int) - T0.sum(axis=(1, 2)).astype(int)
    assert rem_TB.min() >= 0 and rem_La.min() >= 0 and rem_TC.min() >= 0
    Q2 = Q.copy()
    Q2[T0 == 1] = 0.0
    r = solve_flow(Q2, rem_L, rem_La, rem_TB, rem_TC, it)
    return float((T0 * Q).sum() + r['sigma']), int(T0.sum() + r['alloc'])


def trapz(y, t):
    y = np.asarray(y, float); t = np.asarray(t, float)
    return float(np.trapezoid(y, t) / (t[-1] - t[0]))


m = 100
w, _ = at_knob(m=m, family='uniform')
ds = build_dataset(m, 'custom', 0.0, custom_w=w, verbose=False)
Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
Qbar = Q.mean(axis=2)
buy0 = _ratecard_quota(TB, Q.mean(axis=0), 8)
ev0 = even_quota(TB, 8)
bsp = np.minimum(L, buy0)
bep = np.minimum(L, ev0)
DENOM = 1603  # effective contracted ceiling (JOA t=50 alloc)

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
        sc, ac = complete_fixed(Q, T0, L, La, TB, TC, it)
        return dict(rule=s_rule, rule_alloc=a_rule, qfill=s_q, qfill_alloc=a_q,
                    qflow=float(rq['sigma']), qflow_alloc=int(rq['alloc']),
                    cflow=sc, cflow_alloc=ac)

    sp_fill = lambda: _contract_fill(bsp, La, TC, Qbar_ij=Qbar)
    ep_fill = lambda: _fill_by_history(Qbar, bep, TB, La, TC)
    sp = one_arm(bsp, sp_fill)
    ep = one_arm(bep, ep_fill)
    rows.append(dict(t=it + 1, joa=float(rj['sigma']), joa_alloc=int(rj['alloc']),
                     sp_rule=sp['rule'], sp_rule_alloc=sp['rule_alloc'],
                     sp_qfill=sp['qfill'], sp_qfill_alloc=sp['qfill_alloc'],
                     sp_qflow=sp['qflow'], sp_qflow_alloc=sp['qflow_alloc'],
                     sp_cflow=sp['cflow'], sp_cflow_alloc=sp['cflow_alloc'],
                     ep_rule=ep['rule'], ep_rule_alloc=ep['rule_alloc'],
                     ep_qfill=ep['qfill'], ep_qfill_alloc=ep['qfill_alloc'],
                     ep_qflow=ep['qflow'], ep_qflow_alloc=ep['qflow_alloc'],
                     ep_cflow=ep['cflow'], ep_cflow_alloc=ep['cflow_alloc']))
    print('t=%2d JOA %.2f | SP %.2f %.2f %.2f(qf) %.2f(cf) | EP %.2f %.2f %.2f(qf) %.2f(cf)' % (
        it + 1, rj['sigma'], sp['rule'], sp['qfill'], sp['qflow'], sp['cflow'],
        ep['rule'], ep['qfill'], ep['qflow'], ep['cflow']), flush=True)

df = pd.DataFrame(rows)
out = HERE.parent / 'results' / 'mincap_20261227'; out.mkdir(exist_ok=True)
df.to_csv(out / 'uniform_m100_chain.csv', index=False, encoding='utf-8-sig')
t = df.t.values.astype(float)
lines = []


def P(s):
    print(s); lines.append(s)


P('=== uniform m=100 min-cap chain (14-point trapezoid) ===')
for c in df.columns:
    if c == 't' or c.endswith('_alloc'):
        continue
    P('%-14s %.4f' % (c, trapz(df[c].values, t)))
for c in ['joa', 'sp_rule', 'sp_qfill', 'sp_qflow', 'sp_cflow', 'ep_rule', 'ep_qfill', 'ep_qflow', 'ep_cflow']:
    a = df[c + '_alloc'].iloc[-1]
    P('t50 alloc %-10s %4d  fulfillment %.1f%%' % (c, a, 100.0 * a / DENOM))

J = trapz(df.joa.values, t)
P('\n=== Table III / IV ladder (loss vs JOA = %.4f) ===' % J)
for tag, c, a in [('SP', 'sp', 'sp'), ('EP', 'ep', 'ep')]:
    r = trapz(df[c + '_rule'].values, t)
    s = trapz(df[c + '_qfill'].values, t)
    f = trapz(df[c + '_qflow'].values, t)
    P('%s rule %.2f (loss %.2f%%) | qfill %.2f (+%.2f) | qflow %.2f (loss %.2f%%, gain %.2f) | cflow %.2f (loss %.2f%%, gain %.2f)' % (
        tag, r, 100 * (1 - r / J), s, s - r, f, 100 * (1 - f / J), f - s,
        trapz(df[a + '_cflow'].values, t), 100 * (1 - trapz(df[a + '_cflow'].values, t) / J),
        trapz(df[a + '_cflow'].values, t) - r))
    sf = trapz(df[c + '_qflow'].values, t)
    commit = J - sf; execu = sf - r; tot = J - r
    P('   commit %.2f (%.2f%%) exec %.2f (%.2f%%) total %.2f | shares %.2f%% / %.2f%%' % (
        commit, 100 * commit / J, execu, 100 * execu / J, tot,
        100 * commit / tot, 100 * execu / tot))
    # symmetric volume decomposition (per ramp point, matched)
    jv = df.joa.values; Nj = df.joa_alloc.values.astype(float)
    v = df[c + '_qflow'].values; Nf = df[c + '_qflow_alloc'].values.astype(float)
    vj = jv / Nj; vf = v / Nf
    vol = (Nj - Nf) * (vj + vf) / 2
    qual = (vj - vf) * (Nj + Nf) / 2
    P('   volume/quality split: sum dsig %.2f, vol %.2f (%.1f%%), qual %.2f' % (
        (jv - v).sum(), vol.sum(), 100 * vol.sum() / (jv - v).sum(), qual.sum()))

P('\n=== Table V checked points (new SP/EP bare rule) ===')
for tt in [1, 5, 13, 25, 33, 41, 50]:
    r = df[df.t == tt].iloc[0]
    gap_sp = 100 * (1 - r.sp_rule / r.joa)
    gap_ep = 100 * (1 - r.ep_rule / r.joa)
    P('t=%2d JOA %.1f SP %.1f (gap %.2f%%) EP %.1f (gap %.2f%%)' % (tt, r.joa, r.sp_rule, gap_sp, r.ep_rule, gap_ep))

(out / 'summary.txt').write_text('\n'.join(lines), encoding='utf-8')
print('\nSAVED', out)
