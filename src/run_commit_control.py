# -*- coding: utf-8 -*-
"""承诺时点控制组：配额规则完全不变，只把填格信号从历史均值换成当天 Q[i,j,k]。

与 run_tuned_full 的 SP/EP 唯一差别是 _contract_fill / _fill_by_history 里的 score：
  原版  score = Qbar[i,j] = mean_k Q[i,j,k]   （不看当天分数）
  控制  score = Q[i,j,k]                      （看当天分数，但仍按承诺配额履约）
拉平收尾 greedy_fill 两版完全相同，因此差值只来自填格信号。

口径与 run_tuned_full 严格一致：6 规模 x 8 形态 x 14 点；本文只跑 m=100。
env: LA_EXACT_SUM=1 LA_PEAK_MIX=0 AD_BUDGET_SCALE=1.25 LJK_EXPAND=1.5
     BIG_START=800 BIG_STEP=20 RANDOM_SEED=2222
"""
import argparse
import os
import time
from pathlib import Path

os.environ.update(dict(
    LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
    LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results_commit_control'
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']
GRID = list(range(0, 50, 4)) + [49]
COLS = ['m', 'config', 'method', 'iteration', 'sigma', 'alloc', 'elapsed_s']


def _ratecard_quota(TB, Q_jk, K):
    import numpy as np
    from scale_common import period_demand_profile
    TB = np.asarray(TB).astype(float)
    J = len(TB)
    demand = period_demand_profile(K)
    demand = np.asarray(demand, dtype=float)
    demand = demand / demand.mean()
    w = np.maximum(Q_jk, 1e-6) / demand[None, :]
    w = w / w.sum(axis=1, keepdims=True)
    raw = w * TB[:, None]
    buy = np.floor(raw).astype(int)
    rem = (TB - buy.sum(axis=1)).astype(int)
    order = np.argsort(-(raw - buy), axis=1)
    for j in range(J):
        for kk in range(rem[j]):
            buy[j, order[j, kk % K]] += 1
    return buy


def _fill_by_day_sp(buy, La_ik, TC, Q_ijk):
    """逐字照抄 sp_solver._contract_fill，唯一差别：score 用 Q_ijk[i,j,k]。"""
    import numpy as np
    m, J = Q_ijk.shape[0], buy.shape[0]
    K = buy.shape[1]
    T = np.zeros((m, J, K), dtype=np.int8)
    srv_used = np.zeros(m, dtype=int)
    slot_srv_used = np.zeros((m, K), dtype=int)
    ad_used = np.zeros(J, dtype=int)
    for k in range(K):
        pairs = []
        for j in range(J):
            if buy[j, k] <= 0 or ad_used[j] >= buy[:, k].sum():
                continue
            for i in range(m):
                pairs.append((Q_ijk[i, j, k], -j, i, j))
        pairs.sort(reverse=True)
        cnt_j = np.zeros(J, dtype=int)
        for _, _, i, j in pairs:
            if cnt_j[j] >= buy[j, k] or ad_used[j] >= int(buy[j, :].sum()):
                continue
            if slot_srv_used[i, k] >= La_ik[i, k]:
                continue
            if srv_used[i] >= TC[i]:
                continue
            T[i, j, k] = 1
            slot_srv_used[i, k] += 1
            srv_used[i] += 1
            cnt_j[j] += 1
            ad_used[j] += 1
    return T


def _fill_by_day_ep(buy, La_ik, TC, Q_ijk):
    """逐字照抄 ep_solver._fill_by_history，唯一差别：pair 首项用 Q_ijk[i,j,k]。"""
    import numpy as np
    m, J = Q_ijk.shape[0], buy.shape[0]
    K = buy.shape[1]
    T = np.zeros((m, J, K), dtype=np.int8)
    ad_used = np.zeros(J, dtype=int)
    srv_used = np.zeros(m, dtype=int)
    slot_srv_used = np.zeros((m, K), dtype=int)
    TB = buy.sum(axis=1)
    for k in range(K):
        pairs = []
        for j in range(J):
            if buy[j, k] <= 0 or ad_used[j] >= TB[j]:
                continue
            for i in range(m):
                pairs.append((Q_ijk[i, j, k], i, j))
        pairs.sort(reverse=True)
        for _, i, j in pairs:
            if slot_srv_used[i, k] >= La_ik[i, k]:
                continue
            if srv_used[i] >= TC[i]:
                continue
            if ad_used[j] >= TB[j] or buy[j, k] <= 0:
                continue
            if T[:, j, k].sum() >= buy[j, k]:
                continue
            T[i, j, k] = 1
            slot_srv_used[i, k] += 1
            srv_used[i] += 1
            ad_used[j] += 1
    return T


def _even_quota(TB, K):
    import numpy as np
    TB = np.asarray(TB).astype(int)
    J = len(TB)
    Ljk = np.zeros((J, K), dtype=int)
    for j in range(J):
        base, rem = divmod(TB[j], K)
        Ljk[j, :] = base
        Ljk[j, :rem] += 1
    return Ljk


def solve_day(Q_ijk, L_jk, La_ik, TB, TC, mode, iteration=None, **kw):
    t0 = time.time()
    m, J, K = Q_ijk.shape
    if mode == 'sp':
        Q_jk = Q_ijk.mean(axis=0)
        buy = _ratecard_quota(TB, Q_jk, K)
        T = _fill_by_day_sp(buy, La_ik, TC, Q_ijk)
    else:
        buy = _even_quota(TB, K)
        T = _fill_by_day_ep(buy, La_ik, TC, Q_ijk)
    return dict(T=T, sigma=float((T * Q_ijk).sum()), alloc=int(T.sum()),
                elapsed=time.time() - t0, buy=buy)


def build(fam, m):
    if fam == 'uniform':
        from morph import at_knob
        w, _ = at_knob(m=m, family='uniform')
        return w, 'custom'
    from morph_std import make_std
    w, _ = make_std(fam, m)
    return w, fam


def one(payload):
    m, fam, it, meth = payload
    import numpy as np
    from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
    from scale_solvers import greedy_fill

    w, shape = build(fam, m)
    ds = build_dataset(m, shape, 0.0, custom_w=w)
    Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
    La, all_num = generate_La_ik_iterative(
        it, ds['play_ratios'], ds['role_num'], 8, RANDOM_SEED,
        min_per_slot=0, allnum_mode='big')
    TC = np.maximum(np.floor(La.sum(axis=1) * 1.0).astype(int), 1)

    t0 = time.time()
    r = solve_day(Q, L, La, TB, TC, meth, it)
    el = time.time() - t0
    T1 = greedy_fill(r['T'], Q, L, La, TB, TC)
    return dict(m=m, config=fam, method='%s_day' % meth,
                iteration=it + 1, sigma=float((T1 * Q).sum()),
                alloc=int(T1.sum()), elapsed_s=el)


def load_done(path):
    import pandas as pd
    if not path.exists():
        return set(), []
    d = pd.read_csv(path, encoding='utf-8-sig')
    if d.empty:
        return set(), []
    return {(int(a), str(b), int(c), str(e)) for a, b, c, e in
            zip(d['m'], d['config'], d['iteration'] - 1, d['method'])}, d.to_dict('records')


def save(path, recs):
    import pandas as pd
    df = pd.DataFrame(recs)
    for c in COLS:
        if c not in df:
            df[c] = float('nan')
    df = df[COLS].sort_values(['method', 'm', 'config', 'iteration'])
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    os.replace(tmp, path)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ms', nargs='+', type=int, default=[100])
    ap.add_argument('--methods', nargs='+', default=['sp', 'ep'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-seconds', type=float, default=480)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'all_configs.csv'
    done, recs = load_done(path)
    tasks = [(m, fam, it, meth) for meth in args.methods for m in args.ms
             for fam in FAMS for it in GRID
             if (m, fam, it, '%s_day' % meth) not in done]
    print('[control] existing=%d todo=%d' % (len(done), len(tasks)), flush=True)
    if not tasks:
        return 0

    import multiprocessing as mp
    t0 = time.time()
    n = 0
    pool = mp.Pool(processes=args.workers)
    try:
        for rec in pool.imap_unordered(one, tasks, chunksize=1):
            recs.append(rec)
            n += 1
            if n % 16 == 0:
                save(path, recs)
                print('  %d/%d  %.0fs' % (n, len(tasks), time.time() - t0), flush=True)
            if (time.time() - t0) >= args.max_seconds:
                break
    finally:
        pool.terminate()
        pool.join()
    print('[control] saved %d rows; left %d' % (len(save(path, recs)), len(tasks) - n), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
