# -*- coding: utf-8 -*-
"""exp_Q_sensitivity_20261207.py — Q 构造敏感性：只换排序，不换分布。

设计
  Q[i,j,k] 由 Q_ij（服务器 x 广告的 TOPSIS 分）经乘法融合 + 全局 rank→normal 变换得到。
  因为最后一步是 rank 变换，**只有 Q_ij 的排序进入模型**，绝对尺度不进。
  所以每个变体都把新分数"移植"到 base 分数的边际分布上（quantile mapping），
  只改"谁排在前面"，不改取值范围 —— 变量隔离干净。

变体
  base      现成 TOPSIS（scores_pivot_table_fed.csv）
  random    U(0,1) 随机排序（负对照：任何分数是否都一样）
  reversed  反向排序（1-Q：价值判反）
  equal     六指标各自按广告 rank 归一化后等权平均
  click     只用 click_count
  read      只用 read_time
  like      只用 like_count

每个变体跑 8 形态 x 14 点 x 1 seed，三个方法：JOA(flow) / SP / EP。

用法：
  D:/anaconda/python.exe exp_Q_sensitivity_20261207.py --pilot
  D:/anaconda/python.exe exp_Q_sensitivity_20261207.py --run --workers 8
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.update(dict(
    LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
    LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = HERE / 'exp_Q_sensitivity'
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']
GRID = list(range(0, 50, 4)) + [49]
SEEDS = [2222]
FEATS = ['click_count', 'like_count', 'comment_count', 'read_time', 'like_ratio', 'comment_ratio']
VARIANTS = ['base', 'random', 'reversed', 'equal', 'click', 'read', 'like']
COLS = ['variant', 'seed', 'config', 'iteration', 'joa', 'sp', 'ep', 'alloc_joa', 'alloc_sp', 'alloc_ep']


def _rank_norm(x):
    """按广告（列）做 rank 归一化到 (0,1)，逐服务器独立。"""
    import numpy as np
    from scipy.stats import rankdata
    r = rankdata(x, axis=1, method='average')
    return (r - 0.5) / x.shape[1]


def _transplant(new, base):
    """把 new 的排序移植到 base 的边际分布（分位数映射）。"""
    import numpy as np
    from scipy.stats import rankdata
    flat = new.ravel()
    r = rankdata(flat, method='average')
    q = (r - 0.5) / r.size
    vals = np.quantile(base.ravel(), q)
    return vals.reshape(base.shape)


_CACHE = {}


def build_raw():
    """返回 (base_scores(10,J), raw(10,J,6), keys)。raw 里的指标逐服务器独立。"""
    if 'base' in _CACHE:
        return _CACHE['base'], _CACHE['raw']
    import numpy as np
    import pandas as pd
    b = pd.read_csv(BASE / 'data' / 'topsis_scores' / 'scores_pivot_table_fed.csv')
    cols = [f'server_{i}_score_fed' for i in range(1, 11)]
    base = b[cols].fillna(0).values.T.astype(float)          # (10, J)
    raw = np.zeros((10, b.shape[0], len(FEATS)))
    for i in range(1, 11):
        d = pd.read_csv(BASE / 'data' / 'processed' / f'processed_data_{i}.csv')
        m = b[['category_first', 'category_second']].merge(
            d[['category_first', 'category_second'] + FEATS],
            on=['category_first', 'category_second'], how='left')
        assert len(m) == b.shape[0]
        raw[i - 1] = m[FEATS].fillna(0).values
    for fi in range(len(FEATS)):
        raw[:, :, fi] = _rank_norm(raw[:, :, fi])
    _CACHE['base'], _CACHE['raw'] = base, raw
    return base, raw


def variant_scores(variant, base, raw):
    import numpy as np
    if variant == 'base':
        return base
    if variant == 'random':
        rng = np.random.default_rng(2222)
        new = rng.random(base.shape)
    elif variant == 'reversed':
        new = -base
    elif variant == 'equal':
        new = raw.mean(axis=2)
    else:
        new = raw[:, :, FEATS.index({'click': 'click_count', 'read': 'read_time',
                                     'like': 'like_count'}[variant])]
    return _transplant(new, base)


def one(payload):
    variant, fam, it = payload
    import numpy as np
    import scale_common as sc
    from exp_commit_factorial_20261207 import fill_locked
    from run_commit_control import _ratecard_quota, _even_quota
    from scale_solvers import solve_flow

    base, raw = build_raw()
    qs = variant_scores(variant, base, raw)

    orig = sc.load_base
    orig_qjk = sc.generate_ad_period_affinity_enhanced
    ref = {}

    def patched():
        data, pr, _ = orig()
        ref['data'] = data
        data = data.copy()
        data[[f'server_{i}_score_fed' for i in range(1, 11)]] = qs.T
        return data, pr, qs

    def patched_qjk(_data, *a, **kw):
        # 时段偏好与配额固定为参考值，只换服务器-广告分数
        return orig_qjk(ref['data'], *a, **kw)

    sc.load_base = patched
    sc.generate_ad_period_affinity_enhanced = patched_qjk
    try:
        from morph_std import make_std
        if fam == 'uniform':
            from morph import at_knob
            w, shape = at_knob(m=100, family='uniform')
        else:
            w, shape = make_std(fam, 100)
        ds = sc.build_dataset(100, shape, 0.0, custom_w=w, seed=2222, verbose=False)
        Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
        La, _ = sc.generate_La_ik_iterative(it, ds['play_ratios'], ds['role_num'], 8,
                                            2222, min_per_slot=0, allnum_mode='big')
        TC = np.maximum(np.floor(La.sum(axis=1)).astype(int), 1)

        K = Q.shape[2]
        Qbar_b = np.repeat(Q.mean(axis=2)[:, :, None], K, axis=2)
        buy = _ratecard_quota(TB, Q.mean(axis=0), K)
        ev = _even_quota(TB, K)

        f = solve_flow(Q, L, La, TB, TC, it)
        from scale_solvers import greedy_fill
        Tsp = fill_locked(buy, TB, La, TC, Qbar_b)
        Tsp = greedy_fill(Tsp, Q, L, La, TB, TC)
        Tep = fill_locked(ev, TB, La, TC, Qbar_b)
        Tep = greedy_fill(Tep, Q, L, La, TB, TC)
        return dict(variant=variant, seed=2222, config=fam, iteration=it + 1,
                    joa=float(f['sigma']), sp=float((Tsp * Q).sum()),
                    ep=float((Tep * Q).sum()),
                    alloc_joa=int(f['alloc']), alloc_sp=int(Tsp.sum()),
                    alloc_ep=int(Tep.sum()))
    finally:
        sc.load_base = orig
        sc.generate_ad_period_affinity_enhanced = orig_qjk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--variants', default=','.join(VARIANTS))
    a = ap.parse_args()

    vs = [v for v in a.variants.split(',') if v]
    if a.pilot:
        tasks = [(v, 'uniform', 0) for v in vs] + [(v, 'gamma', 48) for v in vs]
    else:
        tasks = [(v, f, it) for v in vs for f in FAMS for it in GRID]

    OUT.mkdir(exist_ok=True)
    p = OUT / 'sensitivity.csv'
    done = set()
    if p.exists() and not a.pilot:
        done = {(r['variant'], r['config'], int(r['iteration']))
                for r in csv.DictReader(open(p, encoding='utf-8-sig'))}
        tasks = [t for t in tasks if (t[0], t[1], t[2] + 1) not in done]
    print(f'tasks={len(tasks)} done={len(done)}', flush=True)

    new = not p.exists()
    fh = open(p, 'a', newline='', encoding='utf-8-sig')
    w = csv.DictWriter(fh, fieldnames=COLS)
    if new:
        w.writeheader()
    n, t0 = 0, time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for fu in as_completed([ex.submit(one, t) for t in tasks]):
            r = fu.result()
            w.writerow({k: r[k] for k in COLS})
            n += 1
            if n % 40 == 0:
                fh.flush()
                print(f'  {n}/{len(tasks)}  {time.time() - t0:.0f}s', flush=True)
    fh.close()
    print(f'done {n} in {time.time() - t0:.0f}s -> {p}')


if __name__ == '__main__':
    main()
