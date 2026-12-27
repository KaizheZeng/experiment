# -*- coding: utf-8 -*-
"""run_cg_tableV.py — 拆开 CG 收尾四档，给 Table V 补 CG 侧那一半。

口径与 run_cg_fix_full.py 完全一致（同一套环境变量、同一实例构造、R=5），
只取 m=100、it=48（正文 t=49）、八种形态，共 8 个任务。

四档是 `solve_cg` 收尾里本来就并行算出的四个候选，构成一个 2x2：
    起底方式  ∈ {模式解起底 pat, 逐时段从零 price}
    排序信号  ∈ {受限主问题的对偶价 v_dual, 原始收益 Q}
输出每个候选各自的 σ，即可把 CG 的损失分解成
    「起底方式」贡献 与 「跨边界信号」贡献，
与 LR 侧 12.6 → 3.9 → 1.4 的 8.7 / 2.5 两项对齐。

用法：
    D:/anaconda/python.exe run_cg_tableV.py
    D:/anaconda/python.exe run_cg_tableV.py --workers 4
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ['LA_EXACT_SUM'] = '1'
os.environ['LA_PEAK_MIX'] = '0'
os.environ['AD_BUDGET_SCALE'] = '1.25'
os.environ['LJK_EXPAND'] = '1.5'
os.environ['BIG_START'] = '800'
os.environ['BIG_STEP'] = '20'
os.environ['RANDOM_SEED'] = '2222'

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results_cg_tableV'
M = 100
IT = 48          # 正文的 t = 49
R_CG = 5
FAMS = ['uniform', 'normal', 'lognormal', 'groups',
        'gamma', 'tiered', 'kbig', 'zipf']
FINISHES = ['pat_raw', 'price_raw', 'pat_dual', 'price_dual']


def build(fam, m):
    if fam == 'uniform':
        from morph import at_knob
        w, _ = at_knob(m=m, family='uniform')
        return w, 'custom', ''
    from morph_std import make_std
    w, _ = make_std(fam, m)
    return w, fam, fam


def one(fam):
    import numpy as np
    import scale_common  # noqa: F401
    from scale_common import RANDOM_SEED, build_dataset, generate_La_ik_iterative
    from scale_solvers import LPBound, solve_cg

    w, shape, family = build(fam, M)
    ds = build_dataset(M, shape, 0.0, custom_w=w)
    Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
    La, all_num = generate_La_ik_iterative(IT, ds['play_ratios'], ds['role_num'], 8,
                                           RANDOM_SEED, min_per_slot=0,
                                           allnum_mode='big')
    TC = np.maximum(np.floor(La.sum(axis=1) * 1.0).astype(int), 1)
    lp = float(LPBound(Q, L).solve(La, L, TB, TC))
    t0 = time.time()
    r = solve_cg(Q, L, La, TB, TC, IT, max_rounds=R_CG)
    el = time.time() - t0

    rec = dict(m=M, config=fam, shape=shape, family=family,
               iteration=IT + 1, all_num=int(all_num),
               lp_bound=lp, elapsed_s=el,
               cg_rounds=int(r['cg_rounds']), n_cols=int(r.get('n_cols', -1)),
               cg_finish=str(r.get('cg_finish', '')),
               sigma=float(r['sigma']), alloc=int(r['alloc']),
               cv_actual=float(np.std(ds['play_ratios']) / np.mean(ds['play_ratios'])))
    for k in FINISHES:
        rec['sig_' + k] = float(r['sigma_by_finish'].get(k, float('nan')))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    recs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, f): f for f in FAMS}
        for fu in as_completed(futs):
            rec = fu.result()
            recs.append(rec)
            print('[%s] sigma=%.3f finish=%s  (%.1fs)'
                  % (rec['config'], rec['sigma'], rec['cg_finish'],
                     rec['elapsed_s']), flush=True)

    recs.sort(key=lambda r: FAMS.index(r['config']))
    (OUT / 'tableV_cg.json').write_text(
        json.dumps(recs, ensure_ascii=False, indent=2), encoding='utf-8')

    import pandas as pd
    df = pd.DataFrame(recs)
    df.to_csv(OUT / 'tableV_cg.csv', index=False, encoding='utf-8-sig')

    print('\n总耗时 %.1f s' % (time.time() - t_all))
    cols = ['config'] + ['sig_' + k for k in FINISHES] + ['sigma', 'cg_finish']
    print(df[cols].to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
