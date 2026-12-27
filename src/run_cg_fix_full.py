# -*- coding: utf-8 -*-
"""run_cg_fix_full.py — 用修好的 CG 收尾口径重算 6 规模 × 8 形态 × 14 点。

背景
  `solve_cg` 原来的收尾只有两档（模式解 + 对偶价逐时段解），排序信号都是
  `Q − π − ν`。π/ν 来自受限主问题，列池越大越把容量内部化，用它给空格排序
  会越来越偏离真实边际价值：同一列池、同一实例，8 形态均值由 9.95% 降到 1.81%。
  2026-11-29 起 `solve_cg` 默认四档取优（上面两档 + 各自换成原始收益 Q 的对照）。

为什么不能直接沿用 results_std_br1_mps0_b20 的 CG 列
  那一列的 JOM/LR 可逐位复现，CG 差 +6.11（实例指纹 lp_bound 两边一致），
  说明是 solve_cg 的实现在两批之间变过。投刊前 CG 列必须同批重算。

口径（与 results_std_br1_mps0_b20 完全一致）
  LA_EXACT_SUM=1 LA_PEAK_MIX=0 AD_BUDGET_SCALE=1.25 LJK_EXPAND=1.5
  BIG_START=800 BIG_STEP=20 RANDOM_SEED=2222
  min_per_slot=0, allnum_mode='big', budget_ratio=1.0, R=5
  迭代网格 it=0,4,...,48,49（对应正文的 1,5,...,49,50）

任务粒度 = (m, 形态, 迭代点)，每个 ≤ 35 s，各自落盘，被工具超时打断后直接
重跑即可续跑，不会丢已完成的工作。

用法：
  D:/anaconda/python.exe run_cg_fix_full.py --m 100 80 --max-seconds 480
  D:/anaconda/python.exe run_cg_fix_full.py --max-seconds 540      # 剩余全部
  D:/anaconda/python.exe run_cg_fix_full.py --verify                # 单点对账
"""

import argparse
import os
import time
from pathlib import Path

# ---- 必须在 import scale_common 之前设定，否则模块级常量会读成默认值 ----
os.environ['LA_EXACT_SUM'] = '1'
os.environ['LA_PEAK_MIX'] = '0'
os.environ['AD_BUDGET_SCALE'] = '1.25'
os.environ['LJK_EXPAND'] = '1.5'
os.environ['BIG_START'] = '800'
os.environ['BIG_STEP'] = '20'
os.environ['RANDOM_SEED'] = '2222'

HERE = Path(__file__).resolve().parent
OUT_DEFAULT = 'results_cgfix_full'

MS = [100, 80, 60, 40, 20, 10]          # 慢的排前面，超时时剩下的都是快的
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']
GRID = list(range(0, 50, 4)) + [49]      # 14 点，与正文同网格
R_CG = 5

COLS = ['m', 'shape', 'config', 'family', 'method', 'iteration', 'all_num',
        'sigma', 'alloc', 'elapsed_s', 'lp_bound', 'gap_pct', 'internal_bound',
        'cg_rounds', 'n_cols', 'cg_finish', 'min_per_slot', 'allnum_mode',
        'ad_budget_scale', 'ljk_expand', 'ljk_ratio', 'neff_actual', 'cv_actual',
        'R']


def build(fam, m):
    """返回 (custom_w, run_scale 口径的 shape 名, family 名)。与 run_morph_compare 一致。"""
    if fam == 'uniform':
        from morph import at_knob
        w, _ = at_knob(m=m, family='uniform')
        return w, 'custom', ''
    from morph_std import make_std
    w, _ = make_std(fam, m)
    return w, fam, fam


def one(payload):
    """单个 (m, 形态, 迭代, R) 任务。"""
    m, fam, it, R = payload
    import numpy as np
    import scale_common  # noqa: F401  （确保环境变量已生效）
    from scale_common import RANDOM_SEED, build_dataset, generate_La_ik_iterative
    from scale_solvers import LPBound, solve_cg

    w, shape, family = build(fam, m)
    ds = build_dataset(m, shape, 0.0, custom_w=w)
    Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
    La, all_num = generate_La_ik_iterative(it, ds['play_ratios'], ds['role_num'], 8,
                                           RANDOM_SEED, min_per_slot=0,
                                           allnum_mode='big')
    TC = np.maximum(np.floor(La.sum(axis=1) * 1.0).astype(int), 1)
    lp = float(LPBound(Q, L).solve(La, L, TB, TC))
    t0 = time.time()
    r = solve_cg(Q, L, La, TB, TC, it, max_rounds=R)
    el = time.time() - t0
    return dict(m=m, shape=shape, config=fam, family=family, method='cg',
                iteration=it + 1, all_num=int(all_num), sigma=float(r['sigma']),
                alloc=int(r['alloc']), elapsed_s=el, lp_bound=lp,
                gap_pct=(lp - float(r['sigma'])) / lp * 100 if lp else float('nan'),
                internal_bound=float(r.get('bound', float('nan'))),
                cg_rounds=int(r['cg_rounds']), n_cols=int(r.get('n_cols', -1)),
                cg_finish=str(r.get('cg_finish', '')),
                min_per_slot=0, allnum_mode='big', ad_budget_scale=1.25,
                ljk_expand=1.5, ljk_ratio=float(L.sum() / TB.sum()),
                neff_actual=float(1.0 / np.sum(ds['play_ratios'] ** 2)),
                cv_actual=float(np.std(ds['play_ratios']) / np.mean(ds['play_ratios'])),
                R=R)


def load_done(path):
    import pandas as pd
    if not path.exists():
        return set(), []
    d = pd.read_csv(path, encoding='utf-8-sig')
    if d.empty:
        return set(), []
    done = {(int(a), str(b), int(c), int(e)) for a, b, c, e in
            zip(d['m'], d['config'], d['iteration'] - 1, d['R'])}
    return done, d.to_dict('records')


def save(path, recs):
    import pandas as pd
    df = pd.DataFrame(recs)
    for c in COLS:
        if c not in df:
            df[c] = float('nan')
    df = df[COLS].sort_values(['R', 'm', 'config', 'iteration'],
                              ascending=[True, False, True, True])
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    os.replace(tmp, path)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--m', type=int, nargs='+', default=MS)
    ap.add_argument('--R', type=int, nargs='+', default=[5],
                    help='列生成轮数，可多值做扫描')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-seconds', type=float, default=480,
                    help='墙钟预算；到点就干净退出，下次续跑')
    ap.add_argument('--out', default=OUT_DEFAULT)
    ap.add_argument('--verify', action='store_true',
                    help='只跑 (m=100, gamma, it=1) 并与 JOM/LR 对账后退出')
    args = ap.parse_args()

    outdir = HERE / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / 'all_configs.csv'
    done, recs = load_done(csv_path)
    print(f'[cgfix] 已有 {len(done)} 个任务完成 → {csv_path}', flush=True)

    if args.verify:
        t0 = time.time()
        r = one((100, 'gamma', 0, 5))
        print(f'[verify] m=100/gamma/it=1 σ={r["sigma"]:.6f} alloc={r["alloc"]} '
              f'finish={r["cg_finish"]}  用时 {time.time() - t0:.1f}s')
        print(f'[verify] lp_bound={r["lp_bound"]:.6f}  '
              f'（JOM 700.137907 / LR 686.045569 应逐位对齐）')
        return 0

    tasks = [(m, fam, it, R) for R in args.R for m in args.m for fam in FAMS
             for it in GRID if (m, fam, it, R) not in done]
    total = len(args.R) * len(args.m) * len(FAMS) * len(GRID)
    print(f'[cgfix] R={args.R} m={args.m} 共 {total} 任务，待跑 {len(tasks)}，'
          f'{args.workers} worker，预算 {args.max_seconds:.0f}s', flush=True)
    if not tasks:
        print('[cgfix] 全部已完成')
        return 0

    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0 = time.time()
    n_done = n_fail = 0
    pending = list(tasks)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while pending and (time.time() - t0) < args.max_seconds:
            wave, pending = pending[:args.workers], pending[args.workers:]
            futs = [pool.submit(one, t) for t in wave]
            for fu, t in zip(futs, wave):
                try:
                    recs.append(fu.result())
                    n_done += 1
                except Exception as e:
                    n_fail += 1
                    print(f'  [FAIL] m={t[0]} {t[1]} it={t[2] + 1}: {e}', flush=True)
            save(csv_path, recs)
            el = time.time() - t0
            print(f'  [{n_done} done / {n_fail} fail] {el:.0f}s  剩 {len(pending)} 任务',
                  flush=True)

    df = save(csv_path, recs)
    print(f'[cgfix] 落盘 {len(df)} 行 → {csv_path}', flush=True)
    if pending:
        print(f'[cgfix] 仍有 {len(pending)} 个任务未跑，重跑本命令即可续跑', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
