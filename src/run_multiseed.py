# -*- coding: utf-8 -*-
"""run_multiseed.py — 多实例（多种子）重复实验。

目的：正文每个 (m, 形态) 格只有一个实例，审稿人可问「结论是不是这一个种子的巧合」。
本脚本对同一配置换 RANDOM_SEED 生成多个独立实例，各方法在同一实例上求解，
用于报告 mean ± 95% CI 与「架构排序在每个实例上都成立」的统计证据。

口径与 run_tuned_full.py 完全一致（LA_EXACT_SUM=1 等），只是把 seed 变成扫描维度。
seed=2222 是主结果集用的种子，必须逐位复现已发表数字（--verify 校验）。

用法：
  python run_multiseed.py --verify
  python run_multiseed.py --ms 100 --seeds 2222 3333 4444 5555 6666 --methods jom lr cg
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.update(dict(
    LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
    LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))

HERE = Path(__file__).resolve().parent
MS = [100, 80, 60, 40, 20, 10]
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']
GRID = list(range(0, 50, 4)) + [49]
COLS = ['seed', 'm', 'config', 'method', 'iteration', 'sigma', 'alloc', 'elapsed_s']


def build(fam, m):
    if fam == 'uniform':
        from morph import at_knob
        w, _ = at_knob(m=m, family='uniform')
        return w, 'custom'
    from morph_std import make_std
    w, _ = make_std(fam, m)
    return w, fam


def one(payload):
    """单个 (seed, m, fam, it, method) 任务。"""
    seed, m, fam, it, meth = payload
    import numpy as np
    from scale_common import build_dataset, generate_La_ik_iterative
    from scale_solvers import SOLVERS, greedy_fill

    w, shape = build(fam, m)
    ds = build_dataset(m, shape, 0.0, custom_w=w, seed=seed, verbose=False)
    Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
    La, all_num = generate_La_ik_iterative(
        it, ds['play_ratios'], ds['role_num'], 8, seed,
        min_per_slot=0, allnum_mode='big')
    TC = np.maximum(np.floor(La.sum(axis=1) * 1.0).astype(int), 1)

    t0 = time.time()
    if meth == 'jom':
        r = SOLVERS['jom'](Q, L, La, TB, TC, it)
    elif meth == 'cg':
        r = SOLVERS['cg'](Q, L, La, TB, TC, it, max_rounds=5)
    elif meth == 'lr':
        r = SOLVERS['lr_price'](Q, L, La, TB, TC, it)
    elif meth == 'sp':
        from sp_solver import solve_sp
        r = solve_sp(Q, L, La, TB, TC, it)
    elif meth == 'ep':
        from ep_solver import solve_ep
        r = solve_ep(Q, L, La, TB, TC, it)
    else:
        raise ValueError(meth)
    el = time.time() - t0

    # 与主结果集一致的拉平收尾
    T1 = greedy_fill(r['T'], Q, L, La, TB, TC)
    sig = float((T1 * Q).sum())
    return dict(seed=seed, m=m, config=fam, method=meth, iteration=it + 1,
                sigma=sig, alloc=int(T1.sum()), elapsed_s=el)


def load_done(path):
    import pandas as pd
    if not path.exists():
        return set(), []
    d = pd.read_csv(path, encoding='utf-8-sig')
    if d.empty:
        return set(), []
    done = {(int(a), int(b), str(c), int(e), str(f)) for a, b, c, e, f in
            zip(d['seed'], d['m'], d['config'], d['iteration'] - 1, d['method'])}
    return done, d.to_dict('records')


def save(path, recs):
    import pandas as pd
    df = pd.DataFrame(recs)
    for c in COLS:
        if c not in df:
            df[c] = float('nan')
    df = df[COLS].sort_values(['method', 'seed', 'm', 'config', 'iteration'])
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    os.replace(tmp, path)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int,
                    default=[2222, 3333, 4444, 5555, 6666])
    ap.add_argument('--ms', nargs='+', type=int, default=[100])
    ap.add_argument('--fams', nargs='+', default=FAMS)
    ap.add_argument('--methods', nargs='+', default=['jom', 'lr', 'cg'])
    ap.add_argument('--points', nargs='+', type=int, default=None,
                    help='只跑这些迭代点（1-based，如 1 25 50）；默认全 14 点')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-seconds', type=float, default=1500)
    ap.add_argument('--out', default='results_multiseed')
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()

    grid = GRID if args.points is None else [t - 1 for t in args.points]

    if args.verify:
        # seed=2222 必须复现主结果集（results_std_br1_mps0_b20）
        for meth in args.methods:
            for it in (0, 49):
                t0 = time.time()
                r = one((2222, 100, 'gamma', it, meth))
                print(f'[verify] {meth} m=100 gamma t={it+1}: '
                      f'sigma={r["sigma"]:.6f} alloc={r["alloc"]} '
                      f'{time.time()-t0:.1f}s', flush=True)
        return 0

    outdir = HERE / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / 'all_configs.csv'
    done, recs = load_done(csv_path)
    print(f'[multiseed] 已有 {len(done)} 行 → {csv_path}', flush=True)

    tasks = [(s, m, fam, it, meth)
             for meth in args.methods for s in args.seeds
             for m in args.ms for fam in args.fams for it in grid
             if (s, m, fam, it, meth) not in done]
    total = len(args.methods) * len(args.seeds) * len(args.ms) * len(args.fams) * len(grid)
    print(f'[multiseed] 共 {total} 任务，待跑 {len(tasks)}，'
          f'{args.workers} worker，预算 {args.max_seconds:.0f}s', flush=True)
    if not tasks:
        print('[multiseed] 全部已完成')
        return 0

    import multiprocessing as mp
    t0 = time.time()
    n_done = n_fail = 0
    pool = mp.Pool(processes=args.workers)
    try:
        for rec in pool.imap_unordered(one, tasks, chunksize=1):
            recs.append(rec)
            n_done += 1
            if n_done % 16 == 0:
                save(csv_path, recs)
                el = time.time() - t0
                print(f'  [{n_done}/{len(tasks)}] {el:.0f}s  '
                      f'ETA {el/n_done*(len(tasks)-n_done):.0f}s', flush=True)
            if (time.time() - t0) >= args.max_seconds:
                break
    finally:
        pool.terminate()
        pool.join()
    n_left = len(tasks) - n_done
    print(f'[multiseed] 落盘 {len(save(csv_path, recs))} 行', flush=True)
    if n_left > 0:
        print(f'[multiseed] 未跑完，剩 {n_left}，重跑本命令续跑', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
