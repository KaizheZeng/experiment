"""run_tuned_full.py — 调优档 + 非联合基线的全量网格。

方法（JOM 复用已有 results_std_br1_mps0_b20）：
  CG   : 调优档 R（命令行 --R，默认 30）
  LR   : price 恢复档（用 v=Q−π−ρ−λ−μ，不是默认 seq）
  SP   : 包段排期（刊例表折算 + 投放前签约）
  EP   : Even Pacing（预算均摊）

口径：6 规模 × 8 形态 × 14 迭代点 = 672 格/方法，与正文网格一致。
      env: LA_EXACT_SUM=1 LA_PEAK_MIX=0 AD_BUDGET_SCALE=1.25 LJK_EXPAND=1.5
           BIG_START=800 BIG_STEP=20 RANDOM_SEED=2222
      CLI: --min-per-slot 0 --allnum-mode big --budget-ratio 1.0

续跑：CSV marker，墙钟预算 --max-seconds，到点干净退出，重跑续跑。
并发：默认 8 worker（上限，16 会耗尽页面文件）。

用法：
  python run_tuned_full.py --verify              # 单点校验
  python run_tuned_full.py --methods lr sp ep    # 先跑便宜的
  python run_tuned_full.py --methods cg --R 30   # 最后跑 CG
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
OUT = HERE / 'results_tuned_full'
MS = [100, 80, 60, 40, 20, 10]
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']
GRID = list(range(0, 50, 4)) + [49]
COLS = ['m', 'config', 'method', 'iteration', 'sigma', 'alloc', 'elapsed_s', 'R']


def build(fam, m):
    if fam == 'uniform':
        from morph import at_knob
        w, _ = at_knob(m=m, family='uniform')
        return w, 'custom'
    from morph_std import make_std
    w, _ = make_std(fam, m)
    return w, fam


def one(payload):
    """单个 (m, fam, it, method, R) 任务。"""
    m, fam, it, meth, R = payload
    import numpy as np
    from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
    from scale_solvers import SOLVERS, greedy_fill

    w, shape = build(fam, m)
    ds = build_dataset(m, shape, 0.0, custom_w=w)
    Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
    La, all_num = generate_La_ik_iterative(
        it, ds['play_ratios'], ds['role_num'], 8, RANDOM_SEED,
        min_per_slot=0, allnum_mode='big')
    TC = np.maximum(np.floor(La.sum(axis=1) * 1.0).astype(int), 1)

    t0 = time.time()
    if meth == 'cg':
        r = SOLVERS['cg'](Q, L, La, TB, TC, it, max_rounds=R)
    elif meth == 'lr_price':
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
    return dict(m=m, config=fam, method=meth, iteration=it + 1,
                sigma=sig, alloc=int(T1.sum()), elapsed_s=el,
                R=(R if meth == 'cg' else 0))


def load_done(path):
    import pandas as pd
    if not path.exists():
        return set(), []
    d = pd.read_csv(path, encoding='utf-8-sig')
    if d.empty:
        return set(), []
    done = {(int(a), str(b), int(c), str(e)) for a, b, c, e in
            zip(d['m'], d['config'], d['iteration'] - 1, d['method'])}
    return done, d.to_dict('records')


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
    ap.add_argument('--methods', nargs='+', default=['lr_price', 'sp', 'ep', 'cg'])
    ap.add_argument('--R', type=int, default=30, help='CG 调优轮数')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-seconds', type=float, default=480)
    ap.add_argument('--out', default='results_tuned_full')
    ap.add_argument('--verify', action='store_true')
    args = ap.parse_args()

    outdir = HERE / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / 'all_configs.csv'
    done, recs = load_done(csv_path)
    print(f'[tuned] 已有 {len(done)} 行 → {csv_path}', flush=True)

    if args.verify:
        for meth in args.methods:
            t0 = time.time()
            r = one((100, 'gamma', 0, meth, args.R))
            print(f'[verify] {meth}: σ={r["sigma"]:.6f} alloc={r["alloc"]} '
                  f'{time.time()-t0:.1f}s', flush=True)
        return 0

    tasks = [(m, fam, it, meth, args.R)
             for meth in args.methods for m in MS for fam in FAMS for it in GRID
             if (m, fam, it, meth) not in done]
    total = len(args.methods) * len(MS) * len(FAMS) * len(GRID)
    print(f'[tuned] 共 {total} 任务，待跑 {len(tasks)}，'
          f'{args.workers} worker，预算 {args.max_seconds:.0f}s', flush=True)
    if not tasks:
        print('[tuned] 全部已完成')
        return 0

    import multiprocessing as mp
    t0 = time.time()
    n_done = n_fail = 0
    pool = mp.Pool(processes=args.workers)
    try:
        # imap_unordered: 单个僵死/超慢任务不会阻塞其它结果返回；
        # 到墙钟预算后 terminate 强杀 worker，绝不 join 等待卡住的进程。
        for rec in pool.imap_unordered(one, tasks, chunksize=1):
            recs.append(rec)
            n_done += 1
            if n_done % 8 == 0:
                save(csv_path, recs)
                print(f'  [{n_done} done / {n_fail} fail] {time.time()-t0:.0f}s  '
                      f'剩 {len(tasks)-n_done}', flush=True)
            if (time.time() - t0) >= args.max_seconds:
                break
    finally:
        pool.terminate()
        pool.join()
    n_left = len(tasks) - n_done
    print(f'[tuned] 落盘 {len(save(csv_path, recs))} 行', flush=True)
    if n_left > 0:
        print(f'[tuned] 未跑完，剩 {n_left}，重跑本命令续跑', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
