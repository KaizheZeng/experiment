# -*- coding: utf-8 -*-
"""run_lr_rounds.py — LR 的对偶迭代轮数扫描（论文口径）。

要回答的问题
  正文的 LR 落差（m=100 全程 7.3%）是不是"没调够"？
  做法：固定实例，只改次梯度轮数 rounds，同时记录
    · bound —— 对偶上界（越小越紧）
    · sigma —— 恢复出的可行解（这才是能交付的东西）
  如果 sigma 随 rounds 不动而 bound 还在降，说明瓶颈在"界 → 可行解"这一步，
  加轮数、加算力都救不了。

两档恢复口径
  seq  : 历史口径（一次前向逐时段填充），对应正文现有数字
  best : 加强恢复（前向/后向取优 + 单广告换位），用于分离"界"与"恢复"

用法：
  D:/anaconda/python.exe run_lr_rounds.py --max-seconds 480
  D:/anaconda/python.exe run_lr_rounds.py --recover seq --max-seconds 480
"""
import argparse
import os
import time
from pathlib import Path

os.environ['LA_EXACT_SUM'] = '1'
os.environ['LA_PEAK_MIX'] = '0'
os.environ['AD_BUDGET_SCALE'] = '1.25'
os.environ['LJK_EXPAND'] = '1.5'
os.environ['BIG_START'] = '800'
os.environ['BIG_STEP'] = '20'
os.environ['RANDOM_SEED'] = '2222'

HERE = Path(__file__).resolve().parent
OUT_DEFAULT = 'results_lr_rounds'

M = 100
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']
ITS = [0, 49]                              # 正文的 it=1 与 it=50
ROUNDS = [3000, 1000, 500, 300, 200, 100, 50, 25, 10]
RECOVERS = ['seq', 'best']

COLS = ['m', 'config', 'family', 'method', 'iteration', 'rounds', 'recover',
        'sigma', 'alloc', 'bound', 'lp_bound', 'gap_sigma_pct', 'gap_bound_pct',
        'elapsed_s', 'all_num', 'min_per_slot', 'allnum_mode']


def build(fam):
    if fam == 'uniform':
        from morph import at_knob
        w, _ = at_knob(m=M, family='uniform')
        return w, 'custom', ''
    from morph_std import make_std
    w, _ = make_std(fam, M)
    return w, fam, fam


def one(payload):
    fam, it, rounds, recover = payload
    import numpy as np
    import scale_common  # noqa: F401
    from scale_common import RANDOM_SEED, build_dataset, generate_La_ik_iterative
    from scale_solvers import LPBound, solve_lr

    w, shape, family = build(fam)
    ds = build_dataset(M, shape, 0.0, custom_w=w)
    Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
    La, all_num = generate_La_ik_iterative(it, ds['play_ratios'], ds['role_num'], 8,
                                           RANDOM_SEED, min_per_slot=0,
                                           allnum_mode='big')
    TC = np.maximum(np.floor(La.sum(axis=1) * 1.0).astype(int), 1)
    lp = float(LPBound(Q, L).solve(La, L, TB, TC))
    t0 = time.time()
    r = solve_lr(Q, L, La, TB, TC, it, rounds=rounds, recover=recover)
    el = time.time() - t0
    sig, bd = float(r['sigma']), float(r['bound'])
    return dict(m=M, config=fam, family=family, method='lr', iteration=it + 1,
                rounds=rounds, recover=recover, sigma=sig, alloc=int(r['alloc']),
                bound=bd, lp_bound=lp,
                gap_sigma_pct=(lp - sig) / lp * 100,
                gap_bound_pct=(bd - lp) / lp * 100,
                elapsed_s=el, all_num=int(all_num), min_per_slot=0,
                allnum_mode='big')


def load_done(path):
    import pandas as pd
    if not path.exists():
        return set(), []
    d = pd.read_csv(path, encoding='utf-8-sig')
    if d.empty:
        return set(), []
    done = {(str(a), int(b), int(c), str(dd)) for a, b, c, dd in
            zip(d['config'], d['iteration'] - 1, d['rounds'], d['recover'])}
    return done, d.to_dict('records')


def save(path, recs):
    import pandas as pd
    df = pd.DataFrame(recs)
    for c in COLS:
        if c not in df:
            df[c] = float('nan')
    df = df[COLS].sort_values(['recover', 'config', 'iteration', 'rounds'])
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    os.replace(tmp, path)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recover', nargs='+', default=RECOVERS, choices=RECOVERS)
    ap.add_argument('--rounds', type=int, nargs='+', default=ROUNDS)
    ap.add_argument('--families', nargs='+', default=FAMS)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max-seconds', type=float, default=480)
    ap.add_argument('--out', default=OUT_DEFAULT)
    args = ap.parse_args()

    outdir = HERE / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / 'all_configs.csv'
    done, recs = load_done(csv_path)
    print(f'[lrR] 已有 {len(done)} 个任务完成 → {csv_path}', flush=True)

    tasks = [(fam, it, R, rec) for rec in args.recover for R in args.rounds
             for fam in args.families for it in ITS
             if (fam, it, R, rec) not in done]
    total = len(args.recover) * len(args.rounds) * len(args.families) * len(ITS)
    print(f'[lrR] 共 {total} 任务，待跑 {len(tasks)}，{args.workers} worker，'
          f'预算 {args.max_seconds:.0f}s', flush=True)
    if not tasks:
        print('[lrR] 全部已完成')
        return 0

    from concurrent.futures import ProcessPoolExecutor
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
                    print(f'  [FAIL] {t}: {e}', flush=True)
            save(csv_path, recs)
            el = time.time() - t0
            print(f'  [{n_done} done / {n_fail} fail] {el:.0f}s  剩 {len(pending)} 任务',
                  flush=True)

    df = save(csv_path, recs)
    print(f'[lrR] 落盘 {len(df)} 行 → {csv_path}', flush=True)
    if pending:
        print(f'[lrR] 仍有 {len(pending)} 个任务未跑，重跑本命令即可续跑', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
