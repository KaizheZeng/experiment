"""
run_pacing.py — 节奏偏差（pacing deviation）定向重跑

测什么：契约给品类 j 的时隙配额分布 L[j,k]，实际投放是 T[:,j,k]。
比较三个架构谁更偏离契约节奏。候选指标（先看哪个有区分度）：

  pace_tv      = 0.5 * Σ_k |a_jk − p_jk| 的品类均值
                 p_jk = L[j,k]/Σ_k L[j,k]，a_jk = delivered_jk/D_j
  pace_l1      = Σ_k |a_jk − p_jk|（未折半）
  slots_used   = 实际有投放的时隙数
  top1_share   = 最大时隙投放占比
  quota_cv     = 各时隙 delivered_jk/L[j,k] 的变异系数（仅 L>0 时隙）
  unfilled_q   = 配额>0 但实际=0 的时隙数

口径与 run_fulfilment.py 完全一致（论文口径）。

用法：
  python run_pacing.py --probe                 # gamma 单点三方法，看区分度
  python run_pacing.py --round last --workers 8
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.update(dict(
    LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
    LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20',
    RANDOM_SEED='2222', LR_ROUNDS='3000'))

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results_pacing'
FAMS = ['uniform', 'normal', 'lognormal', 'groups', 'gamma', 'tiered', 'kbig', 'zipf']
GRID = list(range(0, 50, 4)) + [49]
COLS = ['m', 'config', 'iteration', 'method', 'sigma', 'alloc',
        'pace_tv', 'pace_l1', 'slots_used', 'top1_share', 'quota_cv',
        'unfilled_q', 'elapsed_s', 'R']


def build(fam, m):
    if fam == 'uniform':
        from morph import at_knob
        w, _ = at_knob(m=m, family='uniform')
        return w, 'custom'
    from morph_std import make_std
    w, _ = make_std(fam, m)
    return w, fam


def one(payload):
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
    if meth == 'jom':
        r = SOLVERS['jom'](Q, L, La, TB, TC, it, time_limit=60)
    elif meth == 'cg':
        r = SOLVERS['cg'](Q, L, La, TB, TC, it, max_rounds=R)
    elif meth == 'lr_price':
        r = SOLVERS['lr_price'](Q, L, La, TB, TC, it, rounds=3000)
    else:
        raise ValueError(meth)
    el = time.time() - t0

    T1 = greedy_fill(r['T'], Q, L, La, TB, TC)
    sig = float((T1 * Q).sum())

    delivered = T1.sum(axis=0).astype(float)          # (J, K) 按品类×时隙聚合
    Lq = L.astype(float)
    qsum = Lq.sum(axis=1)
    dsum = delivered.sum(axis=1)
    valid = (qsum > 0) & (dsum > 0)
    p = Lq[valid] / qsum[valid, None]
    a = delivered[valid] / dsum[valid, None]
    tv = 0.5 * np.abs(a - p).sum(axis=1)

    slots = (delivered[valid] > 0).sum(axis=1).astype(float)
    top1 = a.max(axis=1)

    # 配额利用率的变异系数（只在配额>0的时隙上算）
    cvs, unf = [], []
    for j in np.where(valid)[0]:
        qj = Lq[j] > 0
        u = delivered[j, qj] / Lq[j, qj]
        if len(u) > 1 and u.mean() > 0:
            cvs.append(u.std() / u.mean())
        unf.append(int(((Lq[j] > 0) & (delivered[j] == 0)).sum()))
    quota_cv = float(np.mean(cvs)) if cvs else float('nan')
    unfilled = float(np.mean(unf)) if unf else float('nan')

    return dict(m=m, config=fam, iteration=it + 1, method=meth,
                sigma=sig, alloc=int(T1.sum()),
                pace_tv=float(tv.mean()), pace_l1=float(2 * tv.mean()),
                slots_used=float(slots.mean()), top1_share=float(top1.mean()),
                quota_cv=quota_cv, unfilled_q=unfilled,
                elapsed_s=el, R=(R if meth == 'cg' else 0))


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
    df = df[COLS].sort_values(['method', 'config', 'iteration'])
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', default=['jom', 'cg', 'lr_price'])
    ap.add_argument('--configs', nargs='+', default=FAMS)
    ap.add_argument('--R', type=int, default=5)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--round', choices=['probe', 'last', 'all'], default='probe')
    ap.add_argument('--probe', action='store_true')
    args = ap.parse_args()
    if args.probe:
        args.round = 'probe'

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / 'all_configs.csv'
    done, recs = load_done(csv_path)
    print(f'[pacing] 已有 {len(done)} 行 → {csv_path}', flush=True)

    if args.round == 'probe':
        for meth in args.methods:
            t0 = time.time()
            r = one((100, 'gamma', 48, meth, args.R))
            print(f'[probe] {meth:9s} σ={r["sigma"]:8.2f} '
                  f'TV={r["pace_tv"]:.4f} slots={r["slots_used"]:.2f} '
                  f'top1={r["top1_share"]:.3f} cv={r["quota_cv"]:.3f} '
                  f'unfilled={r["unfilled_q"]:.2f} ({time.time()-t0:.0f}s)', flush=True)
        return 0

    its = [48] if args.round == 'last' else GRID
    tasks = [(100, fam, it, meth, args.R)
             for fam in args.configs for it in its for meth in args.methods
             if (100, fam, it, meth) not in done]
    print(f'[pacing] 待跑 {len(tasks)} 点，workers={args.workers}', flush=True)
    t_start = time.time()
    n_ok = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, t): t for t in tasks}
        for fu in as_completed(futs):
            t = futs[fu]
            try:
                r = fu.result()
                recs.append(r); n_ok += 1
                if n_ok % 8 == 0:
                    save(csv_path, recs)
                    print(f'  [{n_ok}/{len(tasks)}] {t[1]}/{t[3]} '
                          f'TV={r["pace_tv"]:.4f} ({time.time()-t_start:.0f}s)', flush=True)
            except Exception as e:
                print(f'  FAILED {t}: {type(e).__name__}: {e}', flush=True)
    save(csv_path, recs)
    print(f'[pacing] 完成 {n_ok}/{len(tasks)}，用时 {time.time()-t_start:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
