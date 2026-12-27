"""Quick reproducibility check.

Prints sigma, number of placements and wall-clock time for one
(servers, capacity family, iteration) point, for any subset of the methods
reported in the paper. The numbers can be compared against Table II, Table III
and Table IV directly.

Example (the point used in the paper for the single-instance comparison):

    python verify.py --m 100 --family gamma --it 1 --methods jom flow cg lr_price

The paper's environment is applied automatically. Override any of it by setting
the same variable before running.
"""
import argparse
import os
import time

# The paper's configuration. These must be set before scale_common is imported,
# because it reads them at module level.
PAPER_ENV = dict(
    LA_EXACT_SUM='1',
    LA_PEAK_MIX='0',
    AD_BUDGET_SCALE='1.25',
    LJK_EXPAND='1.5',
    BIG_START='800',
    BIG_STEP='20',
    RANDOM_SEED='2222',
)
for _k, _v in PAPER_ENV.items():
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402


def build_weights(family, m):
    """Capacity weights for one of the eight families used in the paper."""
    if family == 'uniform':
        from morph import at_knob
        w, _ = at_knob(m=m, family='uniform')
        return w, 'custom'
    from morph_std import make_std
    w, shape = make_std(family, m)
    return w, shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--m', type=int, default=100)
    ap.add_argument('--family', default='gamma')
    ap.add_argument('--it', type=int, default=1)
    ap.add_argument('--methods', nargs='+',
                    default=['jom', 'flow', 'cg', 'lr_price', 'sp', 'ep'])
    ap.add_argument('--R', type=int, default=30, help='CG rounds')
    ap.add_argument('--lr-rounds', type=int, default=300,
                    help='subgradient rounds for lr / lr_price')
    args = ap.parse_args()

    from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
    from scale_solvers import SOLVERS

    w, shape = build_weights(args.family, args.m)
    ds = build_dataset(args.m, shape, 0.0, custom_w=w, verbose=False)
    Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
    La, all_num = generate_La_ik_iterative(
        args.it, ds['play_ratios'], ds['role_num'], 8, RANDOM_SEED,
        min_per_slot=0, allnum_mode='big')
    TC = np.maximum(np.floor(La.sum(axis=1) * 1.0).astype(int), 1)

    cv = np.std(ds['play_ratios']) / np.mean(ds['play_ratios'])
    print(f'm={args.m}  family={args.family}  iteration={args.it}  '
          f'all_num={all_num}  CV={cv:.4f}  |J|={L.shape[0]}  '
          f'|tensor|={Q.shape}')
    print(f'{"method":10s} {"sigma":>14s} {"alloc":>7s} {"elapsed_s":>10s}')
    for meth in args.methods:
        t0 = time.time()
        if meth == 'cg':
            r = SOLVERS['cg'](Q, L, La, TB, TC, args.it, max_rounds=args.R)
        elif meth == 'lr_price':
            r = SOLVERS['lr_price'](Q, L, La, TB, TC, args.it,
                                    rounds=args.lr_rounds)
        elif meth == 'lr':
            r = SOLVERS['lr'](Q, L, La, TB, TC, args.it,
                              rounds=args.lr_rounds)
        elif meth == 'sp':
            from sp_solver import solve_sp
            r = solve_sp(Q, L, La, TB, TC, args.it)
        elif meth == 'ep':
            from ep_solver import solve_ep
            r = solve_ep(Q, L, La, TB, TC, args.it)
        else:
            r = SOLVERS[meth](Q, L, La, TB, TC, args.it)
        dt = time.time() - t0
        alloc = r.get('alloc', float('nan'))
        print(f'{meth:10s} {r["sigma"]:14.6f} {alloc:7.0f} {dt:10.2f}')


if __name__ == '__main__':
    main()
