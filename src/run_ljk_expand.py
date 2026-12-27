"""run_ljk_expand.py — 扫「时段配额放大系数 α」（LJK_EXPAND）的调度器。

一次只改一个旋钮：L_jk[j,k] = clip(round(L_j * α * w_jk), 0, L_j)。C2 形式不变，只换右端值。
其余全部沿用 mps0-b20 口径（min_per_slot=0 + LA_EXACT_SUM=1 + br=1.0 + CG R=5 + 14 点网格）。

规模定标（保证 ρ 恒定，与 m 无关）：
    BIG_START = 8m     BIG_STEP = 0.2m     AD_BUDGET_SCALE = 0.0125m
  m=100 → 800 / 20 / 1.25     （≡ b20，已有数据可直接对照）
  m=300 → 2400 / 60 / 3.75

环境变量（BIG_*/AD_BUDGET_SCALE/LA_EXACT_SUM/LJK_EXPAND）在**进程级**生效，且 scale_common
在 import 时读它们 ⇒ 每个 (α, m) 臂必须是独立子进程，不能塞进同一个进程池。

用法：
  # 试点：4 个 α × m=100 × 3 族 × 4 点（≈10 min）
  python run_ljk_expand.py --alphas 1.0 1.5 2.5 5.0 --scales 100 --iter-grid 17 \
      --only uniform gamma zipf --tag pilot

  # 正式：4 个 α × 2 规模 × 8 族 × 14 点（≈2-4 h）
  python run_ljk_expand.py --alphas 1.0 1.5 2.5 5.0 --scales 100 300 --iter-grid 4 \
      --arm-workers 3 --tag full
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
STD_FAMS = ['uniform', 'normal', 'lognormal', 'gamma', 'zipf', 'kbig', 'tiered', 'groups']


def scale_env(m):
    """规模定标三件套 + 撤地板（ρ 恒定，见 MEMORY §10）。"""
    return {'BIG_START': str(8 * m), 'BIG_STEP': str(int(0.2 * m)),
            'AD_BUDGET_SCALE': str(0.0125 * m), 'LA_EXACT_SUM': '1'}


def arm_cmd(m, a, iterations, iter_grid, only, outdir, workers, methods):
    cmd = [PY, 'run_morph_compare.py', '--scales', str(m), '--targets', '5',
           '--families-set', 'std', '--iterations', str(iterations),
           '--iter-grid', str(iter_grid), '--methods'] + methods + [
           '--budget-ratio', '1.0', '--min-per-slot', '0', '--cg-rounds', '5',
           '--allnum-mode', 'big',
           '--workers', str(workers), '--out', outdir, '--order', 'lpt']
    if only:
        cmd += ['--only'] + only
    return cmd


def run_arm(m, a, cmd, tag, logdir, dry, outdir=None):
    env = dict(os.environ)
    env.update(scale_env(m))
    env['LJK_EXPAND'] = f'{a:g}'
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env.setdefault(v, '1')
    if dry:
        print(f'  [dry] a={a:g} m={m}: ' +
              ' '.join(f'{k}={env[k]}' for k in
                       ('BIG_START', 'BIG_STEP', 'AD_BUDGET_SCALE', 'LJK_EXPAND')),
              flush=True)
        return m, a, True, 0.0, ''
    # 清掉上一轮写下的 FAIL marker（否则 run_morph_compare 会把它当"已完成"跳过）
    if outdir:
        p = HERE / outdir
        for mkr in p.glob('_done_*.marker'):
            try:
                if mkr.read_text(encoding='utf-8').startswith('FAIL'):
                    mkr.unlink()
            except OSError:
                pass
    logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / f'a{a:g}_m{m}.log'
    t0 = time.time()
    with open(log, 'w', encoding='utf-8') as f:
        f.write('CMD ' + ' '.join(cmd) + '\n')
        f.write('ENV ' + ' '.join(f'{k}={env[k]}' for k in
                                 ('BIG_START', 'BIG_STEP', 'AD_BUDGET_SCALE',
                                  'LA_EXACT_SUM', 'LJK_EXPAND')) + '\n\n')
        f.flush()
        r = subprocess.run(cmd, cwd=str(HERE), env=env, stdout=f, stderr=subprocess.STDOUT)
    return m, a, r.returncode == 0, time.time() - t0, str(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alphas', type=float, nargs='+', default=[1.0, 1.5, 2.5, 5.0])
    ap.add_argument('--scales', type=int, nargs='+', default=[100, 300])
    ap.add_argument('--only', nargs='+', default=None, help='只跑这些形态族')
    ap.add_argument('--iterations', type=int, default=50)
    ap.add_argument('--iter-grid', type=int, default=4)
    ap.add_argument('--methods', nargs='+', default=['jom', 'cg', 'lr'])
    ap.add_argument('--arm-workers', type=int, default=3,
                    help='每个臂内部并发跑几个形态族（8 族/臂时 2~3 合适）')
    ap.add_argument('--concurrent', type=int, default=4,
                    help='同时跑几个 (α,m) 臂；受核数约束，'
                         'arm-workers × concurrent 建议 ≤ 14')
    ap.add_argument('--tag', default='full')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    arms = []
    for m in args.scales:
        for a in args.alphas:
            out = f'results_ljk_{args.tag}_a{a:g}_m{m}'
            cmd = arm_cmd(m, a, args.iterations, args.iter_grid, args.only, out,
                          args.arm_workers, args.methods)
            arms.append((m, a, cmd, out))

    n_pts = len(range(0, args.iterations, args.iter_grid)) + 1
    n_fam = len(args.only) if args.only else len(STD_FAMS)
    print(f'[ljk] {len(arms)} 个臂 = {len(args.alphas)} α × {len(args.scales)} 规模；'
          f'每臂 {n_fam} 族 × {n_pts} 点 × {len(args.methods)} 方法 '
          f'= {n_fam * n_pts * len(args.methods)} 次求解', flush=True)
    for m, a, cmd, out in arms:
        e = scale_env(m)
        print(f'  α={a:g} m={m}: LJK_EXPAND={a:g} ' +
              ' '.join(f'{k}={v}' for k, v in e.items()), flush=True)
    if args.dry_run:
        print('\n[dry] 例：', ' '.join(arms[0][2]), flush=True)
        print(f'[dry] arm-workers={args.arm_workers} concurrent={args.concurrent}', flush=True)
        return

    logdir = HERE / 'logs_ljk' / args.tag
    t0 = time.time()
    ok = 0
    with ThreadPoolExecutor(max_workers=args.concurrent) as pool:
        futs = {pool.submit(run_arm, m, a, cmd, args.tag, logdir, False, out): (m, a)
                for m, a, cmd, out in arms}
        for i, fu in enumerate(as_completed(futs), 1):
            m, a, good, el, log = fu.result()
            ok += good
            el_all = time.time() - t0
            print(f'  [{i}/{len(arms)}] α={a:g} m={m} {"OK" if good else "FAIL"} '
                  f'{el/60:5.1f} min | 累计 {el_all/60:5.1f} min  '
                  f'{"log: " + log if not good else ""}', flush=True)
    print(f'\n[ljk] {ok}/{len(arms)} 臂成功，总耗时 {(time.time() - t0)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
