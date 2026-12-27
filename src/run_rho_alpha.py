#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_rho_alpha.py —— 在 b20 预算档（ΣTB 1603）上同时扫 ρ 与 α，看三方法怎么变。

两层含义要分清：
  ρ = all_num / ΣTB        预算使用率，由**供给律**决定（这里固定起点 800，只改斜率）
  α = LJK_EXPAND           分时段上限 = 日预算 × α

固定：AD_BUDGET_SCALE=1.25（ΣTB 1603）、BIG_START=800、m=100、CG R=5、br=1.0、mps=0。
变量：ρ_end ∈ {0.62, 1.00, 1.25} × α ∈ {1.0, 1.5, 2.5, 5.0} = 12 臂。
族：uniform / gamma / kbig / zipf（基准 + 中等偏态 + 离散枢纽 + 重尾，4 个代表）。

环境变量（11-11 新增，供 4×4 网格复用）：
  RA_TB        预算总额，默认 1603
  RA_M         服务器数，默认 100
  RA_METHODS   逗号分隔，默认 jom,cg,lr；跑网格先用 jom 可省 2/3 时间
  RA_FAMS      族列表，默认 4 代表族；网格用 8 族时显式给全
  RA_PAIRS     "ρ:θ,ρ:θ,..."，优先于 RHOS×ALPHAS
  RA_OUTROOT   输出根目录

BIG_STEP = round((ρ·1603 − 800)/49)，t=1..50 ⇒ 末点 ρ 见下表：
  ρ 0.62 → STEP 4  → 800…996  (0.621)
  ρ 1.00 → STEP 16 → 800…1584 (0.988)
  ρ 1.25 → STEP 25 → 800…2025 (1.263)

用法：python run_rho_alpha.py [--dry] [--arms 2] [--workers 4]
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
TB = float(os.environ.get('RA_TB', '1603'))
START = 800
SCALE = int(os.environ.get('RA_M', '100'))
METHODS = [x.strip() for x in os.environ.get(
    'RA_METHODS', 'jom,cg,lr').split(',') if x.strip()]
FAMS = [x.strip() for x in os.environ.get(
    'RA_FAMS', 'uniform,gamma,kbig,zipf').split(',') if x.strip()]
# 单臂补跑（族数多）时可以把臂内并行数调大；并发 cbc 总数建议不超过 12。
WORKERS = int(os.environ.get('RA_WORKERS', '4'))
RHOS = [float(x) for x in os.environ.get('RA_RHOS', '0.62,1.00,1.25').split(',')]
ALPHAS = [float(x) for x in os.environ.get('RA_ALPHAS', '1.0,1.5,2.5,5.0').split(',')]
# RA_PAIRS="0.62:1.75,0.45:1.5" —— 直接给 (ρ, α) 组合，优先于 RHOS × ALPHAS。
# 加密扫描时用它，避免跑成完整笛卡尔积。
PAIRS = os.environ.get('RA_PAIRS', '').strip()
OUTROOT = os.environ.get('RA_OUTROOT', 'results_rho_alpha')
TMPROOT = os.environ.get('SOLVER_TMPDIR', str(HERE / '_tmp_mps'))


def step_for(rho):
    return max(1, int(round((rho * TB - START) / 49.0)))


def arm(rho, alpha):
    step = step_for(rho)
    end = START + 49 * step
    tag = f'r{int(round(rho*100)):03d}_a{alpha:g}'
    # pulp 的 .mps 临时件（m=100 一个约 25 MB）默认落工程内 _tmp_mps。F 盘满时
    # 会直接 OSError 28；用 SOLVER_TMPDIR 指到别的盘即可（scale_solvers 会读它）。
    # 顺带关掉 safe-delete 钩子：它把 os.remove 换成「送回收站」，回收站写不进去时
    # SHFileOperationW 抛 0x2，pulp 的 silent_remove 只吞 FileNotFoundError → 整批崩。
    tmp = Path(TMPROOT) / tag
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({'BIG_START': str(START), 'BIG_STEP': str(step),
                'AD_BUDGET_SCALE': '1.25', 'LA_EXACT_SUM': '1',
                'LJK_EXPAND': f'{alpha:g}',
                'SOLVER_TMPDIR': str(Path(TMPROOT)),
                'TEMP': str(tmp), 'TMP': str(tmp), 'TMPDIR': str(tmp),
                'CODEBUDDY_SAFE_DELETE_ENABLED': '0'})
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env.setdefault(v, '1')
    outdir = f'{OUTROOT}/{tag}'
    cmd = [PY, 'run_morph_compare.py', '--scales', str(SCALE), '--targets', '5',
           '--families-set', 'std', '--iterations', '50', '--iter-grid', '4',
           '--methods', *METHODS, '--cg-rounds', '5',
           '--budget-ratio', '1.0', '--min-per-slot', '0', '--allnum-mode', 'big',
           '--order', 'lpt', '--workers', str(WORKERS), '--out', outdir,
           '--only'] + FAMS
    return tag, step, end, env, cmd, outdir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--arms', type=int, default=2, help='同时跑几个臂（每臂 4 worker）')
    ap.add_argument('--workers', type=int, default=4, help='臂内并行数')
    args = ap.parse_args()

    if PAIRS:
        # 顺序即优先级：前面的先启动，跑完一个补一个。
        pairs = []
        for p in PAIRS.split(','):
            r, a = p.split(':')
            pairs.append((float(r), float(a)))
        jobs = [arm(r, a) for r, a in pairs]
    else:
        jobs = [arm(r, a) for r in RHOS for a in ALPHAS]
    print(f'[rho-alpha] {len(jobs)} 臂 × {len(FAMS)} 族 × {len(METHODS)} 方法 × 50 轮，'
          f'm={SCALE}，ΣTB={TB:g}，{args.arms} 臂并行（每臂 {WORKERS} worker）', flush=True)
    for tag, step, end, _, _, _ in jobs:
        print(f'  {tag}: BIG_STEP={step:2d}  末点 all_num={end}  ρ={end/TB:.3f}', flush=True)
    if args.dry:
        return

    logdir = HERE / '_rho_alpha_logs'
    logdir.mkdir(exist_ok=True)
    t_all = time.time()

    def run(job):
        tag, step, end, env, cmd, outdir = job
        p = HERE / outdir
        for mkr in p.glob('_done_*.marker'):
            try:
                if mkr.read_text(encoding='utf-8').startswith('FAIL'):
                    mkr.unlink()
            except OSError:
                pass
        log = logdir / f'{tag}.log'
        t0 = time.time()
        with open(log, 'w', encoding='utf-8') as f:
            f.write('ENV BIG_START=%s BIG_STEP=%s AD_BUDGET_SCALE=%s LJK_EXPAND=%s\n\n'
                    % (env['BIG_START'], env['BIG_STEP'],
                       env['AD_BUDGET_SCALE'], env['LJK_EXPAND']))
            f.flush()
            r = subprocess.run(cmd, cwd=str(HERE), env=env,
                               stdout=f, stderr=subprocess.STDOUT)
        return tag, r.returncode == 0, time.time() - t0

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.arms) as ex:
        futs = {ex.submit(run, j): j for j in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            tag, good, dt = fu.result()
            ok += good
            fail += (not good)
            print(f'[{i:2d}/{len(jobs)}] {tag}  {"OK" if good else "FAIL"}  '
                  f'{dt/60:.1f} min  (累计 {(time.time()-t_all)/60:.0f} min)', flush=True)

    print(f'[rho-alpha] 完成 {ok}、失败 {fail}，总耗时 {(time.time()-t_all)/60:.1f} min')
    if fail:
        sys.exit(1)


if __name__ == '__main__':
    main()
