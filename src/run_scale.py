"""
run_scale.py — 规模实验主运行器

用法：
  # 正确性验证：m=10 real 数据跑 JOM，与 results_global_optimal/iteration_summary.csv 对比
  python run_scale.py --validate --iterations 20

  # 全规模实验（默认：pareto 形状 CV=1.0，迭代数按规模自适应 100/100/50/25）
  python run_scale.py --servers 10 20 30 50 --methods tfm sfm jom lr cg \
      --shape pareto --cv 1.0 --jom-timelimit 60 --out results

  # 形态族实验 B（拧形态，m=100，N_eff 配平；4 形态 × 2 强度）
  for fam in zipf lognormal kbig tiered; do
    for neff in 25 60; do
      python run_scale.py --servers 100 --methods jom cg lr --family $fam --neff $neff \
          --iterations 5 --jom-timelimit 60 --out results_morphB
    done
  done

  # 形态族实验 A（拧强度，m=100，5 枢纽形态固定，N_eff 6 档；第一档 = 均匀部署）
  for neff in 100 60 40 25 15 10; do
    python run_scale.py --servers 100 --methods jom cg lr --family kbig --neff $neff \
        --iterations 5 --jom-timelimit 60 --out results_morphA
  done

  # CV-4 对照：按 N_eff 反解 CV（恒等式 N_eff=m/(1+CV²)），论文图表继续用 COV 轴
  python run_scale.py --servers 10 --family top --neff 5 --methods jom cg lr --iterations 5 --out results_morphA

输出：results/m{m}_{cfg}/{method}.csv（每次迭代一行：sigma/alloc/elapsed/bound/gap）
      scale_summary.csv（跨规模汇总：mean_sigma_last10 / total_time / mean_gap）
形态族配置的 CSV 额外记录 family / neff_target / neff_actual / cv_actual / knob（旋钮值），
其中 cv_actual 就是论文 COV 轴上的等价 CV。停扫线：N_eff/m ≤ 10%（CV ≥ 3.0）。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scale_common import (build_dataset, generate_La_ik_iterative,
                          BUDGET_RATIO, RANDOM_SEED, AD_BUDGET_SCALE, LJK_EXPAND)
from scale_solvers import SOLVERS, LPBound, greedy_fill
from morph import MORPH_FAMILIES, cv_from_neff, make_family

HERE = Path(__file__).resolve().parent
DEFAULT_ITERS = {10: 100, 20: 100, 30: 50, 50: 25, 100: 25}


def _knob_tag(knob):
    """旋钮 dict → 目录名后缀（只收数值项，如 zipf → _a0.863；tiered 的 tiers 元组被忽略）"""
    if not knob:
        return ''
    parts = [f'{k}{v:g}' for k, v in knob.items()
             if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return '_' + '_'.join(parts) if parts else ''


def run_one(m, shape, cv, methods, iterations, jom_tl, outdir, tag='', alpha=None, custom_w=None,
            family=None, neff_target=None, knob=None, budget_ratio=None,
            shard=0, num_shards=1, iter_range=None, cg_mode=None,
            cg_warm=False, cg_warm_cap=None, iter_list=None, cg_iter_list=None,
            cg_rounds=None, min_per_slot=1, allnum_mode='legacy'):
    """切片模式（iter_list / iter_range / num_shards>1）：只跑指定迭代，
    结果写到 {outdir}/_shards/{cfg_dir}/part*.csv（不写 scale_summary，避免互相覆盖）。
    因为 generate_La_ik_iterative 只依赖 iteration（rng = default_rng(seed+it)），
    各迭代彼此独立，切片后由 merge_shards.py 合并即可，结果与单进程完全等价。
    iter_list：**显式迭代下标列表**（0-based），用于「稀疏网格」——如每 5 轮取 1 点再补末轮，
    可用梯形加权把「全程均值 σ」估到 ≤0.3%，代价只有全 100 轮的 ~1/5。"""
    ds = build_dataset(m, shape, cv, alpha=alpha, custom_w=custom_w)
    Q_ijk, L_jk, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
    role_num, play_ratios = ds['role_num'], ds['play_ratios']
    lp = LPBound(Q_ijk, L_jk)
    cv_actual = float(np.std(play_ratios) / np.mean(play_ratios))
    neff_actual = float(1.0 / np.sum(play_ratios ** 2))
    if custom_w is not None and family is not None:      # 形态族配置（--family + --neff）
        # 标准族口径（neff_target=None）用 {family}_std，避免把「未配平」写成「配平到某值」
        suffix = f'_neff{neff_target:g}' if neff_target is not None else '_std'
        cfg = f'{family}{suffix}' + _knob_tag(knob)
        shape_rec, cv_rec = family, cv_actual
    elif custom_w is not None:                           # 外部权重（demo 等旧路径）
        cfg = 'custom'
        shape_rec, cv_rec = shape, cv_actual
    else:
        cfg = f'zipf_a{alpha}' if shape == 'zipf' else f'{shape}_cv{cv}'
        shape_rec, cv_rec = shape, cv
    br_tag = ('' if budget_ratio is None else f'_br{budget_ratio:g}')
    cfg_dir = f'm{m}_{cfg}{tag}{br_tag}'
    sliced = (num_shards > 1) or (iter_range is not None) or (iter_list is not None) \
        or (cg_iter_list is not None)
    if sliced:
        out_dir = HERE / outdir / '_shards' / cfg_dir
    else:
        out_dir = HERE / outdir / cfg_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if iter_list is not None:
        it_seq = [int(x) for x in iter_list]
        part_name = f'part_grid{len(it_seq):02d}.csv'
        shard_note = f' [网格 {len(it_seq)} 点 it{it_seq[0]+1}..it{it_seq[-1]+1}]'
    elif iter_range is not None:
        lo, hi = int(iter_range[0]), int(iter_range[1])
        it_seq = list(range(lo, hi, num_shards))
        part_name = f'part{lo:03d}_{hi:03d}.csv'
        shard_note = f' [迭代 {lo}..{hi-1}]'
    elif num_shards > 1:
        it_seq = list(range(shard, iterations, num_shards))
        part_name = f'part{shard:03d}.csv'
        shard_note = f' [shard {shard}/{num_shards}]'
    else:
        it_seq, part_name, shard_note = list(range(iterations)), None, ''
    # cg_iter_list：**只让 CG 跑子集**（其余方法跑满 it_seq）。因为 CG 占九成成本而 JOM/LR 很便宜，
    # 这样 JOM/LR 拿到精确全程轨迹、CG 用稀疏网格（梯形加权）估均值，成本几乎不变。
    if cg_iter_list is not None:
        cg_seq = sorted({int(x) for x in cg_iter_list})
        it_seq = sorted(set(it_seq) | set(cg_seq))
        part_name = f'part_all{len(it_seq)}_cg{len(cg_seq)}.csv'
        shard_note = f' [全 {len(it_seq)} 点 / CG 仅 {len(cg_seq)} 点]'
    else:
        cg_seq = None
    print(f'\n{"=" * 64}\n[m={m} | {cfg}] N_eff={neff_actual:.2f} (等价CV={cv_actual:.2f}) '
          f'共 {iterations} 次迭代，本次 {len(it_seq)} 次，方法 {methods}{shard_note}\n{"=" * 64}')

    cg_set = set(cg_seq) if cg_seq is not None else None
    rows = []
    t_start = time.time()
    prev_cols = None            # 跨迭代热启动列池（仅 cg_warm=True 时维护）
    for it in it_seq:
        La_ik, all_num = generate_La_ik_iterative(it, play_ratios, role_num, 8, RANDOM_SEED,
                                                  min_per_slot=min_per_slot,
                                                  allnum_mode=allnum_mode)
        br = BUDGET_RATIO if budget_ratio is None else float(budget_ratio)
        TC = np.maximum(np.floor(La_ik.sum(axis=1) * br).astype(int), 1)
        bound = lp.solve(La_ik, L_jk, TB, TC)
        n_row0 = len(rows)          # 本轮追加的起始下标（CG 网格下本轮可能只追加 2 行）
        for meth in methods:
            if meth == 'cg':
                if cg_set is not None and it not in cg_set:
                    continue           # CG 只在网格点上跑
                if cg_mode is not None:
                    # ---- CG 变体档位（见 cg_restricted.py）----
                    # cg_rounds：列生成轮数预算上限（None = 默认 30）。收紧可同时降耗时与解质量，
                    # 是「CG 计算预算」的标准消融旋钮（结果记入 cg_rounds 列，供分组比较）。
                    from cg_restricted import solve_cg_restricted
                    r = solve_cg_restricted(Q_ijk, L_jk, La_ik, TB, TC, it,
                                            repair_mode=cg_mode,
                                            max_rounds=(cg_rounds or 30),
                                            warm_pool=prev_cols if cg_warm else None,
                                            warm_max_per_ad=cg_warm_cap)
                    if cg_warm and r.get('cols'):
                        prev_cols = r['cols']
                else:
                    # ---- 原版 solve_cg（含 repair_c1c4 + greedy_fill + _per_slot_pass 收尾）----
                    # 同样支持轮数预算：max_rounds 直接透传。
                    r = SOLVERS['cg'](Q_ijk, L_jk, La_ik, TB, TC, it,
                                      max_rounds=(cg_rounds or 30))
            else:
                r = SOLVERS[meth](Q_ijk, L_jk, La_ik, TB, TC, it,
                                  time_limit=jom_tl if meth == 'jom' else None)
            # ---- 拉平收尾（2026-11-29）：对任何方法返回的 T 再跑一次全局贪婪填充，
            # 得到「同一条收尾规则下」的 sigma。纯附加列，不改变 r 的任何数值。
            # 目的：把每个方法的损失拆成「切分」与「收尾」两截——现在 CG 自带 greedy_fill
            # 收尾而 LR 只有一次前向逐时段填充，收尾规则不一致，比出来的差里混着收尾的贡献。
            _T0 = r.get('T')
            if _T0 is not None:
                _T1 = greedy_fill(_T0, Q_ijk, L_jk, La_ik, TB, TC)
                _sig_fin = float((_T1 * Q_ijk).sum()); _alloc_fin = int(_T1.sum())
            else:
                _sig_fin = np.nan; _alloc_fin = np.nan
            gap = (bound - r['sigma']) / bound * 100 if bound and bound == bound else np.nan
            # 曝光集中度（纯附加统计，异常一律 NaN，不影响主流程）
            try:
                from _conc import concentration
                _ex = concentration(r.get('T'))
            except Exception:
                _ex = {}
            rows.append({'m': m, 'shape': shape_rec, 'cv': cv_rec, 'method': meth,
                         'iteration': it + 1, 'all_num': all_num,
                         'sigma': r['sigma'], 'alloc': r['alloc'],
                         'sigma_fin': _sig_fin, 'alloc_fin': _alloc_fin,
                         'elapsed_s': r['elapsed'], 'lp_bound': bound, 'gap_pct': gap,
                         'status': r.get('status', ''),
                         'internal_bound': r.get('bound', np.nan),
                         'cg_rounds': (cg_rounds or '') if meth == 'cg' else '',
                         'min_per_slot': min_per_slot, 'allnum_mode': allnum_mode,
                         'ad_budget_scale': AD_BUDGET_SCALE,
                         'ljk_expand': LJK_EXPAND,
                         'ljk_ratio': float(L_jk.sum() / TB.sum()),
                         'family': family or '', 'neff_target': neff_target,
                         'neff_actual': neff_actual, 'cv_actual': cv_actual,
                         'knob': json.dumps(knob, default=str) if knob else '',
                         **_ex})
        if sliced or (it + 1) % 5 == 0 or it == 0:
            line = f'  it{it+1:3d} all_num={all_num:5d} lp_bound={bound:9.2f} | '
            # 按「本轮实际追加的行」打印，避免 CG 跳点时标签整体错位
            line += ' '.join(f"{r['method']}={r['sigma']:8.2f}" for r in rows[n_row0:])
            print(line, flush=True)

    df = pd.DataFrame(rows)
    if sliced:
        df.to_csv(out_dir / part_name, index=False, encoding='utf-8-sig')
        print(f'[m={m}] {part_name} 完成，{len(df)//max(len(methods),1)} 迭代，'
              f'耗时 {time.time()-t_start:.1f}s → {out_dir / part_name}', flush=True)
        return df
    df.to_csv(out_dir / 'all_methods.csv', index=False, encoding='utf-8-sig')
    for meth in methods:
        sub = df[df.method == meth].drop(columns=['method'])
        sub.to_csv(out_dir / f'{meth}.csv', index=False, encoding='utf-8-sig')
    print(f'[m={m}] 完成，总耗时 {time.time()-t_start:.1f}s → {out_dir}')
    return df


def validate(iterations):
    """m=10 real 数据 + JOM，与 (7) 的结果对比"""
    ref = HERE.parent / 'results_global_optimal' / 'iteration_summary.csv'
    if not ref.exists():
        print(f'[validate] 找不到参照文件 {ref}')
        return
    ref_df = pd.read_csv(ref)
    df = run_one(10, 'real', 0.0, ['jom'], iterations, None, 'results', tag='_validate')
    n = min(iterations, len(ref_df))
    mine = df[df.method == 'jom'].sort_values('iteration')['sigma'].values[:n]
    theirs = ref_df['total_score'].values[:n]
    diff = np.abs(mine - theirs)
    print(f'\n[validate] 对比前 {n} 次迭代：max|Δσ| = {diff.max():.6f}, mean|Δσ| = {diff.mean():.6f}')
    if diff.max() < 1e-6:
        print('[validate] ✓ 数据与求解完全一致（与 (7) 复现成功）')
    elif diff.max() < 1.0:
        print('[validate] ≈ 基本一致（数值精度级差异）')
    else:
        print('[validate] ✗ 差异过大，请检查数据生成链路')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--servers', type=int, nargs='+', default=[10, 20, 30, 50])
    ap.add_argument('--methods', nargs='+', default=['tfm', 'sfm', 'jom', 'lr', 'cg'])
    ap.add_argument('--shape', default='pareto')
    ap.add_argument('--cv', type=float, default=1.0)
    ap.add_argument('--iterations', type=int, nargs='+', default=None,
                    help='每规模迭代数；给 1 个值则全体通用，不给则按 {10:100,20:100,30:50,50:25}')
    ap.add_argument('--jom-timelimit', type=float, default=60)
    ap.add_argument('--out', default='results')
    ap.add_argument('--validate', action='store_true')
    ap.add_argument('--alpha', type=float, default=None,
                    help="shape='zipf' 时的幂律指数（0=均布，1=经典Zipf，越大越集中；默认1.0）")
    ap.add_argument('--family', default=None,
                    help='容量分布形态：CV-4 形状 (top/twin/pareto/linear/real) 或形态族 '
                         f'({"/".join(MORPH_FAMILIES)})；配合 --neff 按 N_eff 配平')
    ap.add_argument('--neff', type=float, default=None,
                    help='目标 N_eff（有效服务器数 = 1/Σr²）；等价 CV = sqrt(m/N_eff-1)')
    ap.add_argument('--kbig-k', type=int, default=None,
                    help='kbig 枢纽数 k（默认 round(0.05m)，m=100 即 5）')
    ap.add_argument('--budget-ratio', type=float, default=None,
                    help='服务器总预算比例 TC = floor(Σ_k La_ik × ratio)，默认 0.75；越小越紧')
    ap.add_argument('--seed', type=int, default=RANDOM_SEED,
                    help='形态族随机种子（lognormal/dirichlet；默认 2222）')
    ap.add_argument('--cg-mode', default=None, choices=['full', 'fill_only', 'price_only', 'none'],
                    help="CG 收尾档位（默认 None = 原版 solve_cg，行为逐位不变）。"
                         "price_only = 列生成主问题解 + 用最优对偶价做分时段精确重解（不含贪心填位）")
    ap.add_argument('--iter-list', type=str, default=None,
                    help='显式迭代下标列表（0-based，逗号分隔），如 "0,5,10,...,95,99"；'
                         '用于稀疏网格近似全程均值（梯形加权），结果写 _shards/part_grid*.csv')
    ap.add_argument('--cg-iter-list', type=str, default=None,
                    help='只让 CG 跑这些迭代（0-based 逗号分隔），其余方法跑 it_seq 全集')
    ap.add_argument('--cg-warm', action='store_true',
                    help='CG 跨迭代热启动：把上一迭代的列池作为本轮初始列（只换供给、结构不变），'
                         '把定价轮数从 ~30 压到个位数。需配合 --cg-mode')
    ap.add_argument('--cg-warm-cap', type=int, default=None,
                    help='热启动每个广告保留的列数上限（默认 None=不限）；越小主问题越快')
    ap.add_argument('--cg-rounds', type=int, default=None,
                    help='CG 列生成轮数预算上限（默认 30）。收紧 = 更快但解更差；'
                         '结果 CSV 记入 cg_rounds 列。需配合 --cg-mode')
    ap.add_argument('--min-per-slot', type=int, default=1,
                    help='每 (服务器, 时段) 的容量下限（默认 1，历史口径）。设 0 关闭地板，'
                         '使 ΣLa 恒等于 all_num；m 大时地板会把供给总量抬高数倍'
                         '（m=100 it=1 实测 4.6×），会抹平形态差异——做形态结论时用它做对照')
    ap.add_argument('--allnum-mode', choices=['legacy', 'sqrt', 'big'], default='legacy',
                    help='广告位总数的增长律。legacy=182+25·it（与 m 无关，历史口径）；'
                         'sqrt=182·√(m/10)+Δ·it（亚线性抬高大 m 的供给密度，'
                         'Δ 按规模适配使各 m 仍在 it=45 撞预算上限 1278）')
    ap.add_argument('--shard', type=int, default=0,
                    help='迭代切片编号（0-based）；配合 --num-shards 把 100 次迭代拆到多进程')
    ap.add_argument('--num-shards', type=int, default=1,
                    help='迭代切片总数；>1 时只跑 it %% num_shards == shard 的迭代，'
                         '结果写 _shards/ 下，需用 merge_shards.py 合并')
    args = ap.parse_args()
    iter_list = [int(x) for x in args.iter_list.split(',')] if args.iter_list else None
    cg_iter_list = [int(x) for x in args.cg_iter_list.split(',')] if args.cg_iter_list else None
    if iter_list is not None:
        args.num_shards = 1          # 网格模式与分片互斥

    if args.validate:
        validate(args.iterations[0] if args.iterations else 20)
        return

    all_df = []
    for mi, m in enumerate(args.servers):
        it = args.iterations[mi] if args.iterations and len(args.iterations) == len(args.servers) \
            else (args.iterations[0] if args.iterations else DEFAULT_ITERS.get(m, 50))
        fam = args.family
        if fam and fam in MORPH_FAMILIES:
            # ---- 形态族路径：按 N_eff 配平生成权重，custom_w 注入 ----
            if args.neff is None:
                ap.error(f'--family {fam} 是形态族，必须同时给 --neff（目标强度）')
            w, knob = make_family(fam, m, args.neff, seed=args.seed, k=args.kbig_k)
            df = run_one(m, fam, 0.0, args.methods, it, args.jom_timelimit, args.out,
                         family=fam, neff_target=args.neff, knob=knob, custom_w=w,
                         budget_ratio=args.budget_ratio,
                         shard=args.shard, num_shards=args.num_shards,
                         cg_mode=args.cg_mode,
                         cg_warm=args.cg_warm, cg_warm_cap=args.cg_warm_cap,
                         iter_list=iter_list, cg_iter_list=cg_iter_list,
                         cg_rounds=args.cg_rounds, min_per_slot=args.min_per_slot,
                         allnum_mode=args.allnum_mode)
        elif fam:
            # ---- CV-4 / real 路径：可用 --neff 反解等价 CV ----
            cv = args.cv
            if args.neff is not None and fam != 'real':
                cv = cv_from_neff(m, args.neff)
                print(f'[neff→cv] m={m}: N_eff={args.neff:g} ⟺ CV={cv:.3f}'
                      f'（恒等式 N_eff=m/(1+CV²)）')
                if cv < 0.05:      # 近均匀：cv_configs 只认 uniform 形状
                    print(f'[neff→cv] CV≈0，改用均匀部署（shape=uniform）')
                    fam, cv = 'uniform', 0.0
            df = run_one(m, fam, cv, args.methods, it, args.jom_timelimit, args.out,
                         budget_ratio=args.budget_ratio,
                         shard=args.shard, num_shards=args.num_shards,
                         cg_mode=args.cg_mode,
                         cg_warm=args.cg_warm, cg_warm_cap=args.cg_warm_cap,
                         iter_list=iter_list, cg_iter_list=cg_iter_list,
                         cg_rounds=args.cg_rounds, min_per_slot=args.min_per_slot,
                         allnum_mode=args.allnum_mode)
        else:
            df = run_one(m, args.shape, args.cv, args.methods, it, args.jom_timelimit, args.out,
                         alpha=args.alpha, budget_ratio=args.budget_ratio,
                         shard=args.shard, num_shards=args.num_shards,
                         cg_mode=args.cg_mode,
                         cg_warm=args.cg_warm, cg_warm_cap=args.cg_warm_cap,
                         iter_list=iter_list, cg_iter_list=cg_iter_list,
                         cg_rounds=args.cg_rounds, min_per_slot=args.min_per_slot,
                         allnum_mode=args.allnum_mode)
        all_df.append(df)

    if args.num_shards > 1:      # 切片模式：不写汇总，交给 merge_shards.py
        return

    full = pd.concat(all_df, ignore_index=True)
    summ = (full.groupby(['m', 'shape', 'method'])
                .agg(mean_sigma_last10=('sigma', lambda s: s.tail(10).mean()),
                     mean_elapsed=('elapsed_s', 'mean'),
                     total_time=('elapsed_s', 'sum'),
                     mean_gap_pct=('gap_pct', 'mean'),
                     n_iters=('iteration', 'count'))
                .reset_index())
    summ_path = HERE / args.out / 'scale_summary.csv'
    if summ_path.exists():
        # 循环跑多配置（如实验 A/B 的 for 循环）时追加合并；同 (m, shape, method) 后者覆盖
        try:
            old = pd.read_csv(summ_path)
            if {'m', 'shape', 'method'}.issubset(old.columns):
                summ = (pd.concat([old, summ], ignore_index=True)
                          .drop_duplicates(subset=['m', 'shape', 'method'], keep='last')
                          .sort_values(['m', 'shape', 'method']).reset_index(drop=True))
        except Exception as e:
            print(f'[summary] 读取旧汇总失败（{e}），仅写本次结果')
    summ.to_csv(summ_path, index=False, encoding='utf-8-sig')
    print('\n===== 汇总 =====')
    print(summ.to_string(index=False))


if __name__ == '__main__':
    main()
