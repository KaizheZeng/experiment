"""
morph.py — 服务器容量分布形态族（CV 四形态的替代；单一事实来源）

为什么需要它：见 形态族设计.md §1 —— CV 受控四形态（top/twin/pareto/linear）在大 m 下退化：
头部份额按 ~1/√m 收缩被均匀尾淹没、高 CV 下形态不可用、固定 CV 的强度含义随 m 漂移。

强度轴统一用 N_eff = 1/Σrᵢ²（有效服务器数，物理解释跨 m 稳定）；
形态轴换剖面结构。恒等式 N_eff = m/(1+CV²)（对任意配比成立，数值误差 7e-16）
⟹ CV 与 N_eff 可互相换算，论文图表继续用 COV 轴。

形态族（旋钮 → 结构）：
  zipf       rᵢ ∝ (i+1)^-α          α↑ 头部集中；平滑重尾、无显式头部（CDN/流行度标准模型）
  lognormal  rᵢ ∝ exp(N(0,σ))       σ↑ 量级分散；排名与量级解耦（文件大小标准模型，抽样版）
  dirichlet  r ~ Dir(α·1) 单抽样     α↓ 随机部署更集中；换种子即换一个随机部署
  kbig       k 个枢纽(内部 1/i)+均匀尾 p=枢纽总份额；显式「少数大服务器」（边缘枢纽）
  tiered     3 层(5%/25%/70%) 1:q:q² q↓ 层级化；核心-边缘-雾架构

分位数确定性构造（rᵢ = F⁻¹((i-0.5)/m)，2026-10-14 按草图建议新增）：
  与「直接随机采样」的关键差别是**无采样噪声**——同族参数下 m=10 与 m=100 落在同一条剖面上，
  N_eff 关于旋钮光滑可精确配平，且不依赖随机种子。
  lognormal_q  rᵢ ∝ exp(σ·Φ⁻¹(pᵢ))       lognormal 的确定性版（新实验首选）
  normal       X ~ N(1,σ) 截断于 [0.05,∞)  σ 即 CV；钟形剖面（多数中等、两端少量），
                截断保正但 σ 有上限（σ=1.5 时约 26% 台数并列在下界），极端异构请换重尾族
  groups       3 档、每档总容量 1/3、档内均分  旋钮是各档台数（离散强度档）；
                唯一能自然表达「部分服务器容量完全一样」的族（连续分布出现并列的概率为 0）

停扫线：N_eff/m ≤ 10% ⟺ CV ≥ 3.0（再集中就只有个别服务器在干活，扫描失去意义）；
硬约束：迭代 0（all_num=182）不允许近死服务器（份额 < 0.5/182，round 后容量为 0）。

用法：
  from morph import make_family, cv_from_neff
  w, knob = make_family('kbig', m=100, neff_target=25)   # knob={'k': 5, 'p_head': 0.38}
  cv = cv_from_neff(100, 25)                             # 1.732，论文 COV 轴用
  ds = build_dataset(m, custom_w=w)                      # 或 run_scale.py --family kbig --neff 25

注意：本文件是形态族的唯一实现。shape_family_analysis.py / demo_morphology.py /
gen_fleet_panels.py 中各有一份历史副本（对应结果已产出，不再改动），新代码一律 import 本模块。
"""

import numpy as np
from scipy import stats as _stats
from scipy.optimize import brentq

from scale_common import cv_configs, zipf_ratios

RANDOM_SEED = 2222
ROLE_NUM = 182          # 广告数 = 迭代 0 的 all_num，死服务器检查的基准规模
CV4_SHAPES = ('top', 'twin', 'pareto', 'linear')
MORPH_FAMILIES = ('zipf', 'lognormal_q', 'normal', 'lognormal', 'dirichlet',
                  'kbig', 'tiered', 'groups')


# ---------------------------------------------------------------- 强度轴工具
def neff(w):
    """有效服务器数 N_eff = 1/Σrᵢ²（1 ≤ N_eff ≤ m，等于 m 当且仅当完全均匀）"""
    return float(1.0 / np.sum(np.square(np.asarray(w, float))))


def cv_of(w):
    """容量配比的变异系数 CV = std(r)/mean(r)"""
    w = np.asarray(w, float)
    return float(np.std(w) / np.mean(w))


def cv_from_neff(m, neff_target):
    """恒等式 N_eff = m/(1+CV²) 的反解：目标 N_eff → 等价 CV（论文 COV 轴用）"""
    if not 0 < neff_target <= m:
        raise ValueError(f'N_eff 目标 {neff_target:g} 不在 (0, {m}] 内')
    return float(np.sqrt(m / neff_target - 1.0))


def gini(w):
    x = np.sort(np.asarray(w, float))
    n = len(x)
    return float((n + 1 - 2 * (np.cumsum(x) / x.sum()).sum()) / n)


def stats(w):
    w = np.asarray(w, float)
    s = np.sort(w)[::-1]
    return dict(neff=neff(w), cv=cv_of(w), top1=s[0], top3=s[:3].sum(),
                top10=s[:10].sum(), gini=gini(w))


def _solve(fn, lo, hi, target):
    """brentq 解 fn(x) = target（fn 关于 x 单调递减）；失败时报旋钮可达的 N_eff 区间"""
    try:
        return brentq(lambda x: fn(x) - target, lo, hi, xtol=1e-10)
    except ValueError as e:
        flo, fhi = fn(lo), fn(hi)
        raise ValueError(
            f'无法配平到 N_eff={target:g}：旋钮在 [{lo:g}, {hi:g}] 内 N_eff 仅覆盖 '
            f'[{min(flo, fhi):.3f}, {max(flo, fhi):.3f}]') from e


# ---------------------------------------------------------------- 分位数确定性构造
# 对称钟形族的重尾升级网格（ν 越小越重尾；由大到小扫，取第一个能配平的 = 最小重尾程度）
_NU_GRID = (60.0, 40.0, 30.0, 24.0, 20.0, 16.0, 13.0, 11.0, 9.5, 8.0, 7.0, 6.0,
            5.5, 5.0, 4.5, 4.0, 3.8, 3.6, 3.4, 3.2, 3.0, 2.8, 2.6, 2.4, 2.2, 2.1)


def _qidx(m):
    """分位数位置 p_i = (i-0.5)/m（i=1..m），中位取值。

    r_i = F⁻¹(p_i) 再归一化：与「直接随机采样」的关键差别是**无采样噪声**——
    同一族参数下 m=10 与 m=100 给出同一条剖面（母分布的分位数序列），
    N_eff 关于旋钮光滑、可精确配平，且不依赖随机种子。
    """
    return (np.arange(1, m + 1) - 0.5) / m


# ---------------------------------------------------------------- 五个形态族
def fam_zipf(m, target, seed=RANDOM_SEED):
    """Zipf 幂律：rᵢ ∝ (i+1)^-α。α=0 均匀；α↑ 头部集中。N_eff 随 α 从 m 单调降到 ~2.5"""
    a = _solve(lambda x: neff(zipf_ratios(m, x)), 0.0, 40.0, target)
    return zipf_ratios(m, a), {'alpha': round(float(a), 4)}


def fam_lognormal(m, target, seed=RANDOM_SEED):
    """对数正态（抽样版，历史实验用）：rᵢ ∝ exp(N(0,σ))。σ=0 均匀；σ↑ 量级分散。
    单抽样 → 有 O(1/√m) 采样噪声，跨 m 严格性不如分位数版（见 fam_lognormal_q）。"""
    def w_of(s):
        rng = np.random.default_rng(seed)
        w = np.exp(rng.normal(0.0, s, size=m))
        return w / w.sum()
    s = _solve(lambda x: neff(w_of(x)), 0.0, 5.0, target)
    return w_of(s), {'sigma': round(float(s), 4), 'seed': seed}


def fam_lognormal_q(m, target, seed=RANDOM_SEED):
    """对数正态（分位数确定性构造，草图推荐）：rᵢ ∝ exp(σ·Φ⁻¹((i-0.5)/m))。
    与 fam_lognormal 同母族，但无采样噪声 → 跨 m 形态稳定、配平精确、不依赖种子。"""
    def w_of(s):
        x = np.exp(s * _stats.norm.ppf(_qidx(m)))
        return x / x.sum()
    s = _solve(lambda x: neff(w_of(x)), 0.0, 6.0, target)
    return w_of(s), {'sigma': round(float(s), 4)}


def fam_normal(m, target, seed=RANDOM_SEED, floor=0.02):
    """对称钟形族（分位数构造 + 下限截齐）。基准为高斯 X ~ N(1, σ)，σ 即 CV（均值 1）；
    rᵢ = max(1 + σ·Φ⁻¹(pᵢ), floor) 归一化 → 确定性、跨 m 稳定、N_eff 精确可配平。

    容量不能为负，所以最小的几台被压到下限（产生并列，这是保正的最小代价；
    比「重新截断母分布」更少人为并列）。

    **强度自适应（2026-10-15 加）**：高斯族有**结构下限 N_eff ≈ 0.32·m**
    —— σ→∞ 且 floor→0 的极限就是 neff(Φ⁻¹(p)⁺)，m=100 实测 **32.07**，
    与 σ、floor、配平区间都无关（把 σ 放宽到 10⁶ 也没用）：因为 Φ⁻¹ 正部本身
    只有 ~3 倍量级跨度，钟形族的「中段平坦」天然对应高 N_eff。
    因此当目标 N_eff 低于该下限时，自动升级为**对称重尾钟形**（Student-t，自由度 ν），
    并取「能达到目标的最小重尾程度」＝ **最大 ν**（Brent 根 + 单调性 → 解唯一、可复现）。

    ν=∞（knob 记 `nu=0`）即标准正态：**轻异构档位（如 m=10 的 N_eff=5）走 ① 分支，
    输出与升级前逐位一致**；只有高斯不可达的档位才启用 ② 的重尾分支。
    实际用到的 ν 写入 knob，供论文标注（ν 越小越重尾）。
    """
    p = _qidx(m)

    def w_of(s, nu):
        if np.isinf(nu):
            z = _stats.norm.ppf(p)
        else:
            z = _stats.t.ppf(p, nu)
            if nu > 2:                      # 归一到单位方差，使 s 仍可比作 CV
                z = z / np.sqrt(nu / (nu - 2.0))
        x = np.maximum(1.0 + s * z, floor)
        return x / x.sum()

    def nf(s, nu):
        return neff(w_of(s, nu))

    # ① 优先高斯（σ ≤ 40，与旧口径一致）：可达即与旧实现逐位一致
    try:
        s = _solve(lambda x: nf(x, np.inf), 0.02, 40.0, target)
        return w_of(s, np.inf), {'sigma': round(float(s), 4), 'floor': floor, 'nu': 0}
    except ValueError:
        pass

    # ② 高斯不可达 → 最小重尾程度：ν 由大到小扫，第一个能配平的即为唯一解
    for nu in _NU_GRID:
        hi = 40.0
        if nf(hi, nu) > target:             # σ=40 仍不够 → 放宽 σ 上界再配平
            hi = 600.0
        try:
            s = _solve(lambda x: nf(x, nu), 0.02, hi, target)
        except ValueError:
            continue
        return w_of(s, nu), {'sigma': round(float(s), 4), 'floor': floor, 'nu': float(nu)}

    # ③ 连最重的尾巴也够不到目标（只在**小 m 的强异构端**发生，例如 m=20 配 CV=1.73
    #    时对称钟形的结构下限 ≈ 0.26·m ≈ 5.17 > 目标 5.0）：返回重尾极限（ν 最小、
    #    σ 最大）给出的**最近可达**剖面，打印警告 + 在 knob 里如实记 neff_actual。
    #    与 groups 的离散档做法一致——不伪造、不硬插值，只标注实际强度。
    #    注意：① 分支不受影响，故所有历史可达档位（含 m=10/N_eff=5）输出逐位不变。
    nu, s = _NU_GRID[-1], 600.0
    w = w_of(s, nu)
    e = neff(w)
    print(f'[morph] ⚠ normal m={m}: 目标 N_eff={target:g} 低于对称钟形结构下限，'
          f'实配 {e:.3f}（重尾极限 ν={nu}，偏差 {abs(e - target) / target:.1%}）')
    return w, {'sigma': round(float(s), 4), 'floor': floor, 'nu': float(nu),
               'neff_actual': round(float(e), 3), 'under': True}


def fam_dirichlet(m, target, seed=RANDOM_SEED, S=160):
    """Dirichlet 随机部署：r ~ Dir(α·1)。α→∞ 均匀；α↓ 集中。

    单抽样的 neff(α) 是跳变函数（同种子不同 α 相当于重新抽一次），无法连续配平，
    因此 α 在 S=160 个抽样的集合均值上配平（平滑），再取最接近目标的那条抽样返回。
    单抽样 N_eff 与靶值有抽样偏差（knob 里记录实际值 neff_draw）。
    """
    def w_of(a, k):
        return np.random.default_rng(seed * 10007 + k).dirichlet(np.full(m, a))
    def mean_neff(a):
        return float(np.mean([neff(w_of(a, k)) for k in range(S)]))
    a = _solve(mean_neff, 0.02, 80.0, target)
    neffs = [neff(w_of(a, k)) for k in range(S)]
    k_best = int(np.argmin([abs(v - target) for v in neffs]))
    return w_of(a, k_best), {'alpha': round(float(a), 4), 'seed': seed,
                             'draw': k_best, 'neff_draw': round(float(neffs[k_best]), 2)}


def fam_kbig(m, target, k=None, seed=RANDOM_SEED):
    """k 个枢纽（内部按 1/i 分配）+ (m-k) 台均匀尾。p=枢纽总份额；p→0 趋近 m-k 台均匀"""
    if k is None:
        k = max(1, int(round(0.05 * m)))
    if not 1 <= k < m:
        raise ValueError(f'kbig 枢纽数 k={k} 不满足 1 ≤ k < m={m}')
    def w_of(p):
        head = p / np.array([1.0 / i for i in range(1, k + 1)])
        head = head / head.sum() * p
        return np.concatenate([head, np.full(m - k, (1 - p) / (m - k))])
    p = _solve(lambda x: neff(w_of(x)), 1e-5, 0.999, target)
    return w_of(p), {'k': k, 'p_head': round(float(p), 4)}


def fam_tiered(m, target, seed=RANDOM_SEED):
    """三层级：台数 (5%, 25%, 70%)，层内均分，层间每台份额 1 : q : q²。q=1 均匀；q→0 仅剩顶层"""
    n1 = max(1, int(round(0.05 * m)))
    n2 = max(1, int(round(0.25 * m)))
    n3 = m - n1 - n2
    if n3 < 1:
        raise ValueError(f'tiered 需要 m ≥ 4（当前 m={m}）')
    def w_of(q):
        t = [np.full(n1, 1.0), np.full(n2, q), np.full(n3, q * q)]
        return np.concatenate(t) / (n1 + n2 * q + n3 * q * q)
    q = _solve(lambda x: neff(w_of(x)), 1e-6, 1.0, target)
    return w_of(q), {'q': round(float(q), 4), 'tiers': (n1, n2, n3)}


def fam_groups(m, target, seed=RANDOM_SEED, G=3, tol=0.05):
    """离散分组（草图的「离散分组 3 档」）：G 档、**每档总容量相同**（各 1/G）、档内均分。

    这是唯一能自然表达「部分服务器容量完全一样」的形态——连续分布抽样出现并列的概率为 0，
    分组分布则按构造就有大量并列（机房/集群/资源池同构的现实对应）。

    代价：旋钮是离散的（各档台数 n_1≤n_2≤n_3），所以强度也是**离散档**：
    N_eff = G²/Σ_g(1/n_g)。做法是在全部 n_1≤n_2≤n_3 的组合里搜最接近目标 N_eff 的一档，
    偏差 >tol 时打印警告（knob 记录实际台数与实际 N_eff），不做插值伪造。
    m=10 可达 N_eff ≈ [4.2, 9.9]，m=100 ≈ [4.5, 99.9]——低强度端够用，超强异构需换族。
    """
    best = None
    for n1 in range(1, m // G + 1):
        for n2 in range(n1, (m - n1) // (G - 1) + 1):
            n3 = m - n1 - n2
            if n3 < n2 or n3 < 1:
                continue
            ns = (n1, n2, n3)
            w = np.concatenate([np.full(n, 1.0 / (G * n)) for n in ns])
            e = neff(w)
            if best is None or abs(e - target) < abs(best[0] - target):
                best = (e, w, ns)
    if best is None:
        raise ValueError(f'groups：m={m} 下不存在 3 档划分')
    e, w, ns = best
    if abs(e - target) > tol * target:
        print(f'[morph] ⚠ groups m={m}: 离散档配不平 N_eff={target:g}，'
              f'最近档台数 {ns} 实际 N_eff={e:.2f}（偏差 {abs(e - target) / target:.1%}）')
    return w, {'sizes': ns, 'groups': G, 'neff_actual': round(float(e), 2)}


_FAM_FN = {'zipf': fam_zipf, 'lognormal': fam_lognormal, 'lognormal_q': fam_lognormal_q,
           'normal': fam_normal, 'dirichlet': fam_dirichlet, 'kbig': fam_kbig,
           'tiered': fam_tiered, 'groups': fam_groups}


def make_family(family, m, neff_target, seed=RANDOM_SEED, k=None):
    """按目标 N_eff 生成容量配比。返回 (w, knob)。

    w: 长度 m 的归一化份额（Σ=1，严格为正）；knob: 该形态的旋钮值（记录进结果 CSV）。
    N_eff = m 时数学上强制为均匀部署（Cauchy-Schwarz：Σrᵢ² ≥ 1/m，取等当且仅当所有 rᵢ 相等），
    与形态族无关，直接返回均匀权重。
    """
    if family not in MORPH_FAMILIES:
        raise ValueError(f'未知形态族 {family!r}；可用: {MORPH_FAMILIES}')
    if not 1 <= neff_target <= m:
        raise ValueError(f'N_eff 目标 {neff_target:g} 不在 [1, {m}]（m={m}）')
    if neff_target >= m - 1e-9:
        return np.full(m, 1.0 / m), {'uniform': True}
    if neff_target <= 0.1 * m:
        print(f'[morph] ⚠ {family} m={m}: N_eff/m = {neff_target / m:.0%} ≤ 10%'
              f'（等价 CV ≥ {cv_from_neff(m, neff_target):.1f}），已达停扫线')
    kw = {'k': k} if family == 'kbig' else {}
    w, knob = _FAM_FN[family](m, float(neff_target), seed=seed, **kw)
    w = np.asarray(w, float)
    assert abs(w.sum() - 1.0) < 1e-12 and (w > 0).all(), '形态族权重异常'
    n_dead = int((np.round(ROLE_NUM * w) < 0.5).sum())
    if n_dead:
        print(f'[morph] ⚠ {family} m={m} N_eff={neff_target:g}: {n_dead} 台服务器在 iter=0'
              f'（all_num={ROLE_NUM}）份额不足半个广告位（近死服务器，容量被 clip 到 1）')
        knob = dict(knob, dead=n_dead)
    return w, knob


# ---------------------------------------------------------------- 按旋钮直接构造（不配平 N_eff）
def at_knob(family, m, sigma=None, alpha=None, q=None, sizes=None,
            seed=RANDOM_SEED, floor=0.02):
    """按**旋钮值**直接构造容量配比，不按 N_eff 配平。

    用于三件事：①「固定分布参数」的形态展示（草图那种直方图）；
    ② 跨 m 稳定性检查（同一旋钮在 m=10 与 m=100 的剖面/强度对比）；
    ③ 消融实验（固定形态旋钮、只拧别的因子）。
    注意：旋钮固定时 N_eff ≈ m/(1+CV²) 随 m 线性增长，**跨 m 比较强度必须回到 N_eff 配平**。
    返回 (w, 旋钮说明)。
    """
    if family == 'uniform':
        return np.full(m, 1.0 / m), {'uniform': True}
    if family == 'normal':
        x = np.maximum(1.0 + sigma * _stats.norm.ppf(_qidx(m)), floor)
        return x / x.sum(), {'sigma': sigma, 'floor': floor}
    if family == 'lognormal_q':
        x = np.exp(sigma * _stats.norm.ppf(_qidx(m)))
        return x / x.sum(), {'sigma': sigma}
    if family == 'lognormal':
        rng = np.random.default_rng(seed)
        x = np.exp(rng.normal(0.0, sigma, size=m))
        return x / x.sum(), {'sigma': sigma, 'seed': seed}
    if family == 'zipf':
        return zipf_ratios(m, alpha), {'alpha': alpha}
    if family == 'tiered':
        n1 = max(1, int(round(0.05 * m)))
        n2 = max(1, int(round(0.25 * m)))
        n3 = m - n1 - n2
        t = [np.full(n1, 1.0), np.full(n2, q), np.full(n3, q * q)]
        return np.concatenate(t) / (n1 + n2 * q + n3 * q * q), {'q': q, 'tiers': (n1, n2, n3)}
    if family == 'groups':
        ns = tuple(int(v) for v in sizes)
        if sum(ns) != m:
            raise ValueError(f'groups 台数 {ns} 合计 {sum(ns)} ≠ m={m}')
        G = len(ns)
        return np.concatenate([np.full(n, 1.0 / (G * n)) for n in ns]), {'sizes': ns, 'groups': G}
    raise ValueError(f'at_knob 不支持形态族 {family!r}；'
                     f"可用: uniform/normal/lognormal_q/lognormal/zipf/tiered/groups")


# ---------------------------------------------------------------- 原 CV 四形态（对照）
def cv4_at_neff(m, target, shape):
    """CV 四形态按 N_eff 配平：网格定括号 + brentq 解 CV。返回 (w, knob)。

    与 shape_family_analysis.fam_cv4 同一算法（CV 保留 2 小数后重建，N_eff 有极小回差）；
    形态有可用 CV 区间，超出即报可达范围。
    """
    if shape not in CV4_SHAPES:
        raise ValueError(f'未知 CV-4 形态 {shape!r}；可用: {CV4_SHAPES}')
    grid = np.round(np.arange(0.05, 6.001, 0.05), 2)
    cvs, nes = [], []
    for cv in grid:
        cfgs = cv_configs(m, float(cv))
        if shape in cfgs:
            cvs.append(float(cv))
            nes.append(neff(cfgs[shape]))
    if not cvs:
        raise ValueError(f'形态 {shape} 在 m={m} 下任何 CV 都不可用')
    nes = np.array(nes)
    if nes.max() < target or nes.min() > target:
        raise ValueError(f'形态 {shape} 在 m={m} 下 N_eff 可达 [{nes.min():.1f}, {nes.max():.1f}]，'
                         f'不含目标 {target:g}')
    for i in range(len(nes) - 1):
        if nes[i] >= target >= nes[i + 1]:
            cv = _solve(lambda x: neff(cv_configs(m, x)[shape]), cvs[i], cvs[i + 1], target)
            return cv_configs(m, round(float(cv), 2))[shape], \
                {'shape': shape, 'cv': round(float(cv), 2)}
    raise ValueError(f'形态 {shape} 配平 N_eff={target:g} 失败')


# ---------------------------------------------------------------- 自检
if __name__ == '__main__':
    print('===== 形态族自检：N_eff 命中 / 旋钮 / 近死服务器 =====')
    print(f'{"m":>4} {"family":<11}{"N_eff靶":>7}{"N_eff实":>8}{"等价CV":>7}'
          f'{"top1%":>7}{"top3%":>7}{"Gini":>7}  knob')
    for m in (10, 100):
        for tgt in {10: (10, 5), 100: (100, 25, 10)}[m]:
            for fam in MORPH_FAMILIES:
                try:
                    w, knob = make_family(fam, m, tgt)
                except ValueError as e:
                    print(f'{m:>4} {fam:<11}{tgt:>7g}  —— {e}')
                    continue
                st = stats(w)
                print(f'{m:>4} {fam:<11}{tgt:>7g}{st["neff"]:>8.2f}{st["cv"]:>7.2f}'
                      f'{st["top1"]*100:>7.1f}{st["top3"]*100:>7.1f}{st["gini"]:>7.3f}  {knob}')
            for sh in CV4_SHAPES:
                try:
                    w, knob = cv4_at_neff(m, tgt, sh)
                except ValueError as e:
                    print(f'{m:>4} cv4_{sh:<7}{tgt:>7g}  —— {e}')
                    continue
                st = stats(w)
                print(f'{m:>4} {"cv4_" + sh:<11}{tgt:>7g}{st["neff"]:>8.2f}{st["cv"]:>7.2f}'
                      f'{st["top1"]*100:>7.1f}{st["top3"]*100:>7.1f}{st["gini"]:>7.3f}  {knob}')
        print()
