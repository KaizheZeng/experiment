"""
scale_common.py — 规模实验公共模块（m 服务器数据生成）

设计原则：
- m=10 且 shape='real' 时，数据与 (7)三维全局最优求解_STOM.py 完全一致（同种子、同生成器），
  用于正确性验证（σ 曲线应与 results_global_optimal/iteration_summary.csv 重合）。
- m>10 时：前 10 台服务器保留真实 TOPSIS 评分，新增服务器按「随机基服务器 + 乘性噪声」合成；
  容量配比用 CV 受控配置（top/linear/twin/pareto 四形状，brentq 精确命中目标 CV），
  形状定义与 (1b)受控配比模拟.py 一致，泛化到任意 m。
- Q_jk / S_ik / Q_ijk / L_jk / La_ik 生成器与 (7) 逐行一致（seed=2222），只把 agent_num 参数化。
"""

import os

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as _stats
from scipy.optimize import brentq

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
TOPSIS_CSV = DATA_DIR / 'topsis_scores' / 'scores_pivot_table_fed.csv'
GS_CSV = DATA_DIR / 'servers_summary' / 'global_summary.csv'
L_VALUES_CSV = DATA_DIR / 'L_values.csv'

TOTAL_PERIODS = 8
RANDOM_SEED = int(os.environ.get('RANDOM_SEED', '2222'))   # 默认 2222；换 seed 仅用于稳健性检查
BUDGET_RATIO = 0.75

_REAL_COLS = [f'server_{i}_score_fed' for i in range(1, 11)]


# ---------------------------------------------------------------- 基础数据
def load_base():
    """返回 (data, play_ratios_real(10,), Q_ij_real(10,J))"""
    data = pd.read_csv(TOPSIS_CSV)
    gs = pd.read_csv(GS_CSV).sort_values('server_id')
    play_ratios = gs['play_ratio'].values.astype(float)
    Q_ij = data[_REAL_COLS].fillna(0).values.T  # (10, J)
    return data, play_ratios, Q_ij


def load_L_ad(data):
    """与 (7) 一致：优先 L_values.csv 双键合并，缺失时动态生成"""
    if L_VALUES_CSV.exists() and 'category_second' in data.columns:
        L_df = pd.read_csv(L_VALUES_CSV)
        if 'category_first' in L_df.columns and 'category_second' in L_df.columns:
            merged = data[['category_first', 'category_second']].reset_index(drop=True).merge(
                L_df[['category_first', 'category_second', 'L_ad']],
                on=['category_first', 'category_second'], how='left')
            if len(merged) == len(data) and merged['L_ad'].notna().all():
                return merged['L_ad'].values.astype(int)
    # 兜底：与 (7) generate_L_ad_vector 相同的动态生成
    rng = np.random.default_rng(RANDOM_SEED)
    mean_scores = data[_REAL_COLS].mean(axis=1).values
    size = len(data)
    p_tail = 0.12
    u = rng.random(size)
    L_main = 1.0 + 9 * rng.beta(a=5.0 + 3.0 * mean_scores, b=2.0, size=size)
    L_tail = 1.0 + 9 * rng.beta(a=1.3, b=6.0, size=size)
    L_mix = np.where(u < p_tail, L_tail, L_main)
    L_noise = rng.normal(loc=0.0, scale=0.45, size=size)
    L_cont = np.clip(L_mix + L_noise, 1.0, 10.0)
    L_ad = np.round(L_cont).astype(int)
    min_count = max(3, int(0.005 * size))
    idx_sorted = np.argsort(L_cont)
    cnt1 = int((L_ad == 1).sum())
    if cnt1 < min_count:
        for idx in [i for i in idx_sorted if L_ad[i] > 1][:min_count - cnt1]:
            L_ad[idx] = 1
    cnt2 = int((L_ad == 2).sum())
    if cnt2 < min_count:
        for idx in [i for i in idx_sorted if L_ad[i] > 2 and L_ad[i] != 1][:min_count - cnt2]:
            L_ad[idx] = 2
    return L_ad


# ---------------------------------------------------------------- CV 配比（泛化 (1b)）
def cv_configs(m, cv_target):
    """4 种形状在 m 台服务器下精确命中 cv_target。返回 {shape: weights}"""
    n = m
    mu = 1.0 / n
    out = {}
    if cv_target <= 0:
        return {'uniform': np.ones(n) / n}

    def cv_of(vals):
        return np.std(vals) / np.mean(vals)

    # 形状A：单峰（1 台独大，其余均分）
    def f_top(p):
        r = (1 - p) / (n - 1)
        return cv_of([p] + [r] * (n - 1)) - cv_target
    try:
        p = brentq(f_top, mu + 1e-9, 1 - 1e-9)
        r = (1 - p) / (n - 1)
        if r > 0:
            w = np.ones(n) * r
            w[0] = p
            out['top'] = w / w.sum()
    except Exception:
        pass

    # 形状B：等比递增
    def f_geom(r):
        if r <= 0 or r == 1:
            return -cv_target
        w = np.array([r ** i for i in range(n)])
        return cv_of(w / w.sum()) - cv_target
    try:
        r_hi = 2.0
        while f_geom(r_hi) < 0 and r_hi < 1000:
            r_hi *= 2
        if f_geom(1 + 1e-9) * f_geom(r_hi) < 0:
            r_sol = brentq(f_geom, 1 + 1e-9, r_hi)
            w = np.array([r_sol ** i for i in range(n)])
            out['linear'] = w / w.sum()
    except Exception:
        pass

    # 形状C：双峰对称
    def f_twin(p2):
        r2 = (1 - 2 * p2) / (n - 2)
        return cv_of([p2, p2] + [r2] * (n - 2)) - cv_target
    try:
        lo, hi = mu + 1e-9, 0.5 - 1e-9
        if f_twin(lo) * f_twin(hi) < 0:
            p2 = brentq(f_twin, lo, hi)
            r2 = (1 - 2 * p2) / (n - 2)
            if r2 > 0 and p2 > r2:
                w = np.ones(n) * r2
                w[0] = p2
                w[1] = p2
                out['twin'] = w / w.sum()
    except Exception:
        pass

    # 形状D：渐进式（前 3 台 3:2:1，其余均分）
    def f_par(k):
        r3 = (1 - 6 * k) / (n - 3)
        return cv_of([3 * k, 2 * k, k] + [r3] * (n - 3)) - cv_target
    try:
        k_sol = brentq(f_par, 1e-6, 1 / 6 - 1e-6)
        r3 = (1 - 6 * k_sol) / (n - 3)
        if r3 > 0:
            w = np.ones(n) * r3
            w[0], w[1], w[2] = 3 * k_sol, 2 * k_sol, k_sol
            out['pareto'] = w / w.sum()
    except Exception:
        pass

    return out


# ---------------------------------------------------------------- Zipf/幂律配比（规模实验新设计）
def zipf_ratios(m, alpha):
    """Zipf/幂律容量配比：r_i ∝ (i+1)^-α（i=0..m-1 降序），归一化。

    α=0 完全均布；α=1 经典 Zipf；α 越大头部越集中。
    N_eff = 1/Σr² 随 α 从 m 平滑降到 ~2.5，是跨 m 可比的异构强度度量。
    锚点：m=10 时 α=0.5 ≈ 真实数据（N_eff 8.6 vs 8.0，CV 0.40 vs 0.50）；
    m=100 时旧四形态（CV=1.0，N_eff=50）≈ α=0.62。
    动机：CV 受控的四形状在大 m 下全部趋同（头部份额塌到 10% 级），
    且固定 CV 无法表达强集中；Zipf 单参数覆盖全区间，是边缘/CDN 文献标准模型。
    """
    if alpha < 0:
        raise ValueError(f'alpha 必须 ≥ 0，当前 {alpha}')
    w = np.array([(i + 1.0) ** (-alpha) for i in range(m)])
    return w / w.sum()


# ---------------------------------------------------------------- m 服务器合成
def synthesize_play_ratios(m, shape, cv, seed=RANDOM_SEED, alpha=None, custom_w=None):
    """shape='real' 且 m=10 → 真实配比；'zipf' → 幂律配比（alpha 控制）；'custom' → 外部权重；
    否则用 CV 配置"""
    if custom_w is not None:
        w = np.asarray(custom_w, dtype=float)
        if len(w) != m:
            raise ValueError(f'custom_w 长度 {len(w)} != m={m}')
        if (w <= 0).any():
            raise ValueError('custom_w 含非正权重')
        return w / w.sum()
    if shape == 'real':
        if m != 10:
            raise ValueError("shape='real' 仅支持 m=10")
        _, ratios, _ = load_base()
        return ratios.copy()
    if shape == 'zipf':
        return zipf_ratios(m, 1.0 if alpha is None else alpha)
    cfgs = cv_configs(m, cv)
    if shape not in cfgs:
        raise ValueError(f"形状 {shape} 在 m={m}, cv={cv} 下不可用；可用: {list(cfgs)}")
    return cfgs[shape]


# --- 服务器 × 广告 的「专长」（比较优势）---------------------------------------
# 两向分解（对数空间，保证 Q>0）：
#   log Q_ij = μ + a_i + b_j + R_ij
#   a_i 服务器主效应：这台台整体强不强（实测只占 1.5% 方差）
#   b_j 广告主效应  ：这条广告本身好不好（91.2%）
#   R_ij 交互项     ：**这台台对这条广告的相对偏好**（7.3%）—— 只有它承载「专长」。
# 「比较优势」在数学上就是 R：A 认为 j 比 j' 好、B 认为反过来。R 太小时所有台
# 对广告的排序几乎相同 ⇒ 异质性换不来「分工收益」，只剩碎片化成本（倒 U 的左支
# 只能靠 S_ik 那条 0.2 权重的斜坡硬撑）。
#
# Q_SPEC = λ：把 R 放大 λ 倍。λ=1 且 Q_COPY_NOISE=0.15 时**逐位复现历史结果**。
# 实测（10 台真实基座）：
#   λ=1 → 行间 Kendall τ=0.787、每列极差/均值 0.215
#   λ=2 → 0.682 / 0.348      λ=3 → 0.568 / 0.472      λ=5 → 0.421 / 0.712
# ⚠ 必须在对数空间做：乘法形式天然保住列边际（每条广告的跨台均值），
#   否则改的是「广告好坏」而不是「服务器专长」，会连带把 L_ad/TB 的口径带偏。
# ⚠ 不能再 clip 到 [0,1]：放大后必然有值 >1，一截就造并列，末端 rankdata 只能
#   按数组位置乱断结（Q_SERVER_CV 那里已经踩过这个坑）。
Q_SPEC = float(os.environ.get('Q_SPEC', '1'))
Q_COPY_NOISE = float(os.environ.get('Q_COPY_NOISE', '0.15'))

# m>10 的台由 10 个真实基座复制而来。现状噪声 U(0.85,1.15) 是**逐元素**的，
# 在 m=200 时把交互占比从 7.3% 抬到 17.4% —— 但那部分是无结构噪声，
# 只能被求解器"挑到哪对算哪对"，产生不了"擅长什么就多投什么"的分工。
# Q_COPY_NOISE=0.03 让 190 个复制台接近其基座，专长才不被噪声淹没。
_LEGACY_Q = (Q_SPEC == 1.0 and Q_COPY_NOISE == 0.15)


def synthesize_Q_ij(Q_real, m, seed=RANDOM_SEED):
    """前 10 台真实；新增服务器 = 随机基服务器评分 × U(1±Q_COPY_NOISE)。
    历史口径（λ=1、噪声 0.15）逐位不变，含 clip 到 [0,1]。"""
    if _LEGACY_Q:
        if m <= 10:
            return Q_real.copy()
        rng = np.random.default_rng(seed)
        extra = m - 10
        base_idx = rng.integers(0, 10, size=extra)
        noise = rng.uniform(0.85, 1.15, size=(extra, Q_real.shape[1]))
        Q_extra = np.clip(Q_real[base_idx] * noise, 0.0, 1.0)
        return np.vstack([Q_real, Q_extra])

    Q = Q_real
    if Q_SPEC != 1.0:
        L = np.log(np.clip(Q_real, 1e-3, None))
        mu = L.mean()
        a = L.mean(1) - mu                       # 服务器主效应
        b = L.mean(0) - mu                       # 广告主效应（列边际，原样保留）
        R = L - mu - a[:, None] - b[None, :]     # 交互 = 专长
        Q = np.exp(mu + a[:, None] + b[None, :] + Q_SPEC * R)
        # exp 之后「几何列均值」守恒、算术列均值不守恒（Jensen，实测 λ=2 漂 6.3%），
        # 那会让方差大的广告整体显得更好看 —— 改的是"广告好坏"而不是"服务器专长"。
        # 每个广告乘一个正常数（不改列内跨台排序）把算术列均值拉回原值。
        Q *= (Q_real.mean(0) / Q.mean(0))[None, :]
    if m <= 10:
        return Q.copy()
    rng = np.random.default_rng(seed)
    extra = m - 10
    base_idx = rng.integers(0, 10, size=extra)
    noise = rng.uniform(1.0 - Q_COPY_NOISE, 1.0 + Q_COPY_NOISE,
                        size=(extra, Q.shape[1]))
    return np.vstack([Q, Q[base_idx] * noise])   # 不截上界，见上文说明


# --- 服务器轴质量异质性（Q_SERVER_CV / Q_SERVER_ALIGN）-------------------------
# 为什么需要：synthesize_Q_ij 让 m>10 的台 = 真实基座 ×U(0.85,1.15) **逐元素**抖动，
# 跨台平均后 q̄ 的 CV 只剩 2.6%（同期广告轴 21.7%、广告×时段 23.1%）。
# 于是「只改服务器轴」的实验（形态族）几乎没有作用空间：cap24 实测 8 族 σ 极差 2.8–4.5%。
#
# 开关给每台服务器乘一个标量 s_i（E[s]=1）：Q_ij[i,:] *= s_i。
# Q_ij 在 Q_ijk_raw = 0.8·Q_ij⊗Q_jk + 0.2·Q_ij⊗S_ik 的**两项里都出现** ⇒ 等价于
# 「整台服务器的原始质量整体升降」。因为 s_i 与广告 j、时段 k 无关，
# **广告轴的组内排序完全不动**（Q_ij 的 CV 保留率实测：τ=0.10 → 97%、0.20 → 90%、0.30 → 81%），
# 这正是「放大服务器轴、保留广告轴」的要求。末端 rank→N(0.6,0.15) 只保留排序，
# 故 Q 的边际分布、mean=0.5998、clip 比例全部逐位不变。
#
# Q_SERVER_ALIGN 决定 s_i 与 play_ratio 排序的关系：
#   indep（默认）随机 ⇒ 只换一个实现，族间排序**不可复现**
#                        （实测 zipf 溢价 5 个种子下 −1.9%…+5.9%，排名 1/8…8/8）
#   same  大台=高质量 ⇒ 可复现的单调排序（τ=0.20：uniform 0 / zipf +16.4%，极差 16.4%）
#   rev   大台=低质量 ⇒ 反向（τ=0.20：zipf −13.0%）
# ⚠ 只有 same/rev 能给出可写进论文的族间差；indep 只能当「质量与容量无关」的零假设。
# --- 「规模—质量弹性」κ（Q_SERVER_ELAST）：值驱动的对齐 ------------------------
# 秩形式（上面的 τ）把「第几名」换成质量：最大台不论份额是均值的 4 倍还是 34 倍，
# 一律 +12.9%；离散族因并列拿平均秩，被系统性削弱（5-Hub 95% 的台只动 −0.8%）。
# 这是离散化副产品，不是经济学。
#
# κ 形式直接对份额取幂：s_i = w_i^κ / mean(w^κ)，E[s]=1。
#   份额翻倍 ⇒ 质量 ×2^κ（κ=0.086 时 +6.1%）
#   只依赖份额的**数值**，与「有几个不同值」无关；w 已归一到均值 1 ⇒ 与 m 无关。
#   实测（m=200，κ=0.086）：gamma 0.768~1.153、5-Hub 0.989~1.367、zipf 0.916~1.443。
# κ=0 时逐位复原历史口径。κ 与 Q_SERVER_CV 同时给时以 κ 为准。
Q_SERVER_ELAST = float(os.environ.get('Q_SERVER_ELAST', '0'))

Q_SERVER_CV = float(os.environ.get('Q_SERVER_CV', '0'))
Q_SERVER_ALIGN = os.environ.get('Q_SERVER_ALIGN', 'indep')

# --- 「份额 → 服务器性能」斜坡（S_ik）的两个旋钮 ------------------------------
# 历史口径：base_perf = 0.7 + 0.3·rank(w)/(m−1)，最大份额台性能 1.0、最小 0.7。
# 问题：① 斜率只有 0.3，异质带来的性能差太浅（形态族左支只有 +0.7%）；
#       ② `argsort(argsort(w))` 在 w 全相等时返回 0..m−1（稳定排序），
#          于是**均匀族也白拿了一条 0.7→1.0 的假斜坡**，概念上应是常数 0.85。
# S_IK_SLOPE：斜率a，base_perf = (1−a) + a·rank/(m−1)。默认 0.3＝历史口径。
# S_IK_TIE  ：1 = 用并列平均秩（全等 w ⇒ 全部落中位秩 ⇒ base_perf 退化成常数）。
# 两个都是**默认关/默认 0.3**，关掉时与原实现逐位一致。
S_IK_SLOPE = float(os.environ.get('S_IK_SLOPE', '0.3'))
S_IK_TIE = os.environ.get('S_IK_TIE', '0') == '1'


def _avg_rank(w):
    """并列平均秩（0 起）。全等 w 时全部返回 (n−1)/2 ⇒ 不再编造一个假排序。
    旧实现 np.argsort(np.argsort(w)) 在 w 全等时返回 0..n−1（稳定排序），
    会把「无差别的服务器」强行排成一列（S_ik 那边同样的坑，见 S_IK_TIE）。"""
    w = np.asarray(w, float)
    order = np.argsort(w, kind='mergesort')
    sw = w[order]
    rk = np.empty(len(w), dtype=float)
    i = 0
    n = len(w)
    while i < n:
        j = i
        while j + 1 < n and sw[j + 1] == sw[i]:
            j += 1
        rk[i:j + 1] = 0.5 * (i + j)
        i = j + 1
    out = np.empty(n, dtype=float)
    out[order] = rk
    return out


def server_scale_multiplier(play_ratios, kappa=None):
    """规模—质量弹性：s_i = w_i^κ / mean(w^κ)，E[s]=1。κ<=0 返回全 1。"""
    kappa = Q_SERVER_ELAST if kappa is None else float(kappa)
    if kappa <= 0:
        return np.ones(len(play_ratios))
    w = np.clip(np.asarray(play_ratios, float), 1e-12, None)
    s = w ** kappa
    return s / s.mean()


def server_quality_multiplier(m, play_ratios, tau=None, align=None, seed=RANDOM_SEED):
    """长度 m 的服务器质量乘子 s（E[s]=1）。tau<=0 时返回全 1（逐位不影响历史结果）。

    align='same'/'rev' 时按**容量份额的并列平均秩**把 z 重排后线性插值；
    均匀族（份额全等 ⇒ 秩恒为 (m−1)/2）得到常数乘子 ⇒ Q 的排序完全不变，
    即「均匀族在 τ>0 下逐位等于 τ=0」。旧版用 argsort 双重排序会给出 0..m−1
    的假排列，让均匀族平白获得一份质量离散度，把溢价基准打歪。
    """
    if Q_SERVER_ELAST > 0:                      # κ 优先于 τ
        return server_scale_multiplier(play_ratios)
    tau = Q_SERVER_CV if tau is None else float(tau)
    align = Q_SERVER_ALIGN if align is None else align
    if tau <= 0:
        return np.ones(m)
    rng = np.random.default_rng(seed + 17)
    z = rng.normal(size=m)
    if align in ('same', 'rev'):
        # rw: 0 = 容量份额最小的台。'same' 要求「份额大 ⇒ z 大」，
        # 所以 rw=0 必须映射到 z 的**最小值** ⇒ 用升序表插值；
        # 'rev' 反过来，用降序表。（2026-10-30 踩过：降序表配 ascending rw
        # 会把 same 悄悄变成 rev，方向反了整批结论就全反。）
        rw = _avg_rank(play_ratios)
        zs = np.sort(z)
        z = np.interp(rw, np.arange(m, dtype=float),
                      zs if align == 'same' else zs[::-1])
    elif align != 'indep':
        raise ValueError(f'Q_SERVER_ALIGN 只能是 indep/same/rev，收到 {align!r}')
    return np.exp(tau * z - 0.5 * tau ** 2)


# ---------------------------------------------------------------- 生成器（与 (7) 逐行一致）
def generate_ad_period_affinity_enhanced(data, TOTAL_PERIODS=8, seed=2222):
    rng = np.random.default_rng(seed)
    Q_jk = np.zeros((len(data), TOTAL_PERIODS))
    mean_scores = data[_REAL_COLS].mean(axis=1).values
    category_period_rules = {}  # 注意：与 (7) 一致——此 dict 从不写入，每个广告独立抽峰值（保持随机流可复现）
    for idx, row in data.iterrows():
        cat_first = int(row['category_first'])
        if cat_first in category_period_rules:
            rule = category_period_rules[cat_first]
            peak_periods = rule['peaks']
            base_score = rule['base']
        else:
            peak_periods = list(rng.choice(TOTAL_PERIODS, size=rng.integers(1, 3), replace=False))
            base_score = 0.7
        Q_jk[idx, peak_periods] = rng.beta(a=8, b=2, size=len(peak_periods))
        low_periods = [k for k in range(TOTAL_PERIODS) if k not in peak_periods]
        Q_jk[idx, low_periods] = base_score + rng.uniform(-0.1, 0.1, size=len(low_periods))
        score_factor = 0.8 + 0.4 * mean_scores[idx]
        Q_jk[idx] *= score_factor
        Q_jk[idx] = np.clip(Q_jk[idx], 0.0, 1.0)
    return Q_jk


_PERIOD_DEMAND_8 = np.array([0.75, 0.60, 0.50, 0.70, 0.85, 1.00, 0.90, 0.45])


def period_demand_profile(TOTAL_PERIODS=8):
    """基准 8 档时段热度曲线，按线性插值重采样到任意档数（用于拧 K 的对照实验）。
    TOTAL_PERIODS == 8 时逐位返回原数组，保证与历史结果完全一致。"""
    if TOTAL_PERIODS == len(_PERIOD_DEMAND_8):
        p = _PERIOD_DEMAND_8.copy()
    else:
        x_old = np.linspace(0.0, 1.0, len(_PERIOD_DEMAND_8))
        x_new = np.linspace(0.0, 1.0, TOTAL_PERIODS)
        p = np.interp(x_new, x_old, _PERIOD_DEMAND_8)
    return p / p.max()


def generate_server_period_capacity(play_ratios, TOTAL_PERIODS=8, seed=2222):
    rng = np.random.default_rng(seed)
    agent_num = len(play_ratios)
    S_ik = np.zeros((agent_num, TOTAL_PERIODS))
    if S_IK_TIE:
        # 并列秩（average rank，范围仍是 0..m-1）。w 全等时全部落在中位秩上，
        # base_perf 退化成常数 ⇒ 均匀族不再白拿一条 0.7→1.0 的假斜坡。
        w = np.asarray(play_ratios, dtype=float)
        order = np.argsort(w, kind='mergesort')
        sw = w[order]
        rk = np.empty(agent_num, dtype=float)
        i = 0
        while i < agent_num:
            j = i
            while j + 1 < agent_num and sw[j + 1] == sw[i]:
                j += 1
            rk[i:j + 1] = 0.5 * (i + j)
            i = j + 1
        ranks = np.empty(agent_num, dtype=float)
        ranks[order] = rk
    else:                                        # 历史口径（argsort(argsort(w)))
        ranks = np.argsort(np.argsort(play_ratios)).astype(float)
    base_perf = (1.0 - S_IK_SLOPE) + S_IK_SLOPE * (ranks / (agent_num - 1))
    period_demand = period_demand_profile(TOTAL_PERIODS)
    if LA_PEAK_MIX > 0:
        P = server_period_profiles(agent_num, TOTAL_PERIODS, seed, base=period_demand)
    else:
        P = np.tile(period_demand, (agent_num, 1))   # 历史路径，逐位不变
    for i in range(agent_num):
        S_ik[i, :] = base_perf[i] * P[i, :]
        S_ik[i, :] *= rng.uniform(0.97, 1.03, size=TOTAL_PERIODS)
        S_ik[i, :] = np.clip(S_ik[i, :], 0.3, 1.0)
    return S_ik


def build_Q_ijk_enhanced(Q_ij, Q_jk, S_ik, alpha=0.8, beta=0.2):
    term1 = Q_ij[:, :, np.newaxis] * Q_jk[np.newaxis, :, :]
    term2 = Q_ij[:, :, np.newaxis] * S_ik[:, np.newaxis, :]
    Q_ijk_raw = alpha * term1 + beta * term2
    # 只保下界：Q_ijk_raw ≤ 0.8+0.2 = 1 在 τ=0 时恒成立，故此改动对历史结果逐位无影响；
    # τ>0 时 Q_ij·s_i 可 >1，若仍截到 1−1e-6 会制造大量并列，后续 rankdata 只能按位置
    # 任意断结 ⇒ 把最高价值的那些 (服务器,广告) 对拍平，等于人为毁掉匹配信号。
    Q_ijk_raw = np.clip(Q_ijk_raw, 1e-6, None)
    flat = Q_ijk_raw.flatten()
    ranks = _stats.rankdata(flat) / (len(flat) + 1)
    normal_vals = _stats.norm.ppf(ranks, loc=0.6, scale=0.15)
    normal_vals = np.clip(normal_vals, 0.1, 1.0)
    return normal_vals.reshape(Q_ijk_raw.shape)


# --- 时段配额放大系数 α（LJK_EXPAND）：C2 右端的唯一实验轴 ---------------------
# L_jk[j,k] = clip(round(L_j * α * w_jk), 0, L_j)，w 按广告自身时段偏好 (Q_jk^γ) 归一。
#   α=1.0 → Σ_k L_jk ≈ L_j：C2 各行之和 = 日预算 ⇒ C2 与 C3 同时紧，广告不能挑时段
#   α=1.5 → 历史硬编码值（ΣL_jk/ΣL_j ≈ 1.498），有一点挑选余地
#   α↑    → 单时段配额变松，但被 clip(·,L_j) 封顶（一个时段最多花完全部日预算）
# ⚠ α 小的代价不是"更紧"而是"整条广告拿不到任何时段"：L_j 小 + w 低 ⇒ round(α·L_j·w)=0
#   （b20 现状 α=1.5 已有 6 条；α=1.0 会显著变多）—— 故 α 轴必须同时报"死广告数"。
# 只改右端值，不动 C2 的形式；三个求解器（含 CG 定价、LR 时段分解）一行都不用改。
LJK_EXPAND = float(os.environ.get('LJK_EXPAND', '1.5'))


def generate_L_jk_from_L_ad(L_ad_vec, Q_jk, TOTAL_PERIODS=8, gamma=1.5, expand_ratio=None):
    if expand_ratio is None:            # 默认走环境变量，保持历史行为（1.5）
        expand_ratio = LJK_EXPAND
    role_num = len(L_ad_vec)
    L_jk = np.zeros((role_num, TOTAL_PERIODS), dtype=int)
    for j in range(role_num):
        total_budget = L_ad_vec[j]
        q_j = Q_jk[j, :]
        weight = (q_j ** gamma) / ((q_j ** gamma).sum() + 1e-12)
        L_float = total_budget * expand_ratio * weight
        L_int = np.maximum(np.round(L_float).astype(int), 0)
        L_int = np.clip(L_int, 0, total_budget)
        L_jk[j, :] = L_int
    return L_jk


_LA_PERIOD_DEMAND_8 = np.array([0.8, 0.9, 1.0, 1.1, 1.0, 1.3, 1.4, 1.3])


def la_period_demand_profile(TOTAL_PERIODS=8):
    """供给侧的时段容量分配曲线（基准 8 档），按线性插值重采样到任意档数。
    TOTAL_PERIODS == 8 时逐位返回原数组。"""
    if TOTAL_PERIODS == len(_LA_PERIOD_DEMAND_8):
        p = _LA_PERIOD_DEMAND_8.copy()
    else:
        x_old = np.linspace(0.0, 1.0, len(_LA_PERIOD_DEMAND_8))
        x_new = np.linspace(0.0, 1.0, TOTAL_PERIODS)
        p = np.interp(x_new, x_old, _LA_PERIOD_DEMAND_8)
    return p / p.sum()


def server_period_profiles(m, TOTAL_PERIODS=8, seed=2222, base=None):
    """路线 C：给每台服务器一条自己的时段份额曲线。

    base 缺省用供给侧公共曲线（行和 1）；也接受 period_demand_profile 那种
    max=1 的曲线，返回值保持与 base 相同的尺度，避免改变 Q_ijk 的 term2 幅度。
    循环移位只重排不改正和，故返回矩阵每行与 base 同量级、总和守恒。
    """
    if base is None:
        base = la_period_demand_profile(TOTAL_PERIODS)
    b = np.asarray(base, dtype=float)
    rng = np.random.default_rng(seed + 7777)
    shifts = rng.permutation(np.arange(m) % TOTAL_PERIODS)
    P = np.array([(1.0 - LA_PEAK_MIX) * b +
                  LA_PEAK_MIX * np.roll(b, int(s)) for s in shifts])
    mx = P.max(axis=1, keepdims=True)
    P = P * (b.max() / np.where(mx > 0, mx, 1.0))
    return P


def la_period_index_sets(TOTAL_PERIODS, profile):
    """平衡预算时"往哪加/从哪减"的档位集合。
    K=8 时严格返回历史用的 [5,6,7] / [0,1,2,3,4]（保证逐位复现）。"""
    if TOTAL_PERIODS == len(_LA_PERIOD_DEMAND_8):
        return [5, 6, 7], [0, 1, 2, 3, 4]
    q75, q50 = np.quantile(profile, 0.75), np.quantile(profile, 0.50)
    hi = [int(k) for k in np.flatnonzero(profile >= q75)] or [int(np.argmax(profile))]
    lo = [int(k) for k in np.flatnonzero(profile <= q50)] or [int(np.argmin(profile))]
    return hi, lo


ALLNUM_MODES = ('legacy', 'sqrt', 'big')
BUDGET_CAP = 1278.0     # Σ TotalBudget（182 个广告 × br=1.0）；实测 alloc 上限
SAT_ITER = 44           # legacy 口径 iteration=44 时 all_num=1282，首次越过 1278

# --- A 方案（抬高天花板）：广告条数倍乘 + 高起点/大步长的供给律 -----------------
# ADS_REPEAT=2 ⇒ J=364、ΣTotalBudget=2556、饱和点 ≈3614
# BIG_START/BIG_STEP ⇒ all_num = 800 + 60·it（it=0 起），起点 ≥ m·K 消除地板
ADS_REPEAT = int(os.environ.get('ADS_REPEAT', '1'))
BIG_START = int(os.environ.get('BIG_START', '800'))
BIG_STEP = int(os.environ.get('BIG_STEP', '60'))

# --- 撤地板口径（b33mps0）：严格总和分配 ------------------------------------
# 原算法在 min_per_slot=0 下，平衡步有 `if La_int[k] > 1` 保护，ΣLa 会偏离 all_num
# 最多 37%（m=100/it=10 实测 700 vs 512）⇒ 标签与真实供给脱钩，自变量不干净。
# LA_EXACT_SUM=1 换成二维最大余数法：ΣLa ≡ all_num 严格成立，行和∝w、列和∝period_demand。
# 只在 min_per_slot=0 时有意义（mps=1 且 all_num<m·K 会直接抛错，不再静默抬升）。
LA_EXACT_SUM = os.environ.get('LA_EXACT_SUM', '0') == '1'

# --- 路线 C：每台服务器自己的时段峰（打破 La 的秩一）--------------------------
# LA_PEAK_MIX = λ：P_i = (1−λ)·p + λ·roll(p, s_i)，按台循环移位。
# λ=0 时代码路径与历史逐位一致（默认关闭，所有旧结果可复现）；λ>0 时要求
# LA_EXACT_SUM=1 且 min_per_slot=0，因为二维 profile 下 legacy 的整数化路径未定义。
# 循环移位只重排、不改和 ⇒ Σ_k La[i,k] 严格守恒，ΣTB 与 J=182 口径不变。
LA_PEAK_MIX = float(os.environ.get('LA_PEAK_MIX', '0'))

# --- 广告侧预算天花板：连续倍率（A' 方案） -----------------------------------
# 广告条数 J 不变，只把每个广告的 TotalBudget 与分时段上限 L_jk 同比例放大 s 倍。
# ΣTB = 1278·s ⇒ 饱和点 all_num ≈ 1775·s（实测 alloc/all_num ≈ 0.72，见 MEMORY §0b）。
# 与 ADS_REPEAT 的区别：ADS_REPEAT 是整数倍乘且整行复制（≡ 预算×k，但 J 也变），
# 本开关不改变 J、不引入重复广告，只动"每个广告能投多少"。
AD_BUDGET_SCALE = float(os.environ.get('AD_BUDGET_SCALE', '1'))

# --- 物理容量上限（cap 口径）：每个 (服务器, 时段) 最多能放几条广告 -------------
# 现状的问题：La_ik 是从 all_num 反推出来的"怎么摊"，TC_i = Σ_k La_ik 又由它反算，
# 于是容量 ≡ 需求、C4 恒等成立、调度永远 100% 占用 —— 系统里**没有独立于需求的容量**。
# 所以换 m 只改变"同一个总量怎么切片"，σ 几乎不动（实测同 all_num 下 m=100→300 仅 +1.4~1.8%）。
# CAP_PER_SERVER = 每台服务器**每天**能投多少条广告（整数，物理吞吐上限）。一旦设定：
#   物理总容量  Cap(m) = m · CAP_PER_SERVER          ← 与需求无关，只随 m 线性长
#   实际投放量  alloc  = min(all_num, Cap(m), ΣTB)
#   占用率      occ    = alloc / Cap(m)               ← 两个天花板谁先撞，自动定，不用人为设
#   预算使用率  used   = alloc / ΣTB
# 两个区制的切换 m* = ΣTB / CAP_PER_SERVER：m < m* 容量先撞顶（occ=100%、预算有剩），
# m > m* 预算先撞顶（occ<100%、出现空位）。这就是"规模扩大→占用率自然下降"的全部机制。
# ⚠ 容量矩阵按 (w_i ⊗ p_k) 分摊（行和 ∝ w），所以满载时行和仍保留形态差；若改成
#   全格同 cap，满载会让 8 个形态族退化成同一个矩阵（行和全相等）。
CAP_PER_SERVER = int(os.environ.get('CAP_PER_SERVER', '0'))

# --- 地板规则：flat（默认，历史口径）vs cond（统一条件地板） ---------------------
# flat：每个 (服务器, 时段) 一律 ≥ min_per_slot。重尾族（Zipf）的小份额服务器会被
#       强行抬到 ≥K，凭空创造容量 —— m=100/t=18 实测 Zipf 供给 1439 vs 名义 1140（+26%）。
# cond：**只有当该服务器的日配额 La_server_i ≥ K 时**才保证每时段 ≥ min_per_slot，
#       配额撑不满 K 的服务器按份额摊（允许某些时段为 0）。
#       规则对 8 族一视同仁，不是给某个族开特例；实测 Zipf 供给回落到 1171，
#       八族 ΣLa 从 1100~1439 收到 1100~1280，σ 极差 19.7%→11.6%。
# ⚠ 只在 min_per_slot ≥ 1 时有意义；与 LA_EXACT_SUM 互斥。
MIN_PER_SLOT_RULE = os.environ.get('MIN_PER_SLOT_RULE', 'flat')


def allnum_at(iteration, role_num, m, mode='legacy'):
    """广告位总数 all_num 的增长律。

    legacy：all_num = role_num + 25·it，与 m 无关 ⇒ m 越大，每台摊到的位数
            d = all_num/m 越少（m=100,it=0 时 d=1.82），小服务器份额不足半个位
            就变成「零容量台」。这是规模轴上供给被稀释的根源。
    sqrt  ：all_num = role_num·√(m/10) + Δ·it，Δ = (1278 − A)/44。
            A 随 m 亚线性上升（m=100 → 576），且斜率按规模调整，使**每个规模都在
            it=45 撞上预算上限 1278**——既抬高了大 m 的供给密度（d 18.2→5.76），
            又保持跨 m 的 anytime 横轴对齐（饱和点不变）。
    big   ：all_num = BIG_START + BIG_STEP·it（默认 800 + 60·it）。
            起点 ≥ m_max·K=800 使 min_per_slot=1 的地板不再主导；配合 ADS_REPEAT=2
            把预算上限抬到 2556，饱和点移到 ≈3614，全程都处在「供给受限」区。
    """
    if mode == 'legacy':
        return role_num + iteration * 25
    if mode == 'sqrt':
        a = role_num * (m / 10.0) ** 0.5
        delta = (BUDGET_CAP - a) / SAT_ITER
        return int(round(a + delta * iteration))
    if mode == 'big':
        return BIG_START + BIG_STEP * iteration
    raise ValueError(f'未知 allnum_mode={mode!r}；可用 {ALLNUM_MODES}')


def _hamilton(total, w, p, min_per_slot=0):
    """二维最大余数法：严格 Σ == total，行和 ∝ w；p 为 1-D 时列和 ∝ p。
    p 允许是 (m, K) 的逐台 profile（路线 C），此时行内按各自曲线分配。
    1-D 分支与历史 np.outer(w, p) 逐位一致。"""
    p = np.asarray(p, dtype=float)
    P = np.tile(p, (w.size, 1)) if p.ndim == 1 else p
    m, K = P.shape
    T = float(total) * (w[:, None] * P)
    base = np.floor(T).astype(int)
    if min_per_slot > 0:
        base = np.maximum(base, int(min_per_slot))
    if base.sum() > total:
        raise ValueError(
            f'all_num={total} < 地板 m·K·min_per_slot={m * K * min_per_slot}'
            f'（m={m}, K={K}）；撤地板口径请设 min_per_slot=0')
    rem = int(total - base.sum())
    if rem > 0:
        frac = (T - np.floor(T)).ravel()
        order = np.argsort(-frac, kind='stable')
        for j in range(rem):
            base.flat[order[j % order.size]] += 1
    return base


def _capped_fill(total, w, p, capmat):
    """在逐格上限 capmat 下把 total 个整数按 w⊗p 比例分配（两段式 water-filling）。

    第一段：求 λ 使 Σ min(capmat, λ·w⊗p) = total（左边对 λ 单调 ⇒ 二分）。
    第二段：下取整后按小数部分最大者补足，补的时候跳过已满的格子。
    total > Σcapmat 时截到 Σcapmat —— 装不下就是装不下，不静默膨胀。
    """
    m, K = w.size, p.size
    capmat = np.asarray(capmat, dtype=int)
    total = int(min(int(total), int(capmat.sum())))
    if total <= 0:
        return np.zeros((m, K), dtype=int)
    W = np.outer(w, p)
    if W.sum() <= 0:
        raise ValueError('play_ratios × period_demand 权重全为 0')
    lo, hi = 0.0, 1.0
    while np.minimum(capmat, hi * W).sum() < total:
        hi *= 2.0
        if hi > 1e15:
            raise RuntimeError('water-filling λ 上界溢出')
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.minimum(capmat, mid * W).sum() < total:
            lo = mid
        else:
            hi = mid
    Xr = np.minimum(capmat, 0.5 * (lo + hi) * W)
    X = np.floor(Xr).astype(int)
    rem = total - int(X.sum())
    guard = 0
    while rem > 0 and guard <= total:
        frac = np.where(X < capmat, Xr - np.floor(Xr), -1.0)
        order = np.argsort(-frac.ravel(), kind='stable')
        took = 0
        for idx in order:
            if rem <= 0:
                break
            i, k = divmod(int(idx), K)
            if X[i, k] < capmat[i, k]:
                X[i, k] += 1
                rem -= 1
                took += 1
        if took == 0:
            break
        guard += took
    return X


def _hamilton_1d(total, p):
    """一维最大余数法：返回 K 个整数，Σ == total，形状 ∝ p。"""
    T = float(total) * np.asarray(p, dtype=float)
    base = np.floor(T).astype(int)
    rem = int(total - base.sum())
    if rem > 0:
        order = np.argsort(-(T - np.floor(T)), kind='stable')
        for j in range(rem):
            base.flat[order[j % order.size]] += 1
    return base


def _exact_la_matrix(all_num, play_ratios, period_demand, min_per_slot=0, cap_per_server=0):
    """严格 Σ La_ik == min(all_num, 物理容量) 的供给侧矩阵。

    cap_per_server == 0（默认）：纯 Hamilton，ΣLa ≡ all_num，行 ∝ w、列 ∝ p。
      注意此时容量是由需求反推的（TC_i = Σ_k La_ik），系统里**没有独立容量**，
      C4 恒等成立、占用率恒为 100% ⇒ 换 m 只是换切法，σ 几乎不动。
    cap_per_server > 0：先按 (w⊗p) 造物理容量矩阵 capmat（Σ = m·CAP，行和 ∝ w，
      **形态留在行和里**），再在 capmat 箱约束下装满 min(all_num, Σcapmat)。
      物理容量第一次独立于需求：ΣLa = min(all_num, m·CAP)，占用率才有定义。
    """
    w = np.asarray(play_ratios, dtype=float)
    w = w / w.sum()
    p = np.asarray(period_demand, dtype=float)
    m, K = w.size, (p.shape[1] if p.ndim == 2 else p.size)
    P = (p / p.sum(axis=1, keepdims=True)) if p.ndim == 2 else np.tile(p / p.sum(), (m, 1))
    if cap_per_server and int(cap_per_server) > 0:
        if p.ndim > 1:
            raise ValueError('CAP_PER_SERVER 与逐台时段 profile 互斥（路线 C 只用纯 Hamilton）')
        if min_per_slot > 0:
            raise ValueError('CAP_PER_SERVER 与 min_per_slot>0 不能同时用；'
                             '容量口径请设 --min-per-slot 0')
        p1 = p / p.sum()
        capmat = _hamilton(int(m * int(cap_per_server)), w, p1)
        return _capped_fill(int(all_num), w, p1, capmat)
    if p.ndim == 2:
        raise ValueError('逐台 profile 请由 generate_La_ik_iterative 组装（需保留历史行和）')
    return _hamilton(int(all_num), w, P, min_per_slot)


def generate_La_ik_iterative(iteration, play_ratios, role_num, TOTAL_PERIODS=8, seed=2222,
                             min_per_slot=1, allnum_mode='legacy'):
    """与 (6)/(7) 一致，返回 (La_ik, all_num)。
    min_per_slot：每个 (服务器, 时段) 的容量下限。默认 1（历史口径）。
    做"时段数 K"对照实验时设 0，可让 ΣLa（供给侧总容量）跨 K 严格守恒，
    否则下限会把小服务器强行抬到 ≥K，K 越大供给膨胀越多（K=8→32 实测 211→645），
    从而把"耦合变长"和"过载率变松"两个效应混在一起。
    allnum_mode：见 allnum_at()。默认 legacy 行为不变。"""
    rng = np.random.default_rng(seed + iteration)
    agent_num = len(play_ratios)
    all_num = allnum_at(iteration, role_num, agent_num, allnum_mode)
    period_demand = la_period_demand_profile(TOTAL_PERIODS)
    if LA_EXACT_SUM:
        if LA_PEAK_MIX > 0:
            if min_per_slot > 0 or allnum_mode != 'big':
                raise ValueError('LA_PEAK_MIX>0 要求 min_per_slot=0 且 allnum_mode=big（论文口径）')
            # 先按历史 1-D 口径求一次 La，逐位保留每台的行和（形态信息全在行和里）；
            # 再在每台内部按自己的时段曲线重分配，行内 Σ 严格不变。
            La_ref = _exact_la_matrix(all_num, play_ratios, period_demand,
                                      min_per_slot, CAP_PER_SERVER)
            row_tot = La_ref.sum(axis=1)
            P = server_period_profiles(agent_num, TOTAL_PERIODS, seed)
            P = P / P.sum(axis=1, keepdims=True)
            La = np.vstack([_hamilton_1d(int(row_tot[i]), P[i])
                            for i in range(agent_num)])
        else:
            La = _exact_la_matrix(all_num, play_ratios, period_demand, min_per_slot,
                                  CAP_PER_SERVER)
        if CAP_PER_SERVER > 0:
            all_num = int(La.sum())   # 撞物理容量时 all_num 回落为真实供给（≤ m·CAP）
        return La, all_num
    La_server = np.zeros(agent_num)
    for i in range(agent_num):
        La_server[i] = round(all_num * play_ratios[i])
    period_demand = la_period_demand_profile(TOTAL_PERIODS)
    hi_idx, lo_idx = la_period_index_sets(TOTAL_PERIODS, period_demand)
    La_ik = np.zeros((agent_num, TOTAL_PERIODS), dtype=int)
    for i in range(agent_num):
        total_cap = int(La_server[i])
        La_float = total_cap * period_demand
        La_int = np.round(La_float).astype(int)
        diff = total_cap - La_int.sum()
        if diff > 0:
            for _ in range(diff):
                k = rng.choice(hi_idx)
                La_int[k] += 1
        elif diff < 0:
            for _ in range(-diff):
                k = rng.choice(lo_idx)
                if La_int[k] > 1:
                    La_int[k] -= 1
        # 地板：flat = 一律兜底；cond = 只有日配额撑得起 K 个时段才兜底
        fl = min_per_slot
        if MIN_PER_SLOT_RULE == 'cond' and min_per_slot > 0 and total_cap < TOTAL_PERIODS:
            fl = 0
        La_int = np.maximum(La_int, fl)
        current_sum = La_int.sum()
        if current_sum != total_cap:
            diff = total_cap - current_sum
            if diff > 0:
                for _ in range(diff):
                    La_int[np.argmax(period_demand)] += 1
            else:
                for _ in range(-diff):
                    k = np.argmax(La_int)
                    if La_int[k] > 1:
                        La_int[k] -= 1
        La_ik[i, :] = La_int
    return La_ik, all_num


# ---------------------------------------------------------------- 数据集
def build_dataset(m, shape='pareto', cv=1.0, seed=RANDOM_SEED, verbose=True, alpha=None,
                  custom_w=None):
    """构建 m 服务器数据集的静态部分。返回 dict（La_ik 按迭代由 runner 生成）。
    shape='zipf' 时 alpha 为幂律指数（默认 1.0），cv 参数被忽略；
    custom_w 给定则直接使用外部容量配比（形态族实证用）。"""
    data, ratios_real, Q_real = load_base()
    if ADS_REPEAT > 1:
        # A 方案：广告条数倍乘。整行复制（评分、类目、L_ad 全同）⇒ ΣTotalBudget 同步 ×k，
        # 预算硬顶从 1278 抬到 1278·k，饱和 all_num 同步 ×k。
        data = pd.concat([data] * ADS_REPEAT, ignore_index=True)
        Q_real = np.tile(Q_real, (1, ADS_REPEAT))
    play_ratios = synthesize_play_ratios(m, shape, cv, seed, alpha=alpha, custom_w=custom_w)
    Q_ij = synthesize_Q_ij(Q_real, m, seed)
    if Q_SERVER_CV > 0 or Q_SERVER_ELAST > 0:
        # 上界不截：见 build_Q_ijk_enhanced 里的说明（Q_ij 本身已顶到 1.000，
        # 再截 1.0 会把大台的头部广告全拍成并列）。两者都为 0 时 s≡1，逐位相同。
        Q_ij = np.clip(Q_ij * server_quality_multiplier(m, play_ratios)[:, None], 0.0, None)
    Q_jk = generate_ad_period_affinity_enhanced(data, TOTAL_PERIODS, seed)
    S_ik = generate_server_period_capacity(play_ratios, TOTAL_PERIODS, seed)
    Q_ijk = build_Q_ijk_enhanced(Q_ij, Q_jk, S_ik)
    L_ad = load_L_ad(data)
    if AD_BUDGET_SCALE != 1.0:
        # 只放大每个广告的预算上限（TB 与 L_jk 同比例），J 不变
        L_ad = np.maximum(np.round(L_ad * AD_BUDGET_SCALE), 1).astype(int)
    L_jk = generate_L_jk_from_L_ad(L_ad, Q_jk, TOTAL_PERIODS)
    if verbose:
        extra = f' alpha={alpha}' if shape == 'zipf' else ''
        print(f"[build_dataset] m={m}, shape={shape}{extra}, cv={cv} | "
              f"Q_ijk={Q_ijk.shape}, mean={Q_ijk.mean():.4f}, "
              f"play_ratio[:5]={np.round(play_ratios[:5], 4)}, "
              f"CV(实际)={np.std(play_ratios)/np.mean(play_ratios):.3f}, "
              f"N_eff={1/np.sum(play_ratios**2):.1f}, L_ad均值={L_ad.mean():.2f}")
    return {
        'm': m, 'shape': shape, 'cv': cv,
        'play_ratios': play_ratios, 'Q_ijk': Q_ijk, 'L_jk': L_jk,
        'TotalBudget_j': L_ad.copy(), 'role_num': len(L_ad),
    }


if __name__ == '__main__':
    # 自检：m=10 real 应与 (7) 数据一致
    ds = build_dataset(10, 'real', 0.0)
    for m in (20, 30, 50):
        for sh in ('top', 'twin', 'pareto', 'linear'):
            cfgs = cv_configs(m, 1.0)
            if sh in cfgs:
                w = cfgs[sh]
                print(f"m={m:3d} {sh:8s} CV(实际)={np.std(w)/np.mean(w):.3f} top1={w.max():.3f}")
