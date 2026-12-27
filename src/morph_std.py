"""morph_std.py — 「标准参数化」形态族（不配平 N_eff / 不硬设下限）

与 morph.py 的区别（这是本轮讨论的核心）：
  morph.py  以 **N_eff 目标**反解形状参数（σ / ν / α / q），并把负值 `max(x, floor)` 截齐。
            ⇒ 当目标不可达（如对称钟形 N_eff < 0.32m）时，会把一半台压到同一个地板值，
               生成一堆份额 ~1e-6 的「幽灵台」（m=100 正态：50 台同值），
               这些台在任何合理广告密度下都拿不到广告位。
  morph_std 反过来：**先给每个族一个教科书默认参数，形状是什么就是什么**，
            只如实报告实际 CV / N_eff / 最小份额。全程不出现人为下限，不产生同值原子。

各族的「标准」取法（理由写在 PARAMS 注释里）：
  uniform   —                      基准（CV=0）
  normal    双侧截断正态，CV=0.40   对称族 + 非负 ⇒ CV 必须小，这是数学约束不是调参
  lognormal σ_log=0.60 (CV≈0.66)   文件大小 / 流量的标准模型，左端自然趋 0 但有正下界
  zipf      s=1.00                 CDN 流行度的标准模型（经典 Zipf）
  gamma     k=2.00 (CV≈0.71)       比 lognormal 更平的中等偏态
  kbig      5% 枢纽 + p_head=0.40  结构型：少数枢纽吃大头（枢纽内部 1/i）
  tiered    q=1/3, 5%/25%/70%      结构型：三层级机房，层间每台 1 : q : q²
  groups    20/30/50%, 1 : .5 : .2 结构型：三档集群，档内同构（唯一有并列值的族）

为什么 normal 只能 CV≈0.4：
  非负 + 对称 ⇒ 左侧在 0 处截断；m 台的分位点 p=1/(2m) 处必须仍为正。
  m=100 ⇒ p=0.005 ⇒ z=-2.576 ⇒ 需要 1 - 2.576·CV > 0 ⇒ CV < 0.39。
  想保留「高 CV」就必须用偏态族（lognormal / zipf / gamma），不能靠对称族硬撑。

用法：
  from morph_std import make_std, FAMILIES
  w, meta = make_std('lognormal', 100)      # meta = {'cv':..., 'neff':..., 'w_min':...}
"""
import numpy as np
from scipy import stats as _stats

RANDOM_SEED = 2222

PARAMS = {
    'uniform':   {},
    'normal':    {'cv': 0.40},
    'lognormal': {'sigma_log': 0.60},
    'zipf':      {'s': 1.00},
    'gamma':     {'k': 2.00},
    # ---- 三个「结构型」离散族：只给固定结构参数，不再反解 N_eff ----
    'kbig':      {'p_head': 0.40, 'k_frac': 0.05},   # 5% 台吃 40% 容量，枢纽内部 1/i
    'tiered':    {'q': 1.0 / 3.0, 'fracs': (0.05, 0.25, 0.70)},  # 层间每台 1 : q : q²
    'groups':    {'fracs': (0.20, 0.30, 0.50), 'levels': (1.0, 0.50, 0.20)},
}
FAMILIES = tuple(PARAMS)

# 为什么离散族也必须固定参数（而不是按 N_eff 配平）：
#   morph.py 的 kbig/tiered/groups 都是「解一个旋钮让 N_eff 命中目标」。若目标写成 m/4，
#   表面上跨 m 一致，但 m=10 只能给 N_eff=5（=50% 台），与 m≥20 的 25% 不同口径；
#   而固定参数后 N_eff/m 对**所有**族都成为常数（见下表），异构强度随规模自然放大，
#   这才是「教科书默认参数」的一致性：
#     m=100: uniform 100 / normal 54 / lognormal 29 / gamma 27 / zipf 16.5
#            kbig 20.6 / tiered 51.5 / groups 68.6   （N_eff/m = 1/.54/.29/.27/.17/.21/.52/.69）


def _qidx(m):
    """分位点 (i-0.5)/m，排序后单调 —— 确定性构造，无采样噪声。"""
    return (np.arange(m) + 0.5) / m


def _meta(w):
    m = len(w)
    return dict(m=m, cv=float(np.std(w) / np.mean(w)), neff=float(1.0 / np.sum(w ** 2)),
                w_min=float(w.min()), w_max=float(w.max()))


def make_std(family, m, **kw):
    """返回 (w, meta)。w 严格为正、Σ=1，且不含人为同值原子（离散族除外）。"""
    p = _qidx(m)
    if family == 'uniform':
        w = np.full(m, 1.0 / m)

    elif family == 'normal':
        # 双侧截断正态：a = -μ/σ（即截在 0），分位构造保证最小台仍 > 0 且互不相同
        cv = kw.get('cv', PARAMS['normal']['cv'])
        tn = _stats.truncnorm(a=-1.0 / cv, b=np.inf, loc=1.0, scale=cv)
        w = tn.ppf(p)
        w = w / w.sum()

    elif family == 'lognormal':
        s = kw.get('sigma_log', PARAMS['lognormal']['sigma_log'])
        w = _stats.lognorm.ppf(p, s=s)
        w = w / w.sum()

    elif family == 'zipf':
        s = kw.get('s', PARAMS['zipf']['s'])
        w = (np.arange(m) + 1.0) ** (-s)
        w = w[::-1] if False else w          # 排名 1 最大
        w = w / w.sum()

    elif family == 'gamma':
        k = kw.get('k', PARAMS['gamma']['k'])
        w = _stats.gamma.ppf(p, a=k, scale=1.0 / k)
        w = w / w.sum()

    elif family == 'kbig':
        # k 个枢纽（内部按 1/i 分配），吃掉总容量的 p_head；其余 (m-k) 台均分尾部
        pr = PARAMS['kbig']
        p_head = kw.get('p_head', pr['p_head'])
        k = max(1, int(round(kw.get('k_frac', pr['k_frac']) * m)))
        if k >= m:
            raise ValueError(f'kbig 需要 m > k（m={m}, k={k}）')
        head = (1.0 / np.arange(1, k + 1))
        head = head / head.sum() * p_head
        w = np.concatenate([head, np.full(m - k, (1.0 - p_head) / (m - k))])

    elif family == 'tiered':
        # 三层级：台数 5% / 25% / 70%，层内均分，层间每台份额 1 : q : q²
        pr = PARAMS['tiered']
        q = kw.get('q', pr['q'])
        fr = kw.get('fracs', pr['fracs'])
        n1 = max(1, int(round(fr[0] * m)))
        n2 = max(1, int(round(fr[1] * m)))
        n3 = m - n1 - n2
        if n3 < 1:
            raise ValueError(f'tiered 需要 m ≥ 4（当前 m={m}）')
        t = np.concatenate([np.full(n1, 1.0), np.full(n2, q), np.full(n3, q * q)])
        w = t / t.sum()

    elif family == 'groups':
        # 三档集群：台数 20/30/50%，档内均分，三档单台容量 1 : 0.5 : 0.2
        pr = PARAMS['groups']
        fr = kw.get('fracs', pr['fracs'])
        lv = kw.get('levels', pr['levels'])
        ns = [max(1, int(round(f * m))) for f in fr]
        ns[-1] = m - sum(ns[:-1])
        if ns[-1] < 1:
            raise ValueError(f'groups 台数分配异常 m={m} → {ns}')
        w = np.concatenate([np.full(n, v) for n, v in zip(ns, lv)])
        w = w / w.sum()

    else:
        raise KeyError(f'未知标准族 {family!r}；可用 {FAMILIES}')

    return np.asarray(w, dtype=float), _meta(w)


if __name__ == '__main__':
    print(f"{'族':<11}{'m':>4}{'CV':>7}{'N_eff':>8}{'最小份额':>11}{'最大份额':>10}"
          f"{'零空台需 all_num':>16}")
    for fam in FAMILIES:
        for m in (10, 20, 40, 60, 80, 100):
            w, mt = make_std(fam, m)
            need = 0.5 / mt['w_min']
            print(f'{fam:<11}{m:>4}{mt["cv"]:>7.2f}{mt["neff"]:>8.1f}'
                  f'{mt["w_min"]:>11.2e}{mt["w_max"]:>10.4f}{need:>16.0f}')
        print()
