"""曝光集中度指标 —— 纯附加统计，不参与任何决策。

用途：TCSS 方案要求补「曝光在广告主之间如何分布」的量化证据（Gini / HHI / top-10% 份额）。
输入是求解器返回的 T 三维数组 (ad, server, slot)，输出若干标量，直接并入结果行。

设计约束：
1. 只读 T，不改 T，不影响 sigma/alloc；
2. 任何异常都被吞掉并返回 NaN，绝不允许因为统计代码让主批处理中断；
3. 不做任何规模化假设 —— n 很小或 T 全零都返回 NaN 而非报错。
"""
import numpy as np


def _safe_float(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def gini(x):
    """标准 Gini 系数。x 为非负数组。全零或单元素返回 NaN。"""
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        return np.nan
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    if x.min() < 0:
        x = np.clip(x, 0.0, None)
    s = x.sum()
    if s <= 0:
        return np.nan
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * (idx * x).sum()) / (n * s) - (n + 1.0) / n)


def concentration(T):
    """从 T (ad, server, slot) 计算曝光集中度指标。

    返回 dict，键名与结果 CSV 列名一致。任何异常返回全 NaN 字典。
    """
    keys = ('expo_gini', 'expo_hhi', 'expo_top10', 'expo_cv',
            'n_ads_served', 'n_ads_total', 'alloc_per_ad_max')
    nan_out = {k: np.nan for k in keys}
    try:
        A = np.asarray(T, dtype=float)
        if A.ndim != 3 or A.size == 0:
            return nan_out
        per_ad = A.sum(axis=(1, 2))           # 每个广告主拿到的总曝光
        tot = per_ad.sum()
        if not np.isfinite(tot) or tot <= 0:
            return nan_out
        share = per_ad / tot
        n = per_ad.size
        hhi = float((share ** 2).sum())
        k = max(1, int(np.ceil(0.10 * n)))
        top10 = float(np.sort(share)[::-1][:k].sum())
        mu = per_ad.mean()
        cv = float(per_ad.std(ddof=1) / mu) if (n > 1 and mu > 0) else np.nan
        return {
            'expo_gini': _safe_float(gini(per_ad)),
            'expo_hhi': _safe_float(hhi),
            'expo_top10': _safe_float(top10),
            'expo_cv': _safe_float(cv),
            'n_ads_served': int((per_ad > 0).sum()),
            'n_ads_total': int(n),
            'alloc_per_ad_max': _safe_float(per_ad.max()),
        }
    except Exception:
        return nan_out
