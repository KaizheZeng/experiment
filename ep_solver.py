"""ep_solver.py — Even Pacing（匀速消耗）非联合基线。

映射逻辑（关键）：
    Even Pacing 是「预算侧」的规则，不是直接选格子。
    论文口径的时段配额 L_jk[j,k] = L[j]*1.5*weight(Q_jk^1.5)，
    即按广告自身的历史热度把日预算摊到 8 个时段（热门时段分得多）。
    Even Pacing 把这个加权分摊换成【均摊】：L_jk[j,k] = round(L[j]/K)。

    配额定了之后，时段内怎么把格子分给服务器？为了保持"非优化"本性，
    用历史均值 Qbar[i,j] = mean_k Q[i,j,k] 排序（刊例表/历史口碑），
    不使用当天的 Q[i,j,k]。

两个变体（对应行业里"匀速"的两种落地方式）：
    EP-only  : 严格均摊配额，时段内按历史均值填，不补填；
    EP+spot  : 均摊配额填完后，剩余容量用当天 Q 贪心补填（临时竞价）。

与 TFM 的区别：TFM 用论文口径的 L_jk（热度加权），EP 用均摊 L_jk。
与 SP 的区别：SP 是合约在投放前锁定，EP 是当天按匀速节奏执行。
"""
import time
import numpy as np


def even_quota(TB, K):
    """匀速配额：把日预算 TB[j] 均摊到 K 个时段（余数给前几个时段）。"""
    TB = np.asarray(TB).astype(int)
    J = len(TB)
    Ljk = np.zeros((J, K), dtype=int)
    for j in range(J):
        base = TB[j] // K
        rem = TB[j] % K
        Ljk[j, :] = base
        Ljk[j, :rem] += 1
    return Ljk


def _fill_by_history(Qbar, Ljk, TB, La_ik, TC):
    """时段内按历史均值 Qbar[i,j] 排序填格子（不用当天 Q）。"""
    m, J = Qbar.shape
    K = Ljk.shape[1]
    T = np.zeros((m, J, K), dtype=np.int8)
    ad_used = np.zeros(J, dtype=int)
    srv_used = np.zeros(m, dtype=int)
    slot_srv_used = np.zeros((m, K), dtype=int)

    for k in range(K):
        # 每个时段内：按 (广告, 服务器) 的历史均值降序填
        # 历史均值矩阵 (J,m)：Qbar[i,j] 转置
        pairs = []
        for j in range(J):
            if Ljk[j, k] <= 0 or ad_used[j] >= TB[j]:
                continue
            for i in range(m):
                pairs.append((Qbar[i, j], i, j))
        pairs.sort(reverse=True)
        for _, i, j in pairs:
            if slot_srv_used[i, k] >= La_ik[i, k]:
                continue
            if srv_used[i] >= TC[i]:
                continue
            if ad_used[j] >= TB[j] or Ljk[j, k] <= 0:
                continue
            # 实际填充时要遵守 Ljk[j,k] 上限
            if T[:, j, k].sum() >= Ljk[j, k]:
                continue
            T[i, j, k] = 1
            slot_srv_used[i, k] += 1
            srv_used[i] += 1
            ad_used[j] += 1
    return T


def solve_ep(Q_ijk, L_jk, La_ik, TB, TC, iteration=None,
             spot=False, greedy_fill=None, **kw):
    """Even Pacing 基线。忽略传入的 L_jk，用均摊配额重算。"""
    t0 = time.time()
    m, J, K = Q_ijk.shape
    Ljk_ep = even_quota(TB, K)
    Qbar = Q_ijk.mean(axis=2)  # (m, J) 历史均值，跨时段平均

    T = _fill_by_history(Qbar, Ljk_ep, TB, La_ik, TC)
    if spot and greedy_fill is not None:
        T = greedy_fill(T, Q_ijk, Ljk_ep, La_ik, TB, TC)

    sigma = float((T * Q_ijk).sum())
    return dict(T=T, sigma=sigma, alloc=int(T.sum()),
                elapsed=time.time() - t0, bound=None, Ljk=Ljk_ep)
