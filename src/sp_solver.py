"""sp_solver.py — 包段排期（spot plan / CPT）非联合基线。

行业依据（2025-2026 仍为主流）：
  * 媒体发布刊例表 rate card：按时段定价，黄金时段贵、凌晨便宜；
  * 广告主按 CPT/CPD/CPM 包段签约，签 spot plan 排期表，锁定"点位+时段+量级"；
  * 计费与当天曝光/点击无关，签约在投放前完成，当天只履约。
  * 2026 程序化花费中 direct/guaranteed deals 仍占 76.3%（eMarketer），
    品牌预算偏好"预订并保证库存"——本基线正是这类交易的抽象。

映射三步骤（贴合行业）：
  ① 刊例表：用广告侧时段需求曲线 d_k（代码里的 period_demand_profile，
     [0.75,0.60,0.50,0.70,0.85,1.00,0.90,0.45]，晚高峰最贵）作为时段价格。
  ② 签约：广告 j 的预算 TB[j] 按刊例价折成各时段可买名额
     buy[j,k] ∝ TB[j] / d_k * Q_jk[j,k]（价格低、自己偏好的时段买得多），
     在 L_jk 与服务器容量内锁定格子；签约不看当天的 Q[i,j,k]。
  ③ 履约：当天只执行合约；剩余容量可选临时竞价补填。

变体：
  SP-contract : 只履约合约（纯包段）
  SP+spot     : 合约 + 剩余容量当天贪心补填（合约 + 临时竞价）

与 EP 的区别：EP 改的是"预算怎么摊到时段"（匀速），SP 改的是"决策时点"
（投放前签约、按时段价格买），且 SP 用的是行业通行的时段价格曲线。
"""
import time
import numpy as np

from scale_common import period_demand_profile


def _ratecard_quota(TB, Q_jk, K, demand=None):
    """刊例表折算：预算 TB[j] 按"时段价格 d_k"折成各时段可买名额。

    经济逻辑：d_k 高的时段贵，同样预算买到的名额少；
    Q_jk[j,k] 是该广告在该时段的历史偏好（广告主愿意多买自己受众活跃的时段）。
    buy[j,k] ∝ TB[j] * Q_jk[j,k] / d_k，最后缩放到总名额 = TB[j]。
    """
    TB = np.asarray(TB).astype(float)
    J = len(TB)
    if demand is None:
        demand = period_demand_profile(K)
    demand = np.asarray(demand, dtype=float)
    demand = demand / demand.mean()  # 归一化，均值=1，不改变总预算规模
    w = np.maximum(Q_jk, 1e-6) / demand[None, :]
    w = w / w.sum(axis=1, keepdims=True)  # (J,K) 每行和=1
    # 最大余数法：保证 sum_k buy[j,k] == TB[j]，合约名额严格等于预算
    raw = w * TB[:, None]
    buy = np.floor(raw).astype(int)
    rem = (TB - buy.sum(axis=1)).astype(int)
    order = np.argsort(-(raw - buy), axis=1)  # 余数大的优先
    for j in range(J):
        for kk in range(rem[j]):
            buy[j, order[j, kk % K]] += 1
    return buy


def _contract_fill(buy, La_ik, TC, Qbar_ij=None, seed=0):
    """签约分配：按合约名额 buy[j,k] 锁定格子。

    服务器选择用历史均值 Qbar[i,j]（刊例表背后的"该广告在该服务器的历史表现"），
    不使用当天的 Q[i,j,k]。同一 (i,k) 格子被多个广告争抢时，按历史均值高者得。
    """
    m, J = (Qbar_ij.shape if Qbar_ij is not None else (La_ik.shape[0], buy.shape[0]))
    K = buy.shape[1]
    T = np.zeros((m, J, K), dtype=np.int8)
    srv_used = np.zeros(m, dtype=int)
    slot_srv_used = np.zeros((m, K), dtype=int)
    ad_used = np.zeros(J, dtype=int)

    # 按时段逐个签约：每个时段内，按 (历史价值, 广告, 服务器) 贪心
    for k in range(K):
        pairs = []
        for j in range(J):
            if buy[j, k] <= 0 or ad_used[j] >= buy[:, k].sum():
                continue
            for i in range(m):
                if Qbar_ij is None:
                    score = 1.0
                else:
                    score = Qbar_ij[i, j]
                pairs.append((score, -j, i, j))  # -j 让预算大的广告优先
        pairs.sort(reverse=True)
        cnt_j = np.zeros(J, dtype=int)
        for _, _, i, j in pairs:
            if cnt_j[j] >= buy[j, k] or ad_used[j] >= int(buy[j, :].sum()):
                continue
            if slot_srv_used[i, k] >= La_ik[i, k]:
                continue
            if srv_used[i] >= TC[i]:
                continue
            T[i, j, k] = 1
            slot_srv_used[i, k] += 1
            srv_used[i] += 1
            cnt_j[j] += 1
            ad_used[j] += 1
    return T


def solve_sp(Q_ijk, L_jk, La_ik, TB, TC, iteration=None,
             spot=False, greedy_fill=None, **kw):
    """包段排期基线。签约用刊例表折算，不看当天 Q。"""
    t0 = time.time()
    m, J, K = Q_ijk.shape
    Q_jk = Q_ijk.mean(axis=0)          # (J,K) 历史时段偏好（刊例表依据）
    Qbar_ij = Q_ijk.mean(axis=2)       # (m,J) 历史服务器适配（签约依据）

    buy = _ratecard_quota(TB, Q_jk, K)
    T = _contract_fill(buy, La_ik, TC, Qbar_ij=Qbar_ij)

    if spot and greedy_fill is not None:
        T = greedy_fill(T, Q_ijk, buy, La_ik, TB, TC)

    sigma = float((T * Q_ijk).sum())
    return dict(T=T, sigma=sigma, alloc=int(T.sum()),
                elapsed=time.time() - t0, bound=None, buy=buy)
