"""
cg_restricted.py — 「受限列池」版列生成（restricted master CG），用于做法 A 的最小对照。

与 scale_solvers.solve_cg 的唯一区别：**定价时每个广告只在降序候选集的前 top_h 个单元格里建列**
（原实现是全体 m*K 个单元格）。top_h=None 时与原实现逐位等价（用于自校验）。

另加收尾开关（四种档位）：
  repair_mode='full'       —— 原 CG 的完整收尾（repair_c1c4 + greedy_fill + _per_slot_pass 取优）
  repair_mode='fill_only'  —— 只保留 repair_c1c4 + greedy_fill（通用填位，非价格驱动）
  repair_mode='price_only' —— 只保留 repair_c1c4 + _per_slot_pass（价格驱动精确分时段重解）
  repair_mode='none'       —— 只做 repair_c1c4 的可行性修复，纯列池输出
兼容旧参数 final_repair（True ≡ 'full'，False ≡ 'none'）。

返回 dict 与 solve_cg 一致，额外给出 n_cols / cg_rounds / bound（= 受限主问题 LP 值）。
"""

import os
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import linprog

from scale_solvers import greedy_fill, repair_c1c4, _per_slot_pass

# 主问题 LP 的求解算法：
#   'highs'      = HiGHS 默认（双单纯形）——列数增长后退化严重，单次最慢到 6.5s
#   'highs-ipm'  = HiGHS 内点法——同一 LP、同一最优目标，实测快 3.4×（m=100，ncol=22.5k）
# 由环境变量 CG_MASTER_METHOD 覆盖；逐位等价见 verify_master_ipm.py。
_MASTER_METHOD = os.environ.get('CG_MASTER_METHOD', 'highs')


def _master_solve(cols, Q_ijk, La_ik, TC, m, K, J, method=None):
    ncol = len(cols)
    c = np.zeros(ncol)
    rows_u, cols_u = [], []
    n_c1rows = m * K
    for ci, (j, p) in enumerate(cols):
        val = 0.0
        for (i, k) in p:
            val += Q_ijk[i, j, k]
            rows_u.append(i * K + k); cols_u.append(ci)
            rows_u.append(n_c1rows + i); cols_u.append(ci)
        c[ci] = val
    A_ub = coo_matrix((np.ones(len(rows_u)), (rows_u, cols_u)),
                      shape=(n_c1rows + m, ncol)).tocsr()
    b_ub = np.concatenate([La_ik.ravel().astype(float), TC.astype(float)])
    rows_e = [j for (j, p) in cols]
    A_eq = coo_matrix((np.ones(ncol), (rows_e, range(ncol))), shape=(J, ncol)).tocsr()
    meth = method or _MASTER_METHOD
    res = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(J),
                  bounds=(0, 1), method=meth)
    if res.status != 0 and meth != 'highs':      # 内点法失败 → 回退双单纯形
        res = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(J),
                      bounds=(0, 1), method='highs')
    return res


def solve_cg_restricted(Q_ijk, L_jk, La_ik, TB, TC, iteration, max_rounds=30,
                        top_h=None, max_cols_per_ad=None, final_repair=True,
                        repair_mode=None, init_i_top=None, n_per_round=1,
                        warm_pool=None, warm_max_per_ad=None, **kw):
    """n_per_round：每轮每个广告最多新增几列（标准列生成一次加多列的做法）。
    n_per_round=1（默认）时与历史实现逐位一致。

    warm_pool / warm_max_per_ad：**跨迭代热启动**。把上一迭代的列池
    （同一个 Q_ijk/L_jk，只换了 La_ik）作为本轮初始列，按列自身目标值每个广告只留
    前 warm_max_per_ad 条。因为迭代间只换供给、结构不变，上一轮的列几乎就是本轮的最优列，
    可把定价轮数从 ~30 压到个位数。warm_pool=None（默认）时行为与历史实现完全一致。"""
    m, J, K = Q_ijk.shape
    t0 = time.time()
    mode = repair_mode if repair_mode is not None else ('full' if final_repair else 'none')
    assert mode in ('full', 'fill_only', 'price_only', 'none'), f'未知 repair_mode={mode}'
    do_fill = mode in ('full', 'fill_only')
    do_price = mode in ('full', 'price_only')

    def cand(order):
        """受限的候选顺序：只保留前 top_h 个。"""
        return order if top_h is None else order[:top_h]

    # ---------------- 初始列（与原实现同构，但 greedy 满 pattern 也受受限）
    # init_i_top：初值单格列只保留「该广告上单格值最高的前 init_i_top 台服务器」，
    # 而不是全部 m 台。可把初始列池从 J×(m+2) 压到 J×(init_i_top+2)。
    cols, best_val = [], {}
    cnt_j = np.zeros(J, dtype=int)
    for j in range(J):
        cols.append((j, ())); cnt_j[j] += 1
        ok = np.where(L_jk[j] > 0)[0]
        if len(ok) > 0:
            if init_i_top is None:
                src = np.arange(m)
            else:
                bestv = Q_ijk[:, j, :][:, ok].max(axis=1)
                src = np.argsort(-bestv)[:init_i_top]
            for i in src:
                i = int(i)
                k = int(ok[np.argmax(Q_ijk[i, j, ok])])
                cols.append((j, ((i, k),))); cnt_j[j] += 1
        flat_order = cand(np.argsort(Q_ijk[:, j, :].ravel())[::-1])
        L_left = L_jk[j].astype(np.int32).copy()
        total_left = int(TB[j])
        p = []
        for idx in flat_order:
            i, k = np.unravel_index(idx, (m, K))
            if L_left[k] > 0 and total_left > 0:
                p.append((i, k)); L_left[k] -= 1; total_left -= 1
        if p:
            cols.append((j, tuple(p))); cnt_j[j] += 1
            best_val[j] = float(sum(Q_ijk[i, j, k] for (i, k) in p))
        else:
            best_val[j] = 0.0

    # ---------------- 热启动：用上一迭代的列池替换初始列（每个广告只留值最大的 N 条）
    if warm_pool:
        cap = warm_max_per_ad if warm_max_per_ad else 10 ** 9
        vals = np.empty(len(warm_pool))
        for ci, (j, p) in enumerate(warm_pool):
            s = 0.0
            for (i, k) in p:
                s += Q_ijk[i, j, k]
            vals[ci] = s
        wcols, wcnt = [], np.zeros(J, dtype=int)
        for ci in np.argsort(-vals):
            j, p = warm_pool[ci]
            if wcnt[j] >= cap:
                continue
            wcols.append((j, p)); wcnt[j] += 1
        have_empty = {j for (j, p) in wcols if not p}
        for j in range(J):                       # 空列必须保留，否则主问题可能不可行
            if j not in have_empty:
                wcols.append((j, ())); wcnt[j] += 1
        cols, cnt_j = wcols, wcnt
        best_val = {j: 0.0 for j in range(J)}

    t_master = 0.0
    _t = time.time()
    res = _master_solve(cols, Q_ijk, La_ik, TC, m, K, J)
    t_master += time.time() - _t
    if res.status != 0:
        raise RuntimeError(f'受限 CG 主问题 LP 失败: {res.status}')
    master_bound = float(-res.fun)
    n_c1rows = m * K
    y = -np.asarray(res.ineqlin.marginals)
    pi = np.maximum(y[:n_c1rows].reshape(m, K), 0.0)
    nu = np.maximum(y[n_c1rows:], 0.0)

    # 预计算扁平索引 → (i,k)，避免在热点循环里调用 ~4.5e6 次 np.unravel_index
    _II = np.arange(m * K) // K
    _KK = np.arange(m * K) % K

    rnd = 0
    for rnd in range(max_rounds):
        best_rv = {}
        for ci, (j, p) in enumerate(cols):
            rv = sum(Q_ijk[i, j, k] - pi[i, k] - nu[i] for (i, k) in p)
            if rv > best_rv.get(j, -np.inf):
                best_rv[j] = rv
        added = 0
        for j in range(J):
            v = Q_ijk[:, j, :] - pi - nu[:, None]
            flat_order = cand(np.argsort(v.ravel())[::-1])
            for t in range(max(1, int(n_per_round))):
                if max_cols_per_ad is not None and cnt_j[j] >= max_cols_per_ad:
                    break
                L_left = L_jk[j].astype(np.int32).copy()
                total_left = int(TB[j])
                p = []
                for pos, idx in enumerate(flat_order):
                    if total_left <= 0 or L_left.sum() <= 0:
                        break              # 配额已满：后续格无论 pos 如何都不可能入选（与原实现同解）
                    if pos < t:
                        continue
                    i = _II[idx]; k = _KK[idx]
                    if L_left[k] > 0 and v[i, k] > 1e-9:
                        p.append((i, int(k))); L_left[k] -= 1; total_left -= 1
                if not p:
                    continue
                rv_new = float(sum(v[i, k] for (i, k) in p))
                if rv_new > best_rv.get(j, -np.inf) + 1e-9:
                    cols.append((j, tuple(p))); cnt_j[j] += 1
                    best_rv[j] = rv_new
                    added += 1
        if added == 0:
            break
        _t = time.time()
        res = _master_solve(cols, Q_ijk, La_ik, TC, m, K, J)
        t_master += time.time() - _t
        if res.status != 0:
            break
        master_bound = float(-res.fun)
        y = -np.asarray(res.ineqlin.marginals)
        pi = np.maximum(y[:n_c1rows].reshape(m, K), 0.0)
        nu = np.maximum(y[n_c1rows:], 0.0)

    # ---------------- 整数化
    xvals = res.x if res.status == 0 else None
    T_pat = np.zeros((m, J, K), dtype=np.int8)
    if xvals is not None:
        for j in range(J):
            cis = [ci for ci, (jj, p) in enumerate(cols) if jj == j]
            if not cis:
                continue
            ci_best = max(cis, key=lambda ci: xvals[ci])
            for (i, k) in cols[ci_best][1]:
                T_pat[i, j, k] = 1
        T_pat = repair_c1c4(T_pat, Q_ijk, La_ik, TC)
        if do_fill:
            T_pat = greedy_fill(T_pat, Q_ijk - pi[:, None, :] - nu[:, None, None],
                                L_jk, La_ik, TB, TC)
    sigma_pat = float((T_pat * Q_ijk).sum())
    T, sigma = T_pat, sigma_pat
    if do_price:
        v = Q_ijk - pi[:, None, :] - nu[:, None, None]
        T_price = _per_slot_pass(v, L_jk, La_ik, TB, TC)
        sigma_price = float((T_price * Q_ijk).sum())
        if sigma_price > sigma_pat:
            T, sigma = T_price, sigma_price

    return dict(T=T, sigma=sigma, alloc=int(T.sum()), elapsed=time.time() - t0,
                bound=master_bound, n_cols=len(cols), cg_rounds=rnd + 1,
                sigma_pat=sigma_pat, repair_mode=mode, cols=cols, t_master=t_master)
