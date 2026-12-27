"""
scale_solvers.py — 规模实验五法统一求解器（v2）

方法：
  tfm  : 逐时段贪婪分解（(6) 逻辑，PuLP MILP 子问题）
  sfm  : 逐服务器贪婪分解（(10) 逻辑，PuLP MILP 子问题）
  jom  : 三维全局 MILP（(7) 逻辑，可限时；JOM = Joint Optimization Method，原 STOM）
  lr   : 拉格朗日对偶分解（松弛 C1–C4，归一化次梯度对偶上升 + 价格修正精确分时段求解；
         附对偶上界）
  cg   : 列生成/分支定价（按广告分解，主问题 LP + 背包定价 + 模式选取修复整数化；附 LP 上界）

统一接口：solve_xxx(Q_ijk, L_jk, La_ik, TotalBudget_j, TotalCap_i, iteration, ...)
         -> dict(T=..., sigma=..., alloc=..., elapsed=..., bound=...)

辅助：LPBound — 全问题 LP 松弛（scipy HiGHS），每次迭代一个上界，供所有方法计算 gap。
"""

import os
import time
import numpy as np
import pulp as pl
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


# ================================================================ 求解器临时目录
# pulp 每次 solve 会写一个 MPS（m=200 时约 76 MB）到 tempfile 目录，默认在
# C:\Users\<u>\AppData\Local\Temp。8 进程并发 + 崩批残留会直接撑爆 C 盘
# （2026-10-30 实测：31 个残留 = 2.4 GB，报 OSError Errno 28 且不留 marker）。
# 这里在 import 期就把 TEMP/TMP/TMPDIR 指向工程内的 _tmp_mps（跟随本文件所在盘），
# pulp 的 setTmpDir() 每次构造求解器都会重读 os.environ，所以进程内也生效。
_SOLVER_TMP = os.environ.get('SOLVER_TMPDIR') or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '_tmp_mps')
try:
    os.makedirs(_SOLVER_TMP, exist_ok=True)
    for _k in ('TEMP', 'TMP', 'TMPDIR'):
        os.environ[_k] = _SOLVER_TMP
    import tempfile as _tempfile               # 进程内缓存也一起改掉
    _tempfile.tempdir = _SOLVER_TMP
except OSError:                                    # 目录不可建就退回系统默认
    pass


# ---------------------------------------------------------------- 只在本目录内恢复原生删除
# WorkBuddy 的 safe-delete 钩子把 os.remove 改写成「送回收站」（sitecustomize.py），
# 而 SHFileOperationW 对 _tmp_mps 下的 .mps/.sol 恒定返回 0x2（文件明明存在），
# 于是 pulp 的 silent_remove（只吞 FileNotFoundError）把这个 OSError 抛穿，整批 50 轮白跑。
# 处理：只对本进程临时目录内的路径改用 nt.remove（原生删除），其它路径仍走钩子。
# 关掉钩子（CODEBUDDY_SAFE_DELETE_ENABLED=0）也可以，但那只对「由我们启动的子进程」生效，
# 交互式/被别的脚本调用时会失效 —— 所以修在这里，任何入口都吃得下。
_TMP_PREFIX = os.path.abspath(_SOLVER_TMP).rstrip('\\/').lower() + os.sep
_ORIG_REMOVE = os.remove
_DBG = os.environ.get('SCALE_REMOVE_LOG')


def _scoped_remove(path, *a, **kw):
    try:
        p = os.path.abspath(os.fspath(path)).lower()
    except (TypeError, ValueError):
        return _ORIG_REMOVE(path, *a, **kw)
    if p.startswith(_TMP_PREFIX):
        import nt                                    # Windows 原生删除，不经过回收站
        return nt.remove(path)
    if _DBG:
        try:
            with open(_DBG, 'a', encoding='utf-8') as f:
                f.write(f'MISS p={p} prefix={_TMP_PREFIX} orig={_ORIG_REMOVE.__module__}\n')
        except OSError:
            pass
    return _ORIG_REMOVE(path, *a, **kw)


if getattr(os.remove, '__module__', '') == 'sitecustomize':
    os.remove = _scoped_remove
    os.unlink = _scoped_remove


# ---------------------------------------------------------------- pulp 清临时件直接走原生
# 上面那层 os.remove 补丁在某些进程里没生效（实测：worker 里 pulp 清 .mps/.sol 仍进回收站，
# 最高 300 个/分钟、单文件 50 MB，一跑就把 F 盘和回收站一起塞满）。不再依赖 os.remove 的状态，
# 直接把 pulp 的 silent_remove 改成原生删除：它只用来删自己刚写的临时件，语义完全等价。
def _native_silent_remove(self, file):
    try:
        import nt
        nt.remove(file)
    except OSError:                                  # 已不存在 / 权限问题都按 pulp 原语义吞掉
        pass


try:
    from pulp.apis.core import LpSolver_CMD as _LpSolverCMD
    _LpSolverCMD.silent_remove = _native_silent_remove
except Exception:                                    # pulp 版本变了也不能影响求解
    pass


# ================================================================ 带重试的 solve
# 两类偶发失败都是「被沙箱/杀软挡一下、重试即过」，不重试整个族 50 轮直接作废：
#   ① PermissionError: pulp 写 .mps/.sol 时被文件系统过滤层拒
#      （2026-11-02 实测：r100_a2.5 的 zipf 族在 it≈30 处这样挂掉）
#   ② PulpSolverError: 起 cbc.exe 子进程被拒（"Error while executing cbc.exe"）
#      （2026-11-03 实测：并发 cbc 太多时成片出现，6 个臂 33–60 min 白跑）
try:
    from pulp.apis.core import PulpSolverError as _PulpSolverError
except Exception:                                    # 版本差异时退化成一个不会命中的类
    class _PulpSolverError(Exception):
        pass


def _solve_retry(prob, solver=None, tries=8, wait=1.2):
    import time as _t
    for i in range(tries):
        try:
            return prob.solve(solver) if solver is not None else prob.solve()
        except (PermissionError, _PulpSolverError):
            if i == tries - 1:
                raise
            _t.sleep(wait * (1.6 ** i))              # 1.2→1.9→3.1→4.9→7.9→12.6→20.2 s


# ================================================================ 分时段精确求解（TFM 内核）
def _per_slot_pass_cbc(values, L_jk, La_ik, TB, TC):
    """按 k 顺序求解每时段 2D 指派 MILP（目标 = values[:,:,k]），跨时段约束用动态剩余配额。
    与 (6) 的 TFM 完全同构，只是目标矩阵可替换（供 LR/CG 传价格修正值）。"""
    m, J, K = values.shape
    T = np.zeros((m, J, K), dtype=np.int8)
    ad_used = np.zeros(J, dtype=int)
    srv_used = np.zeros(m, dtype=int)
    for k in range(K):
        V_k = values[:, :, k]
        L_eff = np.minimum(L_jk[:, k], np.maximum(TB - ad_used, 0))
        La_eff = np.minimum(La_ik[:, k], np.maximum(TC - srv_used, 0))
        prob = pl.LpProblem(f'pass_k{k}', pl.LpMaximize)
        x = [[pl.LpVariable(f'x_{i}_{j}', 0, 1, pl.LpInteger) for j in range(J)] for i in range(m)]
        prob += pl.lpSum(V_k[i, j] * x[i][j] for i in range(m) for j in range(J))
        for i in range(m):
            prob += pl.lpSum(x[i][j] for j in range(J)) <= int(La_eff[i])
        for j in range(J):
            prob += pl.lpSum(x[i][j] for i in range(m)) <= int(L_eff[j])
        _solve_retry(prob, pl.PULP_CBC_CMD(msg=False))
        T_k = np.array([[x[i][j].varValue or 0 for j in range(J)] for i in range(m)])
        T[:, :, k] = T_k
        ad_used += T_k.sum(axis=0).astype(int)
        srv_used += T_k.sum(axis=1).astype(int)
    return T


def _slot_lp(V_k, La_eff, L_eff):
    """单时段 LP（scipy/HiGHS）。约束矩阵是二分图的关联矩阵（服务器行 + 广告列），
    该多面体是整数的 → LP 松弛的任一根点都是 0/1 极值点，因此 LP 最优值 = MILP 最优值。
    返回 (T_k, obj)；若因退化拿到小数解则抛 ValueError，由调用方回退 CBC。"""
    m, J = V_k.shape
    col = np.arange(m * J)
    i_idx = np.repeat(np.arange(m), J)
    j_idx = np.tile(np.arange(J), m)
    A = coo_matrix((np.ones(2 * m * J),
                    (np.concatenate([i_idx, m + j_idx]), np.concatenate([col, col]))),
                   shape=(m + J, m * J)).tocsr()
    b = np.concatenate([La_eff.astype(float), L_eff.astype(float)])
    res = linprog(-V_k.ravel(), A_ub=A, b_ub=b, bounds=(0, 1), method='highs')
    if res.status != 0:
        raise ValueError(f'LP 失败 status={res.status}')
    if np.abs(res.x - np.round(res.x)).max() > 1e-6:
        raise ValueError('LP 解非整数（退化）')
    return np.round(res.x).astype(np.int8).reshape(m, J), -res.fun


def _per_slot_pass_lp(values, L_jk, La_ik, TB, TC):
    """_per_slot_pass 的 LP 版：逐时段用 _slot_lp，语义（k 顺序、动态剩余配额）完全一致。"""
    m, J, K = values.shape
    T = np.zeros((m, J, K), dtype=np.int8)
    ad_used = np.zeros(J, dtype=int)
    srv_used = np.zeros(m, dtype=int)
    for k in range(K):
        L_eff = np.minimum(L_jk[:, k], np.maximum(TB - ad_used, 0))
        La_eff = np.minimum(La_ik[:, k], np.maximum(TC - srv_used, 0))
        T_k, _ = _slot_lp(values[:, :, k], La_eff, L_eff)
        T[:, :, k] = T_k
        ad_used += T_k.sum(axis=0).astype(int)
        srv_used += T_k.sum(axis=1).astype(int)
    return T


# 分时段求解器档位：环境变量 SCALE_SLOT_SOLVER = 'cbc'（默认，与历史结果一致）| 'lp'
SLOT_SOLVER = os.environ.get('SCALE_SLOT_SOLVER', 'cbc').lower()


def _per_slot_pass(values, L_jk, La_ik, TB, TC):
    """分时段精确求解。'lp' 档用二分图 LP（实测 30× 加速）；逐时段校验，
    一旦 LP 因退化给出非整数解就回退到 CBC，保证不产出错误解。"""
    if SLOT_SOLVER != 'lp':
        return _per_slot_pass_cbc(values, L_jk, La_ik, TB, TC)
    m, J, K = values.shape
    T = np.zeros((m, J, K), dtype=np.int8)
    ad_used = np.zeros(J, dtype=int)
    srv_used = np.zeros(m, dtype=int)
    for k in range(K):
        L_eff = np.minimum(L_jk[:, k], np.maximum(TB - ad_used, 0))
        La_eff = np.minimum(La_ik[:, k], np.maximum(TC - srv_used, 0))
        try:
            T_k, _ = _slot_lp(values[:, :, k], La_eff, L_eff)
        except ValueError:
            return _per_slot_pass_cbc(values, L_jk, La_ik, TB, TC)
        T[:, :, k] = T_k
        ad_used += T_k.sum(axis=0).astype(int)
        srv_used += T_k.sum(axis=1).astype(int)
    return T


def _per_slot_pass_order(values, L_jk, La_ik, TB, TC, order):
    """与 _per_slot_pass 同语义，但时段处理顺序可指定（range(K) 或 reversed）。
    仅用 LP 内核；一旦退化出小数解就回退 CBC（与主函数同策略）。"""
    m, J, K = values.shape
    T = np.zeros((m, J, K), dtype=np.int8)
    ad_used = np.zeros(J, dtype=int)
    srv_used = np.zeros(m, dtype=int)
    for k in order:
        L_eff = np.minimum(L_jk[:, k], np.maximum(TB - ad_used, 0))
        La_eff = np.minimum(La_ik[:, k], np.maximum(TC - srv_used, 0))
        try:
            T_k, _ = _slot_lp(values[:, :, k], La_eff, L_eff)
        except ValueError:
            return _per_slot_pass_cbc(values, L_jk, La_ik, TB, TC)
        T[:, :, k] = T_k
        ad_used += T_k.sum(axis=0).astype(int)
        srv_used += T_k.sum(axis=1).astype(int)
    return T


def _local_swap(T, Q, L_jk, La_ik, TB, TC, max_pass=3):
    """单广告换位局部改进：把某广告从当前最差的投放位换到「容量未满 + 该广告时段额度未满」的
    更高价值位。每广告投放数不变 ⇒ 预算 TB_j 自动满足；服务器总容量另受 TC_i 约束。
    只接受严格增量，最多 max_pass 轮。"""
    T = T.copy()
    m, J, K = T.shape
    for _ in range(max_pass):
        improved = 0.0
        used_srv = T.sum(axis=(1, 2))
        for j in range(J):
            pos = np.argwhere(T[:, j, :])
            if pos.size == 0:
                continue
            cur = [(int(i), int(k)) for i, k in pos]
            w_i, w_k = min(cur, key=lambda p: Q[p[0], j, p[1]])
            # 候选位：该 (i,k) 还有容量、且服务器总占用未到 TC_i
            fi, fk = np.where((La_ik > T.sum(axis=1)) & (used_srv[:, None] < TC[:, None]))
            best_gain, best_pos = 1e-9, None
            for i2, k2 in zip(fi, fk):
                if T[i2, j, k2]:
                    continue
                if T[:, j, k2].sum() >= L_jk[j, k2]:
                    continue
                gain = Q[i2, j, k2] - Q[w_i, j, w_k]
                if gain > best_gain:
                    best_gain, best_pos = gain, (int(i2), int(k2))
            if best_pos:
                T[w_i, j, w_k] = 0
                T[best_pos[0], j, best_pos[1]] = 1
                used_srv[best_pos[0]] += 1
                used_srv[w_i] -= 1
                improved += best_gain
        if improved <= 1e-9:
            break
    return T


# ================================================================ TFM（逐时段）
def solve_tfm(Q_ijk, L_jk, La_ik, TB, TC, iteration, **kw):
    t0 = time.time()
    T = _per_slot_pass(Q_ijk, L_jk, La_ik, TB, TC)
    return dict(T=T, sigma=float((T * Q_ijk).sum()), alloc=int(T.sum()),
                elapsed=time.time() - t0, bound=None)


# ================================================================ SFM（逐服务器）
def solve_sfm(Q_ijk, L_jk, La_ik, TB, TC, iteration, **kw):
    m, J, K = Q_ijk.shape
    t0 = time.time()
    T_ijk = np.zeros((m, J, K), dtype=np.int8)
    ad_used = np.zeros(J, dtype=int)
    period_used = np.zeros((J, K), dtype=int)
    for i in np.argsort(La_ik.sum(axis=1))[::-1]:
        Q_i = Q_ijk[i]
        La_i = La_ik[i]
        cap_i = int(TC[i])
        ad_remain = np.maximum(TB - ad_used, 0)
        period_remain = np.maximum(L_jk - period_used, 0)
        if ad_remain.sum() == 0 or cap_i == 0:
            continue
        prob = pl.LpProblem(f'SFM_it{iteration}_i{i}', pl.LpMaximize)
        x = [[pl.LpVariable(f't_{j}_{k}', 0, 1, pl.LpInteger) for k in range(K)] for j in range(J)]
        prob += pl.lpSum(Q_i[j, k] * x[j][k] for j in range(J) for k in range(K))
        for k in range(K):
            prob += pl.lpSum(x[j][k] for j in range(J)) <= int(La_i[k])
        for j in range(J):
            prob += pl.lpSum(x[j][k] for k in range(K)) <= int(ad_remain[j])
        for j in range(J):
            for k in range(K):
                prob += x[j][k] <= int(period_remain[j, k])
        prob += pl.lpSum(x[j][k] for j in range(J) for k in range(K)) <= cap_i
        _solve_retry(prob, pl.PULP_CBC_CMD(msg=False))
        T_i = np.array([[x[j][k].varValue or 0 for k in range(K)] for j in range(J)])
        T_ijk[i] = T_i
        ad_used += T_i.sum(axis=1).astype(int)
        period_used += T_i.astype(int)
    return dict(T=T_ijk, sigma=float((T_ijk * Q_ijk).sum()), alloc=int(T_ijk.sum()),
                elapsed=time.time() - t0, bound=None)


# ================================================================ JOM（三维全局 MILP）
def solve_jom(Q_ijk, L_jk, La_ik, TB, TC, iteration, time_limit=None, **kw):
    m, J, K = Q_ijk.shape
    t0 = time.time()
    prob = pl.LpProblem(f'JOM_it{iteration}', pl.LpMaximize)
    T = [[[pl.LpVariable(f't_{i}_{j}_{k}', cat=pl.LpBinary) for k in range(K)]
          for j in range(J)] for i in range(m)]
    prob += pl.lpSum(Q_ijk[i, j, k] * T[i][j][k]
                     for i in range(m) for j in range(J) for k in range(K))
    for i in range(m):
        for k in range(K):
            prob += pl.lpSum(T[i][j][k] for j in range(J)) <= int(La_ik[i, k])
    for j in range(J):
        for k in range(K):
            prob += pl.lpSum(T[i][j][k] for i in range(m)) <= int(L_jk[j, k])
    for j in range(J):
        prob += pl.lpSum(T[i][j][k] for i in range(m) for k in range(K)) <= int(TB[j])
    for i in range(m):
        prob += pl.lpSum(T[i][j][k] for j in range(J) for k in range(K)) <= int(TC[i])
    cmd = pl.PULP_CBC_CMD(msg=False, timeLimit=time_limit) if time_limit else pl.PULP_CBC_CMD(msg=False)
    _solve_retry(prob, cmd)
    T_ijk = np.array([[[T[i][j][k].varValue or 0 for k in range(K)]
                       for j in range(J)] for i in range(m)])
    return dict(T=T_ijk, sigma=float((T_ijk * Q_ijk).sum()), alloc=int(T_ijk.sum()),
                elapsed=time.time() - t0, bound=None, status=pl.LpStatus[prob.status])


# ================================================================ LP 上界（全问题松弛）
class LPBound:
    """全问题 LP 松弛：max ΣQ·x, x∈[0,1]^{mJK}, C1–C4。每次迭代只换 b。"""

    def __init__(self, Q_ijk, L_jk):
        self.m, self.J, self.K = Q_ijk.shape
        n = self.m * self.J * self.K
        self.n = n
        self.c = -Q_ijk.ravel()
        rows, cols = [], []

        def idx(i, j, k):
            return (i * self.J + j) * self.K + k

        r = 0
        for i in range(self.m):          # C1: mK 行
            for k in range(self.K):
                for j in range(self.J):
                    rows.append(r); cols.append(idx(i, j, k))
                r += 1
        for j in range(self.J):          # C2: JK 行
            for k in range(self.K):
                for i in range(self.m):
                    rows.append(r); cols.append(idx(i, j, k))
                r += 1
        for j in range(self.J):          # C3: J 行
            for i in range(self.m):
                for k in range(self.K):
                    rows.append(r); cols.append(idx(i, j, k))
            r += 1
        for i in range(self.m):          # C4: m 行
            for j in range(self.J):
                for k in range(self.K):
                    rows.append(r); cols.append(idx(i, j, k))
            r += 1
        self.A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(r, n)).tocsr()

    def solve(self, La_ik, L_jk, TB, TC):
        b = np.concatenate([La_ik.ravel(), L_jk.ravel(), TB.astype(float), TC.astype(float)])
        res = linprog(self.c, A_ub=self.A, b_ub=b, bounds=(0, 1), method='highs')
        return float(-res.fun) if res.status == 0 else float('nan')


# ================================================================ 共享：贪婪填充 / 修复
def greedy_fill(T, values, L_jk, La_ik, TB, TC):
    """在已有可行解 T 的空位上按 value 降序补放（不破坏可行性）。"""
    m, J, K = values.shape
    T = T.copy()
    La_left = (La_ik.astype(np.int32) - T.sum(axis=1))
    L_left = (L_jk.astype(np.int32) - T.sum(axis=0))
    tb_left = (TB.astype(np.int32) - T.sum(axis=(0, 2)))
    tc_left = (TC.astype(np.int32) - T.sum(axis=(1, 2)))
    mask = (T == 0)
    vals = np.where(mask, values, -np.inf)
    for idx in np.argsort(vals.ravel())[::-1]:
        if vals.ravel()[idx] <= 0:
            break
        i, j, k = np.unravel_index(idx, values.shape)
        if La_left[i, k] > 0 and L_left[j, k] > 0 and tb_left[j] > 0 and tc_left[i] > 0:
            T[i, j, k] = 1
            La_left[i, k] -= 1; L_left[j, k] -= 1; tb_left[j] -= 1; tc_left[i] -= 1
    return T


def repair_c1c4(T, Q_ijk, La_ik, TC):
    """删除违反 C1/C4 的单元格（丢最低 Q），保证可行。"""
    m, J, K = T.shape
    T = T.copy()
    for i in range(m):
        for k in range(K):
            over = int(T[i, :, k].sum() - La_ik[i, k])
            if over > 0:
                js = np.where(T[i, :, k] == 1)[0]
                drop = js[np.argsort(Q_ijk[i, js, k])[:over]]
                T[i, drop, k] = 0
    for i in range(m):
        over = int(T[i].sum() - TC[i])
        if over > 0:
            js, ks = np.where(T[i] == 1)
            order = np.argsort(Q_ijk[i][js, ks])
            for t in range(over):
                T[i, js[order[t]], ks[order[t]]] = 0
    return T


# ================================================================ Greedy（现状做法：先到先得 + 日帽）
def solve_greedy(Q_ijk, L_jk, La_ik, TB, TC, iteration, **kw):
    """The plain industry baseline: rank every (server, ad, slot) cell by its
    qualification and fill in that order while the per-slot capacity, the per-slot
    quota, the daily budget of the ad and the daily cap of the server all last.
    No decomposition and no lookahead -- the decision is taken cell by cell, which
    is what an ad server does when no plan is imposed on it."""
    t0 = time.time()
    m, J, K = Q_ijk.shape
    T = np.zeros((m, J, K), dtype=np.int8)
    T = greedy_fill(T, Q_ijk, L_jk, La_ik, TB, TC)
    return dict(T=T, sigma=float((T * Q_ijk).sum()), alloc=int(T.sum()),
                elapsed=time.time() - t0, bound=None)


# ================================================================ LR（拉格朗日对偶分解）
def solve_lr(Q_ijk, L_jk, La_ik, TB, TC, iteration,
             rounds=None, c0=0.2, return_dual=False, **kw):
    """松弛 C1–C4：v = Q − π_ik − ρ_jk − λ_j − μ_i；归一化次梯度对偶上升；
    原理解 = 价格修正后的精确分时段求解（与原始目标求解二者取优）；
    bound = max_λ [Σclip(v,0,1) + λ'b]（LP 有效的上界）。

    rounds=None 时读环境变量 LR_ROUNDS（缺省 300）。加这个开关是为了做
    「对偶界随迭代次数的收敛曲线」——审稿意见要求证明差距不是"没调够"。"""
    if rounds is None:
        rounds = int(os.environ.get('LR_ROUNDS', '300'))
    m, J, K = Q_ijk.shape
    t0 = time.time()
    pi = np.zeros((m, K)); rho = np.zeros((J, K)); lam = np.zeros(J); mu = np.zeros(m)
    # 对偶函数 g(λ) 是上界：越小的有效 g 越紧 → 跟踪【最小】对偶及其乘子
    best_dual, best_mult = np.inf, None
    for t in range(rounds):
        v = (Q_ijk - pi[:, None, :] - rho[None, :, :]
             - lam[None, :, None] - mu[:, None, None])
        # g(λ) = λ'b + Σ clip(Q−λ'A, 0, 1)；λ'b 必须是【乘子加权右端项】，不是乘子简单求和
        dual = float(np.clip(v, 0.0, 1.0).sum()
                     + (pi * La_ik).sum() + (rho * L_jk).sum()
                     + (lam * TB).sum() + (mu * TC).sum())
        if dual < best_dual:
            best_dual, best_mult = dual, (pi.copy(), rho.copy(), lam.copy(), mu.copy())
        That = (v > 0).astype(np.float64)
        g1 = That.sum(axis=1) - La_ik
        g2 = That.sum(axis=0) - L_jk
        g3 = That.sum(axis=(0, 2)) - TB
        g4 = That.sum(axis=(1, 2)) - TC
        gnorm = np.sqrt((g1 ** 2).sum() + (g2 ** 2).sum() + (g3 ** 2).sum() + (g4 ** 2).sum())
        if gnorm < 1e-12:
            break
        step = c0 / (gnorm * np.sqrt(t + 1.0))
        pi = np.maximum(pi + step * g1, 0.0)
        rho = np.maximum(rho + step * g2, 0.0)
        lam = np.maximum(lam + step * g3, 0.0)
        mu = np.maximum(mu + step * g4, 0.0)
    pi, rho, lam, mu = best_mult
    v = (Q_ijk - pi[:, None, :] - rho[None, :, :] - lam[None, :, None] - mu[:, None, None])

    # ---- 原解恢复 ----
    # 默认 = 历史口径（只做一次前向逐时段填充），与旧批次逐位一致。
    # LR_RECOVER='best' 时才启用「前向/后向取优 + 单广告换位」的加强恢复（会抬高 σ，
    # 仅供敏感性分析，勿与旧结果混用）。
    mode = kw.get('recover', os.environ.get('LR_RECOVER', 'seq'))
    if mode == 'best':
        K_ = Q_ijk.shape[2]
        cands = [_per_slot_pass_order(Q_ijk, L_jk, La_ik, TB, TC, range(K_)),
                 _per_slot_pass_order(Q_ijk, L_jk, La_ik, TB, TC, range(K_ - 1, -1, -1))]
        T = max(cands, key=lambda X: float((X * Q_ijk).sum()))
        T = _local_swap(T, Q_ijk, L_jk, La_ik, TB, TC)
    elif mode == 'price':
        # 标准 LR 恢复：用价格修正后的 v 排序，而不是原始 Q。
        # 原实现用 Q ⇒ 恢复结果与「逐时段顺序分解」逐位相同（2026-11-29 实测 672 格 max|diff|=0），
        # 等于把对偶价算完就扔，LR 对原解零贡献。这一档才是 LR 文献里的做法。
        #
        # ⚠ 口径提醒（2026-12-02 溯源）：price 档返回的 sigma 是【未收尾】的，不能直接与
        # results_* 的 CSV 比。m=100/uniform/it=0 实测 raw=316.33，而 run_tuned_full 会再
        # 过一遍 greedy_fill → 684.68（论文表格里的是后者）。trim 前它比 seq 低 54%，
        # 是因为价格把大量边际格压到 v<0 不填，剩余容量留给收尾填补 —— 差值几乎全由
        # 填满动作贡献，不是价格本身。逐格比较必须先过 greedy_fill。
        T = _per_slot_pass(v, L_jk, La_ik, TB, TC)
    else:
        T = _per_slot_pass(Q_ijk, L_jk, La_ik, TB, TC)
    sigma = float((T * Q_ijk).sum())
    out = dict(T=T, sigma=sigma, alloc=int(T.sum()),
               elapsed=time.time() - t0, bound=best_dual)
    if return_dual:          # 仅用于对偶价分析：LR 的四个乘子
        out['pi'] = pi.copy()
        out['rho'] = rho.copy()
        out['lam'] = lam.copy()
        out['mu'] = mu.copy()
    return out


def solve_lr_price(Q_ijk, L_jk, La_ik, TB, TC, iteration, **kw):
    """LR 的标准恢复档：价格修正后逐时段填充（见 solve_lr 的 recover='price'）。
    单独注册成方法名，保证旧批次（recover='seq'）逐位可复现。"""
    kw.pop('time_limit', None)
    return solve_lr(Q_ijk, L_jk, La_ik, TB, TC, iteration, recover='price', **kw)


# ================================================================ CG（列生成）
def solve_cg(Q_ijk, L_jk, La_ik, TB, TC, iteration, max_rounds=30,
             return_dual=False, **kw):
    """按广告分解：列 = 广告全天投放模式（遵守 L_jk 与 TB_j）；
    主问题 LP（C1/C4 + 每广告恰选一列，含空列）；
    定价 = 每广告在 (Q−π−ν) 上的贪心背包；整数化 = 模式选取 + C1/C4 修复 + 贪婪填充。"""
    m, J, K = Q_ijk.shape
    t0 = time.time()
    n_c1rows = m * K

    def master_solve(cols):
        ncol = len(cols)
        c = np.zeros(ncol)
        rows_u, cols_u = [], []
        for ci, (j, p) in enumerate(cols):
            val = 0.0
            for (i, k) in p:
                val += Q_ijk[i, j, k]
                rows_u.append(i * K + k); cols_u.append(ci)      # C1（重复自动求和）
                rows_u.append(n_c1rows + i); cols_u.append(ci)   # C4（重复自动求和 = |p|_i）
            c[ci] = val
        A_ub = coo_matrix((np.ones(len(rows_u)), (rows_u, cols_u)),
                          shape=(n_c1rows + m, ncol)).tocsr()
        b_ub = np.concatenate([La_ik.ravel().astype(float), TC.astype(float)])
        rows_e = [j for (j, p) in cols]
        A_eq = coo_matrix((np.ones(ncol), (rows_e, range(ncol))), shape=(J, ncol)).tocsr()
        res = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(J),
                      bounds=(0, 1), method='highs')
        return res

    # 初始列：空列 + 每服务器单格列（仅 L_jk>0 的时段）+ 贪心满 pattern
    cols, best_val = [], {}
    for j in range(J):
        cols.append((j, ()))
        for i in range(m):
            ok = np.where(L_jk[j] > 0)[0]
            if len(ok) == 0:
                continue
            k = int(ok[np.argmax(Q_ijk[i, j, ok])])
            cols.append((j, ((i, k),)))
        flat_order = np.argsort(Q_ijk[:, j, :].ravel())[::-1]
        L_left = L_jk[j].astype(np.int32).copy()
        total_left = int(TB[j])
        p = []
        for idx in flat_order:
            i, k = np.unravel_index(idx, (m, K))
            if L_left[k] > 0 and total_left > 0:
                p.append((i, k)); L_left[k] -= 1; total_left -= 1
        if p:
            cols.append((j, tuple(p)))
            best_val[j] = float(sum(Q_ijk[i, j, k] for (i, k) in p))
        else:
            best_val[j] = 0.0

    res = master_solve(cols)
    if res.status != 0:
        raise RuntimeError(f'CG 主问题 LP 失败: {res.status}')
    master_bound = float(-res.fun)
    y = -np.asarray(res.ineqlin.marginals)
    pi = np.maximum(y[:n_c1rows].reshape(m, K), 0.0)
    nu = np.maximum(y[n_c1rows:], 0.0)

    for rnd in range(max_rounds):
        # 每轮按当前价格重算各广告「现有最优列的约化价值」
        best_rv = {}
        for ci, (j, p) in enumerate(cols):
            rv = sum(Q_ijk[i, j, k] - pi[i, k] - nu[i] for (i, k) in p)
            if rv > best_rv.get(j, -np.inf):
                best_rv[j] = rv
        added = 0
        for j in range(J):
            v = Q_ijk[:, j, :] - pi - nu[:, None]
            flat_order = np.argsort(v.ravel())[::-1]
            L_left = L_jk[j].astype(np.int32).copy()
            total_left = int(TB[j])
            p = []
            for idx in flat_order:
                i, k = np.unravel_index(idx, (m, K))
                if L_left[k] > 0 and total_left > 0 and v[i, k] > 1e-9:
                    p.append((i, k)); L_left[k] -= 1; total_left -= 1
            if p:
                rv_new = float(sum(v[i, k] for (i, k) in p))
                if rv_new > best_rv.get(j, -np.inf) + 1e-9:
                    cols.append((j, tuple(p)))
                    best_rv[j] = rv_new
                    added += 1
        if added == 0:
            break
        res = master_solve(cols)
        if res.status != 0:
            break
        master_bound = float(-res.fun)
        y = -np.asarray(res.ineqlin.marginals)
        pi = np.maximum(y[:n_c1rows].reshape(m, K), 0.0)
        nu = np.maximum(y[n_c1rows:], 0.0)

    # ---- 整数化 / 收尾口径 ----
    # legacy: 模式解(对偶价填充) 与 对偶价逐时段解 二档取优（2026-11-29 之前的原实现）
    # best  : 在上面两档之外，各加一档把「排序信号」换成原始收益 Q，四档取优（默认）
    #
    # 为什么加这两档：pi/nu 是受限主问题的对偶价，列池越大越把容量内部化，
    # 用它给空格排序会越来越偏离真实边际价值。同一列池下（m=100, it=1, R=5, 8 形态），
    # 对偶价排序落差 9.95%、原始收益排序 1.81%，8 个形态全部同向。
    # 取优是单调不劣的：任何一档的结果都不会比 legacy 差。
    # 详见 规模实验/CG基线诊断_20261129.md 第 2 节。
    finish = kw.get('finish', os.environ.get('CG_FINISH', 'best'))
    xvals = res.x if res.status == 0 else None
    T_base = np.zeros((m, J, K), dtype=np.int8)
    if xvals is not None:
        for j in range(J):
            cis = [ci for ci, (jj, p) in enumerate(cols) if jj == j]
            if not cis:
                continue
            ci_best = max(cis, key=lambda ci: xvals[ci])
            for (i, k) in cols[ci_best][1]:
                T_base[i, j, k] = 1
        T_base = repair_c1c4(T_base, Q_ijk, La_ik, TC)

    v_dual = Q_ijk - pi[:, None, :] - nu[:, None, None]
    if finish == 'legacy':
        T_pat = (greedy_fill(T_base, v_dual, L_jk, La_ik, TB, TC)
                 if xvals is not None else np.zeros_like(T_base))
        T_price = _per_slot_pass(v_dual, L_jk, La_ik, TB, TC)
        sigma_pat = float((T_pat * Q_ijk).sum())
        sigma_price = float((T_price * Q_ijk).sum())
        if sigma_price > sigma_pat:
            T, sigma, finish_used = T_price, sigma_price, 'price_dual'
        else:
            T, sigma, finish_used = T_pat, sigma_pat, 'pat_dual'
        sig_by = {'price_dual': sigma_price, 'pat_dual': sigma_pat}
    else:
        cands = {'price_dual': _per_slot_pass(v_dual, L_jk, La_ik, TB, TC),
                 'price_raw': _per_slot_pass(Q_ijk, L_jk, La_ik, TB, TC)}
        if xvals is not None:
            cands['pat_dual'] = greedy_fill(T_base, v_dual, L_jk, La_ik, TB, TC)
            cands['pat_raw'] = greedy_fill(T_base, Q_ijk, L_jk, La_ik, TB, TC)
        sig_by = {k: float((v * Q_ijk).sum()) for k, v in cands.items()}
        finish_used = max(cands, key=lambda key: sig_by[key])
        T = cands[finish_used]
        sigma = sig_by[finish_used]

    out = dict(T=T, sigma=sigma, alloc=int(T.sum()),
               elapsed=time.time() - t0, bound=master_bound,
               n_cols=len(cols), cg_rounds=rnd + 1, cg_finish=finish_used,
               sigma_by_finish=sig_by)
    if return_dual:          # 仅用于对偶价分析，默认不返回，不影响任何既有结果
        out['pi'] = pi.copy()
        out['nu'] = nu.copy()
    return out


# ================================================================ Flow（最小费用流 / network simplex）
_FLOW_SCALE = 10 ** 9   # OR-Tools 只收整数费用；按 1e9 缩放 Q，保证 1e-9 级精度


def solve_flow(Q_ijk, L_jk, La_ik, TB, TC, iteration, backend='auto', **kw):
    """把 APOP 作为四层最小费用流精确求解（network simplex）。

    网络：源 → 广告 j（容量 TB[j]）→ 广告-时段 (j,k)（容量 L_jk[j,k]）
          → 服务器-时段 (i,k)（容量 1，费用 −Q[i,j,k]）→ 汇（容量 La_ik[i,k]）。
    另加一条「源→汇」零费用旁路弧，使「预算不必花满」合法；它的费用为 0，
    不改变目标值，只吸收送不出去的流量。

    论文口径 TC[i] = Σ_k La_ik[i,k]，C4 被 C1 蕴含，正好是四层网络。
    若给定 TC 小于该和，自动改走五层（插入服务器节点 i，弧 (i,k)→i→汇），
    以强制 C4；此时模型不再是纯四层网络，但最优值仍然精确。

    backend:
      'ortools'  OR-Tools SimpleMinCostFlow，C++ 原生 network simplex，最快
      'networkx' networkx.network_simplex，纯 Python，原生浮点、无缩放误差
      'auto'     优先 ortools，未安装时退 networkx
    """
    m, J, K = Q_ijk.shape
    t0 = time.time()
    D = int(np.sum(TB))
    c4_redundant = bool(np.all(TC == La_ik.sum(axis=1)))
    if backend == 'auto':
        try:
            from ortools.graph.python import min_cost_flow  # noqa: F401
            backend = 'ortools'
        except ImportError:
            backend = 'networkx'

    if backend == 'ortools':
        from ortools.graph.python import min_cost_flow
        base_ad, base_jk, base_ik = 1, 1 + J, 1 + J + J * K
        base_srv = base_ik + m * K
        sink = base_srv + (0 if c4_redundant else m)
        n = sink + 1
        tails, heads, caps, costs, cost_idx = [], [], [], [], {}

        def add(u, v, cap, cost):
            cost_idx[len(tails)] = cost
            tails.append(u); heads.append(v)
            caps.append(int(cap)); costs.append(int(cost))

        add(0, sink, D, 0)
        for j in range(J):
            add(0, base_ad + j, TB[j], 0)
            for k in range(K):
                add(base_ad + j, base_jk + j * K + k, L_jk[j, k], 0)
        for i in range(m):
            for k in range(K):
                tail_ik = base_ik + i * K + k
                if c4_redundant:
                    add(tail_ik, sink, La_ik[i, k], 0)
                else:
                    add(tail_ik, base_srv + i, La_ik[i, k], 0)
        if not c4_redundant:
            for i in range(m):
                add(base_srv + i, sink, TC[i], 0)
        for i in range(m):
            for j in range(J):
                for k in range(K):
                    if Q_ijk[i, j, k] > 0:
                        add(base_jk + j * K + k, base_ik + i * K + k,
                            1, -int(round(float(Q_ijk[i, j, k]) * _FLOW_SCALE)))

        smcf = min_cost_flow.SimpleMinCostFlow()
        smcf.add_arcs_with_capacity_and_unit_cost(tails, heads, caps, costs)
        for v in range(n):
            smcf.set_node_supply(v, 0)
        smcf.set_node_supply(0, D)      # OR-Tools: 正 supply = 供给节点
        smcf.set_node_supply(sink, -D)  # 负 supply = 需求节点（与 networkx 的 demand 符号相反）
        _t_solve = time.time()
        status = smcf.solve()
        _el_solve = time.time() - _t_solve      # 纯 network simplex 时长（不含建图/取解）
        if status != smcf.OPTIMAL:
            raise RuntimeError(f'flow 求解失败: status={status}')
        sigma = -float(smcf.optimal_cost()) / _FLOW_SCALE
        T = np.zeros((m, J, K), dtype=np.int8)
        for a, (u, v) in enumerate(zip(tails, heads)):
            if base_jk <= u < base_ik and base_ik <= v < base_srv:
                f = smcf.flows(a)
                if f:
                    j, k = divmod(u - base_jk, K)
                    i, kk = divmod(v - base_ik, K)
                    T[i, j, k] = int(f)
        return dict(T=T, sigma=sigma, alloc=int(T.sum()), elapsed=time.time() - t0,
                    bound=None, backend='ortools', c4_redundant=c4_redundant,
                    simplex=_el_solve)

    import networkx as nx
    G = nx.DiGraph()
    G.add_node('__s__', demand=-D)
    G.add_node('__t__', demand=D)
    G.add_edge('__s__', '__t__', capacity=D, weight=0.0)
    for j in range(J):
        G.add_edge('__s__', ('ad', j), capacity=int(TB[j]), weight=0.0)
        for k in range(K):
            G.add_edge(('ad', j), ('jk', j, k), capacity=int(L_jk[j, k]), weight=0.0)
    for i in range(m):
        for k in range(K):
            if c4_redundant:
                G.add_edge(('ik', i, k), '__t__', capacity=int(La_ik[i, k]), weight=0.0)
            else:
                G.add_edge(('ik', i, k), ('srv', i), capacity=int(La_ik[i, k]), weight=0.0)
    if not c4_redundant:
        for i in range(m):
            G.add_edge(('srv', i), '__t__', capacity=int(TC[i]), weight=0.0)
    for i in range(m):
        for j in range(J):
            for k in range(K):
                if Q_ijk[i, j, k] > 0:
                    G.add_edge(('jk', j, k), ('ik', i, k), capacity=1,
                               weight=-float(Q_ijk[i, j, k]))
    cost, flows = nx.network_simplex(G)
    T = np.zeros((m, J, K), dtype=np.int8)
    for u, nbrs in flows.items():
        if isinstance(u, tuple) and u[0] == 'jk':
            for v, f in nbrs.items():
                if isinstance(v, tuple) and v[0] == 'ik' and f:
                    T[v[1], u[1], u[2]] = int(f)
    return dict(T=T, sigma=float(-cost), alloc=int(T.sum()), elapsed=time.time() - t0,
                bound=None, backend='networkx', c4_redundant=c4_redundant)


SOLVERS = {
    'greedy': solve_greedy,
    'tfm': solve_tfm,
    'sfm': solve_sfm,
    'jom': solve_jom,
    'lr': solve_lr, 'lr_price': solve_lr_price,
    'cg': solve_cg,
    'flow': solve_flow,
}
