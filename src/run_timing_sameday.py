# -*- coding: utf-8 -*-
"""Same-day, single-thread timing of the five JOA rows of Table VI (+ CP-SAT once).
Instance: Uniform m=100, t=25 (it=24), seed 2222, min-cap paper protocol.
3 reps each: MILP-CBC, MILP-HiGHS, LP-CBC, LP-HiGHS, Flow. CP-SAT: one run, 40 s cap.
"""
import os, sys, time, json, statistics
os.environ.update(dict(LA_EXACT_SUM='1', LA_PEAK_MIX='0', AD_BUDGET_SCALE='1.25',
                       LJK_EXPAND='1.5', BIG_START='800', BIG_STEP='20', RANDOM_SEED='2222'))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pulp as pl
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from morph import at_knob
from scale_common import build_dataset, generate_La_ik_iterative, RANDOM_SEED
from scale_solvers import solve_flow, LPBound

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
import psutil
try:
    psutil.Process().cpu_affinity(list(range(12)))
except Exception:
    pass
print('affinity', psutil.Process().cpu_affinity(), flush=True)
IT = 24
m = 100
w, _ = at_knob(m=m, family='uniform')
ds = build_dataset(m, 'custom', 0.0, custom_w=w, verbose=False)
Q, L, TB = ds['Q_ijk'], ds['L_jk'], ds['TotalBudget_j']
J, K = Q.shape[1], Q.shape[2]
La, _ = generate_La_ik_iterative(IT, ds['play_ratios'], ds['role_num'], 8, RANDOM_SEED,
                                 min_per_slot=0, allnum_mode='big')
TC = La.sum(1).astype(int)

def build_pulp(cat):
    t0 = time.perf_counter()
    prob = pl.LpProblem('bench', pl.LpMaximize)
    T = [[[pl.LpVariable('t_%d_%d_%d' % (i, j, k), lowBound=0, upBound=1, cat=cat) for k in range(K)]
          for j in range(J)] for i in range(m)]
    prob += pl.lpSum(Q[i, j, k] * T[i][j][k] for i in range(m) for j in range(J) for k in range(K))
    for i in range(m):
        for k in range(K):
            prob += pl.lpSum(T[i][j][k] for j in range(J)) <= int(La[i, k])
    for j in range(J):
        for k in range(K):
            prob += pl.lpSum(T[i][j][k] for i in range(m)) <= int(L[j, k])
    for j in range(J):
        prob += pl.lpSum(T[i][j][k] for i in range(m) for k in range(K)) <= int(TB[j])
    for i in range(m):
        prob += pl.lpSum(T[i][j][k] for j in range(J) for k in range(K)) <= int(La[i].sum())
    return prob, time.perf_counter() - t0

def build_scipy():
    t0 = time.perf_counter()
    n = m * J * K
    idx = np.arange(n).reshape(m, J, K)
    rows, cols, vals = [], [], []
    r = 0
    for i in range(m):
        for k in range(K):
            rows.append(np.full(J, r)); cols.append(idx[i, :, k]); vals.append(np.ones(J)); r += 1
    for j in range(J):
        for k in range(K):
            rows.append(np.full(m, r)); cols.append(idx[:, j, k]); vals.append(np.ones(m)); r += 1
    for j in range(J):
        rows.append(np.full(m * K, r)); cols.append(idx[:, j, :].ravel()); vals.append(np.ones(m * K)); r += 1
    for i in range(m):
        rows.append(np.full(J * K, r)); cols.append(idx[i].ravel()); vals.append(np.ones(J * K)); r += 1
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, n)).tocsr()
    ub = np.concatenate([La.astype(float).ravel(), L.astype(float).ravel(), TB.astype(float), TC.astype(float)])
    return A, ub, time.perf_counter() - t0

rows = []
def log(method, rep, b, s, obj, status):
    rows.append(dict(method=method, rep=rep, build_s=b, solve_s=s, total_s=b + s, obj=obj, status=status))
    print('%-12s rep%d build %.2f solve %.2f total %.2f obj %.4f %s' % (method, rep, b, s, b + s, obj, status), flush=True)

# warm-up flow
solve_flow(Q, L, La, TB, TC, IT)

for rep in range(1, REPS + 1):
    # MILP CBC
    prob, b = build_pulp(pl.LpBinary)
    t0 = time.perf_counter(); st = prob.solve(pl.PULP_CBC_CMD(msg=False, threads=1)); s = time.perf_counter() - t0
    log('milp_cbc', rep, b, s, pl.value(prob.objective), pl.LpStatus[st])
    # MILP HiGHS (scipy)
    A, ub, b = build_scipy()
    t0 = time.perf_counter()
    r = milp(c=-Q.astype(float).reshape(-1), integrality=np.ones(m * J * K), bounds=Bounds(0, 1),
             constraints=LinearConstraint(A, -np.inf, ub),
             options={'time_limit': 180, 'mip_rel_gap': 0.0, 'presolve': True})
    s = time.perf_counter() - t0
    log('milp_highs', rep, b, s, -r.fun if r.x is not None else float('nan'), str(r.message)[:40])
    # LP CBC
    prob, b = build_pulp(pl.LpContinuous)
    t0 = time.perf_counter(); st = prob.solve(pl.PULP_CBC_CMD(msg=False, threads=1)); s = time.perf_counter() - t0
    log('lp_cbc', rep, b, s, pl.value(prob.objective), pl.LpStatus[st])
    # LP HiGHS (LPBound path, as in paper)
    t0 = time.perf_counter(); lb = LPBound(Q, L); b = time.perf_counter() - t0
    t0 = time.perf_counter(); v = lb.solve(La, L, TB, TC); s = time.perf_counter() - t0
    log('lp_highs', rep, b, s, v, 'ok')
    # Flow
    r = solve_flow(Q, L, La, TB, TC, IT)
    tot = r['elapsed']; simp = r['simplex']; b = tot - simp
    log('flow', rep, b, simp, r['sigma'], 'ok')

# CP-SAT once, 40 s cap, 1 worker
from ortools.sat.python import cp_model
import collections
t0 = time.perf_counter()
mdl = cp_model.CpModel()
n = m * J * K
X = [mdl.NewBoolVar('x%d' % v) for v in range(n)]
mdl.Maximize(sum(int(round(float(Q.reshape(-1)[v]) * 1e9)) * X[v] for v in range(n)))
idx = np.arange(n).reshape(m, J, K)
for i in range(m):
    for k in range(K):
        mdl.Add(sum(X[v] for v in idx[i, :, k]) <= int(La[i, k]))
for j in range(J):
    for k in range(K):
        mdl.Add(sum(X[v] for v in idx[:, j, k]) <= int(L[j, k]))
for j in range(J):
    mdl.Add(sum(X[v] for v in idx[:, j, :].ravel()) <= int(TB[j]))
for i in range(m):
    mdl.Add(sum(X[v] for v in idx[i].ravel()) <= int(TC[i]))
bc = time.perf_counter() - t0
solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 40.0
solver.parameters.num_search_workers = 1
t0 = time.perf_counter(); st = solver.Solve(mdl); sc = time.perf_counter() - t0
cpsat = dict(status=solver.StatusName(st), build=bc, solve=sc,
             obj=(solver.ObjectiveValue() / 1e9 if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None),
             bound=solver.BestObjectiveBound() / 1e9)
print('cpsat', cpsat, flush=True)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'timing_sameday_20261228.json')
json.dump(dict(rows=rows, cpsat=cpsat), open(out, 'w', encoding='utf-8'), indent=1)
print('\n== median total_s ==')
for meth in ['milp_cbc', 'milp_highs', 'lp_cbc', 'lp_highs', 'flow']:
    v = [x['total_s'] for x in rows if x['method'] == meth]
    print('%-11s %s -> median %.3f' % (meth, ['%.2f' % x for x in v], statistics.median(v)))
print('saved', out)
