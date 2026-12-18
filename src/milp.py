"""Exact method: MILP model (1)-(11) solved by HiGHS branch-and-cut (highspy)."""
import time
import numpy as np
import highspy
from core import candidate_mask, objective

INF = highspy.kHighsInf
I_T_MAX = 1e4


def build(I, valid_ineq=True, use_es=True):
    S, P, T, K = I.S, I.P, I.T, I.K
    A = candidate_mask(I, use_es=use_es)
    xidx = -np.ones((S, P, T), dtype=int)
    cost, integ = [], []
    n = 0
    for s in range(S):
        for p in range(P):
            for t in range(T):
                if A[s, p, t]:
                    xidx[s, p, t] = n; n += 1; cost.append(I.g[s, p]); integ.append(1)
    used_pt = A.any(axis=0)
    yidx = -np.ones((P, T), dtype=int)
    for p in range(P):
        for t in range(T):
            if used_pt[p, t]:
                yidx[p, t] = n; n += 1; cost.append(0.0); integ.append(1)
    zidx = np.zeros((S, K), dtype=int)
    for s in range(S):
        for k in range(K):
            zidx[s, k] = n; n += 1; cost.append(I.lam * I.w[k]); integ.append(1)
    rows = []   # (idx list, val list, lb, ub)
    # (2) each problem at most once
    for s in range(S):
        for p in range(P):
            ids = [xidx[s, p, t] for t in range(T) if xidx[s, p, t] >= 0]
            if len(ids) > 1: rows.append((ids, [1.0] * len(ids), -INF, 1.0))
    # (3) student weekly budget
    for s in range(S):
        for t in range(T):
            ids = [xidx[s, p, t] for p in range(P) if xidx[s, p, t] >= 0]
            if ids and sum(I.tau[s, p] for p in range(P) if xidx[s, p, t] >= 0) > I.B[s, t]:
                rows.append((ids, [I.tau[s, p] for p in range(P) if xidx[s, p, t] >= 0], -INF, I.B[s, t]))
    # (4) prerequisites   x[s,v,t] - sum_{t'<t} x[s,u,t'] <= h[s,u]
    n_dag = 0
    for s in range(S):
        for (u, v) in I.E:
            if I.h[s, u] == 1: continue
            for t in range(T):
                if xidx[s, v, t] < 0: continue
                ids = [xidx[s, v, t]] + [xidx[s, u, tt] for tt in range(t) if xidx[s, u, tt] >= 0]
                vals = [1.0] + [-1.0] * (len(ids) - 1)
                rows.append((ids, vals, -INF, 0.0)); n_dag += 1
    # (5') dynamic ZPD with auxiliary cumulative counters c[s,k,t] = #new problems of topic k solved before week t
    #      c[s,k,0] = 0 ;  c[s,k,t+1] = c[s,k,t] + sum_{p in P_k} x[s,p,t] ;  d_p x[s,p,t] - eta c[s,k,t] <= ell + Delta
    cidx = -np.ones((S, K, T), dtype=int)
    if I.zpd == "dynamic":
        need = np.zeros((S, K), dtype=bool)
        for s in range(S):
            for p in range(P):
                if (xidx[s, p] >= 0).any() and I.d[p] > I.ell[s, I.topic[p]] + I.Delta: need[s, I.topic[p]] = True
        for s in range(S):
            for k in range(K):
                if not need[s, k]: continue
                for t in range(1, T):
                    cidx[s, k, t] = n; n += 1; cost.append(0.0); integ.append(0)
                for t in range(1, T):
                    ids = [cidx[s, k, t]]; vals = [1.0]
                    if t - 1 >= 1: ids.append(cidx[s, k, t - 1]); vals.append(-1.0)
                    for p in I.Pk[k]:
                        if xidx[s, p, t - 1] >= 0: ids.append(xidx[s, p, t - 1]); vals.append(-1.0)
                    rows.append((ids, vals, 0.0, 0.0))
                for p in I.Pk[k]:
                    if I.d[p] <= I.ell[s, k] + I.Delta: continue
                    for t in range(T):
                        if xidx[s, p, t] < 0: continue
                        ids = [xidx[s, p, t]]; vals = [I.d[p]]
                        if t >= 1: ids.append(cidx[s, k, t]); vals.append(-I.eta)
                        rows.append((ids, vals, -INF, I.ell[s, k] + I.Delta))
    # (6) linking x <= y
    for s in range(S):
        for p in range(P):
            for t in range(T):
                if xidx[s, p, t] >= 0:
                    rows.append(([xidx[s, p, t], yidx[p, t]], [1.0, -1.0], -INF, 0.0))
    # (7) teacher capacity
    for t in range(T):
        ids = [yidx[p, t] for p in range(P) if yidx[p, t] >= 0]
        if ids: rows.append((ids, [I.r[p] for p in range(P) if yidx[p, t] >= 0], -INF, I.R[t]))
    # (8) coverage   q_k z - sum x <= 0
    for s in range(S):
        for k in range(K):
            ids = [zidx[s, k]]; vals = [I.q[k]]
            for p in I.Pk[k]:
                for t in range(T):
                    if xidx[s, p, t] >= 0: ids.append(xidx[s, p, t]); vals.append(-1.0)
            rows.append((ids, vals, -INF, 0.0))
    # (10) valid inequality: y[p,t] <= sum_s x[s,p,t]
    if valid_ineq:
        for p in range(P):
            for t in range(T):
                if yidx[p, t] < 0: continue
                ids = [yidx[p, t]] + [xidx[s, p, t] for s in range(S) if xidx[s, p, t] >= 0]
                rows.append((ids, [1.0] + [-1.0] * (len(ids) - 1), -INF, 0.0))
    info = dict(n_var=n, n_x=int((xidx >= 0).sum()), n_x_full=S * P * T, n_rows=len(rows), n_dag=n_dag,
                n_full=S * P * T + P * T + S * K)
    info['n_int'] = int(sum(integ)); info['nnz'] = int(sum(len(r[0]) for r in rows))
    return dict(n=n, cost=np.array(cost), integ=integ, rows=rows, xidx=xidx, yidx=yidx, zidx=zidx, info=info)


def _highs(M, relax=False, time_limit=60, verbose=False, seed=0):
    h = highspy.Highs()
    h.setOptionValue("output_flag", verbose)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("random_seed", seed)
    h.setOptionValue("threads", 1)
    n = M["n"]
    lp = highspy.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = len(M["rows"])
    lp.col_cost_ = M["cost"].tolist()
    lp.col_lower_ = [0.0] * n
    lp.col_upper_ = [1.0 if M['integ'][j] else float(I_T_MAX) for j in range(n)]
    lp.sense_ = highspy.ObjSense.kMaximize
    lp.row_lower_ = [r[2] for r in M["rows"]]
    lp.row_upper_ = [r[3] for r in M["rows"]]
    # build CSC by columns
    cols = [[] for _ in range(n)]
    for i, (ids, vals, _, _) in enumerate(M["rows"]):
        for j, v in zip(ids, vals): cols[j].append((i, v))
    start, index, value = [0], [], []
    for j in range(n):
        for i, v in sorted(cols[j]): index.append(i); value.append(v)
        start.append(len(index))
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = start; lp.a_matrix_.index_ = index; lp.a_matrix_.value_ = value
    if not relax:
        lp.integrality_ = [highspy.HighsVarType.kInteger if M['integ'][j] else highspy.HighsVarType.kContinuous for j in range(n)]
    h.passModel(lp)
    return h


def solve_lp_relaxation(I, M=None, valid_ineq=True):
    M = M or build(I, valid_ineq)
    h = _highs(M, relax=True, time_limit=600)
    t0 = time.time(); h.run(); el = time.time() - t0
    col = np.array(h.getSolution().col_value)
    ylp = np.zeros((I.P, I.T))
    for p in range(I.P):
        for t in range(I.T):
            if M["yidx"][p, t] >= 0: ylp[p, t] = col[M["yidx"][p, t]]
    return dict(UB=h.getInfo().objective_function_value, time=el, ylp=ylp)


def decode_solution(I, M, col):
    X = np.zeros((I.S, I.P, I.T), dtype=int); Y = np.zeros((I.P, I.T), dtype=int)
    xi = M["xidx"]
    for s in range(I.S):
        for p in range(I.P):
            for t in range(I.T):
                if xi[s, p, t] >= 0 and col[xi[s, p, t]] > 0.5: X[s, p, t] = 1
    Y = (X.sum(axis=0) > 0).astype(int)
    return X, Y


def solve_milp(I, time_limit=60, valid_ineq=True, use_es=True, warm=None, verbose=False, M=None):
    M = M or build(I, valid_ineq, use_es)
    h = _highs(M, relax=False, time_limit=time_limit, verbose=verbose)
    if warm is not None:
        Xw, Yw = warm
        sol = np.zeros(M["n"])
        for s in range(I.S):
            for p in range(I.P):
                for t in range(I.T):
                    if Xw[s, p, t] and M["xidx"][s, p, t] >= 0: sol[M["xidx"][s, p, t]] = 1
        for p in range(I.P):
            for t in range(I.T):
                if M["yidx"][p, t] >= 0 and Xw[:, p, t].any(): sol[M["yidx"][p, t]] = 1
        _, _, _, z = objective(I, Xw)
        for s in range(I.S):
            for k in range(I.K): sol[M["zidx"][s, k]] = z[s, k]
        hs = highspy.HighsSolution(); hs.col_value = sol.tolist(); hs.value_valid = True
        h.setSolution(hs)
    t0 = time.time(); h.run(); el = time.time() - t0
    info = h.getInfo()
    st = h.getModelStatus()
    res = dict(status=h.modelStatusToString(st), time=el, Z=None, bound=info.mip_dual_bound,
               gap=info.mip_gap, nodes=info.mip_node_count, info=M["info"])
    if info.primal_solution_status >= 1:
        col = np.array(h.getSolution().col_value)
        X, Y = decode_solution(I, M, col)
        res.update(Z=objective(I, X)[0], X=X, Y=Y)
    return res
