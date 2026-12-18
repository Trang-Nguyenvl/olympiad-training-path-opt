"""Shared helpers: preprocessing (variable fixing), objective evaluation and independent verification."""
import numpy as np


def threshold_static(I, s, p, t):
    return I.ell[s, I.topic[p]] + I.Delta + I.delta * t          # t is 0-based week index


def need_count(I, s, p):
    """Dynamic ZPD: minimum number of same-topic problems that must be solved before p becomes admissible."""
    gap = I.d[p] - (I.ell[s, I.topic[p]] + I.Delta)
    if gap <= 0: return 0
    return int(np.ceil(gap / I.eta - 1e-9))


def earliest_start(I):
    """ES[s,p] (0-based week): longest chain of NOT-mastered ancestors of p, plus ZPD requirements.
    A problem cannot be assigned before week ES[s,p]."""
    S, P = I.S, I.P
    order = topo_order(I)
    ES = np.zeros((S, P), dtype=int)
    for s in range(S):
        for v in order:
            e = 0
            for u in I.pred[v]:
                if I.h[s, u] == 0:
                    e = max(e, ES[s, u] + 1)
            if I.zpd == "dynamic" and need_count(I, s, v) > 0:
                e = max(e, 1)
            ES[s, v] = e
    return ES


def topo_order(I):
    indeg = np.zeros(I.P, dtype=int)
    for u, v in I.E: indeg[v] += 1
    st = [p for p in range(I.P) if indeg[p] == 0]; out = []
    while st:
        u = st.pop(); out.append(u)
        for v in I.succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0: st.append(v)
    assert len(out) == I.P, "prerequisite graph has a cycle"
    return out


def candidate_mask(I, use_es=True):
    """allowed[s,p,t] after preprocessing (mastered, ZPD upper bound, earliest start)."""
    S, P, T = I.S, I.P, I.T
    A = np.ones((S, P, T), dtype=bool)
    A[I.h == 1, :] = False
    ES = earliest_start(I) if use_es else np.zeros((S, P), dtype=int)
    for s in range(S):
        for p in range(P):
            if I.h[s, p]: continue
            k = I.topic[p]
            n_avail = int(((I.topic == k) & (I.h[s] == 0)).sum()) - 1
            for t in range(T):
                if I.zpd == "static":
                    if I.d[p] > threshold_static(I, s, p, t) + 1e-9: A[s, p, t] = False
                else:
                    nc = need_count(I, s, p)
                    if nc > min(n_avail, 99) : A[s, p, t] = False
                    if use_es and nc > 0 and t < 1: A[s, p, t] = False
                if t < ES[s, p]: A[s, p, t] = False
                if I.tau[s, p] > I.B[s, t] + 1e-9: A[s, p, t] = False
    return A


def objective(I, X):
    """X[s,p,t] binary -> Z, gain part, coverage part, coverage indicator z[s,k]."""
    done = X.sum(axis=2)
    gain = float((I.g * done).sum())
    cnt = np.zeros((I.S, I.K))
    for k in range(I.K):
        cnt[:, k] = done[:, I.Pk[k]].sum(axis=1)
    z = (cnt >= I.q[None, :] - 1e-9).astype(int)
    cov = float(I.lam * (z * I.w[None, :]).sum())
    return gain + cov, gain, cov, z


def verify(I, X, Y, tol=1e-6):
    """Independent check of constraints (2)-(9) (+ dynamic ZPD when enabled). Returns list of violations."""
    viol = []
    S, P, T = I.S, I.P, I.T
    for s in range(S):
        for p in range(P):
            if X[s, p].sum() > 1 - I.h[s, p] + tol: viol.append(("dup/mastered", s, p))
        for t in range(T):
            if (I.tau[s] * X[s, :, t]).sum() > I.B[s, t] + tol: viol.append(("budget", s, t))
    for s in range(S):
        for (u, v) in I.E:
            for t in range(T):
                if X[s, v, t] > I.h[s, u] + X[s, u, :t].sum() + tol: viol.append(("prereq", s, u, v, t))
    for s in range(S):
        for p in range(P):
            for t in range(T):
                if not X[s, p, t]: continue
                k = I.topic[p]
                if I.zpd == "static":
                    lim = threshold_static(I, s, p, t)
                else:
                    lim = I.ell[s, k] + I.Delta + I.eta * X[s, I.Pk[k], :t].sum()
                if I.d[p] > lim + tol: viol.append(("zpd", s, p, t))
                if X[s, p, t] > Y[p, t] + tol: viol.append(("link", s, p, t))
    for t in range(T):
        if (I.r * Y[:, t]).sum() > I.R[t] + tol: viol.append(("teacher", t))
    return viol
