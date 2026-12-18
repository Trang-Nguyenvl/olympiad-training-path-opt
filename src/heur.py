"""Approximate methods: two-level decomposition.
Upper level: teacher review plan Y = (Y_1..Y_T).  Lower level: Decode(Y) assigns problems to students week by week.
Methods: Lookahead Shared-Value Greedy (constructive) and Simulated Annealing on Y."""
import math, time
import numpy as np
from core import candidate_mask, objective


class Ctx:
    def __init__(self, I, theta=0.35, decoder="greedy", unlock=0.2, compact=True, guided=True):
        self.I = I; self.compact = compact; self.theta = theta; self.decoder = decoder; self.unlock = unlock
        self.A = candidate_mask(I)
        # candidate problems per week (someone may take it)
        self.cand = [np.where(self.A[:, :, t].any(axis=0))[0] for t in range(I.T)]
        pot = (I.g[:, :, None] * self.A).sum(axis=0) / I.r[:, None]     # P x T static shared value / review time
        self.cw = [pot[self.cand[t], t] / pot[self.cand[t], t].sum() if len(self.cand[t]) else None for t in range(I.T)]
        self.guided = guided
        self.succ_g = np.array([[sum(I.g[s, v] for v in I.succ[p]) for p in range(I.P)] for s in range(I.S)])


def _knap_dp(vals, wts, cap, scale=10):
    """0/1 knapsack by dynamic programming (lecture DP: m[i,w]); weights in hours, discretised to 0.1h."""
    n = len(vals)
    if n == 0: return []
    W = int(math.floor(cap * scale + 1e-6))
    wi = [int(math.ceil(w * scale - 1e-6)) for w in wts]
    m = np.zeros(W + 1)
    keep = np.zeros((n, W + 1), dtype=bool)
    for i in range(n):
        w = wi[i]
        if w > W: continue
        cand = m[:W + 1 - w] + vals[i]
        better = cand > m[w:] + 1e-12
        keep[i, w:] = better
        m[w:] = np.where(better, cand, m[w:])
    sel = []; c = W
    for i in range(n - 1, -1, -1):
        if keep[i, c]: sel.append(i); c -= wi[i]
    return sel


class State:
    def __init__(self, I):
        self.done = (I.h == 1).copy()                 # solved or mastered (S x P)
        self.cnt = np.zeros((I.S, I.K))               # new problems solved per topic
        self.X = np.zeros((I.S, I.P, I.T), dtype=np.int8)


def eligible(ctx, st, s, p, t):
    I = ctx.I
    if st.done[s, p] or not ctx.A[s, p, t]: return False
    for u in I.pred[p]:
        if not st.done[s, u]: return False
    if I.zpd == "dynamic":
        k = I.topic[p]
        if I.d[p] > I.ell[s, k] + I.Delta + I.eta * st.cnt[s, k] + 1e-9: return False
    return True


def decode_week(ctx, st, Yt, t):
    """Assign problems of Yt to each student for week t (uses state at start of week)."""
    I = ctx.I
    newly = []
    for s in range(I.S):
        items = [p for p in Yt if eligible(ctx, st, s, p, t)]
        if not items: continue
        vals = []
        for p in items:
            k = I.topic[p]
            cov = I.lam * I.w[k] / max(1.0, I.q[k] - st.cnt[s, k]) if st.cnt[s, k] < I.q[k] else 0.0
            unl = ctx.unlock * sum(I.g[s, v] for v in I.succ[p] if not st.done[s, v])
            vals.append(I.g[s, p] + cov + unl)
        wts = [I.tau[s, p] for p in items]
        if ctx.decoder == "dp":
            sel = _knap_dp(vals, wts, I.B[s, t])
            chosen = [items[i] for i in sel]
        else:  # greedy ratio
            order = sorted(range(len(items)), key=lambda i: -vals[i] / wts[i])
            cap = I.B[s, t]; chosen = []
            for i in order:
                if wts[i] <= cap + 1e-9: chosen.append(items[i]); cap -= wts[i]
        for p in chosen:
            st.X[s, p, t] = 1; newly.append((s, p))
    for s, p in newly:
        st.done[s, p] = True; st.cnt[s, I.topic[p]] += 1


def decode(ctx, Y):
    """Y: list of lists (problems reviewed each week). Returns Z, X, effective Y."""
    I = ctx.I
    st = State(I)
    for t in range(I.T):
        decode_week(ctx, st, Y[t], t)
    X = st.X
    Z = objective(I, X)[0]
    return Z, X


def compact(Y, X):
    """Remove reviewed problems that no student actually works on (frees teacher capacity)."""
    used = X.any(axis=0)
    return [[p for p in Y[t] if used[p, t]] for t in range(len(Y))]


def greedy(ctx):
    """Lookahead Shared-Value Greedy (Algorithm 1)."""
    I = ctx.I; th = ctx.theta
    st = State(I); Y = []
    for t in range(I.T):
        remR = I.R[t]; remB = I.B[:, t].copy(); Yt = []
        while True:
            best, bp = 0.0, -1
            for p in ctx.cand[t]:
                if p in Yt or I.r[p] > remR + 1e-9: continue
                val = 0.0
                for s in range(I.S):
                    if I.tau[s, p] <= remB[s] + 1e-9 and eligible(ctx, st, s, p, t):
                        k = I.topic[p]
                        cov = I.lam * I.w[k] / max(1.0, I.q[k] - st.cnt[s, k]) if st.cnt[s, k] < I.q[k] else 0.0
                        look = sum(I.g[s, v] for v in I.succ[p] if not st.done[s, v])
                        val += I.g[s, p] + cov + th * look
                sc = val / I.r[p]
                if sc > best: best, bp = sc, p
            if bp < 0: break
            Yt.append(bp); remR -= I.r[bp]
            for s in range(I.S):
                if I.tau[s, bp] <= remB[s] and eligible(ctx, st, s, bp, t): remB[s] -= I.tau[s, bp]
        decode_week(ctx, st, Yt, t)
        Y.append(Yt)
    Z = objective(I, st.X)[0]
    return Z, st.X, Y


def set_lp_guidance(ctx, ylp, eps=0.05):
    """LP-guided sampling weights: w[p,t] ~ (y_LP[p,t] + eps) / r_p."""
    I = ctx.I
    ctx.cw = []
    for t in range(I.T):
        c = ctx.cand[t]
        w = (ylp[c, t] + eps) / I.r[c]
        ctx.cw.append(w / w.sum() if len(c) else None)
    ctx.guided = True


def lp_round(ctx, ylp):
    """Initial teacher plan from LP relaxation: per week take problems by decreasing y_LP while capacity allows."""
    I = ctx.I; Y = []
    for t in range(I.T):
        order = sorted(ctx.cand[t], key=lambda p: -ylp[p, t]); rem = I.R[t]; Yt = []
        for p in order:
            if ylp[p, t] < 1e-3: break
            if I.r[p] <= rem + 1e-9: Yt.append(int(p)); rem -= I.r[p]
        Y.append(Yt)
    return Y


def _pick(ctx, rng, t, Yt, room):
    I = ctx.I; c = ctx.cand[t]
    if len(c) == 0: return -1
    m = np.array([(p not in Yt) and I.r[p] <= room + 1e-9 for p in c])
    if not m.any(): return -1
    if ctx.guided:
        w = ctx.cw[t] * m; w = w / w.sum()
        return int(c[rng.choice(len(c), p=w)])
    return int(rng.choice(c[m]))


def sa(ctx, Y0, T0=20.0, alpha=0.994, iters=1200, seed=0, probs=(0.45, 0.25, 0.15, 0.15), trace=False):
    """Simulated Annealing on the teacher plan Y (Algorithm 2). Moves: swap, add, shift-week, drop."""
    I = ctx.I; rng = np.random.default_rng(seed)
    Yc = [list(y) for y in Y0]
    Zc, Xc = decode(ctx, Yc)
    Yb, Zb, Xb = [list(y) for y in Yc], Zc, Xc
    Temp = T0; hist = []
    load = lambda Yt: sum(I.r[p] for p in Yt)
    c1, c2, c3 = np.cumsum(probs)[:3]
    for it in range(iters):
        Yn = [list(y) for y in Yc]
        u = rng.random(); t = int(rng.integers(I.T))
        ok = False
        if u < c1 and Yn[t]:                       # Swap-Problem
            i = int(rng.integers(len(Yn[t]))); pout = Yn[t][i]
            room = I.R[t] - load(Yn[t]) + I.r[pout]
            p = _pick(ctx, rng, t, Yn[t], room)
            if p >= 0: Yn[t][i] = p; ok = True
        elif u < c2:                               # Add-Problem
            room = I.R[t] - load(Yn[t])
            p = _pick(ctx, rng, t, Yn[t], room)
            if p >= 0: Yn[t].append(p); ok = True
        elif u < c3:                               # Shift-Week
            if Yn[t]:
                t2 = int(rng.integers(I.T))
                if t2 != t:
                    i = int(rng.integers(len(Yn[t]))); p = Yn[t][i]
                    if p not in Yn[t2] and load(Yn[t2]) + I.r[p] <= I.R[t2] + 1e-9:
                        Yn[t].pop(i); Yn[t2].append(p); ok = True
        else:                                      # Drop (frees capacity for later Add)
            if Yn[t]: Yn[t].pop(int(rng.integers(len(Yn[t])))); ok = True
        if ok:
            Zn, Xn = decode(ctx, Yn)
            dZ = Zn - Zc
            if dZ >= 0 or rng.random() < math.exp(dZ / max(Temp, 1e-9)):
                Yc, Zc, Xc = (compact(Yn, Xn) if ctx.compact else Yn), Zn, Xn
                if Zc > Zb + 1e-9: Yb, Zb, Xb = [list(y) for y in Yc], Zc, Xc
        Temp *= alpha
        if trace: hist.append((Zc, Zb, Temp))
    return Zb, Xb, Yb, hist
