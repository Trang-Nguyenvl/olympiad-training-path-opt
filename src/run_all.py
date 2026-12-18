"""All experiments. Usage: python3 run_all.py <part>   (parts: toy, bench, ablation, sens, conv)"""
import sys, json, time, itertools, copy
import numpy as np
from data import toy, suite, depth_of
from core import verify, objective, candidate_mask
from milp import build, solve_milp, solve_lp_relaxation
from heur import Ctx, greedy, sa, decode

TL = 180
SA_IT = 4000
SEEDS = [11, 22, 33, 42, 99]
out = {}


def run_sa(I, seeds=SEEDS, iters=SA_IT, **kw):
    c = Ctx(I, decoder="greedy", unlock=0.2)
    t0 = time.time(); Zg, Xg, Yg = greedy(c); tg = time.time() - t0
    res = []
    for sd in seeds:
        t0 = time.time(); Z, X, Y, hist = sa(c, Yg, T0=20, alpha=0.01 ** (1 / iters), iters=iters, seed=sd, trace=True, **kw)
        res.append(dict(Z=Z, t=time.time() - t0, X=X, Y=Y, hist=hist))
    return dict(Zg=Zg, tg=tg, Xg=Xg, Yg=Yg, sa=res)


def Ymat(I, X):
    return (X.sum(axis=0) > 0).astype(int)


def part_toy():
    I = toy()
    r = solve_milp(I, 10)
    # exhaustive enumeration over admissible x (brute force, lecture 2.1)
    A = candidate_mask(I, use_es=False)
    idx = [tuple(v) for v in np.argwhere(A)]
    best, nfeas = -1, 0
    for bits in itertools.product([0, 1], repeat=len(idx)):
        X = np.zeros((I.S, I.P, I.T), dtype=int)
        for b, (s, p, t) in zip(bits, idx):
            X[s, p, t] = b
        if verify(I, X, Ymat(I, X)): continue
        nfeas += 1
        Z = objective(I, X)[0]
        best = max(best, Z)
    c = Ctx(I); Zg, Xg, Yg = greedy(c)
    sas = [sa(c, Yg, iters=500, seed=sd)[0] for sd in SEEDS]
    return dict(milp=r["Z"], bound=r["bound"], n_candidates=len(idx), n_feasible=nfeas, brute_best=best,
                greedy=Zg, sa=sas, milp_X=r["X"].tolist())


def part_bench(names):
    S = suite(); res = {}
    for n in names:
        I = S[n]
        M = build(I)
        lp = solve_lp_relaxation(I, M)
        h = run_sa(I)
        best = max(h["sa"], key=lambda r: r["Z"])
        viol = verify(I, best["X"], Ymat(I, best["X"])) + verify(I, h["Xg"], Ymat(I, h["Xg"]))
        m = solve_milp(I, TL, M=M)
        mw = solve_milp(I, TL, M=M, warm=(best["X"], None))
        vm = verify(I, m["X"], m["Y"]) if m["Z"] is not None else ["none"]
        res[n] = dict(S=I.S, P=I.P, T=I.T, E=len(I.E), depth=depth_of(I.P, I.E), info=M["info"],
                      LP=lp["UB"], LPt=lp["time"],
                      milp=dict(Z=m["Z"], bound=m["bound"], gap=m["gap"], t=m["time"], nodes=m["nodes"], status=m["status"]),
                      hyb=dict(Z=mw["Z"], bound=mw["bound"], gap=mw["gap"], t=mw["time"], status=mw["status"]),
                      greedy=dict(Z=h["Zg"], t=h["tg"]),
                      sa=dict(Z=[r["Z"] for r in h["sa"]], t=[r["t"] for r in h["sa"]]),
                      viol=len(viol) + len(vm))
        print(n, json.dumps({k: v for k, v in res[n].items() if k != "info"}), flush=True)
        if n == "Real-7T":
            np.save("best_real_X.npy", (mw["X"] if (mw["Z"] or 0) >= best["Z"] else best["X"]))
            json.dump(dict(hist=[r["hist"] for r in h["sa"]], Zg=h["Zg"]), open("conv_real.json", "w"))
    return res


def part_ablation():
    S = suite(); I = S["Real-7T"]; res = {}
    # (a) formulation strengthening
    for name, vi, es in [("base", False, False), ("+ES", False, True), ("+ES+VI", True, True)]:
        M = build(I, valid_ineq=vi, use_es=es)
        lp = solve_lp_relaxation(I, M)
        m = solve_milp(I, 60, M=M)
        res[name] = dict(info=M["info"], LP=lp["UB"], Z=m["Z"], bound=m["bound"], gap=m["gap"], t=m["time"])
        print(name, res[name], flush=True)
    # (b) static vs dynamic ZPD
    for z in ["static", "dynamic"]:
        J = copy.deepcopy(I); J.zpd = z
        h = run_sa(J, seeds=SEEDS[:3])
        m = solve_milp(J, 60)
        res["zpd_" + z] = dict(greedy=h["Zg"], sa=max(r["Z"] for r in h["sa"]), milp=m["Z"], bound=m["bound"],
                               nx=build(J)["info"]["n_x"])
        print(z, res["zpd_" + z], flush=True)
    # (c) decoder greedy vs DP and lookahead theta
    for dec in ["greedy", "dp"]:
        for th in [0.0, 0.35]:
            c = Ctx(I, decoder=dec, unlock=0.2, theta=th)
            Zg, _, Yg = greedy(c)
            zs = [sa(c, Yg, T0=20, alpha=0.01 ** (1 / SA_IT), iters=SA_IT, seed=sd)[0] for sd in SEEDS[:3]]
            res[f"dec_{dec}_th{th}"] = dict(greedy=Zg, sa_mean=float(np.mean(zs)), sa_best=float(max(zs)))
            print(dec, th, res[f"dec_{dec}_th{th}"], flush=True)
    return res


def part_sens():
    S = suite(); I0 = S["Real-7T"]; res = {}
    for Rm in [60, 90, 120, 150, 180, 210, 240, 270]:
        I = copy.deepcopy(I0); I.R = I0.R / I0.R.mean() * Rm
        h = run_sa(I, iters=3000)
        zs = [r["Z"] for r in h["sa"]]
        bX = max(h["sa"], key=lambda r: r["Z"])["X"]
        cov_sa = objective(I, bX)[3].mean(); cov_g = objective(I, h["Xg"])[3].mean()
        m = solve_milp(I, 60)
        res[Rm] = dict(greedy=h["Zg"], sa_mean=float(np.mean(zs)), sa_sd=float(np.std(zs)), sa_best=float(max(zs)),
                       cov_g=float(cov_g), cov_sa=float(cov_sa), milp=m["Z"], bound=m["bound"],
                       cov_milp=float(objective(I, m["X"])[3].mean()) if m["Z"] else None)
        print(Rm, res[Rm], flush=True)
    return res


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "toy": r = part_toy()
    elif part == "bench": r = part_bench(sys.argv[2:])
    elif part == "ablation": r = part_ablation()
    elif part == "sens": r = part_sens()
    json.dump(r, open(f"res_{part}{'_' + '_'.join(sys.argv[2:]) if len(sys.argv) > 2 else ''}.json", "w"),
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
