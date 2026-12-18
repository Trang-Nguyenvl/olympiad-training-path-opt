"""Chạy thử nhanh (~1 phút): ví dụ số 2 HS × 5 bài và bộ Small với cả 3 phương pháp."""
import sys, time
from data import toy, suite
from heur import Ctx, greedy, sa
from milp import solve_milp, solve_lp_relaxation
from core import verify

name = sys.argv[1] if len(sys.argv) > 1 else "Small"
tl = float(sys.argv[2]) if len(sys.argv) > 2 else 30
for I in [toy(), suite()[name]]:
    print(f"\n=== {I.name}: {I.S} học sinh, {I.P} bài, {I.T} tuần, {len(I.E)} cạnh tiên quyết ===")
    c = Ctx(I)
    t0 = time.time(); Zg, Xg, Yg = greedy(c); print(f"Greedy           Z = {Zg:9.1f}   ({time.time()-t0:.2f} s)")
    t0 = time.time(); Zs, Xs, Ys, _ = sa(c, Yg, iters=2000, seed=42); print(f"Simulated Ann.   Z = {Zs:9.1f}   ({time.time()-t0:.2f} s)")
    print(f"Cận trên LP      Z ≤ {solve_lp_relaxation(I)['UB']:9.1f}")
    r = solve_milp(I, time_limit=tl)
    print(f"MILP (HiGHS)     Z = {r['Z']:9.1f}   cận đối ngẫu {r['bound']:.1f}   gap {100*r['gap']:.2f}%   {r['status']} ({r['time']:.1f} s)")
    print("Kiểm chứng ràng buộc:", "0 vi phạm" if not verify(I, r["X"], r["Y"]) and not verify(I, Xs, (Xs.sum(0) > 0).astype(int)) else "CÓ VI PHẠM")
    if I.name == "Toy":
        for s, nm in enumerate(["An", "Bình"]):
            print(" ", nm, [[I.pid[p] for p in range(I.P) if r["X"][s, p, t]] for t in range(I.T)])
