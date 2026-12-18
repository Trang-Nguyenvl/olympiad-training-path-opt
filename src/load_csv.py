"""Đọc bộ dữ liệu PCP-TPO từ 6 tệp CSV (+1 tệp tùy chọn), kiểm tra lỗi, giải và xuất kế hoạch.

Cách dùng:
    python load_csv.py ../data/real_7t                # kiểm tra + Greedy + SA + MILP 60 s
    python load_csv.py ../data/mau_doi_tuyen --tl 300  # dữ liệu của nhóm, MILP 300 s

Tệp bắt buộc trong thư mục: problems.csv, prerequisites.csv, students.csv, mastery.csv,
weeks_config.csv, topics_config.csv.  Tùy chọn: student_problem.csv (gain, hours đo/ước lượng thật,
ghi đè công thức g, tau).  Kết quả: ke_hoach.csv (học sinh, tuần, bài) và ke_hoach_chua_bai.csv.
"""
import csv, os, sys, argparse
import numpy as np
from data import Instance


def _read(folder, name, required=True):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        if required: sys.exit(f"[LỖI] Thiếu tệp {name}")
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return rows


def rating_to_difficulty(rating):
    """Quy đổi rating Codeforces (800–2400) sang thang độ khó 2–9 của mô hình."""
    return int(np.clip(round(2 + (float(rating) - 800) / 230), 2, 9))


def load(folder, Delta=3.0, eta=1.0, lam=1.0):
    err, warn = [], []
    T_rows = _read(folder, "topics_config.csv")
    topics = [r["topic_code"] for r in T_rows]
    kid = {k: i for i, k in enumerate(topics)}
    q = np.array([float(r["q_k"]) for r in T_rows]); w = np.array([float(r["w_k"]) for r in T_rows])

    P_rows = _read(folder, "problems.csv")
    pid = [r["problem_id"] for r in P_rows]
    if len(set(pid)) != len(pid): err.append("problem_id bị trùng trong problems.csv")
    pidx = {p: i for i, p in enumerate(pid)}
    topic, d, rmin, base = [], [], [], []
    for r in P_rows:
        if r["topic_code"] not in kid: err.append(f"Bài {r['problem_id']}: chuyên đề '{r['topic_code']}' không có trong topics_config.csv"); continue
        topic.append(kid[r["topic_code"]])
        if r.get("difficulty"): d.append(float(r["difficulty"]))
        elif r.get("cf_rating"): d.append(rating_to_difficulty(r["cf_rating"]))
        else: err.append(f"Bài {r['problem_id']}: cần difficulty hoặc cf_rating"); d.append(0)
        rmin.append(float(r["review_min"])); base.append(float(r["base_hours"]))
    for i, x in enumerate(d):
        if not 1 <= x <= 10: warn.append(f"Bài {pid[i]}: độ khó {x} ngoài thang 1–10")

    E = []
    for r in _read(folder, "prerequisites.csv"):
        u, v = r["u_problem_id"], r["v_problem_id"]
        if u not in pidx or v not in pidx: err.append(f"Cạnh {u}->{v}: mã bài không tồn tại"); continue
        E.append((pidx[u], pidx[v]))

    S_rows = _read(folder, "students.csv")
    sid = [r["student_id"] for r in S_rows]; sidx = {s: i for i, s in enumerate(sid)}
    bcols = sorted([c for c in S_rows[0] if c.startswith("budget_W")], key=lambda c: int(c[8:]))
    W_rows = _read(folder, "weeks_config.csv")
    T = len(W_rows)
    if len(bcols) != T: err.append(f"students.csv có {len(bcols)} cột budget_W nhưng weeks_config.csv có {T} tuần")
    ell = np.array([[float(r[f"skill_{k}"]) for k in topics] for r in S_rows])
    B = np.array([[float(r[c]) for c in bcols] for r in S_rows])
    R = np.array([float(r["R_minutes"]) for r in sorted(W_rows, key=lambda r: int(r["week"]))])

    h = np.zeros((len(sid), len(pid)), dtype=int)
    for r in _read(folder, "mastery.csv"):
        if r["student_id"] not in sidx or r["problem_id"] not in pidx:
            err.append(f"mastery: {r['student_id']}/{r['problem_id']} không tồn tại"); continue
        h[sidx[r["student_id"]], pidx[r["problem_id"]]] = 1
    if err:
        print("\n".join("[LỖI] " + e for e in err)); sys.exit(1)

    I = Instance(os.path.basename(os.path.normpath(folder)), len(sid), len(pid), len(topics), T,
                 np.array(topic), np.array(d, float), np.array(rmin), np.array(base), E, ell, h, B, R, q, w,
                 lam=lam, Delta=Delta, eta=eta)
    I.pid, I.topics, I.sid = pid, topics, sid
    # DAG phải không có chu trình
    from core import topo_order
    I.finalize()
    try: topo_order(I)
    except AssertionError: print("[LỖI] prerequisites.csv có chu trình (A cần B, B lại cần A)"); sys.exit(1)
    # đóng tập đã vững theo DAG: vững v thì phải vững mọi tiên quyết u
    fixed = 0
    changed = True
    while changed:
        changed = False
        for u, v in E:
            for s in range(I.S):
                if h[s, v] and not h[s, u]: h[s, u] = 1; changed = True; fixed += 1
    if fixed: warn.append(f"Đã tự thêm {fixed} bài tiên quyết vào mastery (học sinh vững bài sau thì coi như vững bài trước)")
    I.h = h
    I.finalize()                                   # g, tau theo công thức
    for r in _read(folder, "student_problem.csv", required=False):   # ghi đè bằng số đo thật
        s, p = sidx.get(r["student_id"]), pidx.get(r["problem_id"])
        if s is None or p is None: warn.append(f"student_problem: bỏ qua {r['student_id']}/{r['problem_id']}"); continue
        if r.get("gain"): I.g[s, p] = float(r["gain"])
        if r.get("hours"): I.tau[s, p] = float(r["hours"])
    I.g = np.where(I.h == 1, 0.0, I.g)
    for x in warn: print("[CHÚ Ý]", x)
    return I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("--tl", type=float, default=60)
    ap.add_argument("--delta", type=float, default=3.0); ap.add_argument("--eta", type=float, default=1.0)
    a = ap.parse_args()
    I = load(a.folder, Delta=a.delta, eta=a.eta)
    from heur import Ctx, greedy, sa
    from milp import solve_milp
    from core import verify, objective
    print(f"Đọc xong: {I.S} học sinh, {I.P} bài, {I.K} chuyên đề, {I.T} tuần, {len(I.E)} cạnh tiên quyết")
    c = Ctx(I); Zg, Xg, Yg = greedy(c)
    Zs, Xs, Ys, _ = sa(c, Yg, T0=20, alpha=0.01 ** (1 / 4000), iters=4000, seed=42)
    r = solve_milp(I, time_limit=a.tl, warm=(Xs, None))
    print(f"Greedy Z = {Zg:.1f} | SA Z = {Zs:.1f} | MILP (khởi động từ SA, {a.tl:.0f} s) Z = {r['Z']:.1f}, cận trên {r['bound']:.1f}")
    X = r["X"] if r["Z"] is not None and r["Z"] >= Zs else Xs
    assert not verify(I, X, (X.sum(0) > 0).astype(int)), "nghiệm vi phạm ràng buộc"
    z = objective(I, X)[3]
    with open(os.path.join(a.folder, "ke_hoach.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f); wr.writerow(["student_id", "week", "problem_id", "topic", "gain", "hours"])
        for s in range(I.S):
            for t in range(I.T):
                for p in range(I.P):
                    if X[s, p, t]: wr.writerow([I.sid[s], t + 1, I.pid[p], I.topics[I.topic[p]], I.g[s, p], I.tau[s, p]])
    with open(os.path.join(a.folder, "ke_hoach_chua_bai.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f); wr.writerow(["week", "problem_id", "review_min", "so_hoc_sinh"])
        for t in range(I.T):
            for p in range(I.P):
                n = int(X[:, p, t].sum())
                if n: wr.writerow([t + 1, I.pid[p], int(I.r[p]), n])
    print(f"Tỷ lệ (HS, chuyên đề) đạt bao phủ: {100 * z.mean():.1f}%")
    print("Đã ghi ke_hoach.csv và ke_hoach_chua_bai.csv vào", a.folder)


if __name__ == "__main__":
    main()
