import os; os.makedirs('fig', exist_ok=True)
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import suite, TOPICS
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5})
C = dict(milp='#C44E52', hyb='#8172B3', sa='#4C72B0', gr='#DD8452', lp='#777777')

B = {}
for f in ['res_bench_Small_Medium_Real-7T.json', 'res_bench_Large_XLarge.json']:
    try: B.update(json.load(open(f)))
    except FileNotFoundError: pass
names = [n for n in ['Small', 'Medium', 'Real-7T', 'Large', 'XLarge'] if n in B]

# Fig: gap to best upper bound (bar) + runtime (log)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
x = np.arange(len(names)); w = 0.2
def ub(r): return min(r['LP'], r['milp']['bound'], r['hyb']['bound'])
def gap(z, r): return 100 * (ub(r) - z) / ub(r) if z else np.nan
for i, (lab, key, col) in enumerate([('Greedy', 'gr', C['gr']), ('SA (TB 5 seed)', 'sa', C['sa']), ('MILP (HiGHS)', 'milp', C['milp']), ('MILP + warm-start SA', 'hyb', C['hyb'])]):
    vals = []
    for n in names:
        r = B[n]
        z = r['greedy']['Z'] if key == 'gr' else np.mean(r['sa']['Z']) if key == 'sa' else r[key]['Z']
        vals.append(gap(z, r))
    a1.bar(x + (i - 1.5) * w, vals, w, color=col, label=lab)
a1.set_xticks(x); a1.set_xticklabels(names); a1.set_ylabel('Gap so với cận trên tốt nhất (%)')
a1.set_ylim(0, 31); a1.legend(fontsize=6.3, frameon=False, ncol=2, loc='upper left'); a1.set_title('(a) Chất lượng nghiệm', fontsize=9)
tg = [B[n]['greedy']['t'] for n in names]; ts = [np.mean(B[n]['sa']['t']) for n in names]
tm = [B[n]['milp']['t'] for n in names]; tl = [B[n]['LPt'] for n in names]
nv = [B[n]['info']['n_int'] for n in names]
a2.plot(nv, tg, 'o-', color=C['gr'], label='Greedy'); a2.plot(nv, ts, 's-', color=C['sa'], label='SA')
a2.plot(nv, tl, '^--', color=C['lp'], label='LP relaxation'); a2.plot(nv, tm, 'D-', color=C['milp'], label='MILP (giới hạn 180 s)')
a2.set_xscale('log'); a2.set_yscale('log'); a2.set_xlabel('Số biến nguyên sau tiền xử lý'); a2.set_ylabel('Thời gian (s)')
for n, v, t in zip(names, nv, tm): a2.annotate(n, (v, t), fontsize=6, xytext=(-8, -11), textcoords='offset points')
a2.legend(fontsize=6.5, frameon=False); a2.set_title('(b) Khả năng mở rộng', fontsize=9)
plt.tight_layout(); plt.savefig('fig/bench.png', dpi=200); plt.close()

# Fig: convergence + sensitivity
cv = json.load(open('conv_real.json'))
S = json.load(open('res_sens.json'))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
H = np.array(cv['hist'])  # seeds x iters x 3
it = np.arange(H.shape[1])
a1.plot(it, H[:, :, 0].mean(0), color=C['sa'], lw=0.6, alpha=0.6, label='Z hiện tại (TB)')
a1.plot(it, H[:, :, 1].mean(0), color=C['sa'], lw=1.6, label='Z tốt nhất (TB 5 seed)')
a1.fill_between(it, H[:, :, 1].min(0), H[:, :, 1].max(0), color=C['sa'], alpha=0.15)
a1.axhline(cv['Zg'], color=C['gr'], ls='--', lw=1, label='Greedy')
rb = B.get('Real-7T')
if rb:
    a1.axhline(rb['milp']['Z'], color=C['milp'], ls=':', lw=1.2, label='MILP 180 s')
a1.set_xlabel('Vòng lặp'); a1.set_ylabel('Z'); a1.legend(fontsize=6.5, frameon=False, loc='lower right')
a1.set_title('(a) Hội tụ SA trên Real-7T', fontsize=9)
ax2 = a1.twinx(); ax2.plot(it, H[0, :, 2], color='#999', lw=0.8, ls='-.'); ax2.set_ylabel('Nhiệt độ', color='#777', fontsize=7)
ax2.tick_params(labelsize=6.5, colors='#777')
Rs = sorted(int(k) for k in S)
g = [S[str(r)]['greedy'] for r in Rs]; sm = [S[str(r)]['sa_mean'] for r in Rs]; sd = [S[str(r)]['sa_sd'] for r in Rs]
mz = [S[str(r)]['milp'] for r in Rs]; bd = [S[str(r)]['bound'] for r in Rs]
a2.plot(Rs, g, 'o-', color=C['gr'], label='Greedy'); a2.errorbar(Rs, sm, yerr=sd, fmt='s-', color=C['sa'], capsize=2, label='SA (TB ± σ)')
a2.plot(Rs, mz, 'D-', color=C['milp'], label='MILP 60 s'); a2.plot(Rs, bd, 'k:', lw=1, label='Cận trên MILP')
a2.set_xlabel('Quỹ chữa bài trung bình $R_t$ (phút/tuần)'); a2.set_ylabel('Z')
a3 = a2.twinx(); a3.plot(Rs, [100 * S[str(r)]['cov_milp'] for r in Rs], color='#55A868', lw=1, ls='--', label='Bao phủ (MILP)')
a3.set_ylabel('Tỷ lệ cặp (HS, CĐ) đạt bao phủ (%)', color='#55A868', fontsize=7); a3.tick_params(labelsize=6.5, colors='#55A868'); a3.set_ylim(0, 105)
h1, l1 = a2.get_legend_handles_labels(); h2, l2 = a3.get_legend_handles_labels()
a2.legend(h1 + h2, l1 + l2, fontsize=6.2, frameon=False, loc='lower right'); a2.set_title('(b) Độ nhạy theo quỹ giờ chữa bài', fontsize=9)
plt.tight_layout(); plt.savefig('fig/conv_sens.png', dpi=200); plt.close()

# Fig: personalised routes heatmap (topic x week) for 4 students of different profiles
I = suite()['Real-7T']; X = np.load('best_real_X.npy')
prof = {}
for s in range(I.S):
    prof.setdefault(round(I.ell[s].mean(), 1), s)
gaps = np.argsort(I.ell.mean(1))
pick = [int(gaps[-1]), int(gaps[len(gaps) * 2 // 3]), int(gaps[len(gaps) // 3]), int(gaps[0])]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
for ax, s in zip(axs, pick):
    M = np.zeros((I.K, I.T))
    for p in range(I.P):
        for t in range(I.T):
            if X[s, p, t]: M[I.topic[p], t] += 1
    ax.imshow(M, cmap='Blues', vmin=0, vmax=3, aspect='auto')
    for k in range(I.K):
        for t in range(I.T):
            if M[k, t]: ax.text(t, k, int(M[k, t]), ha='center', va='center', fontsize=6.5, color='w' if M[k, t] >= 2 else 'k')
    ax.set_xticks(range(I.T)); ax.set_xticklabels([f'T{t+1}' for t in range(I.T)], fontsize=6.5)
    ax.set_yticks(range(I.K)); ax.set_yticklabels(TOPICS, fontsize=7)
    ax.set_title(f'HS{s+1:02d} (ℓ TB={I.ell[s].mean():.1f}, {int(X[s].sum())} bài)', fontsize=7.5)
plt.tight_layout(); plt.savefig('fig/routes.png', dpi=200); plt.close()
json.dump(pick, open('routes_pick.json', 'w'))
print('figs ok', names)
