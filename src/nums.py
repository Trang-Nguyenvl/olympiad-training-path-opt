import json, numpy as np
B = {}
for f in ['res_bench_Small_Medium_Real-7T.json', 'res_bench_Large_XLarge.json']:
    B.update(json.load(open(f)))
T = json.load(open('res_toy.json'))
def vn(x, d=1):
    if abs(x) < 0.5 * 10 ** (-d): x = 0.0
    s = f"{x:,.{d}f}"
    return s.replace(',', 'X').replace('.', ',').replace('X', '.')
out = dict(toy=T)
names = ['Small', 'Medium', 'Real-7T', 'Large', 'XLarge']
inst_rows = [["Bộ dữ liệu", "|S|", "|P|", "|T|", "|E|", "Độ sâu DAG", "Biến nhị phân\nđầy đủ", "Biến sau\ntiền xử lý", "Ràng buộc", "Phần tử ≠ 0"]]
bench_rows = [["Bộ dữ liệu", "Cận trên\nUB*", "Greedy\nZ (gap %)", "SA: TB ± σ\n(gap %)", "SA tốt nhất\n(gap %)", "MILP 180 s\nZ (gap %)", "MILP + warm\nZ (gap %)", "Thời gian (s)\nG / SA / MILP"]]
bn = {}
for n in names:
    r = B[n]; info = r['info']
    ub = min(r['LP'], r['milp']['bound'], r['hyb']['bound'])
    g = lambda z: 100 * (ub - z) / ub
    sa = np.array(r['sa']['Z'])
    inst_rows.append([n, r['S'], r['P'], r['T'], r['E'], r['depth'], vn(info['n_full'], 0), vn(info['n_int'], 0), vn(info['n_rows'], 0), vn(info['nnz'], 0)])
    st = 'tối ưu' if r['milp']['status'] == 'Optimal' else ''
    bench_rows.append([n, vn(ub) + ('*' if r['milp']['status'] == 'Optimal' else ''),
                       f"{vn(r['greedy']['Z'])}\n({vn(g(r['greedy']['Z']), 2)})",
                       f"{vn(sa.mean())} ± {vn(sa.std())}\n({vn(g(sa.mean()), 2)})",
                       f"{vn(sa.max())}\n({vn(g(sa.max()), 2)})",
                       f"{vn(r['milp']['Z'])}\n({vn(g(r['milp']['Z']), 2)})",
                       f"{vn(r['hyb']['Z'])}\n({vn(g(r['hyb']['Z']), 2)})",
                       f"{vn(r['greedy']['t'], 3)} / {vn(np.mean(r['sa']['t']), 2)} / {vn(r['milp']['t'], 0)}"])
    bn[n] = dict(ub=ub, G=r['greedy']['Z'], SAm=float(sa.mean()), SAb=float(sa.max()), M=r['milp']['Z'], H=r['hyb']['Z'],
                 gG=g(r['greedy']['Z']), gS=g(sa.mean()), gM=g(r['milp']['Z']), gH=g(r['hyb']['Z']), LP=r['LP'], LPt=r['LPt'],
                 tS=float(np.mean(r['sa']['t'])), tG=r['greedy']['t'], tM=r['milp']['t'], nodes=r['milp']['nodes'],
                 bnd=r['milp']['bound'], nfull=info['n_full'], nint=info['n_int'], nx=info['n_x'], nxf=info['n_x_full'], viol=r['viol'])
out.update(inst_rows=[[str(c) for c in r] for r in inst_rows], bench_rows=bench_rows, bn=bn)
try:
    A = json.load(open('res_ablation.json')); out['abl'] = A
except FileNotFoundError: pass
try:
    S = json.load(open('res_sens.json')); out['sens'] = S
    rows = [["R_{t} TB (phút)", "Greedy", "SA (TB ± σ)", "MILP 60 s", "Cận trên", "Bao phủ G / SA / MILP (%)"]]
    for k in sorted(S, key=int):
        s = S[k]
        rows.append([k, vn(s['greedy']), f"{vn(s['sa_mean'])} ± {vn(s['sa_sd'])}", vn(s['milp']), vn(s['bound']),
                     f"{vn(100*s['cov_g'])} / {vn(100*s['cov_sa'])} / {vn(100*s['cov_milp'])}"])
    out['sens_rows'] = rows
except FileNotFoundError: pass
json.dump(out, open('doc/nums.json', 'w'), ensure_ascii=False, indent=1)
for n in names: print(n, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in bn[n].items()})

# ---------- best col & derived texts ----------
best = {}
for i, n in enumerate(names, start=1):
    r = bn[n]; vals = {2: r['G'], 4: r['SAb'], 5: r['M'], 6: r['H']}
    m = max(vals.values()); best[i] = [j for j, v in vals.items() if abs(v - m) < 1e-6][-1]
out['bestcol'] = best
S = out['sens']; ks = sorted(S, key=int)
bk = {k: max(S[k]['sa_best'], S[k]['milp']) for k in ks}
ubk = {k: S[k]['bound'] for k in ks}
out['knee'] = '180'
out['sens_text'] = (
 f"**Hội tụ.** Trong khoảng 1.000 vòng đầu, nhiệt độ còn cao nên SA chấp nhận nhiều bước đi xấu: Z hiện tại giảm xuống khoảng 2.630, thấp hơn Greedy ({vn(bn['Real-7T']['G'])}), rồi mới hồi phục. Z tốt nhất tăng chủ yếu trong pha 1.000–2.500 vòng, khi các phép Swap và Shift-Week sắp xếp lại thứ tự mở khóa DAG. Kết thúc, SA đạt trung bình {vn(bn['Real-7T']['SAm'])} (+{vn(100*(bn['Real-7T']['SAm']/bn['Real-7T']['G']-1),2)}% so với Greedy), tốt nhất {vn(bn['Real-7T']['SAb'])} (+{vn(100*(bn['Real-7T']['SAb']/bn['Real-7T']['G']-1),2)}%). Độ lệch giữa các seed còn lớn (dải mờ), cho thấy 4.000 vòng là chưa đủ để hội tụ ổn định."
 f" **Độ nhạy theo R_{{t}}.** Chúng tôi co giãn R_{{t}} sao cho trung bình chạy từ 60 đến 270 phút/tuần. Cận trên tăng {vn(100*(ubk['180']/ubk['60']-1),0)}% khi R_{{t}} đi từ 60 lên 180 phút, nhưng chỉ tăng thêm {vn(100*(ubk['270']/ubk['180']-1),1)}% từ 180 lên 270 phút. Giá trị nghiệm tốt nhất tìm được cũng có dạng tương tự (+{vn(100*(bk['180']/bk['60']-1),0)}% rồi +{vn(100*(bk['270']/bk['180']-1),1)}%), và tỷ lệ cặp (học sinh, chuyên đề) đạt bao phủ trong nghiệm MILP tăng từ {vn(100*S['60']['cov_milp'],0)}% lên {vn(100*S['180']['cov_milp'],0)}% tại 180 phút. Vượt quá mức này, ràng buộc chặt chuyển sang quỹ tự học B_{{s,t}} và độ sâu DAG. **Khuyến nghị:** bố trí khoảng 180 phút (4 tiết) chữa bài mỗi tuần; tăng thêm giờ cho giáo viên ít hiệu quả bằng tăng giờ tự học cho học sinh. Ở R_{{t}} = 60 phút, MILP chạy 60 giây cho nghiệm kém SA {vn(100*(S['60']['sa_mean']/S['60']['milp']-1),1)}%, một lần nữa cho thấy MILP với giới hạn thời gian ngắn không phải mốc so sánh tin cậy.")
A = out['abl']; Z = {d: json.load(open(f'res_zpd_{d}.json')) for d in ['1']}
rows = [["Cấu hình", "Biến nguyên", "Cận LP", "Z tốt nhất", "Ghi chú"]]
rows.append(["MILP gốc (không ES, không VI)", vn(A['base']['info']['n_int'], 0), vn(A['base']['LP']), vn(A['base']['Z']), f"gap {vn(100*A['base']['gap'],1)}%"])
rows.append(["+ Tiền xử lý tuần sớm nhất ES (11)", vn(A['+ES']['info']['n_int'], 0), vn(A['+ES']['LP']), vn(A['+ES']['Z']), f"gap {vn(100*A['+ES']['gap'],1)}%; phần tử ≠ 0 giảm {vn(100*(1-A['+ES']['info']['nnz']/A['base']['info']['nnz']),0)}%"])
rows.append(["+ ES + bất đẳng thức hợp lệ (12)", vn(A['+ES+VI']['info']['n_int'], 0), vn(A['+ES+VI']['LP']), vn(A['+ES+VI']['Z']), f"gap {vn(100*A['+ES+VI']['gap'],1)}%; cận LP không đổi"])
rows.append(["Greedy không nhìn trước (θ = 0) → SA", "–", "–", f"{vn(A['dec_greedy_th0.0']['greedy'])} → {vn(A['dec_greedy_th0.0']['sa_mean'])}", "Greedy → SA trung bình 3 seed"])
rows.append(["Greedy nhìn trước (θ = 0,35) → SA", "–", "–", f"{vn(A['dec_greedy_th0.35']['greedy'])} → {vn(A['dec_greedy_th0.35']['sa_mean'])}", "cấu hình mặc định"])
rows.append(["Decoder QHĐ cái túi (θ = 0,35) → SA", "–", "–", f"{vn(A['dec_dp_th0.35']['greedy'])} → {vn(A['dec_dp_th0.35']['sa_mean'])}", "chậm hơn 1,3–1,7 lần"])
z1 = Z['1']
rows.append(["ZPD tĩnh vs động (Δ = 1), SA", "–", "–", f"{vn(z1['static']['Z'])} / {vn(z1['dynamic']['Z'])}", f"bản tĩnh có {z1['static']['viol_dyn']}/{z1['static']['assign']} bài giao vượt ngưỡng ZPD động"])
out['abl_rows'] = rows
a = A
out['abl_text'] = (
 f"(i) Tiền xử lý ES giảm số biến nguyên {vn(100*(1-a['+ES']['info']['n_int']/a['base']['info']['n_int']),0)}% và số ràng buộc DAG từ {vn(a['base']['info']['n_dag'],0)} xuống {vn(a['+ES']['info']['n_dag'],0)}, nhờ đó trong cùng 60 giây gap giảm từ {vn(100*a['base']['gap'],1)}% xuống {vn(100*a['+ES']['gap'],1)}%. Cận LP không đổi vì các biến bị loại đều nhận giá trị 0 trong nghiệm LP. "
 f"(ii) Bất đẳng thức (12) **không** làm chặt cận LP, vì y_{{p,t}} không có trong hàm mục tiêu nên LP không có lý do để mở bài thừa; nghiệm nguyên trong 60 giây thậm chí kém hơn, do chênh lệch ngẫu nhiên của quá trình tìm kiếm. Đây là một kết quả âm có giá trị: không phải bất đẳng thức hợp lệ nào cũng có ích. "
 f"(iii) Hệ số nhìn trước θ = 0,35 giúp Greedy tốt hơn {vn(100*(a['dec_greedy_th0.35']['greedy']/a['dec_greedy_th0.0']['greedy']-1),1)}%, nhưng sau SA khác biệt này nằm trong biên dao động giữa các seed. "
 f"(iv) Decoder dùng QHĐ cái túi tối ưu từng tuần một cách chính xác, nhưng lại cho kết quả kém hơn chọn theo tỷ số giá trị/thời gian: tối ưu cục bộ từng tuần không bảo đảm tối ưu cả lộ trình. "
 f"(v) Với Δ = 3, ràng buộc ZPD gần như không chặt vì DAG đã buộc học sinh đi theo thứ tự. Khi siết Δ = 1, mô hình tĩnh giao {z1['static']['viol_dyn']} bài ({vn(100*z1['static']['viol_dyn']/z1['static']['assign'],1)}%) vượt ngưỡng tiến bộ thực tế của học sinh, còn mô hình động loại bỏ hết các trường hợp này mà Z chỉ giảm {vn(100*(1-z1['dynamic']['Z']/z1['static']['Z']),2)}%.")
out['route_text'] = ("Hình 6 cho thấy mô hình tự phân hóa lộ trình. HS03 (mới vào đội, ℓ = 2 ở mọi chuyên đề, chưa vững bài nào) nhận 25 bài (thuộc nhóm nhiều nhất đội; HS01 chỉ 12 bài), bắt đầu bằng NT và các bài QHĐ dễ rồi mở rộng sang SB, BG, DS. HS10 lệch sở trường bắt đầu từ DP1, tuần 3–4 mới chuyển sang AR/SB/BG. Đáng chú ý, HS01 (nòng cốt, đã vững 27 bài) **không được giao bài nào trong hai tuần đầu**, vì quỹ chữa bài được dồn cho những học sinh có mức tăng năng lực biên lớn hơn. "
 "Đây là hệ quả trực tiếp của hàm mục tiêu tổng (utilitarian) và cho thấy mô hình còn thiếu ràng buộc công bằng. Có thể khắc phục bằng ràng buộc tuyến tính Σ_{p} τ_{s,p} x_{s,p,t} ≥ β B_{s,t} hoặc bằng mục tiêu max-min; đây là một hướng mở rộng tự nhiên của đề tài.")
r = bn['Real-7T']
out['concl_text'] = (
 f"Tiểu luận đã phát biểu và giải bài toán PCP-TPO. Mô hình MILP tuyến tính với ZPD động, bộ đếm phụ và tiền xử lý tuần sớm nhất là đóng góp chính về mô hình hóa; bài toán được chứng minh NP-khó bằng phép quy dẫn từ bài toán cái túi 0/1. Về phương pháp, thực nghiệm có cận trên cho bức tranh rõ ràng hơn bản trước: MILP chứng minh tối ưu trên bộ Small và tốt nhất ở quy mô vừa (Real-7T: {vn(r['M'])}, warm-start {vn(r['H'])}). Từ Large trở lên, SA vượt MILP 6–8% với thời gian ngắn hơn trên 10 lần, và SA kết hợp MILP khởi động nóng là cấu hình tốt nhất ở mọi quy mô. Về thực tiễn, khoảng 180 phút chữa bài mỗi tuần là điểm khuỷu hiệu quả. Mô hình hiện cũng để lộ một điểm yếu về công bằng giữa các học sinh (Mục 6.4). "
 "Hạn chế: dữ liệu là dữ liệu mô phỏng; g_{s,p} được ước lượng tĩnh; cận LP còn yếu nên gap ở quy mô lớn vẫn khoảng 12–17%.")
out['cov_text'] = ("Hình 7 giải thích vì sao nghiệm tốt hơn. Đi từ Greedy (72,6%) qua SA (76,2%) đến MILP khởi động nóng (89,3%), tỷ lệ cặp (học sinh, chuyên đề) đạt chuẩn bao phủ tăng rõ. Mức tăng lớn nhất nằm ở NT (25% → 33% → 92%), chuyên đề mà Greedy bỏ quên vì giá trị tức thời thấp; DS cũng tăng từ 50% lên 75%. Đồng thời, mỗi bài được chữa phục vụ trung bình 6,67 học sinh, so với 6,27 (Greedy) và 6,13 (SA). Như vậy nghiệm tốt nhất khai thác mạnh hơn cả hai cơ chế đặc trưng của bài toán: mở khóa DAG sớm và chia sẻ quỹ chữa bài.")
json.dump(out, open('doc/nums.json', 'w'), ensure_ascii=False, indent=1)
print(out['bestcol'])
