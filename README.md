# PCP-TPO – Hướng dẫn chạy mã nguồn

## 1. Cài đặt (một lần)
Cần Python 3.10 trở lên (Windows, macOS, Linux đều được).

    pip install numpy matplotlib networkx highspy

(highspy là bộ giải HiGHS – miễn phí, không cần license.)

## Chạy trên Google Colab
Mở trực tiếp: https://colab.research.google.com/github/Trang-Nguyenvl/olympiad-training-path-opt/blob/main/G09_Toi_uu_lo_trinh_boi_duong_Olympic_Tin_hoc.ipynb

## 2. Chạy thử nhanh (~1 phút)

    cd src
    python quick_demo.py                 # ví dụ số + bộ Small, MILP 30 s
    python quick_demo.py Real-7T 60      # bộ khác, giới hạn MILP 60 s

## 3. Tái lập toàn bộ kết quả trong báo cáo (chạy trong thư mục src)

| Lệnh | Tạo ra | Dùng cho | Thời gian |
|---|---|---|---|
| python run_all.py toy | res_toy.json | Mục 2.2 (vét cạn, Z* = 70) | ~10 s |
| python run_all.py bench Small Medium Real-7T | res_bench_...json, best_real_X.npy, conv_real.json | Bảng 7, Hình 4, 5a, 6 | ~20 phút |
| python run_all.py bench Large XLarge | res_bench_Large_XLarge.json | Bảng 7, Hình 4 | ~20 phút |
| python run_all.py ablation | res_ablation.json | Bảng 9 | ~8 phút |
| python run_all.py sens | res_sens.json | Bảng 8, Hình 5b | ~12 phút |
| python zpdcheck.py 1 | res_zpd_1.json | dòng ZPD tĩnh/động Bảng 9 | ~30 s |
| python figs_static.py | fig/dag.png, toy.png, framework.png | Hình 1–3 | vài giây |
| python figs_res.py ; python fig_cov.py | fig/bench.png, conv_sens.png, routes.png, cov.png | Hình 4–7 | vài giây |

Muốn vẽ lại hình mà không chạy lại thực nghiệm: chép các tệp trong ../results vào src rồi chạy các lệnh vẽ.
Hai lệnh bench có thể chạy song song ở hai cửa sổ dòng lệnh. Giới hạn thời gian MILP: biến TL trong run_all.py (mặc định 180 s).
Kết quả MILP có thể lệch nhẹ giữa các máy vì bộ giải dừng theo giới hạn thời gian.

## 4. Cấu trúc
- data.py – sinh 5 bộ dữ liệu theo seed cố định; toy() là ví dụ số.
- core.py – tiền xử lý (tuần sớm nhất ES, ZPD), hàm mục tiêu, verify() kiểm tra ràng buộc (2)–(10).
- milp.py – mô hình MILP (1)–(12), cận LP, warm-start.
- heur.py – Decode, Lookahead Greedy (Thuật toán 1), Simulated Annealing (Thuật toán 2).
- data/small, data/medium, data/real_7t, data/large, data/xlarge – 6 tệp CSV của từng bộ trong 5 bộ thực nghiệm (sinh lại bằng: python export_csv.py). data/mau_doi_tuyen – mẫu để điền dữ liệu của đội tuyển. results/ – kết quả đã chạy. figures/ – hình trong báo cáo.

## 5. Dùng dữ liệu của nhóm
Điền 6 tệp CSV theo mẫu data/mau_doi_tuyen/ (xem HUONG_DAN_DU_LIEU.md), rồi:

    cd src
    python load_csv.py ../data/<thu_muc_cua_nhom> --tl 60

Kết quả: ke_hoach.csv và ke_hoach_chua_bai.csv trong cùng thư mục.
