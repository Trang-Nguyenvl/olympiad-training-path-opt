# Hướng dẫn tạo bộ dữ liệu chuẩn cho PCP-TPO

"Dữ liệu thật" KHÔNG phải là tải đề bài (file PDF/đề) lên. Mô hình chỉ cần **các con số mô tả** bài tập,
quan hệ tiên quyết, trình độ học sinh và quỹ thời gian. Đề bài nằm ở trang chấm (VNOJ, Codeforces, CSES…),
CSV chỉ lưu mã bài + đường link.

## 6 tệp bắt buộc (+1 tùy chọn) — xem mẫu trong data/mau_doi_tuyen/

| Tệp | Cột | Lấy từ đâu |
|---|---|---|
| topics_config.csv | topic_code, q_k, w_k | Giáo viên: chuyên đề, số bài tối thiểu, trọng số theo cấu trúc đề thi |
| problems.csv | problem_id, topic_code, difficulty **hoặc** cf_rating, review_min, base_hours (+ ten_bai, nguon tùy ý) | Kho bài của giáo viên; độ khó 2–9 do GV chấm, hoặc rating Codeforces (tự quy đổi); thời gian chữa và giờ làm chuẩn do GV ước lượng |
| prerequisites.csv | u_problem_id, v_problem_id | GV xác định: phải làm u trước v. Không được có chu trình |
| students.csv | student_id, skill_<chuyên đề>…, budget_W1… | skill 1–10: điểm bài kiểm tra đầu vào theo chuyên đề; budget: số giờ tự học/tuần (khảo sát) |
| mastery.csv | student_id, problem_id | Bài học sinh đã AC trước đợt ôn (lịch sử nộp bài trên trang chấm) |
| weeks_config.csv | week, R_minutes | Số phút GV có thể chữa bài mỗi tuần |
| student_problem.csv (tùy chọn) | student_id, problem_id, gain, hours | Số đo thật ghi đè công thức g, τ (ví dụ từ thời gian làm bài thực tế) |

Quy đổi rating Codeforces → độ khó: d = 2 + (rating − 800)/230, làm tròn, giới hạn 2–9
(800 → 2, 1500 → 5, 2400 → 9).

## Chạy
    cd src
    python load_csv.py ../data/mau_doi_tuyen --tl 60

Chương trình kiểm tra lỗi (mã không tồn tại, chu trình, thiếu cột tuần), tự đóng mastery theo DAG,
giải bằng Greedy → SA → MILP (khởi động từ SA) và ghi:
- ke_hoach.csv: học sinh, tuần, bài được giao
- ke_hoach_chua_bai.csv: tuần, bài giáo viên chữa, số học sinh làm chung

## Quyền riêng tư
Học sinh là người chưa thành niên: cần sự đồng ý của nhà trường và phụ huynh; chỉ dùng mã HS01, HS02…;
không đưa họ tên, nick trang chấm hay điểm cá nhân lên GitHub công khai hoặc vào báo cáo.
