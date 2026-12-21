# ML06 — khung 5 slide Mốc 3 (nháp chờ Hiếu đối chiếu)
1. Hiếu — Bài toán và dữ liệu: 1 vụ là 1 mẫu; KSI = Fatal + Serious. Collision + Vehicle → X, Casualty chỉ EDA. Train 311.349 vụ, Validation 100.927 vụ; 2025 khóa.
2. Hiếu — EDA và đặc trưng: tỷ trọng injury-based Train từ 49,62% (2021) đến 53,73% (2023); mô tả không nhân quả. Loại số nạn nhân, severity và biến hậu sự kiện. A/B/C: 13/20/23 X.
3. Nhất — Luật và mô hình: A nhị phân; B cộng 6 điểm, B′ điều chỉnh trên Train (w=[4, 3, 2, 1, 3, 2]). LR, RF, HistGradientBoosting, LightGBM; class_weight balanced. CV mẫu 100.000 vụ (2021→2022; 2021–22→2023), 12 lượt tìm cây + 2 LR đối chứng. Chọn LightGBM bằng AP trung bình Train.
4. Nhất — Validation 2024: LightGBM AP 0.4226 (95% CI 0.4180–0.4289); Recall@20% 0.3556 (0.3519–0.3606). Ưu tiên 20,186 vụ, nhận 8,915/25,069 KSI. Luật B′ AP 0.3228, Recall 0.2829. 
   Bảng A/B/C (AP; Recall): A: 0.3435; 0.3034; B: 0.4066; 0.3415; C: 0.4226; 0.3556
   B−A: +6.31 / +3.81 điểm %; C−B: +1.59 / +1.42 điểm %. Hình: 07_week3_model_metrics.png, 08_week3_ablation.png.
5. Cả hai — Tuần 4: Nhất chốt mô hình, chấm Test 2025 đúng 1 lần; calibration, SHAP, demo có cảnh báo và phân tích lỗi. Hiếu hoàn thiện bộ lọc bản đồ. Cả hai kiểm tra khả năng áp dụng Việt Nam, giới hạn đầu vào và đối chiếu kết quả.
