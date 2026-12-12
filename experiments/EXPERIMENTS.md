# Nhật ký thí nghiệm

Mỗi lần thử một thay đổi, thêm **một dòng mới lên đầu bảng**. Đây là nguồn chính cho phần "các lần điểm tăng" trong report.

- Điểm = trung bình |reward mỗi bước| (thấp = tốt), luôn chạy **đủ 8640 bước**. Số chạy với `--steps` ngắn không so sánh được.
- Ghi commit của simulator (`git log -1 --format=%h upstream/main`) vì simulator có thể được vá.
- "Điểm 10 dev" = trung bình trên 10 kịch bản trong `experiments/dev_scenarios.txt` (đo nhanh hằng ngày). Notebook `notebooks/eval_harness.ipynb` in sẵn một dòng đúng thứ tự cột để dán vào đây.

| Ngày | Phiên bản | Người | Thay đổi | Điểm 30 train | Điểm 10 dev | Điểm validation | Public LB | Commit | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | v6-own | Hoàng | Policy `own` = CtrlX + cổng khởi động muộn học bằng RLS: mỗi nhóm AHU học thời gian làm ấm T = θ0 + θ1·gap + θ2·(T_low − T_ngoài)/10 từ các buổi sáng trước, thay ngưỡng cố định 6 K | | | | | | Dự đoán thấp hơn CtrlX 0,3–1 %. Log sai số dự đoán: `WARMUP_LOG=<thư mục>`. P8: `rls_forget`, `rls_safety`. Notebook: `submission_v6.ipynb` |
| | v5-ctrlx | Hoàng | Policy `ctrlx` = CtrlX v7 (13 cơ chế), tank hold tắt | | | | | | Dự đoán 0,0068, LB cũ 0,0100. P7: `WU_PARAMS='{"arrival_lead_hours": 1.0}'`. Notebook: `submission_v5.ipynb` |
| | v4-night | Hoàng | Policy `ctrlw5` = CtrlW5 với sàn đêm 278 K, nước nóng 336,3 K (bài 4) | | | | | | Dự đoán 0,0070, LB cũ 0,0103. P5: `WU_PARAMS='{"standby_minimum": 285}'`. Notebook: `submission_v4.ipynb` |
| | v3-wu | Hoàng | Đổi nền: policy `wu` = Wu – CPU A alpha 0.75 (RLS từng zone, bù trễ 1 bước, tìm điểm vận hành AHU, 2 MLP sửa sai số), chép từ repo bài 4 (`baselines/wu_family`) | | | | | | Dự đoán 0,0073 (30 train), LB cũ 0,0106. Ablation MLP: `WU_PARAMS='{"residual_alpha": 0}'` (dự đoán kém hơn ~0,8 %), P4 alpha = 1 (~2,8 %). Notebook: `submission_v3.ipynb` |
| | v2-zt-full | Hoàng | `TEAM_VERSION=v2`: v1 + gió cấp theo trung vị nhu cầu PI; áp tĩnh tối thiểu mọi AHU giờ PI; dịch mục tiêu tới 0,6 K về mép rẻ (EMA 144 bước); hạ 2 K ngoài giờ PI + 6 K cuối tuần; chế độ lạnh thích nghi (EMA OAT 288 bước: < −15 °C bật PI trước 4 h, < 12 °C nhắm thấp 0,5 K); prestart 2 h; bỏ trần đêm | | | | | | Dự đoán 0,0102 (30 train), LB cũ 0,0142. Kiểm: action giống hệt `RefZtBest`. Notebook: `submission_v2.ipynb` |
| 06/12 | v1-zt-core | Hoàng | `team`, `TEAM_VERSION=v1`: PI từng zone (KP 0,1, KI 0,005, chống wind-up) trong giờ PI (ngày thường, từ 1 h trước giờ làm); giữ AHU làm mát chạy 288 bước; giờ PI bật mọi AHU + bơm, nước nóng đủ cho reheat; dải zone đọc từ cảm biến; trần đêm = trần comfort. Viết lại _CoolingHoldPolicy → _ZonePIPolicy → _ZonePIEconFixPolicy của ZT Best | | | | | | Dự đoán 30 train 0,015–0,025. Kiểm: action giống hệt bản port ZT Best `_ZonePIEconFixPolicy` 2016 bước (`python -m smart_buildings.baselines.team_versions --version v1`). Sửa economizer của ZT Best không cần trong khung này (pid_water đã đọc OAT đúng Kelvin). Notebook nộp: `notebooks/submissions/submission_v1.ipynb` |
| 28/11 | v0-team | Hoàng | Khung `team_policy.py` + 3 module rỗng | | | | | | Chạy đủ 8640 bước trên máy: `team` = `pid_water` đúng từng số (atlanta_2 −212.354, fairbanks_2 −780.802). CẦN chạy `pid_water` 30 kịch bản trên Kaggle để có mốc thật → `experiments/pid_water_returns.json` |
| | v0 | | Baseline `pid_water` (số từ `baseline_returns.json`) | 0.0541 | 0.05408 | | | 1fb7560 | **Số CŨ**: tạo trước 2 bản vá simulator 16/11. Simulator hiện tại cho kết quả khác (atlanta_2 −212.4 so với −208.2, fairbanks_2 −780.8 so với −689.6) |
