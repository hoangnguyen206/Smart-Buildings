# Nhật ký thí nghiệm

Mỗi lần thử một thay đổi, thêm **một dòng mới lên đầu bảng**. Đây là nguồn chính cho phần "các lần điểm tăng" trong report.

- Điểm = trung bình |reward mỗi bước| (thấp = tốt), luôn chạy **đủ 8640 bước**. Số chạy với `--steps` ngắn không so sánh được.
- Ghi commit của simulator (`git log -1 --format=%h upstream/main`) vì simulator có thể được vá.
- "Điểm 10 dev" = trung bình trên 10 kịch bản trong `experiments/dev_scenarios.txt` (đo nhanh hằng ngày). Notebook `notebooks/eval_harness.ipynb` in sẵn một dòng đúng thứ tự cột để dán vào đây.

| Ngày | Phiên bản | Người | Thay đổi | Điểm 30 train | Điểm 10 dev | Điểm validation | Public LB | Commit | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28/11 | v0-team | Hoàng | Khung `team_policy.py` + 3 module rỗng | | | | | | Chạy đủ 8640 bước trên máy: `team` = `pid_water` đúng từng số (atlanta_2 −212.354, fairbanks_2 −780.802). CẦN chạy `pid_water` 30 kịch bản trên Kaggle để có mốc thật → `experiments/pid_water_returns.json` |
| | v0 | | Baseline `pid_water` (số từ `baseline_returns.json`) | 0.0541 | 0.05408 | | | 1fb7560 | **Số CŨ**: tạo trước 2 bản vá simulator 16/11. Simulator hiện tại cho kết quả khác (atlanta_2 −212.4 so với −208.2, fairbanks_2 −780.8 so với −689.6) |
