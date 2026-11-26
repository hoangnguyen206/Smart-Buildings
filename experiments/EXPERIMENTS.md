# Nhật ký thí nghiệm

Mỗi lần thử một thay đổi, thêm **một dòng mới lên đầu bảng**. Đây là nguồn chính cho phần "các lần điểm tăng" trong report.

- Điểm = trung bình |reward mỗi bước| (thấp = tốt), luôn chạy **đủ 8640 bước**. Số chạy với `--steps` ngắn không so sánh được.
- Ghi commit của simulator (`git log -1 --format=%h upstream/main`) vì simulator có thể được vá.

| Ngày | Phiên bản | Người | Thay đổi | Điểm 30 train | Điểm validation | Public LB | Commit | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | v0 | | Baseline `pid_water` (số từ `baseline_returns.json`) | 0.0541 | | | 1fb7560 | Mốc so sánh |
