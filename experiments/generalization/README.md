# Kiểm tra độ tổng quát trên kịch bản tự sinh (10/12)

Mục đích: 30 kịch bản public là nơi HBD được tune (CMA-ES), nên bench dev lệch LB. README của bộ sinh nói toà chấm
điểm được sinh từ cùng bộ sinh, nên dùng chính bộ sinh của starter kit để tạo toà và kịch bản chưa từng thấy.

## Thiết kế tập kiểm tra
- `DEFAULT_RANGES` của `run_floor_generator` cho toà 400–700 × 300–500 ft, lớn hơn 6 toà huấn luyện (318–430 × 188–301 ft).
  Không biết toà ẩn theo dải nào nên sinh cả hai loại:
  - `buildings/building_0500–0504`: dải mặc định (lớn), `run_floor_generator --start-seed 500`.
  - `buildings/building_0610–0617`: `gen3_build.py`, 6 toà dải giống toà huấn luyện (28–73 vùng, 3–9 AHU), 0616 chữ H cỡ lớn,
    0617 chữ U 4 tầng 112 vùng; vật liệu Latin hypercube (`draw_materials`).
- Thời tiết: bộ sinh chỉ có 48 khung thời tiết thật (6 trạm × 8 khung). Mỗi toà mới ghép 3 khung lạnh/vừa/ấm + 1 khung nóng.
- `wx.py`: nhiệt độ ban đầu, trung bình ngày đầu / 10 ngày / 30 ngày của 48 khung. `dsim.py`: mô phỏng luật chọn lại
  hằng đêm (cơ chế D) trên dữ liệu thời tiết. `gen_sel.py`, `feat_sel.py`: tính bộ chọn với các ngưỡng / đặc trưng.
- Bench chạy bằng runner `tools/run_eval.py` của repo Viet1004 (xem các file `*_bench.sh`), 10 ngày (2880 bước) hoặc 30 ngày.

## Kết quả chính
- 10 ngày, 30 kịch bản mới: HBD tốt hơn Viet ở 12/12 kịch bản lạnh/vừa trên toà cỡ huấn luyện mới; toà 0610 làm Viet
  sưởi thiếu nặng (fairbanks_2: 0,04850 so với 0,02884). Toà lớn và trời nóng: chênh ±3 %.
- 30 ngày: thứ hạng giữ (train_1/atlanta_2 HBD −1,9 %, 0611/denver_8 −2,6 %).
- exp35 (cơ chế D + G trong `smart_buildings/baselines/climate_select.py`) so với exp33, 30 ngày, 8 kịch bản đổi mùa:
  trung bình −1,47 % (tốt hơn hoặc bằng ở 8/8). G riêng (ép dùng Viet, 10 ngày): toà 0610/fairbanks_2 −34,8 %, không báo động nhầm.
