"""Họ bộ điều khiển Heat-Balance Dispatch (HBD), chép từ notebook Kaggle công khai của cuộc thi.

* dispatch.py – HeatBalanceDispatchPolicy, notebook *SmartBuildingbynmindui* (nmindui): mô hình cân bằng
  nhiệt từng zone nhận dạng online, chọn điểm vận hành AHU rẻ nhất theo lưới (áp suất × nhiệt độ cấp ×
  hồi lưu), nhả zone trống nhờ đọc bước nhiệt ~70 W/người khi tổng số người giảm.
* regime.py – RegimeHBD/TunedPolicy, notebook *alifeofavibecoder* (elreyleon): hai bộ hằng số của chính
  bộ điều khiển trên, tinh chỉnh bằng CMA-ES, chuyển theo nhiệt độ ngoài trời.

Notebook công khai trên Kaggle mặc định theo giấy phép Apache-2.0; giữ nguyên ghi nguồn khi dùng lại.
"""
