"""Module LỊCH VẬN HÀNH (Hưng).

Quyết định mỗi bước: đang ở chế độ nào, nhắm dải nhiệt độ nào, và có cho máy chạy không.
Không tự điều khiển AHU hay zone; chỉ đặt `StepContext` cho hai module kia làm theo.

Hai hook:
  plan(obs) -> StepContext
      Gọi ĐẦU mỗi bước. Trả về dải nhiệt độ mục tiêu (low, high) và chế độ.
  finalize(obs, ctx, continuous, discrete)
      Gọi CUỐI mỗi bước, sau AHU và zone. CHỈ được sửa `discrete` (bật/tắt AHU và bơm),
      ví dụ ép tắt máy ban đêm. Ghi vào `continuous` sẽ bị khung chặn.

Mặc định đang giống hệt pid_water (dải comfort trong giờ làm ngày thường, eco ngoài giờ).

Kế hoạch (mục 4 file kế hoạch):
  Tham khảo (bài 4): chế độ đêm/cuối tuần; sàn chống đóng băng; khởi động muộn khi nhà còn ấm;
                     giờ bật máy cố định trước giờ làm.
  Cải tiến riêng:    giờ bật máy sớm học bằng RLS từ các buổi sáng trước.
Mỗi kỹ thuật: thêm 1 cờ vào FLAGS (mặc định False), code trong `if self.flag(...)`.

Dữ liệu hữu ích (xem các hàm tiện ích trong team_policy.py):
  p.zone_temps(obs)        {VAV_id: nhiệt độ zone (K)}
  p.outside_air_temp(obs)  nhiệt độ ngoài trời (K)
  p.num_occupants(obs), p.comfort_mode_now(obs), p.comfort_mode_soon(obs)
  p.comfort_temp_window, p.eco_temp_window, p.morning_start_hour, p.evening_start_hour, p.holidays
"""

from __future__ import annotations

import numpy as np

from smart_buildings.baselines.team_common import StepContext, TeamModule


class Supervisor(TeamModule):
    FLAGS = {
        # Ví dụ: "sup_early_start_fixed": False,
    }

    def plan(self, obs: np.ndarray) -> StepContext:
        p = self.policy
        hour, day = p._get_hour_and_day(obs)
        is_work = day < 5 and p.morning_start_hour <= hour < p.evening_start_hour
        low, high = p.comfort_temp_window if is_work else p.eco_temp_window
        return StepContext(
            hour=hour,
            day=day,
            hour_frac=p.hour_frac(obs),
            is_work_time=is_work,
            low=float(low),
            high=float(high),
            mode="comfort" if is_work else "eco",
        )

    def finalize(self, obs, ctx: StepContext, continuous, discrete) -> None:
        pass
