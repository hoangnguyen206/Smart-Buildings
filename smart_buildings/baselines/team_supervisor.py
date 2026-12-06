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
        # v1 (ZT Best: _BaselinePolicy, _CoolingHoldPolicy, _ZonePIPolicy)
        "sup_sensor_band": False,       # dải từng zone đọc từ cảm biến setpoint của zone
        "sup_night_cool_ceiling": False,  # ngoài giờ làm: trần làm mát = trần comfort (297 K)
        "sup_pi_hours": False,          # báo "giờ PI" cho zone/plant: ngày thường, từ giờ làm - prestart
        "sup_prestart_h": 1.0,          # số giờ bật PI trước giờ làm
    }

    def plan(self, obs: np.ndarray) -> StepContext:
        p = self.policy
        p.USE_SENSOR_BAND = bool(self.flag("sup_sensor_band"))
        hour, day = p._get_hour_and_day(obs)
        is_work = day < 5 and p.morning_start_hour <= hour < p.evening_start_hour
        low, high = p.comfort_temp_window if is_work else p.eco_temp_window
        if self.flag("sup_night_cool_ceiling") and not is_work:
            high = p.comfort_temp_window[1]
        ctx = StepContext(
            hour=hour,
            day=day,
            hour_frac=p.hour_frac(obs),
            is_work_time=is_work,
            low=float(low),
            high=float(high),
            mode="comfort" if is_work else "eco",
        )

        prestart = float(self.flag("sup_prestart_h"))

        pi_active = False
        if self.flag("sup_pi_hours"):
            pi_active = day < 5 and p.morning_start_hour - prestart <= hour < p.evening_start_hour
        ctx.notes["sup.pi_active"] = pi_active
        if pi_active:
            ctx.mode = "pi"
        return ctx

    def finalize(self, obs, ctx: StepContext, continuous, discrete) -> None:
        pass
