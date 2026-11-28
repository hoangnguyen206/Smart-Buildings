"""Module ZONE (Hoàng).

Mỗi bước đặt damper và van reheat cho từng VAV (mỗi zone một VAV).
Chỉ được ghi vào các chỉ số trong `zone_action_indices`; ghi chỗ khác sẽ bị khung chặn.

Hook:
  command(obs, ctx, continuous, discrete)
      Gọi TRƯỚC module AHU (giống thứ tự của pid_water). `ctx.low/ctx.high` là dải mục tiêu
      do supervisor đặt.

Mặc định đang giống hệt pid_water: damper tỉ lệ với độ lệch khỏi dải (mở hết ở 2 K),
van reheat tỉ lệ với độ thiếu nhiệt (mở hết ở 2 K dưới cận dưới).

Kế hoạch (mục 4 file kế hoạch):
  Tham khảo: PI riêng từng zone (Kp, Ki, chống wind-up) thay vòng P (bài 1);
             mục tiêu lệch về mép rẻ của dải (bài 1); dual-max: mở reheat trước, damper sau (bài 3).
  Cải tiến riêng: PI + feedforward theo nhiệt độ ngoài trời và số người.
  Tuỳ chọn: cứu zone sắp vượt 5 K.
Mỗi kỹ thuật: thêm 1 cờ vào FLAGS (mặc định False), code trong `if self.flag(...)`.

Giá trị action: [-1, 1], -1 = đóng hết (0 %), +1 = mở hết (100 %). Simulator tự giữ damper ≥ 10 %.
"""

from __future__ import annotations

from smart_buildings.baselines.team_common import StepContext, TeamModule

DAMPER = "supply_air_damper_percentage_command"
REHEAT = "reheat_valve_percentage_command"


class ZoneController(TeamModule):
    FLAGS = {
        # Ví dụ: "zone_pi": False,
    }

    def command(self, obs, ctx: StepContext, continuous, discrete) -> None:
        p = self.policy
        for ctrl in p.ahu_controllers:
            if not ctrl["zone_obs_indices"]:
                continue  # AHU không có cảm biến zone nào: pid_water cũng bỏ qua
            for vav_id, obs_idx, action_indices in ctrl["zones"]:
                if not action_indices:
                    continue
                lo, hi = p._zone_band(obs, vav_id, ctx.low, ctx.high)
                temp = p._denormalize_zone_temp(obs[obs_idx])
                # > 0: zone lạnh hơn cận dưới; < 0: nóng hơn cận trên; 0: trong dải.
                zone_error = p._deadband_error(temp, lo, hi)

                damper = min(1.0, abs(zone_error) / p.zone_damper_full_k)
                if (i := action_indices.get(DAMPER)) is not None:
                    continuous[i] = 2.0 * damper - 1.0

                opening = min(1.0, max(0.0, zone_error) / p.REHEAT_FULL_K)
                if (i := action_indices.get(REHEAT)) is not None:
                    continuous[i] = 2.0 * opening - 1.0
