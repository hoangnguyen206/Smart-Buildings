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

import numpy as np

from smart_buildings.baselines.team_common import StepContext, TeamModule

DAMPER = "supply_air_damper_percentage_command"
REHEAT = "reheat_valve_percentage_command"


class ZoneController(TeamModule):
    FLAGS = {
        # v1 (ZT Best _ZonePIPolicy): PI riêng từng zone trong giờ PI (cần sup_pi_hours)
        "zone_pi": False,
        # v2 (ZT Best _APResearchPolicy): dịch mục tiêu về mép rẻ theo EMA đầu ra PI
        "zone_shift": False,
        "zone_shift_k": 0.6,    # dịch tối đa (K); ZT Best: 0,6
    }

    KP = 0.1
    KI = 0.005
    MIN_DAMPER = 0.1
    SHIFT_EMA_STEPS = 144   # EMA đầu ra PI của zone
    SHIFT_FULL_U = 0.2      # |EMA u| để dịch hết zone_shift_k

    def __init__(self, policy):
        super().__init__(policy)
        self._integral: dict[str, float] = {}
        self._u_ema: dict[str, float] = {}

    def command(self, obs, ctx: StepContext, continuous, discrete) -> None:
        p = self.policy
        pi_active = bool(self.flag("zone_pi") and ctx.notes.get("sup.pi_active"))
        # Kênh cho module plant: đầu ra PI từng zone và nhu cầu sưởi lớn nhất.
        ctx.notes["zone.u"] = {}
        ctx.notes["zone.max_heat"] = 0.0
        for ctrl in p.ahu_controllers:
            if not ctrl["zone_obs_indices"]:
                continue  # AHU không có cảm biến zone nào: pid_water cũng bỏ qua
            if pi_active:
                self._command_pi(obs, ctx, ctrl, continuous)
                continue
            for vav_id, obs_idx, action_indices in ctrl["zones"]:
                self._integral[vav_id] = 0.0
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

        if pi_active and self.flag("zone_shift"):
            for v, u in ctx.notes["zone.u"].items():
                prev = self._u_ema.get(v, u)
                self._u_ema[v] = prev + (u - prev) / self.SHIFT_EMA_STEPS

    # ------------------------------------------------------------------ PI từng zone
    def _target(self, obs, ctx: StepContext, vav_id: str, lo: float, hi: float) -> float:
        p = self.policy
        target = 0.5 * (lo + hi)
        # Thời tiết mát (chế độ lạnh thích nghi): nhắm thấp hơn tâm dải khi ngoài trời lạnh hơn.
        cold_shift = ctx.notes.get("sup.cold_shift_k", 0.0)
        if cold_shift > 0:
            outside = p.outside_kelvin_first(obs)
            if outside is not None and outside < target:
                target -= min(cold_shift, 0.4 * (hi - lo))
        if not self.flag("zone_shift"):
            return target
        ema = self._u_ema.get(vav_id)
        if ema is None:
            return target
        frac = float(np.clip(ema / self.SHIFT_FULL_U, -1.0, 1.0))
        shift = min(float(self.flag("zone_shift_k")), 0.4 * (hi - lo)) * frac
        return float(np.clip(target + shift, lo + 0.3, hi - 0.3))

    def _command_pi(self, obs, ctx: StepContext, ctrl, continuous) -> None:
        p = self.policy
        lo_c, hi_c = p.comfort_temp_window
        for vav_id, obs_idx, action_indices in ctrl["zones"]:
            if not action_indices:
                continue
            lo, hi = p._zone_band(obs, vav_id, lo_c, hi_c)
            # Trước giờ có người, cảm biến vẫn báo dải eco: nhắm dải comfort.
            if hi - lo > (hi_c - lo_c) + 1e-6:
                lo, hi = lo_c, hi_c
            err = p._denormalize_zone_temp(obs[obs_idx]) - self._target(obs, ctx, vav_id, lo, hi)
            integral = self._integral.get(vav_id, 0.0)
            u_raw = self.KP * err + self.KI * integral
            # Chống wind-up: chỉ tích phân khi chưa bão hoà (hoặc khi sai số kéo ra khỏi bão hoà).
            if abs(u_raw) < 1.0 or np.sign(err) != np.sign(u_raw):
                limit = 1.0 / self.KI
                integral = float(np.clip(integral + err, -limit, limit))
            self._integral[vav_id] = integral
            # u > 0: zone nóng, cần làm mát; u < 0: zone lạnh, cần sưởi.
            u = float(np.clip(self.KP * err + self.KI * integral, -1.0, 1.0))
            ctx.notes["zone.max_heat"] = max(ctx.notes["zone.max_heat"], -u)
            ctx.notes["zone.u"][vav_id] = u
            damper = self.MIN_DAMPER + (1.0 - self.MIN_DAMPER) * abs(u)
            reheat = max(0.0, -u)
            if (i := action_indices.get(DAMPER)) is not None:
                continuous[i] = 2.0 * damper - 1.0
            if (i := action_indices.get(REHEAT)) is not None:
                continuous[i] = 2.0 * reheat - 1.0
