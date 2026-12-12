"""Module AHU + NƯỚC NÓNG (Duy).

Mỗi bước quyết định cho từng AHU: bật/tắt, nhiệt độ gió cấp, áp tĩnh, hồi lưu;
và cho hệ nước nóng: nhiệt độ nước, áp bơm, bật/tắt bơm.
Chỉ được ghi vào temp/pressure/recirculation/water indices và toàn bộ `discrete`;
ghi vào damper/reheat của zone sẽ bị khung chặn.

Hook:
  command(obs, ctx, continuous, discrete)
      Gọi SAU module zone, nên có thể đọc damper/reheat zone vừa đặt trong `continuous`.

Mặc định đang giống hệt pid_water: mỗi AHU chạy PID theo nhiệt độ trung bình các zone nó phục vụ,
tắt khi các zone nằm trong dải; áp tĩnh tỉ lệ |u|; economizer; nước nóng reset theo nhu cầu.

Kế hoạch (mục 4 file kế hoạch):
  Tham khảo (bài 1): giữ AHU đã bật để làm mát chạy ít nhất 24 h; áp tĩnh tối thiểu trong giờ làm;
                     nhiệt độ gió cấp theo trung vị nhu cầu các zone.
  Cải tiến riêng:    làm mát trước vào giờ điện rẻ / ít carbon.
Mỗi kỹ thuật: thêm 1 cờ vào FLAGS (mặc định False), code trong `if self.flag(...)`.

Giá trị action: [-1, 1]. Gió cấp: -1 = 285 K, +1 = 305 K. Áp tĩnh: -1 = 0 Pa, +1 = 2000 Pa
(simulator giữ sàn 200 Pa khi AHU chạy). Hồi lưu: +1 = 100 % (simulator chặn ở 70 %).
`discrete[ctrl["run_discrete_idx"]]` = 1 bật AHU; `discrete[p.water_discrete_idx]` = 1 bật bơm.
"""

from __future__ import annotations

import numpy as np

from smart_buildings.baselines.team_common import StepContext, TeamModule


class Plant(TeamModule):
    FLAGS = {
        # v1 (ZT Best _CoolingHoldPolicy): AHU đã bật để làm mát thì giữ chạy đủ 288 bước (24 h)
        "plant_cool_hold": False,
        # v1 (ZT Best _ZonePIPolicy): trong giờ PI bật mọi AHU, bơm, và cấp đủ nước nóng cho reheat
        "plant_pi_support": False,
        # v2 (ZT Best _DemandSatPolicy): gió cấp theo trung vị nhu cầu PI các zone của AHU
        "plant_median_supply": False,
        # v2 (ZT Best PRESSURE_MIN_ALL): trong giờ PI mọi AHU đang chạy ở áp tĩnh tối thiểu
        "plant_min_pressure": False,
    }

    HOLD_STEPS = 288
    FORCED_SAT = -0.7       # gió cấp của AHU bị ép bật (~15 °C)
    FORCED_PRESSURE = -1.0  # áp tĩnh của AHU bị ép bật (sàn 200 Pa)
    COLD_SAT = -0.7         # gió cấp khi trung vị nhu cầu là làm mát

    def __init__(self, policy):
        super().__init__(policy)
        n = len(policy.ahu_controllers)
        self._on_steps = [0] * n
        self._last_on: list = [None] * n

    def command(self, obs, ctx: StepContext, continuous, discrete) -> None:
        p = self.policy
        low, high = ctx.low, ctx.high
        any_heating = False
        any_active = False
        # Nỗ lực sưởi của từng AHU đang chạy; reset nước nóng (p._water_fraction) đọc biến này.
        p._last_efforts = []

        # Mặc định mọi AHU hồi lưu tối đa; vòng lặp dưới ghi đè AHU nào nó quyết định.
        for idx in p.recirculation_indices:
            continuous[idx] = 1.0

        for i, ctrl in enumerate(p.ahu_controllers):
            if not ctrl["zone_obs_indices"]:
                continue

            # > 0: các zone cần sưởi; < 0: cần làm mát; 0: trong dải.
            error = p._ahu_error(obs, ctrl, low, high)
            state = p.pid_state[i]

            if error == 0.0:  # trong dải: tắt AHU
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                continuous[ctrl["temp_idx"]] = -1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0
                discrete[ctrl["run_discrete_idx"]] = 0
                continue

            state["integral"] = float(
                np.clip(state["integral"] + error, -p.integral_limit, p.integral_limit)
            )
            derivative = error - state["prev_error"]
            state["prev_error"] = error
            u = float(np.clip(
                p.kp * error + p.ki * state["integral"] + p.kd * derivative, -1.0, 1.0))

            continuous[ctrl["temp_idx"]] = u
            p._last_efforts.append(u)
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = float(np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0))
            discrete[ctrl["run_discrete_idx"]] = 1
            if ctrl.get("recirc_idx") is not None:
                continuous[ctrl["recirc_idx"]] = p._recirculation(obs, ctrl, u, low, high)

            any_active = True
            if error > 0:
                any_heating = True

        self._command_water(obs, ctx, continuous, discrete, any_active, any_heating)

        forced: list[int] = []
        if ctx.notes.get("sup.pi_active") and self.flag("plant_pi_support"):
            forced = self._pi_support(ctx, continuous, discrete)
        if ctx.notes.get("sup.pi_active") and self.flag("plant_median_supply"):
            self._median_supply(ctx, continuous, discrete)
        if self.flag("plant_cool_hold"):
            self._cooling_hold(continuous, discrete, forced)

    # ------------------------------------------------------------------ kỹ thuật ZT Best
    def _pi_support(self, ctx, continuous, discrete) -> list[int]:
        p = self.policy
        max_heat = ctx.notes.get("zone.max_heat", 0.0)
        # Reheat của zone cần nước nóng kể cả khi không vòng AHU nào đòi sưởi.
        if p.water_temp_idx is not None and max_heat > 0:
            continuous[p.water_temp_idx] = max(continuous[p.water_temp_idx],
                                               np.float32(2.0 * max_heat - 1.0))
            if p.water_pressure_idx is not None:
                continuous[p.water_pressure_idx] = 1.0
        if self.flag("plant_min_pressure"):
            for ctrl in p.ahu_controllers:
                if ctrl["pressure_idx"] is not None and discrete[ctrl["run_discrete_idx"]]:
                    continuous[ctrl["pressure_idx"]] = -1.0
        forced = []
        for i, ctrl in enumerate(p.ahu_controllers):
            if ctrl["zone_obs_indices"] and not discrete[ctrl["run_discrete_idx"]]:
                forced.append(i)
                discrete[ctrl["run_discrete_idx"]] = 1
                continuous[ctrl["temp_idx"]] = self.FORCED_SAT
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = self.FORCED_PRESSURE
        if 0 <= p.water_discrete_idx < p.n_discrete:
            discrete[p.water_discrete_idx] = 1
        return forced

    def _median_supply(self, ctx, continuous, discrete) -> None:
        p = self.policy
        zone_u = ctx.notes.get("zone.u", {})
        for ctrl in p.ahu_controllers:
            us = [zone_u[v] for v, _, _ in ctrl["zones"] if v in zone_u]
            if not us or not discrete[ctrl["run_discrete_idx"]]:
                continue
            d = float(np.quantile(us, 0.5))
            # Trung vị > 0: đa số zone cần làm mát -> gió cấp lạnh; ngược lại gió ấm nhất.
            continuous[ctrl["temp_idx"]] = np.float32(self.COLD_SAT if d > 0 else 1.0)

    def _cooling_hold(self, continuous, discrete, forced: list[int]) -> None:
        p = self.policy
        for i, ctrl in enumerate(p.ahu_controllers):
            if not ctrl["zone_obs_indices"]:
                continue
            run = ctrl["run_discrete_idx"]
            idx = [j for j in (ctrl["temp_idx"], ctrl["pressure_idx"], ctrl.get("recirc_idx"))
                   if j is not None]
            # Lần chạy trước là làm mát (gió cấp < tâm) và chưa đủ 24 h: giữ chạy với lệnh cũ.
            if (not discrete[run] and 0 < self._on_steps[i] < self.HOLD_STEPS
                    and self._last_on[i][0] < 0):
                discrete[run] = 1
                continuous[idx] = self._last_on[i]
            if discrete[run]:
                self._on_steps[i] += 1
                self._last_on[i] = continuous[idx].copy()
            else:
                self._on_steps[i] = 0
        # AHU bị ép bật trong giờ PI không phải lần chạy làm mát: không cho giữ kéo dài.
        for i in forced:
            if self._last_on[i] is not None:
                self._last_on[i][0] = 0.0

    def _command_water(self, obs, ctx, continuous, discrete, any_active, any_heating) -> None:
        p = self.policy
        if p.water_pressure_idx is not None:
            continuous[p.water_pressure_idx] = 1.0 if any_active else -1.0
        if 0 <= p.water_discrete_idx < p.n_discrete:
            discrete[p.water_discrete_idx] = 1 if any_active else 0
        if p.water_temp_idx is None:
            return

        # Reset nhiệt độ nước nóng theo nhu cầu (PIDWaterResetPolicy).
        shortfall = p._heating_shortfall(obs, ctx.low, ctx.high)
        if shortfall > p.RESET_DEADBAND_K:
            p._water_integral += p.RESET_INTEGRAL_GAIN * (shortfall - p.RESET_DEADBAND_K)
        else:
            p._water_integral *= p.RESET_INTEGRAL_DECAY
        p._water_integral = float(np.clip(p._water_integral, 0.0, 1.0))

        if not any_heating:
            continuous[p.water_temp_idx] = -1.0  # không AHU nào sưởi: để nước nguội
            return
        frac = p._water_fraction(shortfall)
        continuous[p.water_temp_idx] = 2.0 * frac - 1.0
