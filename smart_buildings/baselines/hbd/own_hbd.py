"""Cải tiến của nhóm trên nền Heat-Balance Dispatch (nền tham khảo thứ hai).

Nền: `TunedPolicy` (regime.py, notebook công khai alifeofavibecoder, trên HeatBalanceDispatchPolicy
của nmindui). Phần dưới đây do nhóm viết, mỗi cơ chế một cờ; tắt hết cờ thì giống hệt nền.

Cơ chế R (`recover_floor_enabled`) — sàn "còn kịp làm ấm" sau quãng trống dài.
    Đây là ý tưởng exp27 của nhóm (trên CtrlX: −1,1 % LB) chuyển sang nền HBD.
    Nhận xét (bench 10 ngày): khi nhà trống, HBD tắt hẳn AHU (không có sàn chống lạnh), nên sau
    cuối tuần ở xứ lạnh nhà nguội rất sâu, thời gian làm ấm tối đa 3 giờ không đủ và sáng thứ Hai
    phạt comfort rất nặng (fairbanks_1: phạt comfort ngày thứ Hai 0,0103 so với 0,0024 của exp29).
    Cách làm:
      * Mỗi buổi sáng làm ấm thật (chênh trung bình tới cận dưới comfort > 2 K lúc bắt đầu), đo tốc độ
        làm ấm đạt được  r = (chênh_đầu − chênh_cuối) / số_giờ  (K/giờ), làm mượt qua các buổi sáng.
      * Chưa đo được buổi sáng nào như vậy (khí hậu ôn hoà) thì không làm gì.
      * Trong quãng trống dài (> 24 giờ không ai trong nhà), với H giờ còn lại tới giờ làm kế tiếp,
        sàn của mỗi zone là  T_comfort_thấp − r · (H − buffer) / safety,  không thấp hơn `floor_min_K`.
        Xa giờ làm (thứ Bảy) sàn rất thấp, nhà vẫn thả trôi; gần sáng thứ Hai sàn nâng dần đúng theo
        tốc độ làm ấm đã đo, nên tới giờ làm nhà kịp ấm.
      * Zone nào xuống dưới sàn thì bật bộ dispatch của HBD (engaged) với cận dưới = sàn.
    Sau một đêm thường (có người hôm trước) không đổi gì.
"""

from __future__ import annotations

import json
import os

import numpy as np

import copy

from .regime import REGIME_PARAMS, RegimeHBD, TunedPolicy


class HBDOwn(TunedPolicy):
    """TunedPolicy + các cơ chế của nhóm (mặc định bật)."""

    OWN = {
        "recover_floor_enabled": True,
        "recover_safety": 1.3,
        "recover_buffer_h": 0.5,
        "recover_rate_prior_Kph": 2.0,
        "recover_min_gap_K": 2.0,
        "floor_min_K": 262.0,
        "long_setback_h": 24.0,
        "recover_use_prior": False,      # True: dùng tốc độ tiên nghiệm trước buổi sáng đo đầu tiên
        "recover_prior_gate_c": None,
        "recover_beyond_lead": False,
        "recover_min_lead_scale": 0.0,
        "recover_cold_only": False,      # R4: chỉ bật khi nền đang ở chế độ "cold" (EMA nhiệt độ ngoài < −16 °C)   # R3: chỉ bật khi HBD đã tự học lead dài (≥ ngưỡng) = sưởi bị giới hạn công suất    # R2: chỉ đặt sàn khi còn xa hơn tầm làm ấm tối đa của HBD (LEAD_MAX)    # chỉ dùng tiên nghiệm khi nhiệt độ ngoài (EMA 24 h) < ngưỡng (°C)
        # --- cơ chế L: giờ bắt đầu sưởi buổi sáng theo mô hình RLS của v6, từng nhóm AHU ---
        "recover_gate_c": None,          # R5: chỉ bật R khi EMA 24 h nhiệt độ ngoài < ngưỡng (°C); None = không gác
        "lead_rls_enabled": False,
        "lead_forget": 0.97,
        "lead_min_samples": 2,
        "lead_safety": 1.1,
        "lead_buffer_h": 0.25,
        "lead_reach_tol_K": 0.15,
        "lead_max_track_h": 5.0,
        "regime_override": {},
        # --- tham khảo CPU-B Occupancy (Viet1004), viết lại cho phương trình HBD ---
        "fine_grid": False,              # lưới nhiệt độ gió cấp 0,5 K (41 mức) và 6 mức hồi gió thay cho 10 × 4
        "two_pass": False,               # tính lại nhiệt độ gió hồi bằng lưu lượng của chính ứng viên tốt nhất
        "water_demand": False,           # nước nóng: mức thấp nhất còn cấp đủ nhiệt cho coil đói nhất (không vượt ACTIVE+…)
        "water_dp_target_bar": 8.0,
        "water_margin_K": 2.0,           # thí nghiệm: ghi đè hằng số của cả hai bộ (mild/cold) của nền
    }

    def __init__(self, building_meta_data, action_spec=None):
        self.own = {**self.OWN, **json.loads(os.environ.get("HBD_OWN_PARAMS") or "{}")}
        params = copy.deepcopy(REGIME_PARAMS)
        for regime in ("mild", "cold"):
            params[regime].update(self.own["regime_override"])
        RegimeHBD.__init__(self, building_meta_data, action_spec, params)
        if self.own["fine_grid"]:
            setpoints = np.arange(285.0, 305.01, 0.5)
            recirc = np.array([0.70, 0.55, 0.40, 0.25, 0.10, 0.0])
            p, s, r = np.meshgrid(self.PRESSURES, setpoints, recirc, indexing="ij")
            self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
        self._own_reset()

    def reset(self):
        super().reset()
        self._own_reset()

    def _own_reset(self):
        self._rate = float(self.own["recover_rate_prior_Kph"])
        self._rate_n = 0
        self._last_occupied_k = -10 ** 9      # episode starts on a Sunday: a long setback
        self._morning = None                   # (k0, gap0) of the recovery being measured
        self._floor_steps = 0
        # cơ chế L
        ng = len(self.members)
        self._th = np.tile(np.array([0.2, 0.11, 0.0]), (ng, 1))    # prior = công thức lead của HBD
        self._P = np.tile(np.eye(3) * 10.0, (ng, 1, 1))
        self._n = np.zeros(ng, dtype=int)
        self._started = np.zeros(ng, dtype=bool)
        self._track = {}                                            # g -> (k0, x)
        self._lead_log = []

    # ------------------------------------------------------------------ helpers
    def _occupied(self, obs) -> bool:
        if self.count_col is None:
            return True
        count = float(obs[self.count_col])
        return bool(np.isfinite(count) and count > 0.5)

    def _measure(self, estimate, low, now, engaged, hour, day):
        """Đo tốc độ làm ấm của mỗi buổi sáng (từ lúc HBD bắt đầu làm ấm tới giờ làm)."""
        gap = float(np.mean(np.maximum(self.comfort[0] - estimate, 0.0)))
        if not now and engaged and self._morning is None and self._hours_to_start(hour, day) < 4.0:
            self._morning = (self.k, gap)
        if now and self._morning is not None:
            k0, gap0 = self._morning
            hours = (self.k - k0) / 12.0
            if gap0 >= float(self.own["recover_min_gap_K"]) and hours >= 0.25:
                rate = float(np.clip((gap0 - gap) / hours, 0.3, 10.0))
                self._rate = rate if self._rate_n == 0 else 0.7 * self._rate + 0.3 * rate
                self._rate_n += 1
            self._morning = None

    def _prior_ok(self) -> bool:
        """Trước buổi sáng đo đầu tiên: chỉ dùng tốc độ tiên nghiệm khi được bật và (nếu có ngưỡng) trời đủ lạnh."""
        if not self.own["recover_use_prior"]:
            return False
        gate = self.own["recover_prior_gate_c"]
        if gate is None:
            return True
        ema = getattr(self, "outside_ema", None)
        return ema is not None and ema < 273.15 + float(gate)

    # ------------------------------------------------------------------ cơ chế L
    def _outside_now(self, obs) -> float:
        ema = getattr(self, "outside_ema", None)
        return float(ema) if ema is not None else 283.0

    def _lead_x(self, gap: float, outside: float) -> np.ndarray:
        return np.array([1.0, max(gap, 0.0), (self.comfort[0] - outside) / 10.0])

    def _lead_learn(self, estimate, cl):
        """Đo thời gian làm ấm thật của mỗi nhóm (từ lúc bắt đầu sưởi hết sức tới khi vào dải)."""
        for g in list(self._track):
            k0, x = self._track[g]
            group = self.members[g]
            hours = (self.k - k0) / 12.0
            reached = float(np.max(cl[group] - estimate[group])) <= float(self.own["lead_reach_tol_K"])
            if reached or hours >= float(self.own["lead_max_track_h"]):
                P, th, lam = self._P[g], self._th[g], float(self.own["lead_forget"])
                Px = P @ x
                k = Px / (lam + x @ Px)
                self._lead_log.append((g, float(x @ th), hours, bool(reached)))
                self._th[g] = th + k * (hours - x @ th)
                self._P[g] = (P - np.outer(k, Px)) / lam
                self._n[g] += 1
                del self._track[g]

    def _lead(self, obs, estimate, low, high, now, engaged, hour, day):
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        cl = self.comfort[0] + margin
        ch = self.comfort[1] - margin
        self._lead_learn(estimate, cl)
        if now:
            self._started[:] = False
            return low, high, engaged
        wait = self._hours_to_start(hour, day)
        if wait >= 98.0 or wait > 8.0:
            self._started[:] = False
            return low, high, engaged
        outside = self._outside_now(obs)
        low, high = low.copy(), high.copy()
        idle_low = self.comfort[0] - self.SETBACK_COLD
        idle_high = self.comfort[1] + self.SETBACK_WARM
        any_started = False
        for g, group in enumerate(self.members):
            if not group.size or np.any(estimate[group] > ch[group]):
                continue                                   # cần làm mát: để nguyên HBD
            if self._n[g] < int(self.own["lead_min_samples"]):
                if engaged and not self._started[g]:       # chưa đủ mẫu: theo giờ bắt đầu của HBD
                    self._started[g] = True
                    gap = float(np.max(cl[group] - estimate[group]))
                    if gap > 0.3:
                        self._track[g] = (self.k, self._lead_x(gap, outside))
                if self._started[g]:
                    low[group], high[group] = cl[group], ch[group]
                    any_started = True
                continue
            gap = float(np.max(cl[group] - estimate[group]))
            if not self._started[g]:
                need = float(np.clip(self._lead_x(gap, outside) @ self._th[g], 0.1, 6.0))
                if wait <= float(self.own["lead_safety"]) * need + float(self.own["lead_buffer_h"]):
                    self._started[g] = True
                    if gap > 0.3:
                        self._track[g] = (self.k, self._lead_x(gap, outside))
            if self._started[g]:
                low[group], high[group] = cl[group], ch[group]
                any_started = True
            else:
                low[group], high[group] = idle_low, idle_high
        if any_started:
            return low, high, True
        return low, high, engaged and not np.all(self._n >= int(self.own["lead_min_samples"]))

    # ------------------------------------------------------- dispatch / water
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if self.own["two_pass"] and plan["run"]:
            saved = self.last_flow[group].copy()
            self.last_flow[group] = np.maximum(plan["conductance"] / self.AIR_WK, 1e-3)
            plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
            self.last_flow[group] = saved
        if self.own["water_demand"]:
            self._coil_need[group] = plan["coil"]
            self._coil_supply[group] = plan["supply"]
        return plan

    def _decide(self, obs):
        if self.own["water_demand"]:
            self._coil_need = np.zeros(self.nz)
            self._coil_supply = np.full(self.nz, 290.0)
        action = super()._decide(obs)
        if self.own["water_demand"] and self.water_slot and self.heat_clock == 0 and self.k > self.boost_until:
            # nhiệt độ nước thấp nhất để coil đói nhất nhận đủ nhiệt ở áp bơm mục tiêu
            dp = float(self.own["water_dp_target_bar"])
            need = self._coil_supply + self._coil_need / (self.COIL_WK * np.sqrt(dp))
            target = float(np.max(need[self._coil_need > 1.0])) + float(self.own["water_margin_K"]) \
                if np.any(self._coil_need > 1.0) else self.HOT_WATER_IDLE
            target = float(np.clip(target, self.HOT_WATER_IDLE, self.HOT_WATER_BOOST))
            action["continuous_action"][self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", target, 310.0, 350.0)
        return action

    # ------------------------------------------------------------------ targets
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if self._occupied(obs):
            self._last_occupied_k = self.k
        if self.own["lead_rls_enabled"]:
            low, high, engaged = self._lead(obs, estimate, low, high, now, engaged, hour, day)
        self._measure(estimate, low, now, engaged, hour, day)
        # Chưa đo được buổi sáng làm ấm thật nào (khí hậu ôn hoà): giữ nguyên HBD.
        if not self.own["recover_floor_enabled"] or now or (self._rate_n == 0 and not self._prior_ok()):
            return low, high, now, engaged
        if self.own["recover_cold_only"] and getattr(self, "regime", "mild") != "cold":
            return low, high, now, engaged
        gate = self.own["recover_gate_c"]
        if gate is not None:
            ema = getattr(self, "outside_ema", None)
            if ema is None or ema >= 273.15 + float(gate):
                return low, high, now, engaged
        if self.lead_scale < float(self.own["recover_min_lead_scale"]):
            return low, high, now, engaged
        long_setback = (self.k - self._last_occupied_k) > float(self.own["long_setback_h"]) * 12.0
        if not long_setback:
            return low, high, now, engaged
        wait = self._hours_to_start(hour, day)
        if wait >= 98.0:                       # HBD's "no comfort day tomorrow": still far away
            return low, high, now, engaged
        if self.own["recover_beyond_lead"] and wait <= self.LEAD_MAX_HOURS * max(self.lead_scale, 1.0):
            return low, high, now, engaged     # trong tầm làm ấm của HBD: để HBD tự lo
        budget = max(wait - float(self.own["recover_buffer_h"]), 0.0) / float(self.own["recover_safety"])
        floor = max(self.comfort[0] - self._rate * budget, float(self.own["floor_min_K"]))
        floor = min(floor, self.comfort[0])
        below = estimate < floor
        if not np.any(below):
            return low, high, now, engaged
        self._floor_steps += 1
        if engaged:
            return np.maximum(low, floor), high, now, True
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        return np.full(self.nz, floor), idle_high, now, True

    def experiment_diagnostics(self):
        base = super().experiment_diagnostics() if hasattr(super(), "experiment_diagnostics") else {}
        return {**base, "recover_rate_Kph": self._rate, "recover_mornings": self._rate_n,
                "floor_steps": self._floor_steps, "lead_mornings": int(self._n.sum()),
                "lead_theta": str(np.round(self._th.mean(axis=0), 3).tolist()),
                "lead_err_h": float(np.mean([abs(p - m) for _, p, m, _ in self._lead_log[-20:]])) if self._lead_log else 0.0}
