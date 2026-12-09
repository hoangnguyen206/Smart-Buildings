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
        "regime_override": {},           # thí nghiệm: ghi đè hằng số của cả hai bộ (mild/cold) của nền
    }

    def __init__(self, building_meta_data, action_spec=None):
        self.own = {**self.OWN, **json.loads(os.environ.get("HBD_OWN_PARAMS") or "{}")}
        params = copy.deepcopy(REGIME_PARAMS)
        for regime in ("mild", "cold"):
            params[regime].update(self.own["regime_override"])
        RegimeHBD.__init__(self, building_meta_data, action_spec, params)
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

    # ------------------------------------------------------------------ targets
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if self._occupied(obs):
            self._last_occupied_k = self.k
        self._measure(estimate, low, now, engaged, hour, day)
        # Chưa đo được buổi sáng làm ấm thật nào (khí hậu ôn hoà): giữ nguyên HBD.
        if not self.own["recover_floor_enabled"] or now or (self._rate_n == 0 and not self.own["recover_use_prior"]):
            return low, high, now, engaged
        long_setback = (self.k - self._last_occupied_k) > float(self.own["long_setback_h"]) * 12.0
        if not long_setback:
            return low, high, now, engaged
        wait = self._hours_to_start(hour, day)
        if wait >= 98.0:                       # HBD's "no comfort day tomorrow": still far away
            return low, high, now, engaged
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
                "floor_steps": self._floor_steps}
