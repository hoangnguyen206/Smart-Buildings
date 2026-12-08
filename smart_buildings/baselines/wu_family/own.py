"""v6-own: thời gian làm ấm buổi sáng học online bằng RLS (cải tiến riêng của nhóm).

Ý tưởng (của Hưng, kế hoạch nhóm): CtrlX quyết định "khởi động muộn" cho từng nhóm AHU bằng
một ngưỡng CỐ ĐỊNH: 3 h trước giờ làm, nhóm nào có chênh trung bình tới cận dưới comfort
<= 6 K thì bỏ các ramp sưởi sớm và chỉ được gọi sưởi ở ramp 1 giờ cuối (khi cờ comfort_soon
bật). Ngưỡng 6 K là một con số chung cho mọi toà nhà và mọi thời tiết.

Ở đây mỗi nhóm AHU tự học, từ các buổi sáng đã qua, nó cần bao lâu để làm ấm:

    T_warm (giờ) = θ0 + θ1 · gap (K) + θ2 · (T_comfort_low − T_ngoài) / 10

    gap      chênh trung bình của nhóm tới cận dưới comfort lúc bắt đầu gọi sưởi
    T_warm   thời gian từ lúc cờ comfort_soon bật đến khi trung bình nhóm vào dải (−0,1 K)

θ ước lượng bằng RLS có hệ số quên (mặc định 0,97 ≈ nhớ ~1 tháng buổi sáng). Lúc cửa sổ
quyết định mở, nhóm được khởi động muộn nếu thời gian làm ấm dự đoán (tính với gap hiện tại
cộng phần nguội thêm dự kiến) không vượt quá thời lượng ramp cuối (đo được, thường 1 h).
Khi nhóm chưa có đủ MIN_SAMPLES buổi sáng, giữ đúng ngưỡng 6 K của CtrlX.

Sai số dự đoán từng buổi sáng (đo − dự đoán) được ghi vào `self.warmup_log`; đặt biến môi
trường WARMUP_LOG=<thư mục> để ghi ra file JSON (dùng cho report).
"""

from __future__ import annotations

import json
import os

import numpy as np

from .versions import CtrlXV7


class CtrlXOwn(CtrlXV7):
    """CtrlX v7 + cổng khởi động muộn học bằng RLS cho từng nhóm AHU."""

    name = "ctrlx_own"

    PARAMS = {
        **CtrlXV7.PARAMS,
        "rls_forget": 0.97,
        "rls_min_samples": 3,
        "rls_safety": 1.0,          # khởi động muộn nếu T_dự_đoán <= safety × thời lượng ramp cuối
        "rls_reach_tol_K": 0.1,
        "rls_max_wait_h": 4.0,      # chưa vào dải sau chừng này giờ: ghi nhận giá trị bị chặn
        "rls_min_gap_K": 0.3,       # buổi sáng nhóm gần như đã ấm: không đủ thông tin để học
        # --- exp27: thả sâu khi nhà trống dài, sàn "còn kịp làm ấm" tính từ chính mô hình RLS ---
        "deep_setback_enabled": False,
        "deep_floor": 262.0,        # sàn khi còn rất xa giờ làm (gần như thả trôi)
        "deep_safety": 1.3,         # nhân thời gian làm ấm dự đoán cho chắc
        "deep_buffer_h": 0.5,       # trừ hao trước giờ làm
    }

    N_FEAT = 3

    def reset(self):
        super().reset()
        p = {**type(self).PARAMS, **getattr(self, "PARAMS", {})}
        self._rls_lambda = float(p["rls_forget"])
        self._rls_min = int(p["rls_min_samples"])
        self._rls_safety = float(p["rls_safety"])
        self._reach_tol = float(p["rls_reach_tol_K"])
        self._max_wait = float(p["rls_max_wait_h"]) * 12.0
        self._min_gap = float(p["rls_min_gap_K"])
        n = len(self.groups)
        # Prior nhẹ: 0,25 h + 0,12 h/K — cỡ "3 kW đẩy không khí ~2,5 K mỗi bước" cộng nạp vỏ nhà.
        self._theta = np.tile(np.array([0.25, 0.12, 0.05]), (n, 1))
        self._P = np.stack([np.eye(self.N_FEAT) * 1.0 for _ in range(n)])
        self._samples = np.zeros(n, dtype=int)
        self._soon_prev = False
        self._soon_hours = 1.0         # thời lượng ramp cuối (giờ), cập nhật mỗi sáng
        self._track = None             # buổi sáng đang đo: {group: (step0, x, dự_đoán)}
        self._window_gap = None        # gap lúc mở cửa sổ, để ước lượng phần nguội thêm
        self._cool_rate = np.zeros(n)  # K/giờ nguội thêm từ lúc mở cửa sổ đến lúc gọi sưởi (EMA)
        self.warmup_log: list[dict] = []
        # exp27: sàn thả sâu. Sàn gốc (278 K của CtrlX) chỉ còn là dự phòng khi nhóm chưa học đủ.
        self._deep = bool(p["deep_setback_enabled"])
        self._fallback_floor = float(self.parameters["standby_minimum"])
        if self._deep:
            self._deep_floor = float(p["deep_floor"])
            self._deep_safety = float(p["deep_safety"])
            self._deep_buffer = float(p["deep_buffer_h"])
            self.parameters["standby_minimum"] = min(self._deep_floor, self._fallback_floor)

    # ------------------------------------------------------------------ helpers
    def _outside_mean(self, obs) -> float:
        if not self.outside_obs:
            return 290.0
        return float(np.mean([self._temperature(obs, i, "outside_air_temperature_sensor", 290.0)
                              for i in self.outside_obs]))

    def _rls_features(self, gap: float, outside: float) -> np.ndarray:
        return np.array([1.0, max(gap, 0.0), (self.comfort_band[0] - outside) / 10.0])

    def _rls_predict(self, g: int, gap: float, outside: float) -> float:
        return float(self._rls_features(gap, outside) @ self._theta[g])

    def _rls_update(self, g: int, x: np.ndarray, y: float) -> None:
        P, th, lam = self._P[g], self._theta[g], self._rls_lambda
        Px = P @ x
        k = Px / (lam + x @ Px)
        self._theta[g] = th + k * (y - x @ th)
        self._P[g] = (P - np.outer(k, Px)) / lam
        self._samples[g] += 1

    # ------------------------------------------------------------------ exp27: sàn còn kịp làm ấm
    def _hours_to_next_comfort(self, obs) -> float:
        """Số giờ tới lúc bắt đầu comfort của ngày làm việc kế tiếp (thứ Hai–Sáu)."""
        hour = self._hour(obs)
        weekday = self._weekday(obs)
        if weekday is None:
            return (self.start_hour - hour) % 24.0
        if weekday <= 4 and hour < self.start_hour:
            return self.start_hour - hour
        hours = 24.0 - hour + self.start_hour
        day = (weekday + 1) % 7
        while day >= 5:
            hours += 24.0
            day = (day + 1) % 7
        return hours

    def _recoverable_floor(self, obs, temperature) -> np.ndarray:
        """Sàn thấp nhất mà mỗi nhóm AHU vẫn làm ấm kịp tới giờ làm, theo mô hình RLS của v6.

        Mô hình v6:  T_warm = θ0 + θ1·gap + θ2·x,  x = (T_comfort_low − T_ngoài)/10.
        Đảo lại với thời gian còn lại H (đã trừ hao và chia hệ số an toàn):
            gap_max = (H/safety − θ0 − θ2·x) / θ1,   sàn = T_comfort_low − gap_max.
        Còn xa giờ làm (cuối tuần) thì gap_max lớn, sàn chạm deep_floor: nhà thả trôi.
        Càng gần giờ làm, sàn càng nâng lên theo đúng tốc độ làm ấm mà nhóm đã đo được.
        Nhóm chưa có đủ buổi sáng để học thì giữ sàn gốc (278 K).
        """
        floor = np.full(self.n_zones, self._fallback_floor)
        # Sau một đêm thường (nhà vừa có người hôm qua) sàn không vượt sàn gốc: buổi sáng để
        # nguyên cho cơ chế của v6. Chỉ sau quãng trống dài (cuối tuần, ngày lễ) sàn mới được
        # nâng quá 278 K để bắt đầu làm ấm sớm hơn các ramp 3 giờ cố định.
        long_setback = self.step_count - self._last_occupied_step > self.night_lift_long_steps
        cap = np.inf if long_setback else self._fallback_floor
        remaining = self._hours_to_next_comfort(obs)
        budget = max(remaining - self._deep_buffer, 0.0) / max(self._deep_safety, 1e-6)
        x = (self.comfort_band[0] - self._outside_mean(obs)) / 10.0
        for g, group in enumerate(self.groups):
            if not group.size or self._samples[g] < self._rls_min:
                continue
            th0, th1, th2 = self._theta[g]
            slope = max(float(th1), 0.02)        # ít nhất 0,02 h/K: chặn mô hình học ra hệ số ~0
            gap_max = (budget - float(th0) - float(th2) * x) / slope
            floor[group] = max(self._deep_floor, min(self.comfort_band[0] - gap_max, cap, self.comfort_band[0]))
        return floor

    def _band(self, obs, temperature):
        low, high, now = super()._band(obs, temperature)
        if self._deep and not now:
            floor = self._recoverable_floor(obs, temperature)
            recovery = max(1.0, float(self.parameters["recovery_steps"]))
            floor = np.minimum(floor, temperature + np.maximum((floor - temperature) / recovery, 0.0))
            low = np.maximum(low, floor)
            self._last_low = low.copy()
        return low, high, now

    # ------------------------------------------------------------------ quyết định
    def _lead_band(self, obs, low, temperature):
        remaining = (self.start_hour - self._hour(obs)) % 24.0
        in_window = remaining <= self.late_start_window_hours and self._comfort_day(obs, False)
        if in_window and self._late_start is None:
            gap = self.comfort_band[0] - temperature
            outside = self._outside_mean(obs)
            late = np.zeros(self.n_zones, dtype=bool)
            self._window_gap = np.zeros(len(self.groups))
            self._window_step = self.step_count
            for g, group in enumerate(self.groups):
                if not group.size:
                    continue
                gmean = float(np.mean(gap[group]))
                self._window_gap[g] = gmean
                if self._samples[g] < self._rls_min:
                    ok = gmean <= self.late_start_gap_K          # chưa đủ dữ liệu: cổng 6 K của CtrlX
                else:
                    extra = self._cool_rate[g] * max(remaining - self._soon_hours, 0.0)
                    pred = self._rls_predict(g, gmean + extra, outside)
                    ok = pred <= self._rls_safety * self._soon_hours
                late[group] = ok
            self._late_start = late
        return super()._lead_band(obs, low, temperature)

    # ------------------------------------------------------------------ đo và học
    def get_action(self, obs):
        action = super().get_action(obs)
        o = np.asarray(obs, dtype=float).reshape(-1)
        soon = bool(o[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else False
        now = bool(o[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else False
        temp = self._zone_temperatures(o)
        low = self.comfort_band[0]

        if soon and not now and not self._soon_prev and self._comfort_day(o, False):
            # Cờ comfort_soon vừa bật: bắt đầu đo thời gian làm ấm của mỗi nhóm.
            remaining = (self.start_hour - self._hour(o)) % 24.0
            self._soon_hours = 0.7 * self._soon_hours + 0.3 * max(remaining, 1.0 / 12.0)
            outside = self._outside_mean(o)
            self._track = {}
            for g, group in enumerate(self.groups):
                if not group.size:
                    continue
                gmean = float(np.mean(low - temp[group]))
                if self._window_gap is not None and self.step_count > self._window_step:
                    hours = (self.step_count - self._window_step) / 12.0
                    rate = max(gmean - self._window_gap[g], 0.0) / hours
                    self._cool_rate[g] = 0.7 * self._cool_rate[g] + 0.3 * rate
                if gmean < self._min_gap:
                    continue
                x = self._rls_features(gmean, outside)
                self._track[g] = (self.step_count, x, float(x @ self._theta[g]),
                                  bool(self._late_start[group].any()) if self._late_start is not None else False)
        self._soon_prev = soon and not now

        if self._track:
            for g in list(self._track):
                step0, x, pred, late = self._track[g]
                group = self.groups[g]
                waited = self.step_count - step0
                reached = float(np.mean(temp[group])) >= low - self._reach_tol
                if reached or waited >= self._max_wait:
                    y = waited / 12.0
                    self.warmup_log.append({"step": self.step_count, "group": g, "gap": float(x[1]),
                                            "dT_out_10": float(x[2]), "pred_h": pred, "meas_h": y,
                                            "censored": not reached, "late_start": late,
                                            "n_before": int(self._samples[g])})
                    self._rls_update(g, x, y)
                    del self._track[g]
        return action

    def __del__(self):
        out = os.environ.get("WARMUP_LOG")
        if out and getattr(self, "warmup_log", None):
            try:
                os.makedirs(out, exist_ok=True)
                path = os.path.join(out, f"warmup_{id(self)}.json")
                with open(path, "w") as f:
                    json.dump(self.warmup_log, f)
            except Exception:
                pass
