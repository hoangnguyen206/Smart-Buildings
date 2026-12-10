"""exp36 — ZoneTwin: policy điều khiển HVAC do nhóm tự viết hoàn toàn (không dùng code tham khảo).

Ý tưởng: mỗi vùng có một "bản sao số" (digital twin) nhỏ, học online, dùng để quyết định mỗi bước.

Mô hình (đo trên bộ mô phỏng: cảm biến trễ 1 bước, gió lớn bão hoà trong 1 bước, tường trả lại ~95 % nhiệt):
    y⁺ − y = a·(y − y⁻) + b·h(y⁺) + c·h⁻(y) + d·(Tout − y) + e·occ + f
    h = (lưu lượng·(T gió cấp − y_sau) + nhiệt van)/1000      [kW, dạng ẩn: ổn định cả khi gió rất lớn]
ARX bậc 2 dạng ẩn, khởi tạo từ diện tích sàn đọc trong zone_map, học bằng RLS + bộ quan sát nhiễu nhanh.

Bản sao dùng cho:
  1. Ước lượng nhiệt độ 2 bước tới (hành động bây giờ chỉ hiện ở số đọc 2 bước sau).
  2. Điều phối: với mỗi AHU thử lưới (nhiệt độ gió cấp × tỉ lệ hồi gió, hoặc TẮT), tính lưu lượng, áp suất, van gió
     và van sưởi lại từng vùng, chọn phương án rẻ nhất theo đúng trọng số hàm thưởng (đo trực tiếp: 1 W điện đắt
     ≈ 1,85 W gas; tiện nghi = 0,6 × thiếu hụt năng suất/số vùng, lệch còn kéo dài nên nhân "persist" bước).
  3. Khởi động sáng theo từng vùng: cận dưới/trên đi theo đường dốc kết thúc lúc mở cửa; tốc độ dốc mỗi vùng tự
     chỉnh theo độ trễ đo được mỗi sáng.
Ngoài ra: phát hiện ngày nghỉ / nhà trống từ cảm biến số người, nhiệt độ nước nóng theo nhu cầu, giới hạn lưu lượng
sưởi ở mức có ích (vượt mức van nước nung được tới trần xả 308 K thì thêm gió lạnh chỉ làm mất nhiệt).

Chỉ dùng metadata và quan sát hiện tại/quá khứ. Tham số đặt từ vật lý (vài giá trị chọn bằng bench 10 ngày trên
vài kịch bản dev), ghi đè được qua biến môi trường ZONE_TWIN_PARAMS (JSON) để làm ablation.
"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np


def _natural(text):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(text))]


class ZoneTwin:
    # ---- hằng số vật lý của bộ mô phỏng (mã nguồn công khai của starter kit) ----
    DT = 300.0
    AIR = 1.2 * 1006.0                 # J/(m3 K)
    WATER_PER_VALVE = 4180.0 * 1000.0 * 0.108 / 3600.0   # W/K nước qua một van mở hết ở 1 bar
    DISCHARGE_MAX = 308.15
    DESIGN_P = 2000.0
    P_MIN = 200.0
    DAMPER_MIN = 0.10
    RECIRC_MAX = 0.70
    FAN_EFF = 0.90
    COP = 3.5
    DP_MAX = 20.0
    AHU_MAX_FLOW = 20.0                # m3/s, trần lưu lượng mỗi AHU

    # ---- tham số (đặt từ vật lý, có thể ghi đè) ----
    P = {
        "margin": 0.05,            # K, đệm trong dải tiện nghi khi có người
        "setback_cold": 25.0,      # K dưới cận dưới khi nhà trống (gần như không giữ sàn: giờ trống không tính tiện nghi)
        "setback_warm": 10.0,      # K trên cận trên khi nhà trống
        "lam": 0.998,              # hệ số quên RLS
        "warm_rate": 8.0,          # K/h, tốc độ làm ấm buổi sáng ban đầu (tự chỉnh từng vùng)
        "cool_rate": 3.0,          # K/h, tốc độ làm mát buổi sáng ban đầu
        "check_after_h": 0.0,      # kiểm tra độ trễ buổi sáng ngay khi mở cửa (bước đầu có người)
        "late_K": 0.2,             # vùng lệch quá ngần này lúc kiểm tra thì coi là trễ
        "sigma_pad": 0.0,          # đệm = sigma_pad × độ lệch chuẩn sai số dự báo
        "start_buffer_h": 0.0,
        "empty_confirm_steps": 8,  # 40 phút không có người trong giờ làm việc -> coi là trống
        "water_idle": 310.0, "water_mid": 325.0, "water_high": 345.0,
        "comfort_scale": 1.0,      # nhân trọng số tiện nghi
        "setback_weight": 0.5,     # trọng số giữ dải khi nhà trống (so với tiện nghi)
        "persist_steps": 12.0,     # một độ lệch nhiệt được tính như kéo dài ngần này bước nếu không sửa
        "holiday_detect": True,
    }
    SETPOINTS = np.array([285.0, 287.0, 289.0, 291.0, 293.0, 295.0, 298.0, 305.0])
    RECIRCS = np.array([0.0, 0.35, 0.70])

    def __init__(self, building_meta_data, action_spec=None):
        self.p = {**self.P, **json.loads(os.environ.get("ZONE_TWIN_PARAMS") or "{}")}
        meta = building_meta_data
        self.n_cont = int(meta["n_continuous_action"])
        self.n_disc = int(meta["n_discrete_action"])
        names = [str(n) for n in meta["observation_field_names"]]
        self.col = {n: i for i, n in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}
        za = meta["zone_action_indices"]
        self.zones = sorted(za, key=_natural)
        self.nz = len(self.zones)
        idx = {z: i for i, z in enumerate(self.zones)}
        self.damper_slot = np.array([za[z]["supply_air_damper_percentage_command"] for z in self.zones])
        self.valve_slot = np.array([za[z]["reheat_valve_percentage_command"] for z in self.zones])
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])
        assign = meta.get("ahu_zone_assignments") or {}
        self.ahus = sorted(assign, key=_natural)
        self.na = len(self.ahus)
        self.groups, self.out_col = [], []
        for a in self.ahus:
            g = [idx[str(r).replace("room_", "VAV_")] for r in assign[a] if str(r).replace("room_", "VAV_") in idx]
            self.groups.append(np.array(sorted(set(g)), dtype=int))
            self.out_col.append(self._find(f"ahs_{a}_outside_air_temperature_sensor", "outside_air_temperature_sensor"))
        covered = set(int(i) for g in self.groups for i in g)
        self.loose = np.array([i for i in range(self.nz) if i not in covered], dtype=int)
        self.sat_slot = list(meta["temp_indices"])
        self.pres_slot = list(meta["pressure_indices"])
        self.rec_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._areas(meta.get("zone_map"))
        # trọng số chi phí theo hàm thưởng (đo trên hàm thưởng: mẫu số chuẩn hoá tỉ lệ với số AHU)
        n_ahu = max(1, self.na)
        self.w_gas = 1.142e-6 / n_ahu          # chi phí mỗi bước cho 1 W gas
        self.w_elec = 2.10e-6 / n_ahu          # cho 1 W điện
        # tiện nghi: 0,6 × (thiếu hụt năng suất) / số vùng; thiếu hụt = lệch/5 K (tuyến tính), quá 5 K thì bậc hai.
        # Nhân "persist" bước: lệch nhiệt không tự hết, bỏ qua bây giờ thì các bước sau vẫn chịu (tránh tham lam 1 bước).
        self.w_comfort = 0.6 / max(1, self.nz) * float(self.p["comfort_scale"]) * float(self.p["persist_steps"])
        self.reset()

    # ------------------------------------------------------------------ helpers
    def _find(self, exact, suffix):
        if exact in self.col:
            return self.col[exact]
        for n, i in self.col.items():
            if n.endswith(suffix):
                return i
        return None

    def _areas(self, zone_map):
        """Diện tích sàn (m2) mỗi vùng = số ô của vùng liên thông trong zone_map (ô 0,2 m × 0,2 m)."""
        default = np.full(self.nz, 100.0)
        if zone_map is None:
            return default
        try:
            grid = np.asarray(zone_map) == 0
            if grid.ndim != 2 or grid.size > 6_000_000:
                return default
            rows, cols = grid.shape
            lab = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            for flat in np.flatnonzero(grid.ravel()):
                r, c = divmod(int(flat), cols)
                if lab[r, c]:
                    continue
                sizes.append(0)
                tag = len(sizes)
                lab[r, c] = tag
                todo = [(r, c)]
                while todo:
                    y, x = todo.pop()
                    sizes[-1] += 1
                    for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                        if 0 <= yy < rows and 0 <= xx < cols and grid[yy, xx] and not lab[yy, xx]:
                            lab[yy, xx] = tag
                            todo.append((yy, xx))
            if len(sizes) != self.nz:
                return default
            out = default.copy()
            for i, z in enumerate(self.zones):
                m = re.search(r"(\d+)$", z)
                k = int(m.group(1)) - 1 if m else i
                if 0 <= k < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[k])
            return out
        except Exception:
            return default

    def _kelvin(self, value, key, default):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        v = value * std + mean
        return v if np.isfinite(v) and 150.0 < v < 450.0 else default

    def _zone_temps(self, obs):
        raw = obs[self.temp_col]
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        val = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        back = self.reading if self.reading is not None else np.full(self.nz, 293.0)
        return np.where(np.isfinite(val) & (val > 150.0) & (val < 450.0), val, back)

    def _clock(self, obs):
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        c = self.col
        if "hod_sin_000" in c and "hod_cos_000" in c:
            hour = (math.atan2(obs[c["hod_sin_000"]], obs[c["hod_cos_000"]]) % (2 * math.pi)) * 12.0 / math.pi
        if "dow_sin_000" in c and "dow_cos_000" in c:
            day = int(round((math.atan2(obs[c["dow_sin_000"]], obs[c["dow_cos_000"]]) % (2 * math.pi))
                            * 7.0 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour, day):
        """Giờ tới lúc mở cửa tiếp theo (thứ Hai = 0)."""
        if day is None:
            return (self.day_start - hour) % 24.0
        for ahead in range(8):
            d = (day + ahead) % 7
            if d <= 4:
                t = ahead * 24.0 + self.day_start - hour
                if t > -1e-6 and (ahead > 0 or hour < self.day_start):
                    return t
        return 99.0

    def _encode(self, key, value, lo, hi):
        info = self.act_norm.get(key, {})
        a = float(info.get("min_native_value", lo))
        b = float(info.get("max_native_value", hi))
        na = float(info.get("min_normalized_value", -1.0))
        nb = float(info.get("max_normalized_value", 1.0))
        v = np.clip(value, a, b)
        return na + (v - a) * (nb - na) / max(b - a, 1e-9)

    # ------------------------------------------------------------------ state
    def reset(self):
        n = self.nz
        self.k = 0
        self.reading = None
        self.ys = []                            # 3 số đọc gần nhất (cũ -> mới)
        self.history = []                       # hành động gần đây: (g W/K, Ts, coil W, comfort-mode)
        th_h = self.DT / (3620.0 * self.area) * 1000.0      # K mỗi kW mỗi bước (không khí, trần 3 m)
        self.th_h0 = th_h
        # ARX bậc 2 dạng ẩn cho từng vùng:
        #   y+ - y = a·(y - y-) + b·h(y+) + c·h-(y) + d·(Tout - y) + e·occ + f
        #   h = (g·(Ts - y_sau) + coil)/1000  (kW, tính tại nhiệt độ sau bước -> ổn định khi gió lớn)
        # a: quán tính (khối nhiệt), b: tác dụng tức thời của HVAC, c<0: khối nhiệt "trả lại" ở bước sau.
        self.theta = np.zeros((n, 6))
        self.theta[:, 0] = 0.45
        self.theta[:, 1] = 0.55 * th_h
        self.theta[:, 2] = -0.50 * th_h
        self.theta[:, 3] = 3e-4
        self.Pm = np.zeros((n, 6, 6))
        for i, d in enumerate([0.02, 0.09, 0.09, 1e-6, 1e-3, 1e-3]):
            self.Pm[:, i, i] = d * (th_h ** 2 if i in (1, 2) else 1.0)
        self.dist = np.zeros(n)
        self.err_ms = np.full(n, 0.01)
        self.rate_h = np.full(n, float(self.p["warm_rate"]))     # K/h, dốc làm ấm buổi sáng
        self.rate_c = np.full(n, float(self.p["cool_rate"]))     # K/h, dốc làm mát buổi sáng
        self.checked_day = None
        self.empty_steps = 0
        self.day_idle = False
        self.last_action = None
        self.heat_recent = 10 ** 6
        self.stats = {"late_days": 0, "ok_days": 0, "idle_steps": 0, "rls_updates": 0}

    # ------------------------------------------------------------------ twin
    @staticmethod
    def _h(act, y):
        g, ts, coil, _ = act
        return (g * (ts - y) + coil) / 1000.0

    def _learn(self, tout):
        """Một bước RLS. Số đọc trễ một bước: y_d - y_{d-1} do hành động d-2 gây ra."""
        if len(self.ys) < 3 or len(self.history) < 3:
            return
        y2, y1, y0 = self.ys[-3], self.ys[-2], self.ys[-1]
        a2, a3 = self.history[-2], self.history[-3]
        phi = np.stack([y1 - y2, self._h(a2, y0), self._h(a3, y1), np.full(self.nz, tout) - y1,
                        np.full(self.nz, float(a2[3])), np.ones(self.nz)], axis=1)
        y = y0 - y1
        err = y - np.einsum("ij,ij->i", self.theta, phi)
        ok = np.abs(err) < 3.0
        # bộ quan sát nhiễu nhanh (bù sai số mô hình trong vài bước, kiểu bộ điều khiển "offset-free")
        self.dist = np.where(ok, 0.5 * self.dist + 0.5 * err, 0.5 * self.dist)
        # độ bất định của bản sao: RMS sai số dự báo một bước (dùng làm đệm an toàn khi có người)
        self.err_ms = 0.97 * self.err_ms + 0.03 * np.minimum(err, 3.0) ** 2
        if not np.any(ok):
            return
        lam = float(self.p["lam"])
        Pphi = np.einsum("ijk,ik->ij", self.Pm, phi)
        den = lam + np.einsum("ij,ij->i", phi, Pphi)
        K = Pphi / den[:, None]
        upd = self.theta + K * err[:, None]
        Pn = (self.Pm - np.einsum("ij,ik->ijk", K, Pphi)) / lam
        self.theta = np.where(ok[:, None], upd, self.theta)
        self.Pm = np.where(ok[:, None, None], Pn, self.Pm)
        t = self.theta
        t[:, 0] = np.clip(t[:, 0], 0.0, 0.9)
        t[:, 1] = np.clip(t[:, 1], 0.15 * self.th_h0, 3.0 * self.th_h0)
        t[:, 2] = np.clip(t[:, 2], -0.98 * t[:, 1], 0.0)
        t[:, 3] = np.clip(t[:, 3], 0.0, 0.02)
        t[:, 4] = np.clip(t[:, 4], -0.1, 0.3)
        t[:, 5] = np.clip(t[:, 5], -0.3, 0.3)
        tr = np.trace(self.Pm, axis1=1, axis2=2)
        big = tr > 3.0 * (self.th_h0 ** 2 + 0.03)
        if np.any(big):
            self.Pm[big] *= 0.5
        self.stats["rls_updates"] += 1

    def _base(self, y, y_prev, h_prev, tout, occ, dist=None, th=None):
        """Nhiệt độ bước sau nếu bước này HVAC không cấp gì (phần 'tự do' của ARX)."""
        th = self.theta if th is None else th
        b = (y + th[:, 0] * (y - y_prev) + th[:, 2] * h_prev + th[:, 3] * (tout - y)
             + th[:, 4] * float(occ) + th[:, 5])
        return b + (self.dist if dist is None else dist)

    def _apply(self, base, g, ts, coil, beta=None):
        """Nhiệt độ bước sau với lưu lượng g (W/K), gió cấp ts, nhiệt van coil (W) — giải dạng ẩn."""
        bh = (self.theta[:, 1] if beta is None else beta) / 1000.0
        return (base + bh * (g * ts + coil)) / (1.0 + bh * g)

    # ------------------------------------------------------------------ main
    def get_action(self, obs):
        try:
            action = self._decide(np.asarray(obs, dtype=float).reshape(-1))
            self.last_action = action
            return action
        except Exception:
            self.k += 1
            if self.last_action is not None:
                return self.last_action
            cont = np.zeros(self.n_cont, dtype=np.float32)
            cont[self.valve_slot] = -1.0
            return {"continuous_action": cont, "discrete_action": np.ones(self.n_disc, dtype=np.int32)}

    def _decide(self, obs):
        p = self.p
        reading = self._zone_temps(obs)
        self.reading = reading
        self.ys.append(reading)
        if len(self.ys) > 3:
            del self.ys[0]
        outs = np.array([self._kelvin(obs[c], "outside_air_temperature_sensor", 283.0) if c is not None else 283.0
                         for c in self.out_col]) if self.out_col else np.array([283.0])
        tout = float(np.mean(outs))
        self._learn(tout)
        hour, day = self._clock(obs)
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (
            day is not None and day <= 4 and self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else float("nan")
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0

        maxflow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            v = obs[self.flow_col[known]]
            maxflow[known] = np.where(np.isfinite(v) & (v > 0.01) & (v < 100.0), v, 2.0)
        self._maxflow = maxflow
        # ước lượng trạng thái: số đọc trễ một bước, nên áp hành động đang "bay" (d-1) lên số đọc -> y_{d+1}
        y_prev = self.ys[-2] if len(self.ys) >= 2 else reading
        idle = (np.zeros(self.nz), np.full(self.nz, 290.0), np.zeros(self.nz), False)
        a1 = self.history[-1] if len(self.history) >= 1 else idle
        a2 = self.history[-2] if len(self.history) >= 2 else idle
        x = self._apply(self._base(reading, y_prev, self._h(a2, reading), tout, a2[3]), a1[0], a1[1], a1[2])
        x = np.clip(x, reading - 6.0, reading + 6.0)
        h_fly = self._h(a1, x)

        # ---------- lịch: có người / trống / ngày lễ ----------
        if now and np.isfinite(count):
            self.empty_steps = self.empty_steps + 1 if count < 0.5 else 0
            if count >= 0.5:
                self.day_idle = False
            elif p["holiday_detect"] and self.empty_steps >= int(p["empty_confirm_steps"]):
                self.day_idle = True
        if not now:
            self.empty_steps = 0
            self.day_idle = False
        occupied = now and not self.day_idle
        # 10 phút cuối giờ làm việc: hành động lúc này chỉ còn ảnh hưởng tới giờ trống -> thả dải
        if occupied and day is not None and 0.0 <= self.day_end - hour < 2.0 / 12.0 - 1e-6:
            occupied = False
        if now and self.day_idle:
            self.stats["idle_steps"] += 1

        lo_c, hi_c = self.comfort[0] + p["margin"], self.comfort[1] - p["margin"]
        lo = np.full(self.nz, self.comfort[0] - p["setback_cold"])
        hi = np.full(self.nz, self.comfort[1] + p["setback_warm"])
        weight = self.w_comfort * float(p["setback_weight"])
        wait = self._hours_to_start(hour, day)
        if occupied:
            # đệm theo độ bất định của từng vùng: vùng dự báo kém thì giữ xa mép dải hơn
            pad = np.minimum(float(p["sigma_pad"]) * np.sqrt(self.err_ms) * 2.0, 0.8)   # sai số dự báo 2 bước
            lo[:], hi[:] = lo_c + pad, hi_c - pad
            weight = self.w_comfort
            # tự chỉnh tốc độ dốc từng vùng: ngay khi mở cửa, vùng nào còn ngoài dải thì lần sau dốc thoải hơn
            el = (hour - self.day_start) % 24.0
            check_at = float(p["check_after_h"])
            if day is not None and check_at <= el < check_at + 0.2 and self.checked_day != (day, int(self.k // 288)):
                self.checked_day = (day, int(self.k // 288))
                late_c = self.comfort[0] - x > float(p["late_K"])
                late_h = x - self.comfort[1] > float(p["late_K"])
                self.rate_h = np.clip(np.where(late_c, self.rate_h * 0.8, self.rate_h * 1.03), 1.0, 12.0)
                self.rate_c = np.clip(np.where(late_h, self.rate_c * 0.8, self.rate_c * 1.03), 1.0, 12.0)
                self.stats["late_days" if np.any(late_c | late_h) else "ok_days"] += 1
        elif wait < 10.0:
            # khởi động sớm theo từng vùng: cận dưới/trên đi theo một "đường dốc" kết thúc đúng lúc mở cửa.
            # Tốc độ dốc (K/h) của mỗi vùng tự chỉnh theo độ trễ đo được mỗi sáng (vùng nào trễ thì dốc thoải
            # hơn, tức là bắt đầu sớm hơn). Bản sao số lo phần điều phối từng bước để bám đường dốc rẻ nhất.
            # hành động bây giờ quyết định nhiệt độ 2 bước sau (cảm biến trễ 1 bước) -> dốc phải tới đích sớm 10 phút
            lead = np.maximum(wait - float(p["start_buffer_h"]) - 2.0 / 12.0, 0.0)
            ramp_lo = lo_c - self.rate_h * lead
            ramp_hi = hi_c + self.rate_c * lead
            lo = np.maximum(lo, ramp_lo)
            hi = np.minimum(hi, ramp_hi)
            if np.any(x < lo) or np.any(x > hi):
                weight = self.w_comfort
        self.dbg = (x.copy(), lo.copy(), hi.copy(), occupied, wait)

        # ---------- nhiệt cần cho từng vùng (W, + sưởi / - làm mát) ----------
        base = self._base(x, reading, h_fly, tout, now)          # y_{d+2} nếu bước này không cấp gì
        free = base
        beta = self.theta[:, 1]
        need = np.where(free < lo, (lo - base) * 1000.0 / beta, np.where(free > hi, (hi - base) * 1000.0 / beta, 0.0))
        need_kw = need / 1000.0

        cont = np.full(self.n_cont, -1.0, dtype=np.float32)
        disc = np.zeros(self.n_disc, dtype=np.int32)
        h_kw = np.zeros(self.nz)
        coil = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        cond = np.zeros(self.nz)
        for a, g in enumerate(self.groups):
            if not g.size:
                continue
            plan = self._dispatch(g, x[g], base[g], lo[g], hi[g], need[g], float(outs[a]), water, maxflow[g], weight)
            name = self.ahus[a]
            disc[a] = plan["run"]
            cont[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            cont[self.pres_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            cont[self.rec_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            cont[self.damper_slot[g]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            cond[g], supply[g], coil[g] = plan["cond"], plan["supply"], plan["coil"]

        # ---------- nước nóng: một áp suất bơm cho van cần nhất, mỗi van phần của nó ----------
        lift = np.maximum(water - supply, 1.0)
        want = np.where(coil > 1.0, coil / lift, 0.0)                     # W/K phía nước cần
        dp = 0.0
        valve = np.zeros(self.nz)
        if np.any(want > 0.0):
            dp = float(np.clip((np.max(want) / self.WATER_PER_VALVE) ** 2 * 1.05, 0.3, self.DP_MAX))
            valve = np.clip(want / (self.WATER_PER_VALVE * math.sqrt(dp)), 0.0, 1.0)
            self.heat_recent = 0
        else:
            self.heat_recent += 1
        water_rate = self.WATER_PER_VALVE * math.sqrt(dp) * valve
        delivered = np.minimum(np.minimum(water_rate, cond) * np.maximum(water - supply, 0.0),
                               cond * np.maximum(self.DISCHARGE_MAX - supply, 0.0))
        cont[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
        # nhiệt độ nước: cao khi đang/sắp làm ấm mạnh, vừa khi sưởi duy trì, thấp khi không cần
        preheat_soon = (not occupied) and wait < 2.0 and np.any(x < lo_c)
        if np.any(want > 0.0) and (preheat_soon or (occupied and np.max(need_kw) > 5.0) or dp > 8.0):
            wt = p["water_high"]
        elif self.heat_recent < 36 or preheat_soon:
            wt = p["water_mid"]
        else:
            wt = p["water_idle"]
        if self.water_slot:
            cont[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", wt, 310.0, 350.0)
        if len(self.pres_slot) > self.na:
            cont[self.pres_slot[-1]] = self._encode("differential_pressure_setpoint", dp, 0.0, 20.0)
        if self.n_disc > self.na:
            disc[-1] = 1 if (dp > 0.0 or self.heat_recent < 36 or preheat_soon) else 0

        # ghi lại hành động (lưu lượng, gió cấp, nhiệt van ước lượng) cho RLS và ước lượng trạng thái
        self.history.append((cond.copy(), supply.copy(), delivered.copy(), bool(now)))
        if len(self.history) > 4:
            del self.history[0]
        self.k += 1
        return {"continuous_action": np.clip(np.nan_to_num(cont, nan=-1.0), -1.0, 1.0).astype(np.float32),
                "discrete_action": disc.astype(np.int32)}

    @staticmethod
    def _shortfall(dev):
        """Thiếu hụt năng suất theo hàm thưởng: tuyến tính tới 5 K, bậc hai sau đó."""
        return np.where(dev <= 5.0, dev / 5.0, 1.0 + ((dev - 5.0) / 5.0) ** 2)

    def _dispatch(self, g, x, base, lo, hi, need, tout_a, water, maxflow, weight):
        """Chọn điểm vận hành rẻ nhất cho một AHU (gồm cả TẮT). Dự báo y_{d+2} bằng ARX dạng ẩn."""
        bh = self.theta[g, 1] / 1000.0
        miss_off = self._shortfall(np.maximum(lo - base, 0.0) + np.maximum(base - hi, 0.0))
        off_cost = weight * float(miss_off.sum())
        off = {"run": 0, "setpoint": 305.0, "pressure": 0.0, "recirc": self.RECIRC_MAX,
               "damper": np.full(g.size, self.DAMPER_MIN), "cond": np.zeros(g.size), "supply": np.full(g.size, tout_a),
               "coil": np.zeros(g.size)}
        if off_cost <= 0.0:
            return off
        ret = float(np.mean(x))
        S, R = np.meshgrid(self.SETPOINTS, self.RECIRCS, indexing="ij")
        S, R = S.ravel(), R.ravel()
        mixed = R * ret + (1.0 - R) * tout_a
        ts = np.minimum(S, mixed)[:, None]                          # (C,1)
        fdes = self.AIR * maxflow[None, :]                          # W/K ở 2000 Pa, van gió mở hết
        hot = min(self.DISCHARGE_MAX, water - 1.0)
        L, H = lo[None, :], hi[None, :]
        nd = need[None, :]
        heat, cool = nd > 0.0, nd < 0.0
        # lưu lượng cần: nhiệt tính tại nhiệt độ đích (dạng ẩn)
        g_air_heat = nd / np.maximum(ts - L, 0.5)
        g_coil_heat = nd / max(hot - float(np.min(lo)), 0.5)
        # trần có ích: vượt lưu lượng này van nước không đủ nóng gió tới trần xả, gió lạnh thêm chỉ làm mất nhiệt
        wcap = self.WATER_PER_VALVE * math.sqrt(self.DP_MAX) * np.maximum(water - ts, 0.0)
        g_best = wcap / np.maximum(hot - ts, 0.5)
        g_coil_heat = np.minimum(g_coil_heat, g_best)
        g_heat = np.where(ts > L + 0.5, g_air_heat, g_coil_heat)
        g_cool = np.where(ts < H - 0.5, -nd / np.maximum(H - ts, 0.5), fdes)
        g_need = np.where(heat, g_heat, np.where(cool, g_cool, 0.0))
        ratio = np.max(np.minimum(g_need / fdes, 1.0), axis=1)
        pres = np.clip(self.DESIGN_P * ratio ** 2, self.P_MIN, self.DESIGN_P)
        full = fdes * np.sqrt(pres / self.DESIGN_P)[:, None]
        gz = np.clip(g_need, self.DAMPER_MIN * full, full)
        # AHU giới hạn tổng lưu lượng: vượt thì mọi VAV bị chia đều tỉ lệ
        tot = gz.sum(axis=1, keepdims=True) / self.AIR
        gz = gz * np.minimum(1.0, self.AHU_MAX_FLOW / np.maximum(tot, 1e-9))
        # nhiệt van: vùng không làm mát được sưởi lại đúng tới L (kể cả vùng trung tính bị gió lạnh kéo xuống)
        need_L = (L - base[None, :]) / bh[None, :]                 # W tại L
        coil_need = np.where(cool, 0.0, need_L - gz * (ts - L))
        cap = np.minimum(gz * np.maximum(hot - ts, 0.0),
                         self.WATER_PER_VALVE * math.sqrt(self.DP_MAX) * np.maximum(water - ts, 0.0))
        coilz = np.clip(coil_need, 0.0, cap)
        after = (base[None, :] + bh[None, :] * (gz * ts + coilz)) / (1.0 + bh[None, :] * gz)
        miss = self._shortfall(np.maximum(L - after, 0.0) + np.maximum(after - H, 0.0))
        flow = gz.sum(axis=1) / self.AIR
        fan = flow * pres / self.FAN_EFF * (2.0 - R)
        chill = self.AIR * flow * np.maximum(mixed - ts[:, 0], 0.0) / self.COP
        pump = 0.002 * coilz.sum(axis=1)
        cost = self.w_elec * (fan + chill + pump) + self.w_gas * coilz.sum(axis=1) + weight * miss.sum(axis=1)
        b = int(np.argmin(cost))
        if off_cost <= cost[b]:
            return off
        return {"run": 1, "setpoint": float(S[b]), "pressure": float(pres[b]), "recirc": float(R[b]),
                "damper": np.clip(gz[b] / np.maximum(full[b], 1e-9), self.DAMPER_MIN, 1.0),
                "cond": gz[b], "supply": np.full(g.size, float(ts[b, 0])), "coil": coilz[b]}
