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
        "setback_cold": 45.0,      # K dưới cận dưới khi nhà trống. Cơ chế W (exp37): 25 -> 45, cuối tuần để nhà nguội hẳn
                                   # (sàn 269 K vẫn phải sưởi giữ ở fairbanks; để trôi tự do rồi làm ấm sáng thứ Hai rẻ hơn)
        "setback_warm": 10.0,      # K trên cận trên khi nhà trống
        "lam": 0.998,              # hệ số quên RLS
        "warm_rate": 8.0,          # K/h, tốc độ làm ấm buổi sáng ban đầu (tự chỉnh từng vùng)
        # cơ chế M2 (exp38): khởi động sáng sớm hơn sau nghỉ dài khi nhà lạnh sâu (xem _decide)
        "warm_gap_G": 15.0,        # K, độ cong (0 = tắt, đường dốc tuyến tính như exp36/37)
        "warm_gap_g0": 8.0,        # K, chỉ cong khi khoảng thiếu vượt mức này
        "warm_gap_long_only": True,  # chỉ áp sau > 24 h không có người
        "cool_rate": 3.0,          # K/h, tốc độ làm mát buổi sáng ban đầu
        "check_after_h": 0.0,      # kiểm tra độ trễ buổi sáng ngay khi mở cửa (bước đầu có người)
        "late_K": 0.2,             # vùng lệch quá ngần này lúc kiểm tra thì coi là trễ
        "dist_gain": 0.0,          # hệ số bộ quan sát nhiễu nhanh (0 = tắt)
        "coast_enabled": False,    # cơ chế C: thả vùng trước giờ đóng cửa nếu tự giữ được dải
        "coast_h": 2.0,
        "coast_tol": 0.0,
        "sigma_pad": 0.0,          # đệm = sigma_pad × độ lệch chuẩn sai số dự báo
        "start_buffer_h": 0.0,
        "empty_confirm_steps": 8,  # 40 phút không có người trong giờ làm việc -> coi là trống
        "water_idle": 310.0, "water_mid": 325.0, "water_high": 345.0,
        "comfort_scale": 1.0,      # nhân trọng số tiện nghi
        "setback_weight": 0.5,     # trọng số giữ dải khi nhà trống (so với tiện nghi)
        "persist_steps": 12.0,     # một độ lệch nhiệt được tính như kéo dài ngần này bước nếu không sửa
        "holiday_detect": True,
        # cơ chế Q: nhiệt nội bộ biết trước (đèn/thiết bị theo giờ comfort + 70 W mỗi người) đưa vào bản sao như một
        # nguồn nhiệt cùng đường với HVAC (tác dụng tức thời b, khối nhiệt trả lại c) -> đón trước cú tăng tải lúc mở cửa
        "gain_ff": True,
        "gain_w_m2": 10.0,         # W/m2 khi ở chế độ comfort
        "gain_standby": 0.2,       # phần còn lại ngoài giờ comfort
        "person_w": 70.0,          # W nhiệt hiện mỗi người
        # cơ chế S: theo dõi người rời từng vùng. Khi tổng số người giảm k, bước sau tìm k vùng có sai số dự báo
        # một bước âm cỡ "mất 70 W" (bản sao biết b từng vùng nên biết dấu vết này lớn bao nhiêu); vùng đã đi hết
        # người (số lần rời >= sức chứa) thì nhả dải như giờ trống: không ai bị tính tiện nghi ở đó nữa.
        "depart_release": True,
        "depart_thr": 0.5,         # ngưỡng |sai số| / (b·70 W) để nhận một lần rời
        "arrive_track": 0,         # 0 tắt (exp39: bộ dò người đến buổi sáng sai ~1/3, chặn mất lần rời thật; S2 đã đủ an toàn);
                                   # 1 = chỉ gán người rời cho vùng đã ghi nhận có người đến (exp37/38); 2 = thêm nhả khi số rời = số đến
        "depart_kmax": 99,         # chỉ gán khi số người rời cùng bước <= ngần này (exp37: 2; exp38: không giới hạn nhờ S2)
        "depart_warm_msig": 1.0,   # như depart_msig / depart_kmax nhưng dùng khi ngoài trời nóng hơn dải tiện nghi (exp38)
        "depart_warm_kmax": 99,    # (None = giống bộ lọc thường; nhả nhầm khi làm mát rẻ hơn nhiều so với khi sưởi)
        "depart_zmax": 2.2,        # dấu vết lớn hơn ngần này lần một người thì không phải người (exp37/38: 1,6)
        "depart_amb": 2.0,         # S2: vùng yếu nhất được chọn phải rõ hơn ngần này lần vùng mạnh nhất không được chọn
        "depart_msig": 1.5,        # dấu vết phải vượt ngần này lần độ nhiễu dự báo riêng của vùng (exp37: 2,0)
        "depart_amb_check": True,  # cơ chế S2 (exp38): kiểm tra độ mơ hồ so với MỌI vùng còn lại (dùng depart_amb)
        # cơ chế S4 (exp40): sai số dự báo của bản sao có tự tương quan bậc 1 (ρ ~0,6–0,8 ở fairbanks): phần nhiễu chậm
        # che mất xung một bước của người rời. Khi cách gán thường bỏ qua một sự kiện, thử lại một lần trên sai số đã
        # "làm trắng" e_t − φ·e_{t−1} (φ từng vùng ước lượng online bằng bình phương tối thiểu có quên), cùng bộ lọc.
        "depart_whiten": True,
        "whiten_lam": 0.9995,
        # bộ lọc riêng cho lượt làm trắng: dấu vết một người sau làm trắng rất gọn (|z| 0,9–1,25 ở 90 % lần gán đúng),
        # nên cửa sổ hẹp hơn và đòi nổi bật hơn (vết chạy thật fairbanks_1 + toà 0610: 418 đúng / 0 sai)
        "whiten_thr": 0.7, "whiten_zmax": 1.5, "whiten_msig": 1.5, "whiten_amb": 2.5,
        # khi ngoài trời nóng hơn dải tiện nghi (đang làm mát) nhả nhầm rẻ hơn nhiều: nới bộ lọc lượt làm trắng
        # (8 kịch bản nóng: thêm −0,11 %, 7/7 tốt hơn hoặc bằng). None = như khi lạnh.
        "whiten_warm_msig": 1.0,
        "whiten_warm_amb": 2.0,
        # cơ chế N: ghép vùng kề nhau (đọc từ zone_map) vào bản sao: thêm số hạng g·(T trung bình vùng kề − y).
        # Khi một vùng bị nhả và nguội/ấm đi, vùng bên cạnh không còn "bất ngờ" (bản sao biết nó đang mất nhiệt sang).
        "nbr_couple": False,
        "fine_grid": True,         # cơ chế F (exp39), xem _dispatch
        "grid_sp_step": 1.0,       # K, bước lưới nhiệt độ gió cấp khi fine_grid
        "grid_rc_n": 8,            # số mức hồi gió (0 .. 0,7) khi fine_grid
        "press_grid": False,       # cơ chế P: lưới áp suất quạt (xem _dispatch)
        "depart_llr": 0.0,         # >0: gán theo log tỉ số hợp lý N(e;-s,σ)/N(e;0,σ), cần > ngưỡng này và cách ứng viên kế >= gap
        "depart_llr_gap": 1.0,
        "release_drop_K": 25.0,    # vùng đã trống: cận dưới = comfort_lo - ngần này (giữ sàn để vùng bên cạnh không bị kéo lạnh)
        "release_rise_K": 10.0,    # vùng đã trống: cận trên = comfort_hi + ngần này
        "depart_from_h": 12.5,     # chỉ ghi nhận người rời sau giờ này (người đến chỉ trước giờ này)
    }
    SETPOINTS = np.array([285.0, 287.0, 289.0, 291.0, 293.0, 295.0, 298.0, 305.0])
    RECIRCS = np.array([0.0, 0.35, 0.70])
    PRESS_GRID = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0])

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
        self._lab = None
        self.area = self._areas(meta.get("zone_map"))
        self.nbr = self._neighbors()
        self.q_full = float(self.p["gain_w_m2"]) * self.area / 1000.0      # kW nhiệt nội bộ mỗi vùng (giờ comfort)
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
            self._lab = lab
            return out
        except Exception:
            return default

    def _neighbors(self):
        """Ma trận vùng kề (chuẩn hoá theo hàng) từ ảnh nhãn zone_map: hai vùng kề nhau nếu ô của chúng cách nhau
        qua một bức tường mỏng (dịch 1..4 ô theo hàng/cột gặp nhãn khác). Trọng số = độ dài tường chung."""
        W = np.zeros((self.nz, self.nz))
        lab = self._lab
        if lab is None:
            return W
        try:
            nl = int(lab.max())
            pairs = np.zeros((nl + 1, nl + 1))
            for d in range(1, 5):
                for a, b in ((lab[:-d, :], lab[d:, :]), (lab[:, :-d], lab[:, d:])):
                    m = (a > 0) & (b > 0) & (a != b)
                    np.add.at(pairs, (a[m], b[m]), 1.0)
            pairs = pairs + pairs.T
            num = []
            for i, z in enumerate(self.zones):
                mm = re.search(r"(\d+)$", z)
                num.append(int(mm.group(1)) if mm else i + 1)
            num = np.clip(np.array(num), 0, nl)
            W = pairs[np.ix_(num, num)]
            np.fill_diagonal(W, 0.0)
            rs = W.sum(axis=1, keepdims=True)
            return np.where(rs > 0, W / np.maximum(rs, 1e-9), 0.0)
        except Exception:
            return np.zeros((self.nz, self.nz))

    def _nb(self, y):
        """Chênh nhiệt độ trung bình các vùng kề so với chính vùng (0 nếu tắt cơ chế N)."""
        if not self.p["nbr_couple"]:
            return np.zeros(self.nz)
        has = self.nbr.sum(axis=1) > 0
        return np.where(has, self.nbr @ y - y, 0.0)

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
        self.theta = np.zeros((n, 7))
        self.theta[:, 0] = 0.45
        self.theta[:, 1] = 0.55 * th_h
        self.theta[:, 2] = -0.50 * th_h
        self.theta[:, 3] = 3e-4
        self.Pm = np.zeros((n, 7, 7))
        for i, d in enumerate([0.02, 0.09, 0.09, 1e-6, 1e-3, 1e-3, 1e-3 if self.p["nbr_couple"] else 0.0]):
            self.Pm[:, i, i] = d * (th_h ** 2 if i in (1, 2) else 1.0)
        self.dist = np.zeros(n)
        self.err_ms = np.full(n, 0.01)
        self.sig_prev = np.sqrt(self.err_ms)
        self.rate_h = np.full(n, float(self.p["warm_rate"]))     # K/h, dốc làm ấm buổi sáng
        self.rate_c = np.full(n, float(self.p["cool_rate"]))     # K/h, dốc làm mát buổi sáng
        self.checked_day = None
        self.empty_steps = 0
        self.day_idle = False
        self.last_action = None
        self.last_occ_k = 0             # bước gần nhất có người (cơ chế M2)
        self.heat_recent = 10 ** 6
        self.stats = {"late_days": 0, "ok_days": 0, "idle_steps": 0, "rls_updates": 0,
                      "departs": 0, "departs_seen": 0, "arrives": 0, "arrives_seen": 0, "released_zone_steps": 0}
        self.dep = np.zeros(n)          # số lần rời đã gán cho từng vùng trong ngày
        self.arr = np.zeros(n)          # số lần đến đã gán cho từng vùng trong ngày
        self.prev_count = None
        self.pending = 0.0              # thay đổi số người thấy ở bước trước, chờ dấu vết nhiệt ở bước này
        self.day_peak = 0.0
        self.ep_peak = 0.0
        self.last_err = None
        self.w_sxy = np.zeros(n)        # cơ chế S4: ước lượng φ từng vùng
        self.w_sxx = np.full(n, 1e-9)
        self.w_prev = None
        self.w_ms = np.full(n, 0.01)
        self.w_sig_prev = np.sqrt(self.w_ms)
        self.last_werr = None

    # ------------------------------------------------------------------ twin
    def _q(self, flag, count):
        """Nhiệt nội bộ ước lượng mỗi vùng (kW) trong một bước: đèn/thiết bị + người (chia đều theo vùng)."""
        if not self.p["gain_ff"]:
            return 0.0
        frac = 1.0 if flag else float(self.p["gain_standby"])
        c = float(count) if np.isfinite(count) else 0.0
        return self.q_full * frac + float(self.p["person_w"]) / 1000.0 * c / max(1, self.nz)

    def _h(self, act, y):
        g, ts, coil, flag, count = act
        return (g * (ts - y) + coil) / 1000.0 + self._q(flag, count)

    def _learn(self, tout):
        """Một bước RLS. Số đọc trễ một bước: y_d - y_{d-1} do hành động d-2 gây ra."""
        if len(self.ys) < 3 or len(self.history) < 3:
            return
        y2, y1, y0 = self.ys[-3], self.ys[-2], self.ys[-1]
        a2, a3 = self.history[-2], self.history[-3]
        phi = np.stack([y1 - y2, self._h(a2, y0), self._h(a3, y1), np.full(self.nz, tout) - y1,
                        np.full(self.nz, float(a2[3])), np.ones(self.nz), self._nb(y1)], axis=1)
        y = y0 - y1
        err = y - np.einsum("ij,ij->i", self.theta, phi)
        ok = np.abs(err) < 3.0
        self.last_err = err
        # bộ quan sát nhiễu nhanh (bù sai số mô hình trong vài bước, kiểu bộ điều khiển "offset-free")
        kd = float(self.p["dist_gain"])
        self.dist = np.where(ok, (1.0 - kd) * self.dist + kd * err, (1.0 - kd) * self.dist)
        # độ bất định của bản sao: RMS sai số dự báo một bước (dùng làm đệm an toàn khi có người)
        self.sig_prev = np.sqrt(self.err_ms)
        self.err_ms = 0.97 * self.err_ms + 0.03 * np.minimum(err, 3.0) ** 2
        if self.p["depart_whiten"]:
            # cơ chế S4: sai số làm trắng và độ nhiễu riêng của nó
            if self.w_prev is not None:
                lw = float(self.p["whiten_lam"])
                ew = err - np.clip(self.w_sxy / self.w_sxx, 0.0, 0.99) * self.w_prev
                self.w_sxy = lw * self.w_sxy + self.w_prev * err
                self.w_sxx = lw * self.w_sxx + self.w_prev ** 2
            else:
                ew = err
            self.w_sig_prev = np.sqrt(self.w_ms)
            self.w_ms = 0.97 * self.w_ms + 0.03 * np.minimum(ew, 3.0) ** 2
            self.last_werr = ew
            self.w_prev = err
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
        t[:, 6] = np.clip(t[:, 6], 0.0, 0.2)
        tr = np.trace(self.Pm, axis1=1, axis2=2)
        big = tr > 3.0 * (self.th_h0 ** 2 + 0.03)
        if np.any(big):
            self.Pm[big] *= 0.5
        self.stats["rls_updates"] += 1

    def _base(self, y, y_prev, h_prev, tout, occ, dist=None, th=None, q=0.0):
        """Nhiệt độ bước sau nếu bước này HVAC không cấp gì (phần 'tự do' của ARX; q = nhiệt nội bộ bước này, kW)."""
        th = self.theta if th is None else th
        b = (y + th[:, 0] * (y - y_prev) + th[:, 2] * h_prev + th[:, 3] * (tout - y)
             + th[:, 4] * float(occ) + th[:, 5] + th[:, 1] * q + th[:, 6] * self._nb(y))
        return b + (self.dist if dist is None else dist)

    def _apply(self, base, g, ts, coil, beta=None):
        """Nhiệt độ bước sau với lưu lượng g (W/K), gió cấp ts, nhiệt van coil (W) — giải dạng ẩn."""
        bh = (self.theta[:, 1] if beta is None else beta) / 1000.0
        return (base + bh * (g * ts + coil)) / (1.0 + bh * g)

    def _free_run(self, x, y_prev, h_prev, tout, occ, steps):
        """Chạy tự do bản sao (không HVAC) `steps` bước từ y_{d+1}=x; trả về (min, max) nhiệt độ từng vùng."""
        kd = float(self.p["dist_gain"])
        dist = self.dist.copy()
        lo_t, hi_t = np.full(self.nz, np.inf), np.full(self.nz, -np.inf)
        y, yp, hp = x.copy(), y_prev.copy(), h_prev.copy()
        zero = np.zeros(self.nz)
        for _ in range(max(1, steps)):
            yn = self._base(y, yp, hp, tout, occ, dist=dist)
            lo_t, hi_t = np.minimum(lo_t, yn), np.maximum(hi_t, yn)
            yp, y, hp = y, yn, zero
            dist = dist * (1.0 - kd)
        return lo_t, hi_t

    def _track_occupants(self, count, hour, now, tout=None):
        """Cơ chế S. Số người đọc được trễ 2 bước như nhiệt độ; dấu vết nhiệt của một người đến/rời hiện ra trong
        sai số dự báo một bước của bản sao ở bước kế tiếp. Trả về mặt nạ vùng đã trống (hoặc None)."""
        p = self.p
        if not np.isfinite(count):
            return None
        self.day_peak = max(self.day_peak, count)
        self.ep_peak = max(self.ep_peak, count)
        cap = max(1.0, math.ceil(max(self.day_peak, self.ep_peak) / max(1, self.nz) - 0.05))
        thr = float(p["depart_thr"])
        late = hour >= float(p["depart_from_h"])
        # 1) gán sự kiện của bước trước bằng sai số dự báo vừa tính
        if self.pending != 0.0 and self.last_err is not None:
            z = self.last_err / np.maximum(self.theta[:, 1] * float(p["person_w"]) / 1000.0, 1e-9)
            k = int(round(abs(self.pending)))
            if self.pending < 0 and late:
                room = self.dep < cap - 0.5
                gate = (self.arr - self.dep > 0.5) if p["arrive_track"] else np.ones(self.nz, dtype=bool)
                if float(p["depart_llr"]) > 0.0:
                    # tỉ số hợp lý: dấu vết s = b·70 W so với độ nhiễu riêng σ của từng vùng (vùng nhiễu thì khó được gán)
                    sgn = self.theta[:, 1] * float(p["person_w"]) / 1000.0
                    var = np.maximum(self.err_ms, 1e-6)
                    llr = sgn * (-self.last_err - 0.5 * sgn) / var
                    llr = np.where(room & gate & (z > -float(p["depart_zmax"])), llr, -np.inf)
                    order = np.argsort(-llr)
                    pick = [i for j, i in enumerate(order[:k])
                            if llr[i] > float(p["depart_llr"])
                            and llr[i] - llr[order[k]] >= float(p["depart_llr_gap"])] if k < len(order) else []
                    pick = np.array(pick, dtype=int)
                else:
                    # xếp hạng MỌI vùng còn chỗ theo độ nổi bật thống kê (sai số / độ nhiễu riêng), lấy k vùng đầu,
                    # rồi mới lọc: dấu vết cỡ 0,5–1,6 người, vượt msig lần độ nhiễu, vùng đã ghi nhận người đến.
                    # Vùng rõ nhất mà trượt bộ lọc thì bỏ qua sự kiện, không để một vùng nhiễu "lấp chỗ".
                    def choose(err, sig, white=False):
                        z = err / np.maximum(self.theta[:, 1] * float(p["person_w"]) / 1000.0, 1e-9)
                        sigz = err / np.maximum(sig, 1e-6)
                        cand = np.where(room & (z < -(float(p["whiten_thr"]) if white else thr)))[0]
                        cand = cand[np.argsort(sigz[cand])][:k]
                        # ngoài trời nóng hơn dải tiện nghi (đang làm mát, sai số dự báo nhỏ) -> bộ lọc có thể nới
                        warm = tout is not None and tout > self.comfort[1]
                        msig = float(p["depart_warm_msig"] if (warm and p["depart_warm_msig"] is not None) else p["depart_msig"])
                        kmax = int(p["depart_warm_kmax"] if (warm and p["depart_warm_kmax"] is not None) else p["depart_kmax"])
                        if white:
                            msig = float(p["whiten_warm_msig"] if (warm and p["whiten_warm_msig"] is not None)
                                         else p["whiten_msig"])
                        zmax = float(p["whiten_zmax"] if white else p["depart_zmax"])
                        good = ((z[cand] > -zmax) & (sigz[cand] < -msig)
                                & gate[cand])
                        pick = cand[good]
                        if k > 1 and not np.all(good):
                            pick = cand[:0]          # nhiều người rời: một vùng đứng đầu trượt bộ lọc -> sự kiện mơ hồ, bỏ qua
                        if k > kmax:
                            pick = cand[:0]          # nhiều người rời cùng lúc: dễ lẫn vùng nhiễu -> bỏ qua (an toàn)
                        if p["depart_amb_check"] and len(pick):
                            # cơ chế S2: vùng yếu nhất được chọn phải nổi bật hơn hẳn (amb lần) vùng mạnh nhất KHÔNG được chọn
                            # (xét mọi vùng). Sự kiện mơ hồ thì bỏ qua -> cho phép gán cả khi nhiều người rời cùng bước.
                            rest = np.ones(self.nz, dtype=bool)
                            rest[cand[:k]] = False
                            worst = float(np.min(sigz[rest])) if np.any(rest) else 0.0
                            amb = float(p["depart_amb"])
                            if white:
                                amb = float(p["whiten_warm_amb"] if (warm and p["whiten_warm_amb"] is not None)
                                            else p["whiten_amb"])
                            if not sigz[pick[-1]] < amb * min(worst, 0.0):
                                pick = cand[:0]
                        return pick
                    pick = choose(self.last_err, self.sig_prev)
                    if not len(pick) and p["depart_whiten"] and self.last_werr is not None:
                        pick = choose(self.last_werr, self.w_sig_prev, white=True)
                        self.stats["departs_w"] = self.stats.get("departs_w", 0) + len(pick)
                self.dep[pick] += 1.0
                self.stats["departs_seen"] += k
                self.stats["departs"] += len(pick)
            elif self.pending > 0 and not late and p["arrive_track"]:
                cand = np.where((self.arr < cap - 0.5) & (z > thr))[0]
                pick = cand[np.argsort(-z[cand])][:k]
                self.arr[pick] += 1.0
                self.stats["arrives_seen"] += k
                self.stats["arrives"] += len(pick)
        # 2) sự kiện mới (số người đổi) -> chờ dấu vết ở bước sau
        self.pending = 0.0 if self.prev_count is None else count - self.prev_count
        self.prev_count = count
        if not late:
            return None
        if int(p["arrive_track"]) >= 2:
            return (self.dep >= self.arr - 0.5) & ((self.arr > 0.5) | (self.dep > 0.5)) | (self.dep >= cap - 0.5)
        return self.dep >= cap - 0.5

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
        self.last_err = None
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
        idle = (np.zeros(self.nz), np.full(self.nz, 290.0), np.zeros(self.nz), False, 0.0)
        a1 = self.history[-1] if len(self.history) >= 1 else idle
        a2 = self.history[-2] if len(self.history) >= 2 else idle
        if p["gain_ff"]:
            # bước d-1 đang "bay": HVAC a1, nhiệt nội bộ của chính bước đó
            x = self._apply(self._base(reading, y_prev, self._h(a2, reading), tout, a1[3], q=self._q(a1[3], a1[4])),
                            a1[0], a1[1], a1[2])
        else:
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
        if occupied:
            self.last_occ_k = self.k
        # 10 phút cuối giờ làm việc: hành động lúc này chỉ còn ảnh hưởng tới giờ trống -> thả dải
        if occupied and day is not None and 0.0 <= self.day_end - hour < 2.0 / 12.0 - 1e-6:
            occupied = False
        if now and self.day_idle:
            self.stats["idle_steps"] += 1
        empty_zone = self._track_occupants(count, hour, now, tout) if (p["depart_release"] and now) else None
        self.last_empty = empty_zone
        if not now:
            self.dep[:] = 0.0
            self.arr[:] = 0.0
            self.day_peak = 0.0
            self.prev_count = None
            self.pending = 0.0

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
            if empty_zone is not None and np.any(empty_zone):
                # vùng đã đi hết người: như giờ trống (dải nới rộng, trọng số giữ dải thấp)
                lo = np.where(empty_zone, self.comfort[0] - float(p["release_drop_K"]), lo)
                hi = np.where(empty_zone, self.comfort[1] + float(p["release_rise_K"]), hi)
                weight = np.where(empty_zone, self.w_comfort * float(p["setback_weight"]), self.w_comfort)
                self.stats["released_zone_steps"] += int(empty_zone.sum())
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
            rate = self.rate_h
            if float(p["warm_gap_G"]) > 0.0 and ((self.k - self.last_occ_k) / 12.0 > 24.0 or not p["warm_gap_long_only"]):
                # cơ chế M2 (exp38): sau một kỳ nghỉ dài ở nơi rất lạnh (sáng thứ Hai), khối tường cũng lạnh nên vùng ấm
                # lên chậm hơn hẳn so với sáng thường ngày -> thời gian cần tăng hơn tuyến tính khi khoảng thiếu vượt g0:
                # t = gap/rate·(1 + (gap − g0)/G). Đảo lại để được khoảng thiếu cho phép khi còn `lead` giờ.
                Gk, g0 = float(p["warm_gap_G"]), float(p["warm_gap_g0"])
                lin = rate * lead
                curved = (-(Gk - g0) + np.sqrt((Gk - g0) ** 2 + 4.0 * Gk * lin)) / 2.0
                ramp_lo = lo_c - np.where(lin <= g0, lin, curved)
            else:
                ramp_lo = lo_c - rate * lead
            ramp_hi = hi_c + self.rate_c * lead
            lo = np.maximum(lo, ramp_lo)
            hi = np.minimum(hi, ramp_hi)
            if np.any(x < lo) or np.any(x > hi):
                weight = self.w_comfort
        # cơ chế C (coast): cuối ngày, vùng nào bản sao dự báo tự giữ được trong dải tới hết giờ thì thả trước
        if occupied and p["coast_enabled"] and day is not None:
            left_h = self.day_end - hour
            if 0.0 < left_h <= float(p["coast_h"]):
                steps = int(round(left_h * 12.0)) - 1        # số bước còn có người mà hành động bây giờ ảnh hưởng tới
                if steps >= 1:
                    tmin, tmax = self._free_run(x, reading, h_fly, tout, now, steps)
                    tol = float(p["coast_tol"])
                    free_ok = (tmin >= self.comfort[0] - tol) & (tmax <= self.comfort[1] + tol)
                    lo = np.where(free_ok, self.comfort[0] - p["setback_cold"], lo)
                    hi = np.where(free_ok, self.comfort[1] + p["setback_warm"], hi)
                    self.stats["coast_zone_steps"] = self.stats.get("coast_zone_steps", 0) + int(free_ok.sum())
        self.dbg = (x.copy(), lo.copy(), hi.copy(), occupied, wait)

        # ---------- nhiệt cần cho từng vùng (W, + sưởi / - làm mát) ----------
        base = self._base(x, reading, h_fly, tout, now, q=self._q(now, count))   # y_{d+2} nếu bước này không cấp gì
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
            wz = weight[g] if np.ndim(weight) else weight
            plan = self._dispatch(g, x[g], base[g], lo[g], hi[g], need[g], float(outs[a]), water, maxflow[g], wz)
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
        self.history.append((cond.copy(), supply.copy(), delivered.copy(), bool(now),
                             count if np.isfinite(count) else 0.0))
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
        off_cost = float(np.sum(weight * miss_off))
        off = {"run": 0, "setpoint": 305.0, "pressure": 0.0, "recirc": self.RECIRC_MAX,
               "damper": np.full(g.size, self.DAMPER_MIN), "cond": np.zeros(g.size), "supply": np.full(g.size, tout_a),
               "coil": np.zeros(g.size)}
        if off_cost <= 0.0:
            return off
        ret = float(np.mean(x))
        # cơ chế F (exp39): lưới mịn hơn cho gió cấp (từng 1 K) và hồi gió (từng 0,1). Ở khí hậu ôn hoà, AHU vừa phải
        # làm mát vùng trong vừa sưởi lại vùng biên: lưới thô {0; 0,35; 0,7} buộc chọn gió quá lạnh hoặc quá ấm.
        sp = np.arange(285.0, 305.0 + 1e-6, float(self.p["grid_sp_step"])) if self.p["fine_grid"] else self.SETPOINTS
        rc = np.linspace(0.0, self.RECIRC_MAX, int(self.p["grid_rc_n"])) if self.p["fine_grid"] else self.RECIRCS
        S, R = np.meshgrid(sp, rc, indexing="ij")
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
        if np.ndim(weight):
            g_coil_heat = nd / np.maximum(hot - L, 0.5)             # theo cận dưới của từng vùng (dải khác nhau)
        else:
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
        valid = None
        if self.p["press_grid"]:
            # cơ chế P: thử cả các áp suất THẤP hơn mức vùng khó nhất cần. Áp thấp -> lưu lượng tối thiểu (10 %
            # van gió) của mọi vùng khác nhỏ đi -> ít gió ngoài trời phải sưởi/làm mát và ít điện quạt; đổi lại vùng
            # khó nhất có thể thiếu một chút. Bản sao tính hết, chọn theo cùng hàm chi phí.
            K = len(self.PRESS_GRID) + 1
            Pc = np.concatenate([pres[:, None], np.broadcast_to(self.PRESS_GRID, (len(pres), K - 1))], axis=1)
            valid = (Pc <= pres[:, None] + 1e-6).ravel()
            rr = np.repeat(np.arange(len(pres)), K)
            S, R, mixed, ts, g_need = S[rr], R[rr], mixed[rr], ts[rr], g_need[rr]
            pres = Pc.ravel()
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
        if np.ndim(weight):
            comfort_cost = (miss * np.asarray(weight)[None, :]).sum(axis=1)
        else:
            comfort_cost = weight * miss.sum(axis=1)
        cost = self.w_elec * (fan + chill + pump) + self.w_gas * coilz.sum(axis=1) + comfort_cost
        if valid is not None:
            cost = np.where(valid, cost, np.inf)
        b = int(np.argmin(cost))
        if off_cost <= cost[b]:
            return off
        return {"run": 1, "setpoint": float(S[b]), "pressure": float(pres[b]), "recirc": float(R[b]),
                "damper": np.clip(gz[b] / np.maximum(full[b], 1e-9), self.DAMPER_MIN, 1.0),
                "cond": gz[b], "supply": np.full(g.size, float(ts[b, 0])), "coil": coilz[b]}
