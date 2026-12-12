"""exp33 — bộ chọn nền theo khí hậu (cơ chế của nhóm, cờ CLIMATE_SELECT_PARAMS).

Hai nền tham khảo, giữ nguyên bản gốc:
  * HBD  = TunedPolicy (baselines/hbd/regime.py; notebook công khai nmindui + alifeofavibecoder), LB 0,00946.
  * Viet = TunedGatedMPC (baselines/viet_rbl/; github.com/Viet1004/neurips2026-smart-buildings-read-between-the-lines,
           Apache-2.0, dựng trên cpu_b của Daniel Wu, Apache-2.0), LB 0,00943, tham số trong submission_kwargs.json.

Quan sát của nhóm (bench 10 ngày × 30 kịch bản, 10/12): HBD rẻ hơn Viet ở gần như mọi kịch bản cần sưởi
(fairbanks_2 −7,9 %, denver_3 −6,6 %, denver_7 −5,3 %), Viet rẻ hơn ở khí hậu nóng (singapore_6 −3,8 %,
phoenix_3 −4,9 %, atlanta_5 −1,9 %). Đường chia khớp với nhiệt độ ngoài trời ở bước đầu tiên (6 h sáng Chủ nhật):
dưới khoảng 17 °C thì nhà cần sưởi trong tuần, trên đó thì chủ yếu làm mát.

Cơ chế: ở bước đầu tiên đọc nhiệt độ ngoài trời T0. Nếu T0 < cận dưới comfort − `margin_K` (mặc định 4 K,
tức 290 K ≈ 17 °C với dải 294–297 K) thì dùng HBD, ngược lại dùng Viet, và giữ nguyên lựa chọn cả episode
(mỗi nền có trạng thái học online riêng, đổi giữa chừng sẽ làm hỏng trạng thái đó).
Ngày đầu là Chủ nhật, nhà trống, nên một lần đo lúc 6 h là đủ phân biệt khí hậu.

CLIMATE_SELECT_PARAMS (JSON): {"margin_K": 4.0, "force": null | "hbd" | "viet"}; force dùng cho ablation.

exp35 — bộ chọn thích nghi (cơ chế nhóm tự viết, 2 cờ, mặc định TẮT => hành vi y hệt exp33):
  * `daily_reselect` (cơ chế D): T0 chỉ là một lần đo lúc 6 h, còn episode dài 30 ngày và có thể vắt qua mùa
    (vd. minneapolis_7: T0 19 °C nhưng trung bình 30 ngày 14 °C). Bộ chọn tự giữ nhiệt độ ngoài trời trung bình
    trượt `window_h` giờ; mỗi nửa đêm (nhà trống) nếu trung bình > θ + trễ thì chuyển sang Viet, < θ − trễ thì
    chuyển sang HBD, với θ = cận dưới comfort − `daily_center_K`. Nền được chuyển tới khởi tạo MỚI (không chạy
    song song, vì cả hai nền đều tự học từ phản ứng của nhà với hành động của chính nó).
  * `comfort_guard` (cơ chế G): bench trên toà tự sinh cho thấy Viet có thể sưởi thiếu nặng ở toà lạ (toà 0610:
    phạt tiện nghi gấp 16 lần HBD). Khi Viet đang chạy, bộ chọn đo độ thiếu/thừa nhiệt trung bình các vùng trong
    giờ có người của mỗi ngày; nếu > `guard_K` thì chuyển hẳn sang HBD và khoá (không chọn lại Viet nữa).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from .hbd.regime import TunedPolicy

VIET_DIR = Path(__file__).resolve().parent / "viet_rbl"


def _viet_kwargs() -> dict:
    kw = json.loads((VIET_DIR / "submission_kwargs.json").read_text())["kwargs"]
    kw["gate_model"] = str(VIET_DIR / kw["gate_model"][3:])          # "sb/results/..." -> đường dẫn tuyệt đối
    return kw


def _make_viet(meta, spec):
    path = str(VIET_DIR / "policies")
    if path not in sys.path:
        sys.path.insert(0, path)
    import tuned_gated  # noqa: E402  (module phẳng của repo Viet)
    return tuned_gated.TunedGatedMPC(meta, spec, **_viet_kwargs())


class ClimateSelect:
    DEFAULTS = {"margin_K": 4.0, "force": None,
                "daily_reselect": False, "daily_center_K": 2.0, "daily_hyst_K": 1.5, "window_h": 48,
                "comfort_guard": False, "guard_K": 0.5}

    def __init__(self, building_meta_data, action_spec=None):
        self.p = {**self.DEFAULTS, **json.loads(os.environ.get("CLIMATE_SELECT_PARAMS") or "{}")}
        self.meta, self.spec = building_meta_data, action_spec
        self.hbd = TunedPolicy(building_meta_data, action_spec)      # rẻ; dùng luôn bộ đọc cảm biến của HBD
        self.inner = None
        self.choice = None
        self.t0 = None
        self.adaptive = bool(self.p["daily_reselect"] or self.p["comfort_guard"])
        self.log = []                       # (bước, nền mới, lý do) để kiểm tra / ghi báo cáo
        self.k = 0
        self.temps = []                     # nhiệt độ ngoài trời mỗi bước (K)
        self.prev_hour = None
        self.locked = False
        self.def_sum, self.def_n = 0.0, 0

    def _outside(self, obs) -> float:
        h = self.hbd
        vals = [h._kelvin(obs[c], "outside_air_temperature_sensor", np.nan) for c in h.outside_col if c is not None]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    def _choose(self, obs) -> str:
        if self.p["force"] in ("hbd", "viet"):
            return self.p["force"]
        self.t0 = self._outside(obs)
        if not np.isfinite(self.t0):
            return "viet"                                            # không đọc được: nền LB tốt hơn
        return "hbd" if self.t0 < self.hbd.comfort[0] - float(self.p["margin_K"]) else "viet"

    # ------------------------------------------------------------- exp35: bộ chọn thích nghi
    def _new(self, which):
        return TunedPolicy(self.meta, self.spec) if which == "hbd" else _make_viet(self.meta, self.spec)

    def _switch(self, which, why):
        if which == self.choice:
            return
        self.inner = self._new(which)
        self.choice = which
        self.log.append((self.k, which, why))

    def _occupied(self, o, hour, day):
        h = self.reader
        if h.count_col is not None:
            c = float(o[h.count_col])
            if np.isfinite(c) and c > -0.5 and abs(c - round(c)) < 1e-6:     # số người thô (như HBD dùng)
                return c > 0.5
        if h.now_col is not None:
            return float(o[h.now_col]) > 0.5
        return day is not None and day <= 4 and h.day_start <= hour < h.day_end

    def _end_of_day(self):
        lo = self.reader.comfort[0]
        if self.p["comfort_guard"] and self.choice == "viet" and self.def_n >= 12:
            if self.def_sum / self.def_n > float(self.p["guard_K"]):
                self._switch("hbd", f"guard {self.def_sum / self.def_n:.2f}K")
                self.locked = True
        self.def_sum, self.def_n = 0.0, 0
        w = int(self.p["window_h"]) * 12
        if self.p["daily_reselect"] and not self.locked and len(self.temps) >= w:
            m = float(np.nanmean(self.temps[-w:]))
            theta, hy = lo - float(self.p["daily_center_K"]), float(self.p["daily_hyst_K"])
            if self.choice == "hbd" and m > theta + hy:
                self._switch("viet", f"mean {m - 273.15:.1f}C")
            elif self.choice == "viet" and m < theta - hy:
                self._switch("hbd", f"mean {m - 273.15:.1f}C")

    def _adaptive_action(self, obs, o):
        if self.inner is None:
            self.choice = self._choose(o)
            self.reader = TunedPolicy(self.meta, self.spec)          # chỉ dùng để giải mã cảm biến
            self.inner = self.hbd if self.choice == "hbd" else _make_viet(self.meta, self.spec)
            self.hbd = None
            self.log.append((0, self.choice, f"T0 {self.t0 - 273.15:.1f}C" if self.t0 else "force"))
        r = self.reader
        hour, day = r._clock(o)
        vals = [r._kelvin(o[c], "outside_air_temperature_sensor", np.nan) for c in r.outside_col if c is not None]
        vals = [v for v in vals if np.isfinite(v)]
        out = float(np.mean(vals)) if vals else np.nan
        self.temps.append(out if np.isfinite(out) else (self.temps[-1] if self.temps else np.nan))
        if self._occupied(o, hour, day):
            z = r._zone_temperatures(o)
            lo, hi = r.comfort
            self.def_sum += float(np.mean(np.maximum(lo - z, 0.0) + np.maximum(z - hi, 0.0)))
            self.def_n += 1
        if self.prev_hour is not None and hour < self.prev_hour - 12.0:      # qua nửa đêm
            self._end_of_day()
        self.prev_hour = hour
        self.k += 1
        return self.inner.get_action(obs)

    def get_action(self, obs):
        if self.adaptive:
            action = self._adaptive_action(obs, np.asarray(obs, dtype=float).reshape(-1))
            if self.spec is not None:
                c, d = self.spec["continuous_action"], self.spec["discrete_action"]
                action = {"continuous_action": np.clip(action["continuous_action"], c.low, c.high).astype(np.float32),
                          "discrete_action": np.clip(action["discrete_action"], d.low, d.high).astype(np.int32)}
            return action
        if self.inner is None:
            self.choice = self._choose(np.asarray(obs, dtype=float).reshape(-1))
            if self.choice == "hbd":
                self.inner = self.hbd
            else:
                self.inner = _make_viet(self.meta, self.spec)
                self.hbd = None
        action = self.inner.get_action(obs)
        if self.spec is not None:
            c, d = self.spec["continuous_action"], self.spec["discrete_action"]
            action = {"continuous_action": np.clip(action["continuous_action"], c.low, c.high).astype(np.float32),
                      "discrete_action": np.clip(action["discrete_action"], d.low, d.high).astype(np.int32)}
        return action
