"""exp34 — cơ chế W của nhóm trên nền Viet (Read Between the Lines, TunedGatedMPC, LB 0,00943).

Điểm yếu đo được (bench 10 ngày, 10/12): ở lạnh sâu, nền Viet mở cửa khi nhà chưa ấm.
  * fairbanks_1: phạt comfort 0,00241 (5 % chi phí, gấp 7 lần HBD); 58 % rơi vào sáng thứ Hai sau cuối tuần
    (lựa chọn đêm lạnh: thả tới 264,6 K, làm ấm theo đường thẳng 6,06 h, không đủ), phần còn lại sáng các ngày
    thường (đêm thường: sàn 275,4 K, chỉ làm ấm trong giờ cuối nhờ cờ comfort_mode_soon). Phạt tập trung 6–9 h.
  * fairbanks_2: phạt comfort gấp 7 lần HBD chưa tune, ở sáng thứ Hai và thứ Ba.
  Các tham số của Viet được tune một lần cho mọi toà; nhà nào làm ấm chậm hơn mức đó thì luôn mở cửa muộn.

Cơ chế W (`warmup_learn_enabled`): học phần lead làm ấm còn thiếu từ chính các buổi sáng đã đo, phản hồi một chiều.
  * Mỗi buổi sáng làm việc có người tới (bỏ ngày lễ: không có ai trong `holiday_check_h` giờ đầu), đo τ = số giờ từ lúc
    mở cửa tới khi độ thiếu lớn nhất trong các zone (cận dưới comfort − nhiệt độ đo) xuống dưới `reach_tol_K` (0,25 K), tối đa 6 h.
  * Hai biến học riêng: E_ngắn cho đêm thường, E_dài cho quãng trống > 24 h (cuối tuần). Muộn (τ > `late_h`)
    thì E += `gain`·τ; đúng giờ thì E −= `decay_h`; E trong [0, `max_extra_h`]. Đêm dài dùng max(E_dài, E_ngắn).
  * Lúc đóng cửa, nền Viet chọn (sàn S, lead L) cho đêm; W chỉ cộng E vào L. E = 0 thì giống hệt nền.
  Vì chỉ tăng khi đo thấy muộn, ở khí hậu ôn hoà (sáng nào cũng kịp) W không bao giờ kích hoạt: khác cơ chế R trên HBD
  (đặt sàn theo mô hình, có hại trên LB vì kích hoạt cả khi không cần).

VIET_OWN_PARAMS (JSON) ghi đè OWN; mặc định tắt = nền Viet nguyên bản; {"warmup_learn_enabled": true} = W1.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

VIET_DIR = Path(__file__).resolve().parent / "viet_rbl"
if str(VIET_DIR / "policies") not in sys.path:
    sys.path.insert(0, str(VIET_DIR / "policies"))

import tuned_gated  # noqa: E402  (module phẳng của repo Viet)


def viet_kwargs() -> dict:
    kw = json.loads((VIET_DIR / "submission_kwargs.json").read_text())["kwargs"]
    kw["gate_model"] = str(VIET_DIR / kw["gate_model"][3:])          # "sb/results/..." -> đường dẫn tuyệt đối
    return kw


class VietOwn(tuned_gated.TunedGatedMPC):
    OWN = {
        "warmup_learn_enabled": False,          # kết quả âm (nhật ký 10/12), giữ để tái lập
        "reach_tol_K": 0.25,
        "late_h": 0.25,
        "gain": 0.75,
        "decay_h": 0.25,
        "max_extra_h": 6.0,
        "max_track_h": 6.0,
        "holiday_check_h": 3.0,
        "long_only": False,              # W2: chỉ học/áp dụng cho quãng trống dài (sáng thứ Hai)
    }

    def __init__(self, building_meta_data, action_spec=None, **kw):
        self.own = {**self.OWN, **json.loads(os.environ.get("VIET_OWN_PARAMS") or "{}")}
        kwargs = viet_kwargs()
        kwargs.update(kw)
        super().__init__(building_meta_data, action_spec, **kwargs)

    def reset(self):
        super().reset()
        self.w_extra = {"short": 0.0, "long": 0.0}
        self.w_night = "long"            # tập bắt đầu sáng Chủ nhật: đêm đầu là quãng trống dài
        self.w_track = None              # (bước mở cửa, loại đêm, đã thấy người?)
        self.w_prev_now = False
        self.w_step = 0
        self.w_log = []

    # ---------------------------------------------------------------- chọn đêm
    def choose(self, s):
        option, x = super().choose(s)
        self.w_night = "long" if s["to_open"] > 24.0 else "short"
        if not self.own["warmup_learn_enabled"]:
            return option, x
        extra = 0.0 if self.own["long_only"] else self.w_extra["short"]
        if self.w_night == "long":
            extra = max(extra, self.w_extra["long"])
        if extra <= 0.0:
            return option, x
        return (option[0], float(option[1]) + extra), x

    # ---------------------------------------------------------------- đo buổi sáng
    def _w_measure(self, obs, now):
        if now and not self.w_prev_now:
            self.w_track = {"k0": self.w_step, "night": self.w_night, "seen": False, "tau": None}
        self.w_prev_now = now
        tr = self.w_track
        if tr is None:
            return
        if not now:                           # đóng cửa trước khi đo xong: bỏ
            self.w_track = None
            return
        hours = (self.w_step - tr["k0"]) / 12.0
        idx = getattr(self, "occupancy_index", None)
        if idx is not None:
            count = float(obs[idx])
            if np.isfinite(count) and count > 0.0:
                tr["seen"] = True
        if tr["tau"] is None:
            deficit = float(np.max(np.maximum(self.comfort_band[0] - self._zone_temperatures(obs), 0.0)))
            if deficit < float(self.own["reach_tol_K"]):
                tr["tau"] = max(hours - 1.0 / 12.0, 0.0)      # số đọc trễ một bước
            elif hours >= float(self.own["max_track_h"]):
                tr["tau"] = hours
        if not tr["seen"]:
            if hours >= float(self.own["holiday_check_h"]):
                self.w_track = None           # không ai tới: ngày lễ, không học
            return
        if tr["tau"] is None:
            return
        night, tau = tr["night"], tr["tau"]
        e = self.w_extra[night]
        if tau > float(self.own["late_h"]):
            e = e + float(self.own["gain"]) * tau
        else:
            e = e - float(self.own["decay_h"])
        self.w_extra[night] = float(np.clip(e, 0.0, float(self.own["max_extra_h"])))
        self.w_log.append((night, round(tau, 2), round(self.w_extra[night], 2)))
        self.w_track = None

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        if self.own["warmup_learn_enabled"]:
            self._w_measure(obs, now)
        self.w_step += 1
        return super().get_action(obs)
