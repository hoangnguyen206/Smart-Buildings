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
    DEFAULTS = {"margin_K": 4.0, "force": None}

    def __init__(self, building_meta_data, action_spec=None):
        self.p = {**self.DEFAULTS, **json.loads(os.environ.get("CLIMATE_SELECT_PARAMS") or "{}")}
        self.meta, self.spec = building_meta_data, action_spec
        self.hbd = TunedPolicy(building_meta_data, action_spec)      # rẻ; dùng luôn bộ đọc cảm biến của HBD
        self.inner = None
        self.choice = None
        self.t0 = None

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

    def get_action(self, obs):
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
