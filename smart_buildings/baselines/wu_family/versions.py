"""Các phiên bản từ v3 của nhóm trên nền họ controller Wu / bài 4.

    v3  "wu"      Wu – CPU A alpha 0.75: mô hình nhiệt RLS từng zone, bù trễ cảm biến 1 bước,
                  tìm điểm vận hành AHU rẻ nhất, ensemble 2 MLP sửa sai số (alpha = 0.75).

Mỗi lớp nhận PARAMS ghi đè qua biến môi trường WU_PARAMS (JSON) để chạy ablation, ví dụ
WU_PARAMS='{"residual_alpha": 0}'.
"""

from __future__ import annotations

import json
import os

from .wu_core import ResidualEnsemble, ResidualPolicy
from .wu_weights import members as _wu_members


def _overrides() -> dict:
    return json.loads(os.environ.get("WU_PARAMS") or "{}")


class WuPolicy(ResidualPolicy):
    """v3: Wu – CPU A alpha 0.75, đúng cách notebook của Wu dựng (TransferPolicy.DEFAULTS)."""

    PARAMS = {"residual_alpha": 0.75, "correction_limit": 0.25, "disagreement_limit": 0.15}

    def __init__(self, building_meta_data, action_spec=None):
        p = {**self.PARAMS, **_overrides()}
        super().__init__(building_meta_data, action_spec,
                         ensemble=ResidualEnsemble(_wu_members()),
                         alpha=float(p["residual_alpha"]),
                         correction_limit=float(p["correction_limit"]),
                         disagreement_limit=float(p["disagreement_limit"]))

