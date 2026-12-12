"""Policy của nhóm: khung ghép 3 module (Hoàng giữ; thành viên KHÔNG sửa file này).

Mỗi người chỉ sửa file module của mình:

    team_supervisor.py   Hưng    lịch vận hành: chế độ, dải nhiệt độ mục tiêu, bật/tắt máy
    team_plant.py        Duy     AHU (gió cấp, áp tĩnh, hồi lưu, bật/tắt) + nước nóng
    team_zone.py         Hoàng   damper và van reheat từng zone

Một bước 5 phút chạy theo thứ tự:

    ctx = supervisor.plan(obs)                         -> StepContext (dải mục tiêu, chế độ)
    zone.command(obs, ctx, continuous, discrete)       -> chỉ ghi damper/reheat
    plant.command(obs, ctx, continuous, discrete)      -> chỉ ghi AHU + nước nóng + discrete
    supervisor.finalize(obs, ctx, continuous, discrete)-> chỉ ghi discrete (ép bật/tắt)

Sau mỗi hook, khung kiểm tra module chỉ ghi vào phần action của mình. Ghi sai chỗ sẽ báo lỗi
(STRICT = True, dùng khi phát triển) hoặc bị hoàn lại kèm cảnh báo (STRICT = False, dùng khi nộp).

Khi mọi cờ ở mặc định ban đầu, policy này cho action GIỐNG HỆT pid_water
(kiểm bằng `python -m smart_buildings.baselines.team_policy`).

Bật/tắt kỹ thuật để làm ablation, không cần sửa code:

    TEAM_FLAGS="zone_pi=1,plant_keep_on_24h=0" python -m smart_buildings.evaluate --policies team ...

Chạy:

    python -m smart_buildings.evaluate --policies team --buildings building_train_1 --weathers atlanta_2 --steps 288
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.baselines.team_common import StepContext, TeamModule
from smart_buildings.baselines.team_plant import Plant
from smart_buildings.baselines.team_supervisor import Supervisor
from smart_buildings.baselines.team_zone import ZoneController


def _parse_flag_value(text: str) -> Any:
    t = text.strip().lower()
    if t in ("1", "true", "on", "yes"):
        return True
    if t in ("0", "false", "off", "no"):
        return False
    try:
        return float(t)
    except ValueError:
        return text.strip()


def parse_flag_overrides(spec: str | None) -> dict[str, Any]:
    """'a=1,b=0,c=0.5' -> {'a': True, 'b': False, 'c': 0.5}."""
    out: dict[str, Any] = {}
    for part in (spec or "").split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise ValueError(f"TEAM_FLAGS: '{part}' thieu dau '=' (dang dung: ten_co=1)")
        key, value = part.split("=", 1)
        out[key.strip()] = _parse_flag_value(value)
    return out


class TeamPolicy(PIDWaterResetPolicy):
    # True: module ghi sai phần action -> báo lỗi ngay. Notebook nộp bài đặt False.
    STRICT = True
    # Bộ cờ dùng khi không đặt TEAM_VERSION (xem team_versions.py).
    DEFAULT_VERSION = "v0"

    def __init__(self, building_meta_data, action_spec=None, flags: dict[str, Any] | None = None):
        super().__init__(building_meta_data, action_spec)
        self._build_obs_indices()

        self.supervisor = Supervisor(self)
        self.plant = Plant(self)
        self.zone = ZoneController(self)
        self.modules: dict[str, TeamModule] = {
            "supervisor": self.supervisor, "plant": self.plant, "zone": self.zone}

        # Phiên bản (bộ cờ) mặc định: DEFAULT_VERSION, đổi bằng TEAM_VERSION=v1/v2/...
        from smart_buildings.baselines.team_versions import VERSIONS
        version = os.environ.get("TEAM_VERSION") or self.DEFAULT_VERSION
        overrides = dict(VERSIONS[version])
        overrides.update(parse_flag_overrides(os.environ.get("TEAM_FLAGS")))
        overrides.update(flags or {})
        self._apply_flag_overrides(overrides)
        self._build_ownership()
        self.violations: list[str] = []
        # Hạ cận dưới (K) cho bước hiện tại, do supervisor đặt (hạ đêm / cuối tuần).
        # Áp vào dải từng zone và vào sai số AHU; 0 = giống pid_water.
        self.band_drop = 0.0

    @property
    def name(self) -> str:
        # Tên thư mục kết quả (results/<building>/<weather>/team) và khoá cho score_leaderboard.
        return "team"

    # ------------------------------------------------------------------ bước chính
    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        ctx = self.supervisor.plan(obs)
        self.last_ctx = ctx
        self._call("zone", self.zone.command, obs, ctx, continuous, discrete)
        self._call("plant", self.plant.command, obs, ctx, continuous, discrete)
        self._call("supervisor", self.supervisor.finalize, obs, ctx, continuous, discrete)

        # Lưới an toàn cuối: không bao giờ gửi NaN hay giá trị ngoài [-1, 1].
        continuous = np.clip(np.nan_to_num(continuous, nan=0.0), -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}

    # ------------------------------------------------------------------ tiện ích cho module
    def hour_frac(self, obs: np.ndarray) -> float:
        """Giờ trong ngày có phần lẻ (0..24), ví dụ 6.5 = 6h30."""
        angle = float(np.arctan2(obs[self.hod_sin_index], obs[self.hod_cos_index]))
        if angle < 0:
            angle += 2 * np.pi
        return 24.0 * angle / (2 * np.pi)

    def zone_temps(self, obs: np.ndarray) -> dict[str, float]:
        """{VAV_id: nhiệt độ zone (K)} cho mọi zone có cảm biến."""
        return {vav: self._denormalize_zone_temp(obs[i]) for vav, i in self._zone_obs_index.items()}

    def outside_air_temp(self, obs: np.ndarray) -> float | None:
        """Nhiệt độ ngoài trời (K), trung bình các cảm biến AHU; None nếu không có."""
        values = [float(obs[i]) for i in self._oat_indices if np.isfinite(obs[i])]
        return float(np.mean(values)) if values else None

    def num_occupants(self, obs: np.ndarray) -> float:
        return float(obs[self._occupancy_idx]) if self._occupancy_idx is not None else 0.0

    def comfort_mode_now(self, obs: np.ndarray) -> float:
        return float(obs[self._comfort_now_idx]) if self._comfort_now_idx is not None else 0.0

    def comfort_mode_soon(self, obs: np.ndarray) -> float:
        return float(obs[self._comfort_soon_idx]) if self._comfort_soon_idx is not None else 0.0

    def _zone_band(self, obs, vav_id, low, high):
        lo, hi = super()._zone_band(obs, vav_id, low, high)
        return lo - self.band_drop, hi

    def _ahu_error(self, obs, ctrl, low, high):
        return super()._ahu_error(obs, ctrl, low - self.band_drop, high)

    def outside_kelvin_first(self, obs: np.ndarray) -> float | None:
        """Nhiệt độ ngoài trời (K) của cảm biến AHU đầu tiên (như ZT Best dùng)."""
        return float(obs[self._oat_indices[0]]) if self._oat_indices else None

    @property
    def holidays(self):
        return self.metadata.get("holidays", set())

    # ------------------------------------------------------------------ nội bộ khung
    def _build_obs_indices(self) -> None:
        names = list(self.field_names)

        def find(field: str) -> int | None:
            return names.index(field) if field in names else None

        self._zone_obs_index = {
            vav: obs_idx for ctrl in self.ahu_controllers for vav, obs_idx, _ in ctrl["zones"]}
        self._oat_indices = [c["oat_idx"] for c in self.ahu_controllers if c.get("oat_idx") is not None]
        self._occupancy_idx = find("num_occupants")
        self._comfort_now_idx = find("comfort_mode_now")
        self._comfort_soon_idx = find("comfort_mode_soon")

    def _apply_flag_overrides(self, overrides: dict[str, Any]) -> None:
        owner: dict[str, TeamModule] = {}
        for mod_name, mod in self.modules.items():
            for key in mod.flags:
                if key in owner:
                    raise ValueError(f"Co '{key}' bi khai bao o 2 module; dat tien to khac nhau.")
                owner[key] = mod
        unknown = sorted(set(overrides) - set(owner))
        if unknown:
            raise ValueError(f"TEAM_FLAGS co co khong ton tai: {unknown}. Cac co hien co: {sorted(owner)}")
        for key, value in overrides.items():
            owner[key].flags[key] = value

    def all_flags(self) -> dict[str, Any]:
        return {k: v for mod in self.modules.values() for k, v in mod.flags.items()}

    def _build_ownership(self) -> None:
        zone_idx = {i for d in self.zone_action_indices.values() for i in d.values()}
        plant_idx = set(self.temp_indices) | set(self.pressure_indices) \
            | set(self.recirculation_indices) | set(self.water_indices)
        all_disc = set(range(self.n_discrete))
        # (chỉ số continuous được ghi, chỉ số discrete được ghi)
        self._owns = {
            "zone": (zone_idx, set()),
            "plant": (plant_idx - zone_idx, all_disc),
            "supervisor": (set(), all_disc),
        }

    def _call(self, mod_name: str, fn, obs, ctx: StepContext, continuous, discrete) -> None:
        before_c, before_d = continuous.copy(), discrete.copy()
        fn(obs, ctx, continuous, discrete)
        own_c, own_d = self._owns[mod_name]
        changed_c = {int(i) for i in np.flatnonzero(
            ~((continuous == before_c) | (np.isnan(continuous) & np.isnan(before_c))))}
        changed_d = {int(i) for i in np.flatnonzero(discrete != before_d)}
        bad_c, bad_d = sorted(changed_c - own_c), sorted(changed_d - own_d)
        if not bad_c and not bad_d:
            return
        msg = (f"Module '{mod_name}' ghi vao phan action khong thuoc no: "
               f"continuous {bad_c}, discrete {bad_d}")
        if self.STRICT:
            raise RuntimeError(msg)
        if msg not in self.violations:
            self.violations.append(msg)
            warnings.warn(msg + " (da hoan lai)")
        continuous[bad_c] = before_c[bad_c]
        discrete[bad_d] = before_d[bad_d]


# ---------------------------------------------------------------------- tự kiểm tra
def _self_check(building: str = "building_train_1", weather: str = "atlanta_2",
                steps: int = 576) -> None:
    """Chạy song song TeamPolicy và pid_water trên cùng observation, so action từng bước.

    Với cờ mặc định, hai action phải giống hệt nhau. Dùng sau khi sửa khung, hoặc để thấy
    module của mình đã làm action khác pid_water từ bước nào.
    """
    from pathlib import Path

    from smart_buildings import evaluate as ev

    scen = Path(ev.DEFAULT_SCENARIOS_DIR) / building / weather
    env = ev.load_hybrid_environment(scen / "config.gin")
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, scen)
    spec = env.action_spec()
    team, ref = TeamPolicy(meta, spec), PIDWaterResetPolicy(meta, spec)
    print("Co dang dung:", team.all_flags() or "(chua co co nao)")

    obs = env.reset()[0]
    first_diff = None
    for t in range(steps):
        a, b = team.get_action(obs), ref.get_action(obs)
        same = (np.array_equal(a["discrete_action"], b["discrete_action"])
                and np.allclose(a["continuous_action"], b["continuous_action"], atol=1e-6))
        if not same and first_diff is None:
            first_diff = t
            dc = np.flatnonzero(~np.isclose(a["continuous_action"], b["continuous_action"], atol=1e-6))
            print(f"Buoc {t}: khac pid_water o continuous {dc.tolist()[:10]}, "
                  f"discrete {np.flatnonzero(a['discrete_action'] != b['discrete_action']).tolist()}")
        obs = env.step(ev.validate_action(a, spec))[0]
    print(f"{steps} buoc: " + ("GIONG HET pid_water" if first_diff is None
                                else f"KHAC pid_water tu buoc {first_diff}"))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="So action cua TeamPolicy voi pid_water.")
    ap.add_argument("--building", default="building_train_1")
    ap.add_argument("--weather", default="atlanta_2")
    ap.add_argument("--steps", type=int, default=576)
    args = ap.parse_args()
    _self_check(args.building, args.weather, args.steps)
