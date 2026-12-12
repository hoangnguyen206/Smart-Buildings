"""Bộ cờ của từng phiên bản (v1, v2, ...) và công cụ kiểm tra tái hiện ZT Best.

Mỗi phiên bản = một bộ cờ cho 3 module. Chọn bằng biến môi trường TEAM_VERSION
(ví dụ TEAM_VERSION=v2); TEAM_FLAGS vẫn ghi đè từng cờ cho ablation.

Kiểm tra khung 3 module cho action giống hệt bản port ZT Best (repo bài 4,
reference/ref_ztbest.py):

    python -m smart_buildings.baselines.team_versions --version v2 --steps 2016
"""

from __future__ import annotations

V1 = {
    "sup_sensor_band": True,
    "sup_night_cool_ceiling": True,
    "sup_pi_hours": True,
    "sup_prestart_h": 1.0,
    "zone_pi": True,
    "plant_cool_hold": True,
    "plant_pi_support": True,
}

V2 = {
    **V1,
    "sup_night_cool_ceiling": False,
    "sup_prestart_h": 2.0,
    "sup_night_drop_k": 2.0,
    "sup_weekend_drop_k": 6.0,
    "sup_adaptive_cold": True,
    "zone_shift": True,
    "plant_median_supply": True,
    "plant_min_pressure": True,
}

VERSIONS = {"v0": {}, "v1": V1, "v2": V2}

# Lớp tham chiếu trong bản port ZT Best tương ứng mỗi phiên bản.
REFERENCE_CLASS = {"v1": "_ZonePIEconFixPolicy", "v2": "RefZtBest"}


def _check(version: str, building: str, weather: str, steps: int) -> int:
    from pathlib import Path

    import numpy as np

    from smart_buildings import evaluate as ev
    from smart_buildings.baselines.reference import ref_ztbest
    from smart_buildings.baselines.team_policy import TeamPolicy

    scen = Path(ev.DEFAULT_SCENARIOS_DIR) / building / weather
    env = ev.load_hybrid_environment(scen / "config.gin")
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, scen)
    spec = env.action_spec()
    team = TeamPolicy(meta, spec, flags=VERSIONS[version])
    ref_cls = getattr(ref_ztbest, REFERENCE_CLASS[version])
    ref = ref_cls(meta, spec)

    obs = env.reset()[0]
    for t in range(steps):
        a, b = team.get_action(obs), ref.get_action(obs)
        dc = np.flatnonzero(~np.isclose(a["continuous_action"], b["continuous_action"], atol=1e-5))
        dd = np.flatnonzero(a["discrete_action"] != b["discrete_action"])
        if len(dc) or len(dd):
            print(f"{building}/{weather} buoc {t}: KHAC continuous {dc.tolist()[:10]} discrete {dd.tolist()}")
            print("  team", a["continuous_action"][dc[:5]], " ref", b["continuous_action"][dc[:5]])
            return 1
        obs = env.step(ev.validate_action(b, spec))[0]
    print(f"{building}/{weather} {version}: {steps} buoc GIONG HET {REFERENCE_CLASS[version]}")
    return 0


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2")
    ap.add_argument("--building", default="building_train_1")
    ap.add_argument("--weather", default="atlanta_2")
    ap.add_argument("--steps", type=int, default=2016)
    a = ap.parse_args()
    sys.exit(_check(a.version, a.building, a.weather, a.steps))
