"""Mổ xẻ điểm của một policy theo giờ trong ngày và theo ngày trong tuần.

Ghi lại từng bước: giờ địa phương, thứ, phần phạt comfort / năng lượng / carbon (đã nhân trọng số),
tiền gas, tiền điện, số người và điểm của bước. Kết quả lưu .npy (cột như trên) và in:
tỉ trọng điểm theo giờ, theo ngày, và phần gas trong chi phí năng lượng.
Đây là công cụ nhóm dùng để tìm chỗ v6 mất điểm (sáng 4–7h, cuối tuần, nạp bình nước nóng).

Ví dụ:
    python experiments/cost_anatomy.py --scenario building_train_1/fairbanks_1 --steps 2880 \
        --params '{"deep_setback_enabled": true}' --out /tmp/fb1_exp27.npy
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--steps", type=int, default=2880)
    ap.add_argument("--params", default="{}", help="WU_PARAMS JSON cho CtrlXOwn")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ["WU_PARAMS"] = args.params
    from smart_buildings import evaluate as ev
    from smart_buildings.baselines.wu_family.own import CtrlXOwn

    scen = Path(ev.DEFAULT_SCENARIOS_DIR) / args.scenario
    env = ev.load_hybrid_environment(scen / "config.gin")
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, scen)
    spec = env.action_spec()
    rf = env.reward_function
    pw, ew, cw = rf._productivity_weight, rf._energy_cost_weight, rf._carbon_emission_weight
    s = pw + ew + cw
    orig, last = rf.compute_reward, {}

    def wrap(info):
        last["r"] = orig(info)
        return last["r"]

    rf.compute_reward = wrap
    policy = CtrlXOwn(meta, spec)
    obs = env.reset()[0]
    rows = []
    for _ in range(args.steps):
        try:
            ts = env.current_local_timestamp
        except Exception:  # giờ không tồn tại lúc đổi giờ mùa hè
            ts = env.current_simulation_timestamp
        obs, r, term, trunc, _ = env.step(ev.validate_action(policy.get_action(obs), spec))
        R = last["r"]
        rows.append([ts.hour + ts.minute / 60.0, ts.dayofweek,
                     -R.normalized_productivity_regret * pw / s, R.normalized_energy_cost * ew / s,
                     R.normalized_carbon_emission * cw / s, R.natural_gas_energy_cost,
                     R.electricity_energy_cost, R.total_occupancy, -float(r)])
        if term or trunc:
            break
    a = np.array(rows)
    np.save(args.out, a)
    tot = max(a[:, 8].sum(), 1e-12)
    hour = a[:, 0].astype(int)
    day = np.arange(len(a)) // 288
    print(f"điểm {a[:, 8].mean():.6f}  comfort {a[:, 2].mean():.2e}  năng lượng {a[:, 3].mean():.2e}  "
          f"carbon {a[:, 4].mean():.2e}  gas/(gas+điện) {a[:, 5].sum() / max(a[:, 5].sum() + a[:, 6].sum(), 1e-9):.2f}")
    print("tỉ trọng theo giờ (%):", " ".join(f"{h}:{100 * a[hour == h, 8].sum() / tot:.1f}" for h in range(24)))
    print("điểm trung bình theo ngày (ngày 0 = Chủ nhật 6h):",
          " ".join(f"{d}:{a[day == d, 8].mean():.4f}" for d in range(day.max() + 1)))


if __name__ == "__main__":
    main()
