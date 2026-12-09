"""Bench bật/tắt các cơ chế tự viết của nhóm (wu_family/own.py) trên cùng bộ kịch bản.

Mỗi cơ chế là một cờ trong CtrlXOwn.PARAMS; tắt cờ thì bộ điều khiển giống hệt bản trước.
Script chạy từng cấu hình trên từng kịch bản (song song theo tiến trình), ghi JSONL từng lần
chạy và in bảng Markdown: điểm (mean |reward|, thấp hơn là tốt), tách comfort / năng lượng / carbon,
và chênh lệch so với cấu hình gốc (dòng đầu tiên).

Mặc định 2880 bước = 10 ngày: episode bắt đầu Chủ nhật 6h, nên 10 ngày có đủ cuối tuần và sáng
thứ Hai tuần sau. (Cửa sổ 7 ngày kết thúc trước sáng thứ Hai, phóng đại mọi cơ chế thả nhà cuối tuần.)

Ví dụ:
    python experiments/bench_onoff.py --steps 2880 --jobs 4 \
        --scenarios building_train_1/fairbanks_1 building_train_8/fairbanks_8 \
                    building_train_1/denver_7 building_train_1/atlanta_2 \
        --configs 'v6={}' 'exp27={"deep_setback_enabled": true}' \
                  'exp28={"water_learn_enabled": true}'
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_one(name: str, params: str, scenario: str, steps: int) -> dict:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ["WU_PARAMS"] = params
    from smart_buildings import evaluate as ev
    from smart_buildings.baselines.wu_family.own import CtrlXOwn

    scen = Path(ev.DEFAULT_SCENARIOS_DIR) / scenario
    env = ev.load_hybrid_environment(scen / "config.gin")
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, scen)
    spec = env.action_spec()
    rf = env.reward_function
    w = rf._productivity_weight + rf._energy_cost_weight + rf._carbon_emission_weight
    orig, last = rf.compute_reward, {}

    def wrap(info):
        last["r"] = orig(info)
        return last["r"]

    rf.compute_reward = wrap
    policy = CtrlXOwn(meta, spec)
    obs = env.reset()[0]
    tot = comfort = energy = carbon = 0.0
    t0 = time.time()
    for t in range(steps):
        obs, r, term, trunc, _ = env.step(ev.validate_action(policy.get_action(obs), spec))
        resp = last["r"]
        tot -= float(r)
        comfort -= resp.normalized_productivity_regret * rf._productivity_weight / w
        energy += resp.normalized_energy_cost * rf._energy_cost_weight / w
        carbon += resp.normalized_carbon_emission * rf._carbon_emission_weight / w
        if term or trunc:
            break
    n = t + 1
    return {"config": name, "params": params, "scenario": scenario, "steps": n, "score": tot / n,
            "comfort": comfort / n, "energy": energy / n, "carbon": carbon / n,
            "seconds": round(time.time() - t0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True, help="ten=JSON WU_PARAMS; cấu hình đầu là gốc")
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=2880)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "experiments" / "bench_onoff.jsonl"))
    args = ap.parse_args()
    configs = [c.split("=", 1) for c in args.configs]
    jobs = [(name, params, sc, args.steps) for name, params in configs for sc in args.scenarios]
    results = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for res in pool.map(run_one, *zip(*jobs)):
            results.append(res)
            with open(args.out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(json.dumps(res), flush=True)
    base = {r["scenario"]: r["score"] for r in results if r["config"] == configs[0][0]}
    print("\n| Cấu hình | Kịch bản | Điểm | Comfort | Năng lượng | Carbon | So với gốc |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        d = (r["score"] / max(base[r["scenario"]], 1e-12) - 1.0) * 100.0 if r["scenario"] in base else float("nan")
        print(f"| {r['config']} | {r['scenario']} | {r['score']:.6f} | {r['comfort']:.2e} | "
              f"{r['energy']:.2e} | {r['carbon']:.2e} | {d:+.1f} % |")
    for name, _ in configs:
        tot = sum(r["score"] for r in results if r["config"] == name)
        tb = sum(base.values())
        print(f"Tổng {name}: {tot:.6f} ({(tot / max(tb, 1e-12) - 1) * 100:+.1f} % so với {configs[0][0]})")


if __name__ == "__main__":
    main()
