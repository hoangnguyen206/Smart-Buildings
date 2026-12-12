import sys, random, hashlib
sys.path.insert(0, '/home/user/Smart-Buildings')
from pathlib import Path
from smart_buildings.run_floor_generator import save_config, summarize, DEFAULT_RANGES
from smart_buildings.smart_control.utils.config_generator import generate_config
from smart_buildings.smart_control.utils.materials import draw_materials
from smart_buildings.smart_control.utils.scenario_generator import check_zone_floor_areas, scenario_config_from_dict
# training-like ranges: envelope of the 6 shipped training buildings
SMALL = dict(width=(310, 440), height=(185, 310), num_floors=(2, 4), min_room_size=(25, 36),
             room_size_span=(11, 16), shape_ratio=(0.28, 0.40), composite_coverage=(0.65, 0.85),
             composite_style="architectural", num_ahus=(3, 9), occupants_per_zone=(1, 2))
plan = [(610, "composite", SMALL), (611, "composite", SMALL), (612, "composite", SMALL),
        (613, "composite", SMALL), (614, "composite", SMALL), (615, "composite", SMALL),
        (616, "h_shape", DEFAULT_RANGES), (617, "u_shape", SMALL)]
out = Path('/tmp/gen/buildings3'); out.mkdir(parents=True, exist_ok=True)
seeds = [p[0] for p in plan]
digest = hashlib.sha256(repr(seeds).encode()).digest()
mats = draw_materials(random.Random(int.from_bytes(digest[:8], "big")), len(seeds))
for (seed, shape, rng), m in zip(plan, mats):
    tries = 0
    s = seed
    while True:
        cfg = generate_config(name=f"building_{seed:04d}", seed=s, building_shape=shape, **rng)
        cfg["materials"] = m
        try:
            check_zone_floor_areas(scenario_config_from_dict(cfg)); break
        except ValueError as e:
            print("  skip", s, e); s += 1000; tries += 1
            if tries > 5: raise
    summarize(cfg)
    save_config(cfg, out, save_pdf=False, show=False)
