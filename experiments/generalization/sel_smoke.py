import os, sys, json, time
sys.path.insert(0, '/home/user/Smart-Buildings'); os.chdir('/home/user/Smart-Buildings')
import numpy as np
from pathlib import Path
from smart_buildings import evaluate as ev
from smart_buildings.baselines.climate_select import ClimateSelect
sc, steps = Path(sys.argv[1]), int(sys.argv[2])
env = ev.load_hybrid_environment(sc / 'config.gin'); env._occupancy_normalization_constant = 125.0
meta = ev.create_building_meta_data(env, sc); spec = env.action_spec()
pol = ClimateSelect(meta, spec)
obs = env.reset()[0]; tot = 0.0; t = time.time()
for k in range(steps):
    obs, r, *_ = env.step(ev.validate_action(pol.get_action(obs), spec)); tot += abs(float(r))
print(sc.name, 'cost', tot / steps, 'log', pol.log, 'defn', pol.def_n if pol.adaptive else '-', f'{time.time()-t:.0f}s')
