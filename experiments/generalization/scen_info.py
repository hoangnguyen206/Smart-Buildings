import os,sys,glob
sys.path.insert(0,'/home/user/Smart-Buildings'); os.chdir('/home/user/Smart-Buildings')
import numpy as np
from smart_buildings import evaluate as ev
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
def one(sc):
    import os; os.chdir('/home/user/Smart-Buildings')
    env=ev.load_hybrid_environment(Path(sc)/'config.gin'); env._occupancy_normalization_constant=125.0
    meta=ev.create_building_meta_data(env,Path(sc))
    names=list(meta['observation_field_names'])
    obs=env.reset()[0]
    idx=[i for i,n in enumerate(names) if 'outside_air_temperature' in n]
    nz=sum(1 for n in names if 'zone_air_temperature' in n)
    nahu=sum(1 for n in names if 'supply_air_heating_temperature_setpoint' in n or 'supply_air_temperature_setpoint' in n)
    return '/'.join(sc.split('/')[-2:]), float(np.mean(obs[idx])), nz, nahu, len(names)
scs=sorted(glob.glob(sys.argv[1]))
with ProcessPoolExecutor(2) as p:
    for r in p.map(one,scs): print(r[0], f"{r[1]:.2f}", "zones",r[2],"ahu",r[3],"obs",r[4])
