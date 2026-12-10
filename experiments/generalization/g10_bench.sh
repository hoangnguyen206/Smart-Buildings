cd /tmp/ref/viet
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CLIMATE_SELECT_PARAMS='{"force": "viet", "comfort_guard": true}' /home/user/Smart-Buildings/.venv/bin/python tools/run_eval.py --policy smart_buildings.baselines.climate_select:ClimateSelect --steps 2880 --workers 1 --tag g10_VG --scenarios /tmp/gen/scen3/building_0610/fairbanks_2 /tmp/gen/scen3/building_0610/atlanta_2 /tmp/gen/scen4/building_0611/singapore_3 /tmp/gen/scen4/building_0610/singapore_4 > /tmp/scr/g10_VG.log 2>&1
