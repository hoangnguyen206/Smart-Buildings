import sys, csv, yaml, glob, os
sys.path.insert(0, '/home/user/Smart-Buildings')
from smart_buildings.smart_control.utils import scenario_generator as sg
import numpy as np, datetime as dt
out = {}
for p in sg.list_weather_presets():
    w = sg.load_weather_config(p)
    path = os.path.join('/home/user/Smart-Buildings/smart_buildings/weather', w.weather_csv)
    rows = list(csv.DictReader(open(path)))
    ts = [dt.datetime.strptime(r['Time'], '%Y%m%d-%H%M') for r in rows]; T = np.array([float(r['TempC']) for r in rows])
    st = dt.datetime.strptime(w.start_timestamp, '%Y-%m-%d %H:%M')
    i = next(k for k, t in enumerate(ts) if t >= st)
    out[p] = dict(t0=T[i], d1=T[i:i+24].mean(), d1min=T[i:i+24].min(), d10=T[i:i+240].mean(), d30=T[i:i+720].mean())
import json; json.dump(out, open('/tmp/scr/preset_wx.json', 'w'), indent=0)
pt = {l.split()[0]: float(l.split()[1]) - 273.15 for l in open('/tmp/scr/preset_t0.txt')}
for p in sorted(out, key=lambda p: out[p]['d30']):
    o = out[p]; print(f"{p:14s} T0csv {o['t0']:6.1f} T0env {pt.get(p, float('nan')):6.1f} d1 {o['d1']:6.1f} d10 {o['d10']:6.1f} d30 {o['d30']:6.1f}")
