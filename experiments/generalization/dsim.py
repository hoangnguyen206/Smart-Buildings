import sys, csv, os, datetime as dt, numpy as np
sys.path.insert(0, '/home/user/Smart-Buildings')
from smart_buildings.smart_control.utils import scenario_generator as sg
TH = 294.0 - 273.15 - float(sys.argv[1]); HY = float(sys.argv[2]); W = int(sys.argv[3])
for p in sorted(sg.list_weather_presets()):
    w = sg.load_weather_config(p)
    rows = list(csv.DictReader(open(os.path.join('/home/user/Smart-Buildings/smart_buildings/weather', w.weather_csv))))
    ts = [dt.datetime.strptime(r['Time'], '%Y%m%d-%H%M') for r in rows]; T = np.array([float(r['TempC']) for r in rows])
    st = dt.datetime.strptime(w.start_timestamp, '%Y-%m-%d %H:%M'); i0 = next(k for k, t in enumerate(ts) if t >= st)
    cur = 'H' if T[i0] < 16.85 else 'V'; seq = [cur]; sw = []
    for h in range(1, 720):
        i = i0 + h
        if ts[i].hour == 0 and h >= W:
            m = T[i - W:i].mean()
            if cur == 'H' and m > TH + HY: cur = 'V'; sw.append((h // 24, 'V', round(m, 1)))
            elif cur == 'V' and m < TH - HY: cur = 'H'; sw.append((h // 24, 'H', round(m, 1)))
    if sw: print(f"{p:14s} start {seq[0]}  switches {sw}")
