import re, sys, math
def logres(path):
    d = {}
    try:
        for line in open(path):
            m = re.search(r"(building_\S+)\s+cost=([0-9.]+)", line)
            if m: d[m.group(1)] = float(m.group(2))
    except FileNotFoundError: pass
    return d
def csvres(path):
    d = {}
    for i, line in enumerate(open(path)):
        if i == 0: continue
        p = line.strip().split(",")
        d[p[0]] = float(p[1])
    return d
def t0map(path):
    d = {}
    for line in open(path):
        p = line.split()
        b, s = p[0].split("/")
        d[(b, s)] = float(p[1])
    return d
def key2t0(k, t0, gen):
    b, s = k.split("/")
    bid = b.replace("building_", "").replace("train_", "")
    bid = bid.lstrip("0") or "0"
    if b.startswith("building_train_") and not gen: bid = b.split("_")[-1]
    return t0.get((bid, s))

# generated
V = {}; H = {}
for t in ["gen", "gen2", "gen3", "gen4"]:
    V.update(logres(f"/tmp/scr/{t}_viet.log")); H.update(logres(f"/tmp/scr/{t}_hbd.log"))
t0g = t0map("/tmp/scr/t0_gen.txt")
def gkey(k):
    b, s = k.split("/")
    if b.startswith("building_train_"): bid = b.split("_")[-1]
    else: bid = str(int(b.split("_")[-1]) - 500)
    return t0g[(bid, s)]
T3 = {l.split()[0]: float(l.split()[1]) for f in ["/tmp/scr/t0_gen3.txt", "/tmp/scr/t0_gen4.txt"] for l in open(f)}
def gk(k):
    return T3[k] if k in T3 else gkey(k)
gen = [(k, gk(k), V[k], H[k]) for k in V if k in H]
# dev
vd = csvres("/mnt/project-files/exp33-wip/viet10.csv"); hd = csvres("/mnt/project-files/exp33-wip/hbd32_10.csv")
hd["building_train_1/fairbanks_1"] = 0.04903  # R off = TunedPolicy base
t0d = t0map("/mnt/project-files/exp33-wip/t0.txt")
dev = []
for k in vd:
    b, s = k.split("/"); bid = b.split("_")[-1]
    dev.append((k, t0d[(bid, s)], vd[k], hd[k]))
def summ(rows, name):
    if not rows: print(name, "no rows"); return
    n = len(rows)
    mv = sum(r[2] for r in rows) / n; mh = sum(r[3] for r in rows) / n
    print(f"\n== {name}: n={n}  Viet {mv:.6f}  HBD {mh:.6f}  HBD vs Viet {100*(mh/mv-1):+.2f}%  geo {100*(math.exp(sum(math.log(r[3]/r[2]) for r in rows)/n)-1):+.2f}%")
    for thr in [262, 266, 269, 272, 275, 278, 282, 286, 290, 294, 999]:
        ms = sum((r[3] if r[1] < thr else r[2]) for r in rows) / n
        nh = sum(r[1] < thr for r in rows)
        print(f"  HBD if T0<{thr}K ({thr-273.15:+.1f}C): {ms:.6f}  vs Viet {100*(ms/mv-1):+.2f}%  vs HBD {100*(ms/mh-1):+.2f}%  (HBD on {nh})")
    orc = sum(min(r[2], r[3]) for r in rows) / n
    print(f"  oracle: {orc:.6f} vs Viet {100*(orc/mv-1):+.2f}%")
if "-v" in sys.argv:
    for r in sorted(gen, key=lambda r: r[1]):
        print(f"{r[0]:40s} T0 {r[1]-273.15:+6.1f}C  V {r[2]:.5f}  H {r[3]:.5f}  {100*(r[3]/r[2]-1):+5.1f}%")
summ(gen, "GENERATED")
summ(dev, "DEV30")
summ(gen + dev, "COMBINED")
