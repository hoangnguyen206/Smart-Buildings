import json, re, math, sys
sys.argv=['x']; exec(open('/tmp/scr/gen_sel.py').read().split('def summ')[0])
wx = json.load(open('/tmp/scr/preset_wx.json'))
rows = [(k, wx[k.split('/')[1]], v, h, 'gen') for k, _, v, h in gen] + [(k, wx[k.split('/')[1]], v, h, 'dev') for k, _, v, h in dev]
print("n", len(rows))
for feat in ['t0', 'd1', 'd10', 'd30']:
    print(f"\n-- feature {feat}")
    for src in ['gen', 'dev', 'all']:
        R = [r for r in rows if src == 'all' or r[4] == src]
        mv = sum(r[2] for r in R) / len(R); mh = sum(r[3] for r in R) / len(R)
        best = []
        for thr in [0, 4, 8, 10, 12, 14, 16, 17, 18, 20, 22, 24, 26, 99]:
            ms = sum((r[3] if r[1][feat] < thr else r[2]) for r in R) / len(R)
            best.append(f"{thr}:{100*(ms/mv-1):+.2f}")
        print(f"  {src:3s} n={len(R)} HBDvsViet {100*(mh/mv-1):+.2f}% |", ' '.join(best))
# per scenario sorted by d10, relative diff
print()
for r in sorted(rows, key=lambda r: r[1]['d10']):
    if r[1]['d10'] > 12: print(f"{r[4]} {r[0]:36s} t0 {r[1]['t0']:5.1f} d1 {r[1]['d1']:5.1f} d10 {r[1]['d10']:5.1f}  H/V {100*(r[3]/r[2]-1):+6.1f}%  V {r[2]:.5f}")
