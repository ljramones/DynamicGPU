"""Whole-stack (32-layer Q4K) comparison of TILED (mode 0: today's public QuantizedGemm route), routed (mode 4: direct
from 17) and routed-skinny (mode 5: as 4 with composite SKINNY for K/V up to 33). python3 stack6.py SUITE.xml OUT.csv"""
import sys, os, csv, collections, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import lines, raw, pct
ls = lines(sys.argv[1])
rows = [r for r in raw(ls, "pass") if r["phase"] == "prefill"]
by = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rows: by[int(r["tokens"])][int(r["round"])][r["arm"]] = (float(r["wall_us"]) / 1e3, float(r["gpu_us"]) / 1e3, int(r["submissions"]))
out = []
for t in sorted(by):
    rounds = by[t]; arms = sorted({a for rd in rounds.values() for a in rd})
    assert all(set(rd) == set(arms) for rd in rounds.values()), t
    med = {a: st.median(rd[a][0] for rd in rounds.values()) for a in arms}
    for num, den in (("routed", "TILED"), ("routed-skinny", "TILED"), ("routed-skinny", "routed")):
        if num not in arms or den not in arms: continue
        pr = [(rd[num][0], rd[den][0], rd[num][1], rd[den][1]) for rd in rounds.values()]
        ratios = [a / b for a, b, _, _ in pr]
        out.append(dict(tokens=t, arm=num, versus=den, rounds=len(pr), wall_ms=round(med[num], 3), versus_wall_ms=round(med[den], 3),
                        tok_s=round(t / (med[num] / 1e3), 1), ratio=round(st.median(ratios), 4), p10=round(pct(ratios, .1), 4), p90=round(pct(ratios, .9), 4),
                        wins=sum(a < b for a, b, _, _ in pr), gpu_ratio=round(st.median(c / d for _, _, c, d in pr), 4)))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for o in out: print(o["tokens"], o["arm"], "/", o["versus"], o["ratio"], "%s-%s" % (o["p10"], o["p90"]), "wins %d/%d" % (o["wins"], o["rounds"]), "wall", o["wall_ms"], "vs", o["versus_wall_ms"])
