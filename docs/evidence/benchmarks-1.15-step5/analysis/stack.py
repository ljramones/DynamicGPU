import sys, collections, json
sys.path.insert(0, sys.argv[0].rsplit("/",1)[0]); from common import *
ls = lines(sys.argv[1])
rows = [r for r in raw(ls, "pass") if r["phase"] == "prefill"]
by = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rows: by[int(r["tokens"])][int(r["round"])][r["arm"]] = (float(r["wall_us"]) / 1e3, float(r["gpu_us"]) / 1e3, int(r["order"]))
out = []
print("| Tokens | Arm | Wall median ms | tok/s | GPU median ms |")
for t in sorted(by):
    rounds = by[t]; arms = sorted({a for rd in rounds.values() for a in rd})
    for a in arms:
        w = [rd[a][0] for rd in rounds.values() if a in rd]; g = [rd[a][1] for rd in rounds.values() if a in rd]
        print(f"| {t} | {a} | {med(w):.1f} | {t/(med(w)/1e3):.0f} | {med(g):.1f} |")
print()
print("| Tokens | Ratio | Median paired ratio | p10–p90 | Direct faster in | Median paired difference ms | p10–p90 ms |")
for t in sorted(by):
    rounds = by[t]
    for num, den in (("direct", "resident"), ("direct", "TILED"), ("direct", "two-pass"), ("routed", "TILED"), ("routed", "direct")):
        pr = [(rd[num][0], rd[den][0]) for rd in rounds.values() if num in rd and den in rd]
        if not pr: continue
        ratios = [a / b for a, b in pr]; diffs = [a - b for a, b in pr]
        wins = sum(a < b for a, b in pr)
        print(f"| {t} | {num}/{den} | {med(ratios):.3f} | {pct(ratios,.1):.3f}–{pct(ratios,.9):.3f} | {wins}/{len(pr)} | {med(diffs):.1f} | {pct(diffs,.1):.1f}–{pct(diffs,.9):.1f} |")
sel = [l for l in ls if l.startswith("block-selected|") or l.startswith("block-parity|")]
print(); print("\n".join(sel))
