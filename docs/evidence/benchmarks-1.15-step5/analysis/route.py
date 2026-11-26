"""Paired routing analysis: per case, direct over AUTO wall per round; decision rule <=0.95 median and >=10/12 wins."""
import sys, collections, json
sys.path.insert(0, sys.argv[0].rsplit("/",1)[0]); from common import *
rows = []
for f in sys.argv[1:]:
    if f.startswith("--"): continue
    rows += [r for r in raw(lines(f), "product") if r["section"].startswith("route")]
cases = collections.OrderedDict()
for r in rows:
    key = (r["backend"], r["section"], r["format"], r["block"], r["n"], r["k"], r["output"], r["epilogue"], int(r["m"]), r["seed"])
    cases.setdefault(key, collections.defaultdict(dict))[int(r["round"])][r["arm"]] = (float(r["wall_us"]), float(r["gpu_us"]), r["algorithm"])
res = []
for key, rounds in cases.items():
    pr = [(rd["direct"][0], rd["AUTO"][0]) for rd in rounds.values() if "direct" in rd and "AUTO" in rd]
    gp = [rd["direct"][1] / rd["AUTO"][1] for rd in rounds.values() if "direct" in rd and "AUTO" in rd]
    ratios = [a / b for a, b in pr]; wins = sum(a < b for a, b in pr)
    best = None
    if any("SKINNY" in rd for rd in rounds.values()):
        # fastest eligible current path (AUTO, SKINNY, TILED), by median wall
        arms = {a for rd in rounds.values() for a in rd if a != "direct"}
        meds = {a: med([rd[a][0] for rd in rounds.values() if a in rd]) for a in arms}
        best = min(meds, key=meds.get)
        bpr = [(rd["direct"][0], rd[best][0]) for rd in rounds.values() if best in rd]
        bratio = med([a / b for a, b in bpr]); bwins = sum(a < b for a, b in bpr)
    else:
        bratio, bwins = med(ratios), wins
    n = len(pr)
    verdict = "direct" if med(ratios) <= 0.95 and wins >= round(10 * n / 12) and bratio <= 0.95 else ("keep" if med(ratios) >= 1.05 and wins <= n - round(10 * n / 12) else "inconclusive")
    auto_alg = next(iter(rounds.values()))["AUTO"][2]; dir_alg = next(iter(rounds.values()))["direct"][2]
    res.append(dict(backend=key[0], section=key[1], format=key[2], block=int(key[3]), n=int(key[4]), k=int(key[5]), output=key[6], epilogue=key[7],
                    m=key[8], seed=key[9], rounds=n, ratio=med(ratios), p10=pct(ratios, .1), p90=pct(ratios, .9), wins=wins, gpu_ratio=med(gp),
                    best_current=best or "AUTO", ratio_vs_best=bratio, wins_vs_best=bwins, auto=auto_alg, direct=dir_alg, verdict=verdict,
                    auto_wall_us=med([b for _, b in pr]), direct_wall_us=med([a for a, _ in pr])))
outs = [a[6:] for a in sys.argv[1:] if a.startswith("--out=")]
json.dump(res, open(outs[0], "w") if outs else sys.stdout, indent=1)
