"""Step 6 section 4 scorer: python3 qs6.py OUT.csv FILE... (suite XML or raw CSV with qskinny:* sections)

Per case (run, backend, section = qskinny:role:weights, format, block, m, n, k, output, epilogue, seed), complete 12 paired
rounds required. Arms: AUTO, TILED, SKINNY (m <= 16), composite SKINNY arms ("SKINNY <plan>", m > 16), direct.
Three decisions, each with ONE comparator named per case (lowest median wall among its set; ties AUTO, TILED, SKINNY, name)
and the Section 1 rule (ratio <= 0.95 and >= 10 wins: challenger; ratio >= 1.05 and <= 2 wins: keep; else inconclusive):
  direct_vs_existing   direct against {AUTO, TILED, SKINNY}            (the Step 5 question, corrected)
  skinny_vs_existing   best composite SKINNY arm against {AUTO, TILED} (m > 16 only; the exact-weight challenger)
  direct_vs_all        direct against every exact-weight arm, composites included (what changes when SKINNY competes)
"""
import sys, os, csv, collections, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route6 import read, pct

ORDER = ["AUTO", "TILED", "SKINNY"]

def pick(meds, arms):
    lo = min(meds[a] for a in arms)
    tied = sorted([a for a in arms if meds[a] == lo], key=lambda a: (ORDER.index(a) if a in ORDER else 99, a))
    return tied[0], tied

def decide(rr, ch, comp, n=12):
    ratios = [rd[ch][0] / rd[comp][0] for rd in rr]; wins = sum(rd[ch][0] < rd[comp][0] for rd in rr)
    ratio = st.median(ratios); need = round(10 * n / 12)
    v = "challenger" if ratio <= 0.95 and wins >= need else ("keep" if ratio >= 1.05 and wins <= n - need else "inconclusive")
    return ratio, wins, pct(ratios, .1), pct(ratios, .9), st.median([rd[ch][1] / rd[comp][1] for rd in rr]), v

def score(rows, n=12):
    cases = collections.OrderedDict()
    for r in rows:
        if not r["section"].startswith("qskinny"): continue
        key = (r["run"], r["backend"], r["section"], r["format"], r["block"], int(r["m"]), int(r["n"]), int(r["k"]), r["output"], r["epilogue"], r["seed"])
        rd = cases.setdefault(key, collections.defaultdict(dict))[int(r["round"])]
        assert r["arm"] not in rd, key
        rd[r["arm"]] = (float(r["wall_us"]), float(r["gpu_us"]), r["algorithm"])
    out = []
    for key, rounds in cases.items():
        arms = set().union(*[set(x) for x in rounds.values()])
        assert sorted(rounds) == list(range(n)) and all(set(x) == arms for x in rounds.values()), ("incomplete", key)
        rr = [rounds[i] for i in range(n)]
        meds = {a: st.median([x[a][0] for x in rr]) for a in arms}
        existing = [a for a in arms if a in ORDER]
        composites = [a for a in arms if a.startswith("SKINNY ")]
        row = dict(zip(["run", "backend", "section", "format", "block", "m", "n", "k", "output", "epilogue", "seed"], key))
        row["weights"] = key[2].split(":")[-1]; row["role"] = key[2].split(":")[1]
        for a in sorted(arms): row["wall_" + a.replace(" ", "_")] = meds[a]
        row["chains"] = ";".join("%s=%s" % (a, rr[0][a][2]) for a in sorted(arms))
        c, tied = pick(meds, existing)
        row.update(zip(["dve_comparator", "dve_ratio", "dve_wins", "dve_p10", "dve_p90", "dve_gpu_ratio", "dve_verdict"], (c,) + decide(rr, "direct", c, n)))
        if composites:
            best, _ = pick(meds, composites)
            c2, _ = pick(meds, [a for a in existing if a != "SKINNY"])
            row.update(zip(["sve_arm", "sve_comparator", "sve_ratio", "sve_wins", "sve_p10", "sve_p90", "sve_gpu_ratio", "sve_verdict"], (best, c2) + decide(rr, best, c2, n)))
        c3, _ = pick(meds, existing + composites)
        row.update(zip(["dva_comparator", "dva_ratio", "dva_wins", "dva_p10", "dva_p90", "dva_gpu_ratio", "dva_verdict"], (c3,) + decide(rr, "direct", c3, n)))
        out.append(row)
    return out

if __name__ == "__main__":
    rows = [r for f in sys.argv[2:] for r in read(f)]
    res = score(rows)
    keys = []
    for r in res:
        for k in r:
            if k not in keys: keys.append(k)
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(res)
    print(len(res), "cases", collections.Counter((r["dve_verdict"], r.get("sve_verdict", "-"), r["dva_verdict"]) for r in res))
