"""Step 6 dense selector gate: python3 selector6.py SUITE.xml OUT_PREFIX [--gate=1.15]

Per observation (section, m, n, k, batch, layout; duplicates in different sections kept):
  regret = median AUTO GPU time / lowest median GPU time among the eligible forced kernels;
  legacy_regret = median GPU time of the forced kernel the Step 5 estimator picks (perf-legacy) / the same lowest;
  auto_over_same = AUTO / the same kernel forced (harness overhead and noise); wall regret alike.
Writes OUT_PREFIX.csv (every observation), OUT_PREFIX-summary.json (counts, max, p95, misses) and OUT_PREFIX-sentinel.csv.
"""
import sys, os, csv, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import lines, raw, pct

def analyze(xml, gate=1.15):
    ls = lines(xml)
    cases = collections.OrderedDict()
    legacy = collections.defaultdict(list)
    for l in ls:
        if l.startswith("perf-legacy|"):
            f = l.split("|")
            legacy[(f[1], f[2], f[3], f[4], f[5], f[6])].append(f[7])
        if l.startswith("perf|"):
            f = l.split("|")[1:]
            key = (f[0], f[2], f[3], f[4], f[5], f[6])
            cases.setdefault(key, collections.OrderedDict())
            # a duplicate (section, shape) in one file is a separate observation: index it
            obs = cases[key]
            obs.setdefault(f[1], []).append(dict(selected=f[8], gpu=float(f[10]), wall=float(f[14]), check=float(f[16])))
    out = []
    for key, arms in cases.items():
        nobs = len(arms["AUTO"])
        for o in range(nobs):
            a = arms["AUTO"][o]
            forced = {k: v[o] for k, v in arms.items() if k != "AUTO" and len(v) > o}
            best = min(forced, key=lambda k: forced[k]["gpu"])
            same = forced.get(a["selected"])
            leg = legacy[key][o] if len(legacy[key]) > o else None
            out.append(dict(section=key[0], m=int(key[1]), n=int(key[2]), k=int(key[3]), batch=int(key[4]), layout=key[5],
                            auto=a["selected"], legacy=leg, fastest=best, auto_gpu_us=a["gpu"], fastest_gpu_us=forced[best]["gpu"],
                            regret=a["gpu"] / forced[best]["gpu"], wall_regret=a["wall"] / forced[best]["wall"],
                            legacy_regret=(forced[leg]["gpu"] / forced[best]["gpu"]) if leg in forced else None,
                            auto_over_same=(a["gpu"] / same["gpu"]) if same else None,
                            forced=";".join("%s=%.3f" % (k, v["gpu"]) for k, v in forced.items())))
    sent = raw(ls, "sentinel")
    return out, sent

def summary(rows, gate, field="regret"):
    xs = [r[field] for r in rows if r[field] is not None]
    miss = [r for r in rows if r[field] is not None and r[field] > gate]
    return dict(observations=len(xs), over_gate=len(miss), max=max(xs), p95=pct(xs, .95), median=pct(xs, .5),
                misses=[{k: r[k] for k in ("section", "m", "n", "k", "batch", "layout", "auto", "legacy", "fastest", field, "wall_regret")} for r in sorted(miss, key=lambda r: -r[field])])

if __name__ == "__main__":
    xml, prefix = sys.argv[1], sys.argv[2]
    gate = float(([a.split("=")[1] for a in sys.argv[3:] if a.startswith("--gate=")] or ["1.15"])[0])
    rows, sent = analyze(xml, gate)
    with open(prefix + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if sent:
        with open(prefix + "-sentinel.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sent[0].keys())); w.writeheader(); w.writerows(sent)
    groups = collections.OrderedDict()
    for r in rows:
        g = "old-grid" if not (r["section"].startswith(("val-", "cal-")) or r["section"] == "heldout") else ("old-seam" if r["section"] == "heldout" else r["section"].split("-")[0] + "-fresh")
        groups.setdefault(g, []).append(r)
    res = {"all": {"auto": summary(rows, gate)}}
    if all(r["legacy_regret"] is not None for r in rows):
        res["all"]["legacy"] = summary(rows, gate, "legacy_regret")
    for g, rs in groups.items():
        res[g] = {"auto": summary(rs, gate)}
        if all(r["legacy_regret"] is not None for r in rs):
            res[g]["legacy"] = summary(rs, gate, "legacy_regret")
    res["sentinel"] = [{k: s[k] for k in ("label", "kernel", "gpu_median_us", "wall_median_us")} for s in sent]
    json.dump(res, open(prefix + "-summary.json", "w"), indent=1)
    for g, v in res.items():
        if g == "sentinel": continue
        for which, s in v.items():
            print(g, which, "obs", s["observations"], "over", s["over_gate"], "max %.3f p95 %.3f" % (s["max"], s["p95"]))
