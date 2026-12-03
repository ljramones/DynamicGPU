"""Observations for the dense fit: per (backend, source, section, m, n, k, batch, layout): median GPU us of each forced kernel."""
import csv, gzip, collections, statistics as st, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
S5 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../benchmarks-1.15-step5/")

def step5():
    obs = []
    for be, f in (("METAL", "selector-metal.csv"), ("VULKAN", "selector-vulkan.csv"), ("METAL", "selector-metal-repeat.csv"), ("VULKAN", "selector-vulkan-repeat.csv")):
        cases = collections.OrderedDict()
        for r in csv.DictReader(open(S5 + f)):
            key = (r["section"], int(r["m"]), int(r["n"]), int(r["k"]), int(r["batch"]), r["layout"])
            cases.setdefault(key, {})[r["variant"]] = float(r["gpu_median_us"])
        for key, arms in cases.items():
            obs.append(dict(backend=be, source="s5-" + f.replace(".csv", ""), section=key[0], m=key[1], n=key[2], k=key[3], batch=key[4], layout=key[5],
                            forced={a: t for a, t in arms.items() if a != "AUTO"}, auto=arms["AUTO"]))
    hc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(gzip.open(S5 + "heldout-raw-product.csv.gz", "rt")):
        key = (r["backend"], r["run"], int(r["m"]), int(r["n"]), int(r["k"]), int(r["batch"]), r["layout"])
        hc[key][r["arm"]].append(float(r["gpu_us"]))
    for key, arms in hc.items():
        meds = {a: st.median(v) for a, v in arms.items()}
        obs.append(dict(backend=key[0], source="s5-heldout-" + key[1], section="heldout", m=key[2], n=key[3], k=key[4], batch=key[5], layout=key[6],
                        forced={a: t for a, t in meds.items() if a != "AUTO"}, auto=meds["AUTO"]))
    return obs

def from_xml(xml, backend, source):
    from selector6 import analyze
    rows, _ = analyze(xml)
    out = []
    for r in rows:
        forced = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in r["forced"].split(";")}
        out.append(dict(backend=backend, source=source, section=r["section"], m=r["m"], n=r["n"], k=r["k"], batch=r["batch"], layout=r["layout"],
                        forced=forced, auto=r["auto_gpu_us"]))
    return out

def regret(obs, variant):
    from costs import pick
    res = []
    for o in obs:
        p = pick(o["m"], o["n"], o["k"], o["batch"], o["layout"], o["backend"], variant)
        best = min(o["forced"].values())
        t = o["forced"].get(p)
        res.append((t / best if t else float("nan"), p, o))
    return res
