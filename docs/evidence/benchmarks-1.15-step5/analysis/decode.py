import sys, collections
sys.path.insert(0, sys.argv[0].rsplit("/",1)[0]); from common import *
ls = lines(sys.argv[1])
rows = [r for r in raw(ls, "pass") if r["phase"] == "decode"]
by = collections.defaultdict(list)
for r in rows: by[int(r["context"])].append(r)
keys = ["create_us", "record_us", "submit_us", "wait_us", "wall_us", "gpu_us"]
res = {}
print("| Context | Rounds | Encoder create | Record | Submit call | Wait | Wall | GPU (own clock) | Wall − GPU | Submissions | Upload bytes |")
for c in sorted(by):
    rs = by[c]; m = {k: med([float(r[k]) for r in rs]) / 1e3 for k in keys}
    gap = med([(float(r["wall_us"]) - float(r["gpu_us"])) / 1e3 for r in rs])
    res[c] = m
    print(f"| {c} | {len(rs)} | {m['create_us']:.3f} | {m['record_us']:.3f} | {m['submit_us']:.3f} | {m['wait_us']:.3f} | {m['wall_us']:.3f} | {m['gpu_us']:.3f} | {gap:.3f} | {rs[0]['submissions']} | {rs[0]['upload_bytes']} |")
if len(res) >= 2:
    a, b = sorted(res)[:2]
    print("\nDelta %d -> %d (medians, ms): " % (a, b) + ", ".join(f"{k[:-3]} {res[b][k]-res[a][k]:+.3f}" for k in keys))
for l in ls:
    if l.startswith("block-stages|") and "|decode|" in l: print(l)
