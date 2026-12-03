"""Reference-kernel (sentinel) readings across the run: python3 sentinel6.py RUN_DIR OUT.csv
Every raw-sentinel line of every stage's last attempt, in time order, with the stage name; both kernels are forced
(TILED 1024^3 B^T FP16, SKINNY 1x4096x4096 B^T), so the selector cannot change them."""
import sys, os, glob, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import lines
run, out = sys.argv[1], sys.argv[2]
rows = []
for xml in glob.glob(os.path.join(run, "*", "attempt-*", "suite.xml")):
    stage = xml.split(os.sep)[-3]
    if stage.startswith("pilot"): continue
    hdr = None
    for l in lines(xml):
        if l.startswith("raw-sentinel|"):
            f = l.split("|")[1:]
            rows.append(dict(stage=stage, run=f[0], backend=f[1], label=f[3], seq=f[4], utc=f[5], kernel=f[6], shape=f[7], gpu_median_us=f[11], gpu_p10_us=f[12], gpu_p90_us=f[13], wall_median_us=f[14]))
rows.sort(key=lambda r: r["utc"])
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import collections
g = collections.defaultdict(list)
for r in rows: g[(r["stage"], r["backend"], r["kernel"])].append(float(r["gpu_median_us"]))
for k, v in g.items(): print(k, "n=%d" % len(v), "min %.1f max %.1f" % (min(v), max(v)))
