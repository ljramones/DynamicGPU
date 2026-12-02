"""Export raw records of every stage into CSVs for docs/evidence/benchmarks-1.15-step5/."""
import sys, csv, glob, os, json, gzip
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
B, R, P = sys.argv[2], sys.argv[3], sys.argv[4]
def dump(name, rows, gz=False):
    if not rows: print("empty", name); return
    keys = list(rows[0].keys())
    path = os.path.join(out, name + (".gz" if gz else ""))
    f = gzip.open(path, "wt", newline="") if gz else open(path, "w", newline="")
    w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows); f.close()
    print(name, len(rows))
def collect(files, kind, stage=None):
    rows = []
    for fl in files:
        st_ = stage or fl.split("/")[-2]
        for r in raw(lines(fl), kind): rows.append({"stage": st_, **r})
    return rows
stack = [f"{B}/metal-stack/suite.xml", f"{B}/vulkan-stack/suite.xml"]
dump("stack-raw-pass.csv", collect(stack, "pass"))
dump("decode-raw-pass.csv", collect([f"{B}/metal-decode/suite.xml", f"{B}/vulkan-decode/suite.xml"], "pass"))
dump("soak-raw.csv", collect([f"{B}/metal-soak/suite.xml"], "soak"))
dump("soak-memory.csv", collect([f"{B}/metal-soak/suite.xml"], "memory"))
routes = sorted(glob.glob(f"{R}/*-route-*/*.log") + glob.glob(f"{R}/*-bridge/*.log"))
dump("routing-raw-product.csv", collect(routes, "product"), gz=True)
dump("heldout-raw-product.csv", collect(sorted(glob.glob(f"{R}/*-heldout/*.log")), "product"))
val = sorted(glob.glob(f"{P}/*-val-*/*.log"))
if val: dump("validation-raw-product.csv", collect(val, "product"), gz=True)
rs = [f"{P}/metal-routed-stack/metal-reports/TEST-org.dynamisengine.gpu.primitives.MetalTransformerBlockTest.xml", f"{P}/vulkan-routed-stack/vulkan-reports/TEST-org.dynamisengine.gpu.primitives.VulkanTransformerBlockTest.xml"] + sorted(glob.glob(f"{P}/vulkan-routed-short/vulkan-reports/*.xml"))
if rs: dump("routed-stack-raw-pass.csv", collect(rs, "pass", None))
