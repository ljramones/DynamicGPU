"""Reconcile the Step 8 mean phase savings from the original per-token timestamps."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import runpy
from statistics import fmean

HERE=Path(__file__).resolve().parent
S8=HERE.parent/"benchmarks-1.15-step8"
read=runpy.run_path(str(S8/"analyze_host.py"))["raw"]
pairs=defaultdict(dict)
for _,r in read(S8/"raw/metal-host.2.txt.gz",{"s8-host"}):
    if not r["arm"].startswith("mapped-"):
        continue
    start,record,submit,wait,end=(int(r[k]) for k in ("start_ns","submit_enter_ns","submit_return_ns","wait_done_ns","checked_ns"))
    spans=(record-start,submit-record,wait-submit,end-wait,end-start,int(r["gpu_ns"]))
    assert all(x>=0 for x in spans) and sum(spans[:4]) == spans[4]
    pair=pairs[int(r["cycle"]),int(r["quartet"])]
    assert r["arm"] not in pair
    pair[r["arm"]]=spans
assert len(pairs)==3032 and all(set(v)=={"mapped-fresh","mapped-replay"} for v in pairs.values())
deltas={k:[(a-b)/1e6 for a,b in zip(v["mapped-fresh"],v["mapped-replay"])] for k,v in pairs.items()}
cycles=defaultdict(list)
for (cycle,_),d in deltas.items(): cycles[cycle].append(d[4])
assert len(cycles)==379 and all(len(v)==8 for v in cycles.values())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=HERE/"results")
out = parser.parse_args().out
out.mkdir(exist_ok=True)
with (out/"step8-paired-means.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(("phase","mean_fresh_minus_replay_ms","pairs","cycles","cycles_with_wall_saving"))
    for i,name in enumerate(("create_and_record","submit","wait_to_completion","mapped_check","wall","gpu_overlapping")):
        w.writerow((name,f"{fmean(d[i] for d in deltas.values()):.9f}",len(pairs),len(cycles),sum(fmean(v)>0 for v in cycles.values())))
