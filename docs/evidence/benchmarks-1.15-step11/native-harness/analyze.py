"""Validate the native run, time native command-buffer intervals, and report perturbation separately."""
import argparse
import collections
import csv
import hashlib
import io
import json
import statistics as st
from pathlib import Path

PARSER = argparse.ArgumentParser()
PARSER.add_argument("output", type=Path)
args = PARSER.parse_args()
out = args.output

def rows(name):
    with (out / name).open(newline="") as f:
        return list(csv.DictReader(f))

def require(ok, why):
    if not ok:
        raise ValueError(why)

def gpu_union(times):
    total = 0.0
    end = 0.0
    for a, b in sorted(times):
        if b > end:
            total += b - max(a, end)
            end = b
    return total

log = (out / "native.log").read_text()
require("offloaded 33/33 layers to GPU" in log and "Apple M4 Max" in log and
        "step11-llama-complete" in log, "missing offload or completion")
inputs = rows("consumed.csv")
for phase in range(3):
    x = [r for r in inputs if int(r["phase"]) == phase]
    require([int(r["position"]) for r in x] == list(range(4224)), "input positions or phase count")
    raw = io.StringIO()
    writer = csv.writer(raw, lineterminator="\n")
    writer.writerow(["position", "input_token"])
    writer.writerows((r["position"],r["input_token"]) for r in x)
    require(hashlib.sha256(raw.getvalue().encode("ascii")).hexdigest() ==
            "739dd274ff9db7dd02db5f1133f29488846ac3ec1c967ea1c539279b84abab19", "frozen token mismatch")
samples = {4097,4111,4127,4143,4159,4160,4191,4223}
parity = rows("parity.csv")
require(len(parity)==260 and sum(r["vs"]=="step10" for r in parity)==4, "missing parity checks")
require(all(int(r["top1_match"]) for r in parity), "changed top-1")
stock_checks = [r for r in parity if r["vs"]=="step10"]
observer_checks = [r for r in parity if r["vs"]=="stock"]
require(all(int(r["bit_differences"]) == 0 for r in stock_checks), "stock differs from pinned Step 10")
nodes = rows("nodes.csv")
scopes = {int(r["scope"]):r for r in rows("scopes.csv")}
require(len(scopes)==128, "missing graph scope metadata")
for s in scopes.values():
    layer=int(s["layer"])
    g=nodes[int(s["start_ordinal"]):int(s["end_ordinal"])+1]
    role=s["role"]
    if role in ("up_mul_mat","gate_mul_mat"):
        require(len(g)==1 and g[0]["operand0"]==f"blk.{layer}.ffn_{role.split('_')[0]}.weight"
                and g[0]["weight_type"]=="q4_K" and int(g[0]["weight_ne0"])==4096
                and int(g[0]["weight_ne1"])==14336 and int(g[0]["output_ne1"])==1,
                f"wrong native node for {s}")
wall = rows("tokens-wall.csv")
for phase in range(3):
    require([int(r["position"]) for r in wall if int(r["phase"])==phase] == list(range(4096,4224)),
            "invalid advancing step range")
def wall_ms(r):
    return int(r["wall_ns"]) / 1e6
stock_ms = {int(r["position"]):wall_ms(r) for r in wall if r["phase"]=="0"}
modes = {}
for mode in ("stock","observer-off","joint","split"):
    observed=[r for r in wall if r["mode"]==mode]
    tot=sum(map(wall_ms,observed))
    controls=sum(stock_ms[int(r["position"])] for r in observed)
    modes[mode]=dict(tokens=len(observed), mean_ms=tot/len(observed), paired_stock_ms=controls/len(observed),
                     ratio_to_stock=tot/controls, tok_per_sec=len(observed)*1000/tot)
    if mode in ("joint","split"):
        require({int(r["position"]) for r in observed} == samples and len(observed)==8,"uncrossed diagnostic positions")

cmds=collections.defaultdict(list)
skip=collections.Counter()
zero_duration=collections.Counter()
for r in rows("command-buffers.csv"):
    key=(int(r["phase"]),int(r["position"]),int(r["scope"]))
    a,b=float(r["gpu_start_s"]),float(r["gpu_end_s"])
    if int(r["status"])!=4 or not (0<a<=b):
        skip[key]+=1
        continue
    if a==b:
        zero_duration[key]+=1
    cmds[key].append((a,b))
per_role=collections.defaultdict(lambda:collections.defaultdict(list))
per_scope=[]
for r in rows("roles-host.csv"):
    phase,pos,scope=int(r["phase"]),int(r["position"]),int(r["scope"])
    key=(phase,pos,scope)
    s=scopes[scope]; role=s["role"]
    times=cmds.get(key,[])
    valid=any(b>a for a,b in times) and key not in skip
    duration=gpu_union(times)*1000 if valid else None
    item=dict(phase=phase,position=pos,layer=s["layer"],role=role,host_ms=int(r["host_ns"])/1e6,
              valid_buffers=len(times),missing_timestamps=skip[key],zero_duration_buffers=zero_duration[key],gpu_union_ms=duration)
    per_scope.append(item)
    per_role[role][pos].append(item)
require(len(per_scope)==1024, "missing target scopes")
roles={}
for role, data in per_role.items():
    require(set(data)==samples and all(len(items)==32 for items in data.values()),"missing layer or position")
    complete=[sum(r["gpu_union_ms"] for r in items) for items in data.values() if all(r["gpu_union_ms"] is not None for r in items)]
    all_gpu=[r["gpu_union_ms"] for items in data.values() for r in items if r["gpu_union_ms"] is not None]
    host_totals=[sum(r["host_ms"] for r in items) for items in data.values()]
    roles[role]=dict(positions=len(data),positions_with_32_gpu_scopes=len(complete),gpu_scope_coverage=len(all_gpu),
                     mean_32_layers_ms=st.mean(complete) if complete else None,median_scope_us=st.median(all_gpu)*1000 if all_gpu else None,
                     min_32_layers_ms=min(complete) if complete else None,max_32_layers_ms=max(complete) if complete else None,
                     mean_host_32_layers_ms=st.mean(host_totals))
with (out/"scope-durations.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(per_scope[0]))
    w.writeheader()
    w.writerows(per_scope)
summary=dict(stock_step10_bit_differences=sum(int(r["bit_differences"]) for r in stock_checks),
             observer_stock_max_abs=max(float(r["max_abs"]) for r in observer_checks),
             observer_stock_rows_bit_identical=sum(int(r["bit_differences"])==0 for r in observer_checks),
             observer_stock_top1_identical=len(observer_checks), host_modes=modes, role_diagnostics=roles,
             observed_command_buffers=sum(map(len,cmds.values())),invalid_command_buffers=sum(skip.values()),zero_duration_command_buffers=sum(zero_duration.values()))
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
