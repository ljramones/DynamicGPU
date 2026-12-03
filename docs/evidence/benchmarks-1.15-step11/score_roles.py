"""Validate the four advancing positions and compute logical bytes and elapsed time by real projection role."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

POSITIONS={4096,4159,4160,4223}
# (packed format, GGUF role) -> (number in this checkpoint, output width, input width, epilogue)
ROLES={
    ("Q4K","attn_q"):(32,4096,4096,"none"),
    ("Q4K","attn_k"):(32,1024,4096,"none"),
    ("Q4K","attn_v"):(16,1024,4096,"none"),("Q6K","attn_v"):(16,1024,4096,"none"),
    ("Q4K","attn_output"):(32,4096,4096,"residual"),
    ("Q4K","ffn_up"):(32,14336,4096,"none"),("Q4K","ffn_gate"):(32,14336,4096,"SiLU-times-up-FP16"),
    ("Q4K","ffn_down"):(16,4096,14336,"residual"),("Q6K","ffn_down"):(16,4096,14336,"residual"),
    ("Q6K","vocabulary"):(1,128256,4096,"none-FP32-output"),
}
def rows(path):
    with path.open() as f: return list(csv.DictReader(f))
def write(path,data):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,data[0].keys(),lineterminator="\n")
        w.writeheader(); w.writerows(data)
def score(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    spans=rows(raw/"role-spans.csv"); stages=rows(raw/"role-stages.csv")
    if len(spans)!=8 or {int(r["position"]) for r in spans}!=POSITIONS: raise ValueError("Missing profile controls")
    matches={(int(r["pass"]),int(r["position"])) for r in spans if r["profiled"]=="true"}
    if len(matches)!=4 or {p for _,p in matches}!=POSITIONS: raise ValueError("Invalid trace positions")
    details=defaultdict(dict)
    for row in stages:
        at=(int(row["pass"]),int(row["position"]))
        if at not in matches: raise ValueError("Stage outside a traced submission")
        parts=row["stage"].split("/")
        if parts[0]=="vocabulary":
            fmt,role="Q6K","vocabulary"
        elif parts[0] in ("Q4K","Q6K"):
            fmt,role=parts[:2]
        else: continue
        label=parts[-1]
        n=int(row["calls"]); ns=int(row["dispatch_sum_ns"])
        key=(fmt,role)
        if key not in ROLES or n!=ROLES[key][0] or ns<=0 or at in details[key]:
            raise ValueError(f"Unexpected role coverage {row}")
        details[key][at]=(ns,label)
    if set(details)!=set(ROLES): raise ValueError("Incomplete model coverage")
    summary=[]
    for key,(n,cols,k,ep) in ROLES.items():
        samples=details[key]
        if set(samples)!=matches: raise ValueError(f"Incomplete timing for {key}")
        fmt,role=key
        packed=cols*k//256*(144 if fmt=="Q4K" else 212)
        avg=fmean(v[0] for v in samples.values())
        pipeline={v[1] for v in samples.values()}
        if len(pipeline)!=1: raise ValueError(f"Mixed pipelines for {key}")
        us=[ns/n/1e3 for ns,_ in samples.values()]
        summary.append(dict(format=fmt,role=role,m=1,n=cols,k=k,epilogue=ep,kernel=pipeline.pop(),
                            calls_per_token=n,positions=len(matches),packed_bytes_per_call=packed,
                            mean_us_per_call=avg/n/1e3,min_position_us_per_call=min(us),
                            max_position_us_per_call=max(us),gpu_ms_per_token=avg/1e6,logical_packed_GB_s=n*packed/avg))
    write(out/"projection-roles.csv",summary)
    overhead=[]
    for pos in sorted(POSITIONS):
        pair={r["profiled"]:(float(r["wall_ns"])/1e6,float(r["gpu_ns"])/1e6) for r in spans if int(r["position"])==pos}
        if set(pair)!={"true","false"}: raise ValueError("Missing traced/control pair")
        wall,gpu=pair["false"]; traced,tgpu=pair["true"]
        overhead.append(dict(position=pos,control_wall_ms=wall,traced_wall_ms=traced,wall_ratio=traced/wall,
                             control_gpu_ms=gpu,traced_gpu_ms=tgpu))
    write(out/"trace-controls.csv",overhead)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();score(a.raw,a.out)
