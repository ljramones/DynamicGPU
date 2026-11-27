"""Validate and score Step 9 moving decode. Use a passing JUnit XML or its archived raw text."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path
import re
from statistics import mean, median
import xml.etree.ElementTree as ET


ARMS = ("CHECKED_FRESH", "MAPPED_FRESH", "MAPPED_REPLAY")
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0))
STEPS, START, ROUNDS = 8, 4030, 12
S9 = {"s9-move", "s9-move-setup", "s9-move-fault", "s9-move-done"}


def must(value, message):
    if not value:
        raise ValueError(message)


def load(path):
    if path.suffix == ".xml":
        suite = ET.parse(path).getroot()
        must(int(suite.get("tests", 0)) >= 1 and not any(int(suite.get(key, 0)) for key in
             ("errors","failures","skipped")), "hardware suite failed/skipped")
        lines = (line.strip() for node in suite.iter("system-out") for line in (node.text or "").splitlines())
    else:
        opener = gzip.open if path.suffix==".gz" else open
        with opener(path, "rt") as f:
            lines = [line.strip() for line in f]
    headers, rows = {}, defaultdict(list)
    for line in lines:
        v = line.split("|")
        if len(v) > 1 and v[0] == "raw-header" and v[1] in S9:
            must(v[1] not in headers, "duplicate header")
            headers[v[1]] = v[2:]
        elif v[0].startswith("raw-") and v[0][4:] in S9:
            key = v[0][4:]
            must(key in headers, "missing header")
            rows[key].append(dict(zip(headers[key],v[1:],strict=True)))
    must(set(headers)==set(rows)==S9 and len({r["run"] for rr in rows.values() for r in rr})==1,
         "incomplete or mixed runs")
    return rows


def quantile(seq, fraction):
    a=sorted(seq)
    n=(len(a)-1)*fraction
    i=int(n)
    return a[i] if i==len(a)-1 else a[i]+(n-i)*(a[i+1]-a[i])


def unique(rr, key):
    result={key(r):r for r in rr}
    must(len(result)==len(rr), "duplicate records")
    return result


def write(out, name, rows):
    with (out/(name+".csv")).open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})


def score(path, out):
    raw=load(path)
    end=raw["s9-move-done"]
    must(len(end)==1 and [int(end[0][k]) for k in ("rounds","steps","arms","layers","kv_bytes_per_step","hidden_bytes")]
         ==[12,8,3,32,131072,8192], "incomplete ending")
    faults=unique(raw["s9-move-fault"], lambda r:r["arm"])
    must(set(faults)==set(ARMS), "missing fault arms")
    for arm,r in faults.items():
        must([r[k] for k in ("slot","layer","operand","code","index","count","clear")]==["17","8","K","1","0","1","1"]
             and r["delivery"]==("submission" if arm==ARMS[0] else "mapped-after-await"), "incorrect fault delivery")
    setup=unique(raw["s9-move-setup"],lambda r:(int(r["round"]),r["arm"]))
    expected={(i,arm) for arm in ARMS for i in range(ROUNDS)}
    must(set(setup)==expected and all(int(v["fork_and_buffers_ns"])>0 and
         ((int(v["recording_close_ns"])>0) == (a==ARMS[2])) for (_,a),v in setup.items()),"missing setup or close")
    timed=unique(raw["s9-move"],lambda r:(int(r["round"]),r["arm"],int(r["step"])))
    must(set(timed)=={(rnd,arm,s) for rnd,arm in expected for s in range(STEPS)}, "incomplete workload")
    hashes = defaultdict(set)
    for (rnd,arm,s),r in timed.items():
        pos=START+s
        must(arm==ARMS[ORDERS[rnd%6][int(r["order"])]] and [int(r[k]) for k in ("position","keys","pages")]
             ==[pos,pos+1,pos//64+1] and int(r["page_id"])>=0, "position, context length or order mismatch")
        must([int(r[k]) for k in ("patched","rebound")]==[96 if arm==ARMS[2] and s>0 else 0,
             96 if arm==ARMS[2] and s==2 else 0], "recording update mismatch")
        wall,gpu,update,record,close=[int(r[k]) for k in ("wall_ns","gpu_ns","updates_ns","record_ns","close_ns")]
        must(wall>0 and gpu>0 and 0<=update<=wall and 0<=close<=wall and 0<=record<=wall and
             update+record+close<=wall and ((record>0)==(arm==ARMS[2] and s==0)), "bad timings")
        for key in ("input_sha256","hidden_sha256","kv_sha256"):
            must(re.fullmatch(r"[0-9a-f]{64}",r[key]) and r[key]==timed[rnd,ARMS[0],s][key],
                 f"parity {rnd} {s} {key}")
            hashes[key].add(r[key])
        page=int(r["page_id"])
        must(page==int(timed[rnd,arm,0 if s<2 else 2]["page_id"]), "unexpected page mapping")
        must(int(timed[rnd,arm,1]["page_id"]) != int(timed[rnd,arm,2]["page_id"]), "page boundary never crossed")
    must(all(len(h)==STEPS*ROUNDS for h in hashes.values()),"expected distinct generated inputs, outputs and states")
    groups={"all":tuple(range(STEPS)), "first":(0,), "after-first":tuple(range(1,STEPS)),
            "page-cross":(2,), "interior-after-first":(1,3,4,5,6,7)}
    arms,paired,trajectories=[],[],[]
    for scope,steps in groups.items():
        for arm in ARMS:
            a=[timed[i,arm,s] for i in range(ROUNDS) for s in steps]
            row={"scope":scope,"arm":arm,"tokens":len(a)}
            for field in ("wall","gpu","updates","record","close"):
                values=[int(x[field+"_ns"])*1e-6 for x in a]
                for name,v in (("mean",mean(values)),("p50",median(values)),("p99",quantile(values,.99))):
                    row[field+"_"+name+"_ms"]=v
            row["tok_s"]=1e3/row["wall_mean_ms"]
            arms.append(row)
        for base in ARMS[:2]:
            ds = [(int(timed[i,base,s]["wall_ns"])-int(timed[i,ARMS[2],s]["wall_ns"]))*1e-6
                  for i in range(ROUNDS) for s in steps]
            paired.append({"scope":scope,"base":base,"candidate":ARMS[2],"pairs":len(ds),"replay_wins":sum(d>0 for d in ds),
                           "wall_saving_mean_ms":mean(ds),"wall_saving_p50_ms":median(ds),"wall_saving_p99_ms":quantile(ds,.99)})
    for i in range(ROUNDS):
        for arm in ARMS:
            total=sum(int(timed[i,arm,s]["wall_ns"]) for s in range(STEPS))
            setup_ns=int(setup[i,arm]["fork_and_buffers_ns"])
            close_ns=int(setup[i,arm]["recording_close_ns"])
            trajectories.append(dict(round=i,arm=arm,token_wall_ms=total/1e6,fork_and_buffers_ms=setup_ns/1e6,
                                     recording_teardown_ms=close_ns/1e6,
                                     wall_plus_setup_and_recording_teardown_ms=(total+setup_ns+close_ns)/1e6))
    whole = []
    by_round = {(r["round"],r["arm"]):r for r in trajectories}
    for base in ARMS[:2]:
        for field in ("token_wall_ms","wall_plus_setup_and_recording_teardown_ms"):
            differences = [by_round[i,base][field]-by_round[i,ARMS[2]][field] for i in range(ROUNDS)]
            whole.append(dict(base=base,candidate=ARMS[2],metric=field,trajectories=ROUNDS,steps=STEPS,
                              replay_wins=sum(d>0 for d in differences),saving_mean_ms=mean(differences),
                              saving_p50_ms=median(differences),saving_per_token_mean_ms=mean(differences)/STEPS))
    out.mkdir(parents=True,exist_ok=True)
    write(out,"moving-arms",arms)
    write(out,"moving-paired",paired)
    write(out,"moving-trajectories",trajectories)
    write(out,"moving-trajectory-paired",whole)
    print(f"Verified {len(timed)} tokens, {len(setup)} trajectories, {len(faults)} fault checks")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args=ap.parse_args()
    score(args.source,args.out)
