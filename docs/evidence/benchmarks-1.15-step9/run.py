"""Run the Step 9 M4 Max experiments serially against separate, pinned source trees."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
s8 = runpy.run_path(str(HERE.parent/"benchmarks-1.15-step8/run.py"))
s6, s7 = s8["S6"], s8["S7"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out.resolve()
    os.fstat(int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"]))
    out.mkdir(parents=True, exist_ok=True)
    grids = HERE/"grids"
    subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=grids, check=True)
    grid = grids/"q6k.csv"
    digest = hashlib.sha256(grid.read_bytes()).hexdigest()
    cfg = {"block.benchmark":"true", "block.weights":"Q4K", "block.layers":"32", "block.decode":"4096", "block.rounds":"12"}
    stages = []
    for backend in ("metal","vulkan"):
        props = {"perf.probe":"true","perf.only":"qboundary","perf.gridFile":str(grid),"perf.rounds":"12"}
        stages.append(("grid",s7["new_stage"](backend,"PerfProbeTest","q6k",props,{"s7-grid-done|qboundary|40":1})))
    fixed = dict(cfg, **{"block.step9Fixed":"true","block.prefill":"512","block.quantPrefill":"dequant","block.sustainMinutes":"10"})
    move = dict(cfg, **{"block.step9Moving":"true","block.prefill":"1"})
    stages.append(("diagnostic",s7["new_stage"]("metal","TransformerBlockTest","fixed",fixed,{"raw-s9-fixed-total|":1,"raw-s9-fixed-check|":8,"raw-s9-fixed-fault|":4})))
    stages.append(("clean",s7["new_stage"]("metal","TransformerBlockTest","moving",move,{"raw-s9-move-done|":1,"raw-s9-move|":288,"raw-s9-move-fault|":3})))
    stages.extend(("clean",s) for s in s7["make_stages"](Path("/unused"),Path("/unused")) if s["id"].startswith("conf-"))
    run_stage = s6["run_stage"]
    run_stage.__globals__["RUN"] = out
    common = s6["load_step5"](REPO)
    reader = common.thermal_reader(out)
    manifest = out/"manifest.jsonl"
    env = {k:s6["capture"](v) for k,v in {"os":["sw_vers"],"gpu":["system_profiler","SPDisplaysDataType","-json"],
           "java":["java","-version"],"maven":["mvn","-v"],"power":["pmset","-g","custom"],"supply":["pmset","-g","batt"]}.items()}
    gpu = json.loads(env.pop("gpu"))["SPDisplaysDataType"][0]
    env["gpu"] = {k:gpu.get(k) for k in ("sppci_model","sppci_cores","spdisplays_metal")}
    if not (out/"environment.json").exists():
        (out/"environment.json").write_text(json.dumps(dict(env,start=s8["utc"](),grid_sha256=digest),indent=2)+"\n")
    issues = []
    for tag,stage in stages:
        repo, rev = s8["frozen"](out,tag)
        sid = stage["id"]
        stage["repo"] = str(repo)
        old = [json.loads(l) for l in manifest.read_text().splitlines()] if manifest.exists() else []
        if any(r["stage"]==sid and r["status"]=="PASS" and r["revision"]==rev and
               (out/sid/f"attempt-{r['attempt']}"/"passed").is_file() for r in old):
            continue
        wait = time.monotonic()
        while any(s7["other_gpu_processes"]()):
            if time.monotonic()-wait>1800:
                raise RuntimeError("Another GPU job still active")
            time.sleep(5)
        if hashlib.sha256(grid.read_bytes()).hexdigest()!=digest:
            raise RuntimeError("Frozen grid changed")
        attempts = [int(p.name.split("-")[-1]) for p in (out/sid).glob("attempt-*")]
        n = max(attempts,default=0)+1
        row = dict(stage=sid,attempt=n,revision=rev,start=s8["utc"](),props=stage.get("props"))
        print(row["start"],sid,rev[:8],flush=True)
        try:
            status,note=run_stage(stage,n,reader,common)
        except Exception as exc:
            status,note="FAILED",str(exc)
        row.update(status=status,note=note,end=s8["utc"]())
        with manifest.open("a") as f:
            print(json.dumps(row),file=f)
        if status=="PASS":
            (out/sid/f"attempt-{n}"/"passed").write_text(row["end"]+"\n")
        else:
            issues.append(sid)
        print(row["end"],sid,status,note,flush=True)
    return int(bool(issues))


if __name__=="__main__":
    raise SystemExit(main())
