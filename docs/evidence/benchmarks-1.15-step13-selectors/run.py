"""Run the frozen Step 13 selector inventories under the existing GPU lock."""
import argparse
import csv
import datetime
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

grid = module("step7_grid", HERE.parent / "benchmarks-1.15-step7/analysis/grid.py")
queue = module("step6_queue", HERE.parent / "benchmarks-1.15-step6/analysis/queue.py")

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["discovery", "stockholdout", "holdout", "recheck", "regression", "extra", "reserve", "stockreserve", "reextra"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=["metal","vulkan"], action="append")
    args = p.parse_args()
    os.fstat(int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"]))
    sha = subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
    if subprocess.check_output(["git","status","--short","--untracked-files=no"],cwd=REPO):
        raise ValueError("tracked sources must be clean before collecting")
    subprocess.run(["shasum","-a","256","-c","SHA256SUMS"],cwd=HERE,check=True)
    dataset = "discovery" if args.phase == "recheck" else args.phase
    if args.phase == "stockholdout": dataset = "holdout"
    if args.phase == "stockreserve": dataset = "reserve"
    if args.phase == "reextra": dataset = "extra"
    for backend in (args.backend or ["metal","vulkan"]):
        for case, mode in [("dense","sealed"),("q6k","qboundary")]:
            name = f"{backend}-{case}"
            out = args.out.resolve()/args.phase/name
            if (out/"receipt.json").exists():
                receipt = json.loads((out/"receipt.json").read_text())
                if receipt["source"] == sha and receipt["status"] == "completed":
                    continue
                raise ValueError(f"existing results at {out} use a different revision or were incomplete")
            out.mkdir(exist_ok=True,parents=True)
            inventory = HERE/f"{dataset}-{case}.csv"
            with inventory.open() as f:
                keys = [tuple(r[k] for k in grid.KEY) for r in csv.DictReader(f)]
            if len(keys)!=len(set(keys)): raise ValueError("duplicate frozen keys")
            stage = dict(id="s13-"+args.phase+"-"+name,backend=backend,repo=str(REPO),
                test=("Metal" if backend=="metal" else "Vulkan")+"PerfProbeTest",
                props={"perf.probe":"true","perf.rounds":"12","perf.only":mode,"perf.gridFile":str(inventory)})
            cmd, env, xml = queue.maven(stage)
            before = xml.stat().st_mtime_ns if xml.exists() else None
            receipt=dict(source=sha,stage=name,phase=args.phase,start=utc(),command=cmd,
                         inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest())
            print(utc(),args.phase,name,len(keys),"cases",flush=True)
            with (out/"maven.log").open("wb") as log:
                rc = subprocess.run(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            receipt.update(end=utc(),exit_code=rc)
            if rc or not xml.exists() or xml.stat().st_mtime_ns==before:
                raise RuntimeError(f"{name} failed exit={rc}, inspect {out/'maven.log'}")
            grid.score(xml,mode,out,backend.upper(),frozen_keys=keys)
            with xml.open("rb") as src, gzip.open(out/"suite.xml.gz","wb") as dst:
                shutil.copyfileobj(src,dst)
            receipt.update(status="completed",suite_sha256=hashlib.sha256(xml.read_bytes()).hexdigest())
            (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":
    main()
