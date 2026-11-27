"""Run the Step 8 hardware experiments serially, using frozen source checkouts."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
S6 = runpy.run_path(str(HERE.parent / "benchmarks-1.15-step6/analysis/queue.py"))
S7 = runpy.run_path(str(HERE.parent / "benchmarks-1.15-step7/run.py"))


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def frozen(folder, tag):
    marker = folder / (tag + ".ready")
    deadline = time.monotonic() + 3600
    while not marker.exists():
        if time.monotonic() > deadline:
            raise RuntimeError(f"Timed out waiting for frozen {tag} sources")
        time.sleep(2)
    checkout = folder / tag
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if rev != marker.read_text().strip() or subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=checkout):
        raise RuntimeError(f"Unexpected {tag} source state")
    return checkout, rev


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.fstat(int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"]))
    out = args.out.resolve()
    grids = HERE / "grids"
    subprocess.run(["shasum", "-a", "256", "-c", "Q6K.sha256"], cwd=grids, check=True)
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in grids.glob("*.csv")}
    run_stage = S6["run_stage"]
    run_stage.__globals__["RUN"] = out
    common = S6["load_step5"](REPO)
    thermal = common.thermal_reader(out)
    env = {k: S6["capture"](v) for k, v in {"os":["sw_vers"], "machine":["sysctl","-n","machdep.cpu.brand_string"],
            "java":["java","-version"], "maven":["mvn","-v"], "power":["pmset","-g","custom"], "supply":["pmset","-g","batt"]}.items()}
    (out/"environment.json").write_text(json.dumps(dict(env, start=utc(), grids=digests), indent=2) + "\n")
    stages = []
    for task, source, size in [("calibration", "baseline", 79), ("validation", "candidate", 84)]:
        for backend in ("metal", "vulkan"):
            props = {"perf.probe":"true", "perf.only":"qboundary","perf.rounds":"12",
                     "perf.gridFile":str(grids / f"q6k-{task}.csv")}
            stages.append((source, S7["new_stage"](backend, "PerfProbeTest", task, props,
                                                 {f"s7-grid-done|qboundary|{size}": 1})))
        if task == "calibration":
            props = {"block.benchmark":"true","block.step8Host":"true","block.weights":"Q4K",
                     "block.quantPrefill":"dequant","block.prefill":"512","block.decode":"4096",
                     "block.layers":"32","block.rounds":"12","block.sustainMinutes":"10"}
            stages.append(("host", S7["new_stage"]("metal", "TransformerBlockTest", "host", props,
                                                {"raw-s8-host-total|": 1,"raw-s8-host-setup|": 1, "raw-s8-host-check|": 8})))
    stages.extend(("candidate", s) for s in S7["make_stages"](Path("/unused"),Path("/unused")) if s["id"].startswith("conf-"))
    failures = []
    for source, stage in stages:
        key = stage["id"]
        checkout, rev = frozen(out, source)
        stage["repo"] = str(checkout)
        attempts = list((out/key).glob("attempt-*"))
        if any((p/"passed").exists() for p in attempts):
            continue
        if any(hashlib.sha256((grids/name).read_bytes()).hexdigest() != digest for name,digest in digests.items()):
            raise RuntimeError("A frozen grid was modified")
        waiting = time.monotonic()
        while any(S7["other_gpu_processes"]()):
            if time.monotonic() - waiting > 1800:
                raise RuntimeError("Another GPU job is still active")
            time.sleep(5)
        n = max((int(p.name.split("-")[-1]) for p in attempts),default=0) + 1
        record = dict(stage=key,attempt=n,revision=rev,start=utc(),props=stage.get("props"))
        print(record["start"], key, rev[:8], flush=True)
        try:
            status, note = run_stage(stage, n, thermal, common)
        except Exception as exc:
            status, note = "FAILED", str(exc)
        record.update(status=status, note=note, end=utc())
        with (out/"manifest.jsonl").open("a") as log:
            print(json.dumps(record),file=log)
        if status=="PASS":
            (out/key/f"attempt-{n}"/"passed").write_text(record["end"]+"\n")
        else:
            failures.append(key)
        print(record["end"],key,status,note,flush=True)
    return int(bool(failures))


if __name__=="__main__":
    raise SystemExit(main())
