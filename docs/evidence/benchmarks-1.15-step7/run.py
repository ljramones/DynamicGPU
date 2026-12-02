"""Run Step 7 stages sequentially under scripts/with-benchmark-lock.py."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

EVIDENCE = Path(__file__).resolve().parent
REPO = EVIDENCE.parents[2]
STEP6 = EVIDENCE.parent / "benchmarks-1.15-step6"
SDK = Path(os.environ.get("VULKAN_SDK") or Path.home() / "VulkanSDK/1.4.341.0/macOS")
COMMON = {"block.benchmark": "true", "block.weights": "Q4K", "block.layers": "32",
          "block.rounds": "12", "block.prefill": "33", "block.decode": "64",
          "block.quantPrefill": "compare", "block.seed": "7331", "block.checkStack": "true"}
DIRECT = "q=17,k=17,v=17,o=17,up=17,gate=17,down=17"


def new_stage(backend, test, name, properties, expected):
    return dict(id=f"{backend}-{name}", kind="maven", backend=backend, repo=str(REPO),
                test=("Metal" if backend == "metal" else "Vulkan") + test,
                props=properties, verify="generic", expect=expected, timeout_min=60)


def make_stages(bridge, experimental_down):
    stages = []
    for backend in ("metal", "vulkan"):
        for background, modes, overrides in (("exact33", "0,5,6", {}),
                                            ("direct33", "4,5,6", {"block.route": DIRECT})):
            props = dict(COMMON, **{"block.routeSkinny": "k=33,v=33", "block.compareModes": modes}, **overrides)
            stages.append(new_stage(backend, "TransformerBlockTest", background, props, {"block-finite|": 3}))
    props = dict(COMMON, **{"block.prefill": "15,16", "block.compareModes": "0,4",
                           "block.route": "q=14,k=17,v=17,o=14,up=13,gate=13,down=15"})
    stages.append(new_stage("vulkan", "TransformerBlockTest", "short", props, {"block-finite|": 4}))
    for backend in ("metal", "vulkan"):
        for task, filename, count in (("sealed", "dense.csv", 40), ("qboundary", "q6k.csv", 38)):
            props = {"perf.probe": "true", "perf.rounds": "12", "perf.only": task,
                     "perf.gridFile": str(EVIDENCE / "grids" / filename)}
            stages.append(new_stage(backend, "PerfProbeTest", task, props, {f"s7-grid-done|{task}|{count}": 1}))
    profile = {"block.benchmark": "true", "block.weights": "Q4K", "block.quantPrefill": "dequant",
               "block.prefill": "512", "block.decode": "4096", "block.layers": "32", "block.rounds": "12",
               "block.sustainMinutes": "10", "block.profileToken": "true", "block.profileRounds": "12",
               "dynamisgpu.metal.library": str(bridge)}
    stages.append(new_stage("metal", "TransformerBlockTest", "token", profile, {"block-sustained-total|": 1, "raw-token-trace|": 24}))
    for backend in ("metal", "vulkan"):
        props = {"perf.probe": "true", "perf.only": "down7", "perf.rounds": "12"}
        if backend == "metal":
            props["perf.down7Shuffle"] = str(experimental_down)
        stages.append(new_stage(backend, "PerfProbeTest", "down", props, {"down7-shape|": 5}))
    commands = {"portable": ["mvn", "-o", "-B", "clean", "verify"],
                "metal": ["mvn", "-o", "-B", "-Pmetal-native,metal-hardware", "test"],
                "moltenvk": ["mvn", "-o", "-B", "-Pvulkan-hardware", "-Ddynamisgpu.vk.loader="+str(SDK/"lib/libvulkan.1.dylib"), "test"],
                "cross": ["mvn", "-o", "-B", "-Pmetal-native,metal-hardware,vulkan-hardware",
                          "-Ddynamisgpu.vk.loader="+str(SDK/"lib/libvulkan.1.dylib"), "-Dtest=CrossBackend*Test",
                          "-Dsurefire.failIfNoSpecifiedTests=false", "test"],
                "lavapipe": ["sh", "scripts/test-lavapipe.sh"]}
    import shlex
    for name, cmd in commands.items():
        stages.append(dict(id="conf-"+name, repo=str(REPO), kind="shell", cmd=shlex.join(cmd), timeout_min=45,
                           env={"VK_DRIVER_FILES": str(SDK/"share/vulkan/icd.d/MoltenVK_icd.json")} if name in ("moltenvk","cross") else {},
                           expect_log={"llvmpipe" if name=="lavapipe" else "BUILD SUCCESS": 1,
                                       "Tests run: [1-9]": 1}))
    return stages


def other_gpu_processes():
    status = subprocess.check_output(["ps", "-axo", "comm=,args="], text=True)
    for line in status.splitlines():
        words = line.strip().split(None, 1)
        if len(words) != 2:
            continue
        exe, args = Path(words[0]).name, words[1]
        if exe in {"llama-bench", "llama-server", "Runner.Worker"} or (exe=="java" and "surefirebooter" in args) or (exe=="ollama" and " runner " in args):
            yield exe


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bridge", type=Path, default=Path("/private/tmp/dynamisgpu-step7-intervals.dylib"))
    ap.add_argument("--experimental-down", type=Path, default=Path("/private/tmp/dynamisgpu-step7-down-shuffle.metal"))
    ap.add_argument("--only", nargs="+", help="stage IDs, in run order")
    args = ap.parse_args()
    if "DYNAMISGPU_BENCHMARK_LOCK_FD" not in os.environ:
        sys.exit("The serial benchmark lock is required")
    os.fstat(int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"]))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    previous = runpy.run_path(str(STEP6/"analysis/queue.py"))
    run_stage = previous["run_stage"]
    run_stage.__globals__["RUN"] = out
    step5 = previous["load_step5"](REPO)
    reader = step5.thermal_reader(out)
    stages = {s["id"]: s for s in make_stages(args.bridge.resolve(), args.experimental_down.resolve())}
    chosen = args.only or list(stages)
    if set(chosen)-stages.keys():
        ap.error("unknown stages: "+str(set(chosen)-stages.keys()))
    previous["need"](subprocess.run(["shasum","-a","256","-c","SHA256SUMS"],cwd=EVIDENCE/"grids").returncode==0, "frozen grids changed")
    manifest = out/"manifest.jsonl"
    stamp = lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    failed = []
    for key in chosen:
        attempts = sorted((out/key).glob("attempt-*"))
        if any((attempt/"passed").exists() for attempt in attempts):
            print("Verified earlier:", key, flush=True)
            continue
        waiting = time.monotonic()
        while any(other_gpu_processes()):
            if time.monotonic()-waiting>1800:
                sys.exit("Another GPU job is still active")
            time.sleep(10)
        n = max((int(p.name.split("-")[-1]) for p in attempts),default=0)+1
        stage = stages[key]
        record = dict(stage=key,attempt=n,start=stamp(),props=stage.get("props"),head=step5.capture(["git","rev-parse","HEAD"],REPO))
        print(record["start"], key, "attempt", n, flush=True)
        try:
            status, note = run_stage(stage,n,reader,step5)
        except Exception as exc:
            status,note = "FAILED",str(exc)
        folder = out/key/f"attempt-{n}"
        record.update(status=status,note=note,end=stamp())
        with manifest.open("a") as f:
            print(json.dumps(record),file=f)
        if status=="PASS":
            (folder/"passed").write_text(record["end"]+"\n")
        else:
            failed.append(key)
        print(record["end"], key,status,note,flush=True)
    return int(bool(failed))


if __name__=="__main__":
    sys.exit(main())
