#!/usr/bin/env python3
"""DynamisGPU 1.15 Step 6 serial queue: the one foreground controller that owns every GPU job.

Run under the benchmark lock (it refuses otherwise):
    /usr/bin/caffeinate -i python3 scripts/with-benchmark-lock.py -- python3 "$RUN/queue.py" --stages "$RUN/seg1.json"

Each stage runs synchronously in its own process group; the queue waits for it to exit (SIGTERM, then SIGKILL, on
timeout or interrupt). Attempts are kept in RUN/<stage>/attempt-<n>/. The manifest (RUN/manifest.jsonl) records every
attempt as it starts and finishes. On restart, stages whose last attempt is PASS or GATE_MISS are skipped (resume from
verified evidence); a FAILED stage is retried once in a new attempt directory, then left FAILED.
"""
import argparse, csv, datetime as dt, gzip, importlib.util, json, math, os, re, shlex, shutil, signal, subprocess, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path

RUN = Path(__file__).resolve().parent
PREFIX = "org.dynamisengine.gpu.primitives."
SDK = Path(os.environ.get("VULKAN_SDK") or Path.home() / "VulkanSDK/1.4.341.0/macOS")


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def capture(args, cwd=None, timeout=30):
    try:
        r = subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return "unavailable: " + str(e)


def load_step5(repo):
    spec = importlib.util.spec_from_file_location("step5", repo / "scripts/run-step5-baseline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def manifest(entry):
    with (RUN / "manifest.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")


def last_status():
    out = {}
    p = RUN / "manifest.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            e = json.loads(line)
            if e.get("event") == "end":
                out.setdefault(e["stage"], []).append(e["status"])
    return out


def contention(own_pgid=None):
    """Other GPU users: surefire/llama/ollama runners, and the CI runner's worker."""
    ps = capture(["ps", "-axo", "pid=,pgid=,command="])
    found = []
    for line in ps.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, pgid, cmd = parts
        if own_pgid and pgid == str(own_pgid):
            continue
        if int(pid) == os.getpid():
            continue
        if ("surefire" in cmd and "booter" in cmd) or "llama-bench" in cmd or "Runner.Worker" in cmd or "ollama runner" in cmd \
                or "llama-server" in cmd:
            found.append(cmd[:160])
    loaded = capture(["ollama", "ps"])
    if loaded and len(loaded.splitlines()) > 1 and not loaded.startswith("unavailable"):
        found.append("ollama model loaded: " + loaded.splitlines()[1][:80])
    return found


def maven(stage):
    """The Maven command and environment of a maven stage."""
    backend = stage["backend"]
    native = backend == "metal"
    mods = "dynamis-gpu-" + backend + ",dynamis-gpu-primitives"
    profile = "metal-native,metal-hardware" if native else "vulkan-hardware"
    cmd = ["mvn", "-o", "-B", "-pl", mods, "-am", "-P" + profile, "test", "-Dtest=" + stage["test"],
           "-Dsurefire.failIfNoSpecifiedTests=false", "-Dbench.runId=" + stage["id"]]
    env = os.environ.copy()
    env.pop("DYNAMISGPU_BENCHMARK_LOCK_FD", None)
    if not native:
        env["VK_DRIVER_FILES"] = str(SDK / "share/vulkan/icd.d/MoltenVK_icd.json")
        cmd.append("-Ddynamisgpu.vk.loader=" + str(SDK / "lib/libvulkan.1.dylib"))
    cmd += [("-D%s=%s" % (k, v)) for k, v in stage.get("props", {}).items()]
    cls = stage["test"].split("#")[0]
    xml = Path(stage["repo"]) / "dynamis-gpu-primitives/target/surefire-reports" / ("TEST-" + PREFIX + cls + ".xml")
    return cmd, env, xml


def supervise(cmd, env, cwd, log_path, timeout_min, thermal_path, reader, step5):
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + timeout_min * 60
        try:
            while proc.poll() is None:
                step5.record_thermal(thermal_path, reader)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("stage timeout %d min" % timeout_min)
                try:
                    proc.wait(timeout=min(60, remaining))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    return proc.returncode


def suite_lines(xml):
    suite = ET.parse(xml).getroot()
    tests = int(suite.get("tests", "0"))
    bad = {k: int(suite.get(k, "0")) for k in ("skipped", "errors", "failures")}
    lines = [l.strip() for node in suite.iter("system-out") for l in (node.text or "").splitlines()]
    return suite.get("name", ""), tests, bad, lines


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def device_ok(lines, backend):
    dev = "METAL" if backend == "metal" else "VULKAN"
    need(any(x.startswith(("perf-device|Apple M4 Max|" + dev + "|", "block-device|Apple M4 Max|" + dev + "|")) for x in lines),
         "missing Apple M4 Max " + dev + " device marker")


def verify_grid(lines, stage, folder):
    device_ok(lines, stage["backend"])
    grid = [l for l in Path(stage["props"]["perf.gridFile"]).read_text().splitlines()
            if l.strip() and not l.startswith(("#", "section,"))]
    legacy = [x for x in lines if x.startswith("perf-legacy|")]
    need(len(legacy) == len(grid), "grid cases %d of %d" % (len(legacy), len(grid)))
    need(any(x == "perf-grid-done|%d" % len(grid) for x in lines), "grid did not finish")
    perf = [x.split("|")[1:] for x in lines if x.startswith("perf|")]
    for r in perf:
        need(len(r) == 17, "perf line format changed")
        need(int(r[9]) == int(stage["props"].get("perf.rounds", 10)), "round count")
        chk = float(r[16])
        need(0 <= chk <= 1, "accuracy check failed or missing: " + "|".join(r))
        need(float(r[10]) > 0 and math.isfinite(float(r[10])), "invalid GPU time")
    sentinels = [x for x in lines if x.startswith("raw-sentinel|")]
    need(len(sentinels) >= 4, "missing sentinel readings")
    mism = [x for x in legacy if stage.get("expect_legacy_equal") and x.split("|")[7] != x.split("|")[8]]
    need(not mism, "legacy estimator copy disagrees with AUTO on the baseline revision: %s" % mism[:3])
    (folder / "cases.txt").write_text("%d cases, %d perf rows, %d sentinel rows\n" % (len(grid), len(perf), len(sentinels)))


def verify_sentinel(lines, stage, folder):
    device_ok(lines, stage["backend"])
    need(len([x for x in lines if x.startswith("raw-sentinel|")]) == 2, "sentinel readings")


def verify_soak(lines, stage, folder):
    device_ok(lines, stage["backend"])
    minutes = int(stage["props"]["block.sustainMinutes"])
    dev = "METAL" if stage["backend"] == "metal" else "VULKAN"
    need(any(x.startswith("block-selected|Q4K|prefill|512|q=UNPACK16+") for x in lines), "soak prefill did not select direct unpack")
    series = [x for x in lines if x.startswith("block-sustained|" + dev + "|Q4K|")]
    have = {x.split("|")[3] for x in series}
    need({"minute=%d" % i for i in range(1, minutes + 1)}.issubset(have), "incomplete %d-minute series" % minutes)
    for x in series:
        counts = re.findall(r"\bn=(\d+)\b", x)
        need(len(counts) == 2 and int(counts[0]) > 0 and int(counts[1]) == 32 * int(counts[0]), "invalid sustained counts: " + x)
    total = [x for x in lines if x.startswith("block-sustained-total|" + dev + "|")]
    need(len(total) == 1, "missing block-sustained-total")
    cycles = int(re.search(r"cycles=(\d+)", total[0]).group(1))
    soak = [x.split("|") for x in lines if x.startswith("raw-soak|")]
    pre = {(r[3], r[4]) for r in soak if r[5] == "prefill512"}
    dec = [r for r in soak if r[5] == "decode4096"]
    need(len(pre) == cycles and len(dec) == 32 * cycles, "raw soak records %d/%d vs %d cycles" % (len(pre), len(dec), cycles))
    need(len([x for x in lines if x.startswith("raw-memory|")]) >= minutes + 1, "memory series incomplete")
    (folder / "diagnostics.txt").write_text("\n".join(x for x in lines if x.startswith(("block-selected|", "block-stage", "block-sustained"))) + "\n")


def verify_generic(lines, stage, folder):
    device_ok(lines, stage["backend"])
    for pat, count in stage.get("expect", {}).items():
        got = len([x for x in lines if x.startswith(pat)])
        need(got >= count, "expected >= %d lines starting %r, got %d" % (count, pat, got))


VERIFY = {"grid": verify_grid, "sentinel": verify_sentinel, "soak": verify_soak, "generic": verify_generic}


def run_stage(stage, attempt, reader, step5):
    folder = RUN / stage["id"] / ("attempt-%d" % attempt)
    folder.mkdir(parents=True, exist_ok=False)
    thermal = folder / "thermal.csv"
    thermal.write_text("utc,system_thermal_state\n")
    kind = stage["kind"]
    if kind == "idle":
        end = time.monotonic() + stage["seconds"]
        while time.monotonic() < end:
            step5.record_thermal(thermal, reader)
            time.sleep(min(60, max(0, end - time.monotonic())))
        step5.record_thermal(thermal, reader)
        return "PASS", "idle %d s" % stage["seconds"]
    if kind == "shell":
        cmd = stage["cmd"]
        (folder / "command.txt").write_text(cmd + "\n")
        env = os.environ.copy(); env.pop("DYNAMISGPU_BENCHMARK_LOCK_FD", None)
        env.update(stage.get("env", {}))
        rc = supervise(["/bin/zsh", "-c", cmd], env, stage.get("repo"), folder / "output.log", stage.get("timeout_min", 60), thermal, reader, step5)
        (folder / "result.json").write_text(json.dumps({"exit_code": rc}) + "\n")
        if rc != 0:
            return "FAILED", "exit %d" % rc
        for pat, count in stage.get("expect_log", {}).items():
            got = len(re.findall(pat, (folder / "output.log").read_text(errors="replace"), re.M))
            if got < count:
                return "FAILED", "expected %d matches of %r in the log, got %d" % (count, pat, got)
        return "PASS", "exit 0, log checks passed"
    cmd, env, xml = maven(stage)
    before = xml.stat().st_mtime_ns if xml.exists() else None
    (folder / "command.txt").write_text(shlex.join(cmd) + "\ncwd=" + stage["repo"] + "\nVK_DRIVER_FILES=" + env.get("VK_DRIVER_FILES", "") + "\n")
    rc = supervise(cmd, env, stage["repo"], folder / "maven.log", stage.get("timeout_min", 60), thermal, reader, step5)
    fresh = xml.is_file() and xml.stat().st_mtime_ns != before
    if fresh:
        shutil.copy2(xml, folder / "suite.xml")
    (folder / "result.json").write_text(json.dumps({"exit_code": rc, "fresh_xml": fresh}) + "\n")
    if rc != 0 or not fresh:
        return "FAILED", "Maven exit %s, fresh Surefire XML %s" % (rc, fresh)
    name, tests, bad, lines = suite_lines(folder / "suite.xml")
    if tests < 1 or any(bad.values()):
        return "FAILED", "suite %s ran %d tests with %s" % (name, tests, bad)
    if stage.get("verify") == "precision":
        step5.verify(folder / "suite.xml", folder, stage["backend"], "precision")
    else:
        VERIFY[stage.get("verify", "generic")](lines, stage, folder)
    if stage.get("verify") == "grid":
        return "PASS", "executed and evidence validated"
    return "PASS", "executed and evidence validated"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not os.environ.get("DYNAMISGPU_BENCHMARK_LOCK_FD") and not args.dry_run:
        print("run me under scripts/with-benchmark-lock.py", file=sys.stderr)
        return 2
    spec = json.loads(args.stages.read_text())
    repo = Path(spec["repo"])
    step5 = load_step5(Path(spec["launcher_repo"]))
    stages = spec["stages"]
    for s in stages:
        s.setdefault("repo", str(repo))
    if args.dry_run:
        for s in stages:
            if s["kind"] == "maven":
                print(s["id"], shlex.join(maven(s)[0]))
            else:
                print(s["id"], s["kind"], s.get("cmd", s.get("seconds", "")))
        return 0
    reader = step5.thermal_reader(RUN)
    env_info = {k: capture(c, str(repo)) for k, c in {
        "commit": ["git", "rev-parse", "HEAD"], "status": ["git", "status", "--short", "--branch"],
        "production_diff_vs_f8fb938": ["git", "diff", "--stat", "f8fb938", "HEAD", "--", "*/src/main/*"],
        "os": ["sw_vers"], "uname": ["uname", "-a"], "hardware": ["sysctl", "-n", "machdep.cpu.brand_string"],
        "java": ["java", "-version"], "maven": ["mvn", "-v"], "power": ["pmset", "-g", "batt"], "power_settings": ["pmset", "-g", "custom"],
        "power_live": ["pmset", "-g"], "assertions": ["pmset", "-g", "assertions"]}.items()}
    env_info.update(start_utc=utc(), segment=args.stages.name, pid=os.getpid())
    with (RUN / "environment-segments.jsonl").open("a") as f:
        f.write(json.dumps(env_info) + "\n")
    stop = {"flag": False}

    def interrupt(_s, _f):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    done = last_status()
    for stage in stages:
        sid = stage["id"]
        hist = done.get(sid, [])
        if hist and hist[-1] in ("PASS", "GATE_MISS", "BLOCKED"):
            print(utc(), sid, "skip (verified:", hist[-1] + ")", flush=True)
            continue
        if len(hist) >= 2:
            print(utc(), sid, "skip (failed twice)", flush=True)
            continue
        for dep in stage.get("needs", []):
            if done.get(dep, [None])[-1] != "PASS":
                manifest(dict(event="end", stage=sid, attempt=0, start=utc(), end=utc(), status="BLOCKED",
                              note="prerequisite %s did not pass" % dep))
                done.setdefault(sid, []).append("BLOCKED")
                break
        else:
            attempts = len(hist)
            while attempts < 2:
                attempts += 1
                if stage.get("settle_s"):
                    time.sleep(stage["settle_s"])
                others = contention()
                waited = 0
                while others and waited < 1800:
                    print(utc(), sid, "waiting for other GPU work:", others, flush=True)
                    time.sleep(60); waited += 60
                    others = contention()
                start = utc()
                git = capture(["git", "rev-parse", "HEAD"], stage["repo"])
                manifest(dict(event="start", stage=sid, attempt=attempts, start=start, kind=stage["kind"], backend=stage.get("backend"),
                              revision=git, props=stage.get("props"), seed=stage.get("seed"), expected=stage.get("expected"),
                              contention_before=others))
                print(start, sid, "attempt", attempts, flush=True)
                try:
                    status, note = run_stage(stage, attempts, reader, step5)
                except KeyboardInterrupt:
                    manifest(dict(event="end", stage=sid, attempt=attempts, start=start, end=utc(), status="INTERRUPTED", note="controller interrupted"))
                    return 130
                except (OSError, ValueError, KeyError, ET.ParseError, TimeoutError) as exc:
                    status, note = "FAILED", "%s: %s" % (type(exc).__name__, exc)
                if status == "PASS" and stage.get("gate"):
                    status, note = gate(stage, status, note)
                after = contention()
                manifest(dict(event="end", stage=sid, attempt=attempts, start=start, end=utc(), status=status, note=note,
                              contention_after=after))
                print(utc(), sid, status, note, flush=True)
                done.setdefault(sid, []).append(status)
                if status != "FAILED":
                    break
    return 0


def gate(stage, status, note):
    return status, note


if __name__ == "__main__":
    sys.exit(main())
