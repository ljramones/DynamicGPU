"""Conformance counts from the queue's shell-stage logs: python3 conf6.py RUN_DIR OUT_DIR
For each conf-* stage, the last attempt's output.log and result.json: per Maven module the Surefire summary line
(Tests run / Failures / Errors / Skipped), the hardware test classes that must have executed (count and skips), the
Vulkan device names printed, the build result, and the exit status. Writes OUT_DIR/summary.csv and
OUT_DIR/classes.csv and prints a text summary."""
import sys, os, re, glob, json, csv

run, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
STAGES = ["conf-portable", "conf-metal", "conf-moltenvk", "conf-lavapipe", "conf-cross-backend"]
SUM = re.compile(r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)(.*)")
BUILD = re.compile(r"\[INFO\] Building (.+?) \S+\s+\[\d+/\d+\]|\[INFO\] Building (.+?) \S+$")
CLS = re.compile(r"-- in (\S+)")
HW = ("MetalComputeTest", "VulkanComputeTest", "MetalQuantizedTest", "VulkanQuantizedTest", "CrossBackend")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
summary, classes = [], []
for st in STAGES:
    atts = sorted(glob.glob(os.path.join(run, st, "attempt-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    if not atts:
        summary.append(dict(stage=st, attempt="", module="", tests="", failures="", errors="", skipped="",
                            build="", exit="", status="NOT RUN")); continue
    a = atts[-1]
    res = {}
    if os.path.exists(os.path.join(a, "result.json")):
        res = json.load(open(os.path.join(a, "result.json")))
    log = os.path.join(a, "output.log")
    text = open(log, errors="replace").read() if os.path.exists(log) else ""
    module, build, devices = "", "", set()
    tot, ctot = [0, 0, 0, 0], [0, 0, 0, 0]
    for raw in text.splitlines():
        l = ANSI.sub("", raw)
        m = re.search(r"\[INFO\] Building (\S.*?) (\d[\w.\-]*)(\s+\[\d+/\d+\])?$", l)
        if m and "jar" not in m.group(1): module = m.group(1)
        if "BUILD SUCCESS" in l: build = "SUCCESS"
        if "BUILD FAILURE" in l: build = "FAILURE"
        d = re.search(r"deviceName\s*=\s*(.+)", l)
        if d: devices.add(d.group(1).strip())
        s = SUM.search(l)
        if not s: continue
        n = [int(x) for x in s.groups()[:4]]
        c = CLS.search(s.group(5))
        if c:
            name = c.group(1)
            ctot = [x + y for x, y in zip(ctot, n)]
            if any(h in name for h in HW):
                classes.append(dict(stage=st, cls=name, tests=n[0], failures=n[1], errors=n[2], skipped=n[3]))
        elif "Time elapsed" not in s.group(5):
            summary.append(dict(stage=st, attempt=os.path.basename(a), module=module, tests=n[0], failures=n[1],
                                errors=n[2], skipped=n[3], build="", exit="", status=""))
            tot = [x + y for x, y in zip(tot, n)]
    if tot == [0, 0, 0, 0]:  # quiet Maven inside the lavapipe container prints only per-class lines
        tot = ctot
    summary.append(dict(stage=st, attempt=os.path.basename(a), module="ALL", tests=tot[0], failures=tot[1],
                        errors=tot[2], skipped=tot[3], build=build, exit=res.get("exit_code", ""),
                        status=res.get("status", "")))
    print("%s %s: tests=%d failures=%d errors=%d skipped=%d build=%s exit=%s status=%s%s" % (
        st, os.path.basename(a), tot[0], tot[1], tot[2], tot[3], build or "-", res.get("exit_code"),
        res.get("status"), (" devices=" + "; ".join(sorted(devices))) if devices else ""))
for fn, rows in (("summary.csv", summary), ("classes.csv", classes)):
    if rows:
        with open(os.path.join(out, fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for c in classes:
    print("  %(stage)s %(cls)s tests=%(tests)d failures=%(failures)d errors=%(errors)d skipped=%(skipped)d" % c)
