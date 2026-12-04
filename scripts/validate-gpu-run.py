"""Run a hardware suite and propagate validation failures written by the native driver."""
from pathlib import Path
import re
import subprocess
import sys

# LWJGL and Metal diagnostics can bypass Java stdout. Surefire captures those in .dumpstream.
error = re.compile(r"Validation Error:|\\bVUID-[\\w-]+|SYNC-HAZARD-|Shader Validation Error|"
                   r"Invalid device (?:load|store)|MTLCommandBufferErrorDomain", re.IGNORECASE)

def reports():
    return {
        path: (path.stat().st_mtime_ns, path.stat().st_size)
        for path in Path(".").glob("*/target/surefire-reports/*")
        if path.is_file() and path.suffix in {".xml", ".txt", ".dumpstream"}
    }

def run(command):
    before = reports()
    failures = set()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if error.search(line):
                failures.add(line.strip())
        status = process.wait()
    for path, stamp in reports().items():
        if before.get(path) == stamp:
            continue
        with path.open(errors="replace") as stream:
            for line in stream:
                if error.search(line):
                    failures.add(f"{path.name}: {line.strip()}")
    for finding in sorted(failures)[:20]:
        print(finding, file=sys.stderr)
    return status or int(bool(failures))

if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
