#!/usr/bin/env python3
"""Fail if a command of the self-hosted Apple GPU job can open Metal or Vulkan without the shared GPU lock.

Benchmarks on the same Mac hold /tmp/dynamis-gpu-benchmark.lock (scripts/with-benchmark-lock.py). A CI command that
creates a Metal device, compiles on it or allocates GPU buffers before taking the lock can disturb a timed run, so
every such command in the Apple GPU job runs under the wrapper. Here that means Maven (except `mvn -v`),
system_profiler and scripts run with --metal. Each logical line (backslash continuations joined) that runs one must
contain with-benchmark-lock.py.
"""
import re
import sys
from pathlib import Path

GPU = re.compile(r"\bmvn\b(?!\s+-v\b)|\bsystem_profiler\b|--metal\b")


def main(path):
    text = Path(path).read_text()
    start = text.find("name: Apple GPU (Metal, MoltenVK)")
    if start < 0:
        sys.exit(f"{path}: no Apple GPU job")
    rest = text[start:]
    end = re.search(r"^  [A-Za-z0-9_-]+:\s*$", rest, re.MULTILINE)   # the next job, if any
    job = rest[:end.start()] if end else rest
    lines, current = [], ""
    for raw in job.splitlines():
        current += raw.rstrip()
        if current.endswith("\\"):
            current = current[:-1] + " "
            continue
        lines.append(current)
        current = ""
    unlocked = [l.strip() for l in lines
                if GPU.search(l) and "with-benchmark-lock.py" not in l and not l.strip().startswith(("#", "- name:", "name:"))]
    if unlocked:
        print("Apple GPU commands without the shared GPU lock:")
        for line in unlocked:
            print("  " + line)
        sys.exit(1)
    print(f"{path}: every Apple GPU command takes the shared GPU lock")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".github/workflows/ci.yml")
