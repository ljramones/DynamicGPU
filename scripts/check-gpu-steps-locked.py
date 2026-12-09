#!/usr/bin/env python3
"""Fail if a command of the self-hosted Apple GPU job can open Metal or Vulkan without the shared GPU lock.

Benchmarks on the same Mac hold /tmp/dynamis-gpu-benchmark.lock (scripts/with-benchmark-lock.py). A CI command that
creates a Metal device, compiles on it or allocates GPU buffers before taking the lock can disturb a timed run, so
every such command in the Apple GPU job runs under the wrapper. A command counts as GPU work when it is:
- Maven running tests: a test, verify, install, package, deploy or integration-test goal, without -DskipTests or
  -Dmaven.test.skip (the hardware suites run as tests; `mvn -v` and test-free builds don't count);
- system_profiler (its display reporter opens Metal);
- a script given the --metal flag.
Each logical line (backslash continuations joined) that runs one must contain with-benchmark-lock.py. A command that
opens a GPU some other way (a plain `java` main, for example) is not recognised: wrap it and keep it out of this list.
"""
import re
import sys
from pathlib import Path

MAVEN = re.compile(r"\bmvn\b")
TEST_GOALS = re.compile(r"(?<![\w:.-])(test|verify|install|package|deploy|integration-test)(?![\w:-])")
SKIPS_TESTS = re.compile(r"-DskipTests\b(?!=false)|-Dmaven\.test\.skip(=true)?\b(?!=false)")
OTHER_GPU = re.compile(r"\bsystem_profiler\b|--metal(?![\w-])")


def touches_gpu(line):
    """Whether a logical command line can open Metal or Vulkan (see the module comment)."""
    if OTHER_GPU.search(line):
        return True
    maven = MAVEN.search(line)
    if not maven:
        return False
    after = line[maven.end():]
    return bool(TEST_GOALS.search(after)) and not SKIPS_TESTS.search(after)


def unlocked(job):
    """The logical lines of a job's text that touch the GPU without the lock wrapper."""
    lines, current = [], ""
    for raw in job.splitlines():
        current += raw.rstrip()
        if current.endswith("\\"):
            current = current[:-1] + " "
            continue
        lines.append(current)
        current = ""
    return [l.strip() for l in lines
            if touches_gpu(l) and "with-benchmark-lock.py" not in l and not l.strip().startswith(("#", "- name:", "name:"))]


def main(path):
    text = Path(path).read_text()
    start = text.find("name: Apple GPU (Metal, MoltenVK)")
    if start < 0:
        sys.exit(f"{path}: no Apple GPU job")
    rest = text[start:]
    end = re.search(r"^  [A-Za-z0-9_-]+:\s*$", rest, re.MULTILINE)   # the next job, if any
    job = rest[:end.start()] if end else rest
    found = unlocked(job)
    if found:
        print("Apple GPU commands without the shared GPU lock:")
        for line in found:
            print("  " + line)
        sys.exit(1)
    print(f"{path}: every Apple GPU command takes the shared GPU lock")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".github/workflows/ci.yml")
