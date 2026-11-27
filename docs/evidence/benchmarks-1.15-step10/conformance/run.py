"""Run the five standard DynamisGPU profiles at the integrated Step 10 revision."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

EXPECTED = "f379e1e2e85745d181ae29c7be1c371f5ba35511"
PROFILES = ("portable", "metal", "moltenvk", "cross", "lavapipe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.fstat(int(os.environ["DYNAMISGPU_BENCHMARK_LOCK_FD"]))
    repo = args.checkout.resolve()
    out = args.out.resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if head != EXPECTED or subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"],cwd=repo):
        sys.exit("Expected a clean checkout of " + EXPECTED)
    controller = repo / "docs/evidence/benchmarks-1.15-step7/run.py"
    args = [sys.executable, "-B", str(controller), "--out",str(out), "--only", *("conf-"+p for p in PROFILES)]
    os.execv(sys.executable, args)


if __name__ == "__main__":
    main()
