"""Collect completed paired selector suites and reproduce the frozen route comparisons."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("comparison", HERE / "compare.py")
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)

def collect(runs, target, phase):
    for dirname in ["metal-dense", "metal-q6k", "vulkan-dense", "vulkan-q6k"]:
        source = runs / phase / dirname
        receipt = json.loads((source / "receipt.json").read_text())
        if receipt["status"] != "completed" or receipt["exit_code"] != 0:
            raise ValueError(f"incomplete stage {source}")
        dest = target / phase / dirname
        dest.mkdir(parents=True, exist_ok=True)
        for fn in ["receipt.json", "summary.json", "cases.csv", "raw.csv.gz", "sentinels.csv", "suite.xml.gz"]:
            shutil.copyfile(source / fn, dest / fn)
    rows = list(comparison.compare(target, phase))
    with (target / (phase + "-comparison.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def manifest(target):
    files = sorted(p for p in target.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (target / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(target)}\n" for f in files))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("phases", nargs="+", choices=["discovery", "recheck", "holdout"])
    args = parser.parse_args()
    for phase in args.phases:
        collect(args.runs, args.target, phase)
    manifest(args.target)
