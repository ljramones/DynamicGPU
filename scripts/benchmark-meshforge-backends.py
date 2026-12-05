#!/usr/bin/env python3
"""Time MeshForge activation with no graphics device, native Metal and Vulkan on the same host."""
import argparse
from benchmark_lock import benchmark_lock
import csv
import gzip
from collections import Counter
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
MAIN = "org.dynamisengine.gpu.bench.ingest.meshforge.MeshForgeBackendTiming"
CONFIGS = [("cpu", "none"), ("vulkan", "borrowed"), ("metal", "borrowed"),
           ("vulkan", "snapshot"), ("metal", "snapshot")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path, help="CSV or CSV.gz file for the paired samples")
    parser.add_argument("--cooked", type=Path, help="directory containing matching MGI files from the fast cook profile (defaults to fixtures)")
    args = parser.parse_args()
    with benchmark_lock():
        return measure(args, parser)


def measure(args, parser):
    fixtures = args.fixtures.resolve()
    assets = sorted(p.name for p in fixtures.glob("*.obj"))
    reports = ROOT / "dynamis-gpu-bench/target/surefire-reports"
    report = next(reports.glob("TEST-*.xml"), None)
    if not assets or report is None:
        parser.error("Supply the OBJ fixtures and build dynamis-gpu-bench with -am -Pmetal-native test first")
    cp = ET.parse(report).find(".//property[@name='java.class.path']").get("value")
    java = ["java", "-Xms1g", "-Xmx2g", "--enable-preview", "--add-modules", "jdk.incubator.vector",
            "--enable-native-access=ALL-UNNAMED", "-cp", cp, MAIN]
    rows = []
    identities = {}
    cooked = (args.cooked or fixtures).resolve()
    for asset in assets:
        if not (cooked / Path(asset).with_suffix(".mgi")).is_file():
            parser.error(f"Missing fast-profile cooked input for {asset} in {cooked}")
    for fork, configs in enumerate((CONFIGS, list(reversed(CONFIGS))), 1):
        for backend, ownership in configs:
            for source in (("mgi", "pack") if fork == 1 else ("pack", "mgi")):
                print(f"Fork {fork}: {source} {backend} {ownership}", flush=True)
                run = subprocess.run(java + [backend, ownership, str(fixtures), str(cooked), source],
                                     text=True, stdout=subprocess.PIPE, check=True)
                lines = run.stdout.splitlines()
                head = next(i for i, line in enumerate(lines) if line.startswith("source,backend,"))
                counts = Counter()
                for row in csv.DictReader(lines[head:]):
                    key = row["asset"]
                    if (row["source"], row["backend"], row["ownership"]) != (source, backend, ownership):
                        raise ValueError(f"Unexpected result {row}")
                    counts[key] += 1
                    identity = (row["bytes"], row["sha256"])
                    if identities.setdefault(key, identity) != identity:
                        raise ValueError(f"Different packed bytes for {key}")
                    rows.append({"fork": fork, **row})
                samples = 30 if source == "mgi" else 9
                if counts != Counter({asset: samples for asset in assets}):
                    raise ValueError(f"Missing or repeated measurements: {counts}")
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} samples across {len(assets)} fixtures", file=sys.stderr)


if __name__ == "__main__":
    main()
