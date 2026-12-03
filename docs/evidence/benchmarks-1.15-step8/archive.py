"""Archive completed Step 8 source XML records and conformance counts using the Step 7 format."""
import argparse
import json
from pathlib import Path
import runpy
import shutil

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    archive = runpy.run_path(str(HERE.parent / "benchmarks-1.15-step7/archive.py"))["bundle"]
    archive.__globals__["EVIDENCE"] = HERE
    archive(args.run)
    shutil.copyfile(args.run/"environment.json", HERE/"environment.json")

    segment_path = args.run/"environment-segments.jsonl"
    if segment_path.exists():
        shutil.copyfile(segment_path, HERE/"environment-segments.jsonl")
    for record in map(json.loads, (args.run/"manifest.jsonl").read_text().splitlines()):
        if record["status"] == "PASS":
            continue
        stage, attempt = record["stage"], record["attempt"]
        folder = args.run/stage/f"attempt-{attempt}"
        source = next(p for p in (folder/"maven.log", folder/"output.log") if p.exists())
        messages = [s.rstrip() for s in source.read_text(errors="replace").splitlines()
                    if s.startswith(("[ERROR]", "org.", "java.", "Caused by:"))]
        (HERE/"raw"/f"{stage}.{attempt}.failure.txt").write_text("\n".join(messages)+"\n")
