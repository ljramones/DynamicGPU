"""Verify archived digests and reproduce every result table from the archived measurements."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def run(tool, *args):
    subprocess.run([sys.executable, "-B", str(HERE / tool), *args], check=True)


def main():
    for line in (HERE / "ARTIFACTS.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")

    raw = HERE / "raw"
    passes = {}
    for line in (raw / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["status"] == "PASS":
            passes[row["stage"]] = raw / f"{row['stage']}.{row['attempt']}.txt.gz"

    with TemporaryDirectory() as temp:
        out = Path(temp)
        run("review_step8.py", "--out", out)
        for backend in ("metal", "vulkan"):
            stem = backend + "-q6k"
            run("score_q6k.py", passes[stem], backend.upper(), out / (stem + ".csv"))
        run("score_fixed.py", passes["metal-fixed"], "--out", out)
        run("score_moving.py", passes["metal-moving"], "--out", out)
        reference = HERE / "results"
        names = sorted(p.name for p in reference.glob("*.csv"))
        if names != sorted(p.name for p in out.glob("*.csv")):
            raise ValueError("Recomputed table inventory differs")
        for name in names:
            if (reference / name).read_bytes() != (out / name).read_bytes():
                raise ValueError(f"Recomputed table differs: {name}")
    print(f"Verified all artifact hashes and reproduced {len(names)} result tables.")


if __name__ == "__main__":
    main()
