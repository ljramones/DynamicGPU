"""Archive focused native KV lifetime commands and outputs from the serial Step 9 run."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re


BACKENDS = {"metal": ("METAL", "Apple M4 Max", "MetalAttentionTest"),
            "moltenvk": ("VULKAN", "Apple M4 Max", "VulkanAttentionTest"),
            "lavapipe": ("VULKAN", "llvmpipe", "VulkanAttentionTest")}
COUNTS = re.compile(r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+).*? -- in ([\w.$]+)")
MARKER = re.compile(r"cow-lifetime\|([^|]+)\|([^|]+)\|layers=(\d+)\|pools=(\d+)\|copied-bytes=(\d+)\|released=(\d+)")


def archive(root, out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(line) for line in (root/"manifest.jsonl").read_text().splitlines()]
    rows, passed = [], set()
    for item in manifest:
        if not item["stage"].startswith("conf-cow-"):
            continue
        target = item["stage"].removeprefix("conf-cow-")
        backend, adapter, test = BACKENDS[target]
        attempt = item["attempt"]
        folder = root/item["stage"]/f"attempt-{attempt}"
        blob = (folder/"output.log").read_bytes()
        log = blob.decode(errors="replace")
        filename = f"{target}.{attempt}.log.gz"
        (out/filename).write_bytes(gzip.compress(blob, compresslevel=9, mtime=0))
        rc = json.loads((folder/"result.json").read_text())["exit_code"]
        named = {name: tuple(map(int, (n, f, e, s))) for n, f, e, s, name in COUNTS.findall(log)}
        matches = [v for k,v in named.items() if k.endswith("." + test)]
        marker = MARKER.findall(log)
        if item["status"] == "PASS":
            if (rc != 0 or matches != [(1, 0, 0, 0)] or len(marker) != 1 or
                marker[0][0] != backend or not marker[0][1].startswith(adapter) or
                list(map(int,marker[0][2:])) != [2,4,512,4]):
                raise ValueError(f"Missing focused lifetime execution evidence in {filename}")
            passed.add(target)
        row = dict(target=target,attempt=attempt,status=item["status"],exit_code=rc,revision=item["revision"],
                   device=marker[0][1] if len(marker)==1 else "",method=test+"#pagedCopyOnWriteReleasesPools",
                   tests=matches[0][0] if len(matches)==1 else "",skipped=matches[0][3] if len(matches)==1 else "",
                   log=filename,log_sha256=hashlib.sha256(blob).hexdigest(),command=(folder/"command.txt").read_text().strip())
        rows.append(row)
    if passed != set(BACKENDS):
        raise ValueError(f"Missing passing native suites: {sorted(set(BACKENDS)-passed)}")
    with (out/"hardware.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent)
    args = parser.parse_args()
    archive(args.run,args.out)
