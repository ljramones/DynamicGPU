"""Preserve benchmark records and conformance evidence after the serial queue."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

EVIDENCE = Path(__file__).resolve().parent
TIMED = re.compile(r"^(?:raw-|block(?:-|\|)|perf(?:-|\|)|s7-|down7-)")


def put_gzip(path, content):
    with path.open("wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as stream:
            stream.write(content)


def verify_conditioning(lines):
    schema = next(s.split("|")[2:] for s in lines if s.startswith("raw-header|soak|"))
    observations = [dict(zip(schema, line.split("|")[1:], strict=True)) for line in lines if line.startswith("raw-soak|")]
    cycles = defaultdict(Counter)
    minutes = set()
    for r in observations:
        assert float(r["gpu_us"]) > 0 and float(r["wall_us"]) > 0
        cycles[int(r["cycle"])][(r["kind"], int(r["index"]))] += 1
        minutes.add(int(r["minute"]))
    expected = Counter([("prefill512", 0)] + [("decode4096", i) for i in range(32)])
    assert minutes == set(range(1, 11)) and cycles and all(v == expected for v in cycles.values())
    summary = next(line for line in lines if line.startswith("block-sustained-total|"))
    assert f"|cycles={len(cycles)}|prefill tokens={512 * len(cycles)} " in summary
    assert f"|decode tokens={32 * len(cycles)} " in summary
    return {"cycles": len(cycles), "minute_bins": len(minutes), "token_rows": len(observations), "total": summary}


def bundle(root):
    out = EVIDENCE/"raw"
    out.mkdir(exist_ok=True)
    ledger = [json.loads(line) for line in (root/"manifest.jsonl").read_text().splitlines()]
    past_end = ""
    for record in ledger:
        assert record["start"] >= past_end, "overlapping timing jobs"
        past_end = record["end"]
        stage, attempt = record["stage"], record["attempt"]
        folder = root/stage/f"attempt-{attempt}"
        xml = folder/"suite.xml"
        if xml.is_file():
            record["suite_xml_sha256"] = hashlib.sha256(xml.read_bytes()).hexdigest()
            tree = ET.parse(xml).getroot()
            record["suite"] = {attr: tree.get(attr) for attr in ("name", "tests", "failures", "errors", "skipped")}
            payload = [line.strip() for node in tree.iter("system-out") for line in (node.text or "").splitlines() if TIMED.match(line.strip())]
            if stage == "metal-token" and record["status"] == "PASS":
                record["conditioning"] = verify_conditioning(payload)
            put_gzip(out/f"{stage}.{attempt}.txt.gz", ("\n".join(payload)+"\n").encode())
        if stage.startswith("conf-") and (folder/"output.log").is_file():
            log = (folder/"output.log").read_text(errors="replace")
            lines = [s.rstrip() for s in log.splitlines() if "Tests run:" in s or "llvmpipe" in s or "BUILD SUCCESS" in s or "BUILD FAILURE" in s]
            named = {}
            for line in lines:
                entry = re.search(r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+).*? -- in ([\w.$]+)", line)
                if entry:
                    named[entry.group(5)] = tuple(map(int, entry.groups()[:4]))
            if record["status"] == "PASS":
                assert named and all(not (failures or errors) for _, failures, errors, _ in named.values()), stage
                assert sum(n-s for n, _, _, s in named.values()) > 0
                required = {"conf-metal": "MetalComputeTest", "conf-moltenvk": "VulkanComputeTest",
                            "conf-lavapipe": "VulkanComputeTest", "conf-cross": "CrossBackendPrimitivesTest"}
                if stage in required:
                    assert any(key.endswith("." + required[stage]) and n > skipped for key,(n,_,_,skipped) in named.items()), stage
                if stage == "conf-lavapipe":
                    assert "llvmpipe" in log
            record["conformance_reported_classes"] = len(named)
            record["conformance_counts"] = dict(zip(("tests","failures","errors","skipped"), map(sum,zip(*named.values()))))
            (out/f"{stage}.{attempt}.txt").write_text("\n".join(lines)+"\n")
        if (folder/"thermal.csv").is_file():
            with (folder/"thermal.csv").open() as f:
                record["thermal_samples"] = [row[1] for row in list(csv.reader(f))[1:] if len(row)>1]
        if (folder/"command.txt").exists():
            record["command"] = (folder/"command.txt").read_text().splitlines()
    (out/"manifest.jsonl").write_text("".join(json.dumps(row)+"\n" for row in ledger))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    bundle(parser.parse_args().run)
