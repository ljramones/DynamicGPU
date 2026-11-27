"""Preserve benchmark records and conformance evidence after the serial queue."""
import argparse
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
            put_gzip(out/f"{stage}.{attempt}.txt.gz", ("\n".join(payload)+"\n").encode())
        if stage.startswith("conf-") and (folder/"output.log").is_file():
            log = (folder/"output.log").read_text(errors="replace")
            lines = [s for s in log.splitlines() if "Tests run:" in s or "llvmpipe" in s or "BUILD SUCCESS" in s or "BUILD FAILURE" in s]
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
