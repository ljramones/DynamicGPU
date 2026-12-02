"""Copy the machine-readable lines of every stage's final attempt into the evidence (gzip), with an index.

  python3 archive_raw.py RUN_DIR OUT_DIR

Kept: lines starting raw-, perf, perf-legacy, qs-arm, decode1, block-, unpackF16, gemm cost model. Each output file is
<stage>.attempt-N.lines.gz; index.csv gives stage, attempt, status (from manifest.jsonl), interval, revision, line count
and the SHA-256 of the archived Surefire XML.
"""
import sys, os, json, gzip, hashlib, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import lines
KEEP = ("raw-", "perf|", "perf-legacy|", "perf-grid-done|", "qs-arm|", "decode1|", "block-", "unpackF16", "gemm cost model")
run, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
ends, starts = {}, {}
for l in open(os.path.join(run, "manifest.jsonl")):
    d = json.loads(l)
    (ends if d["event"] == "end" else starts)[(d["stage"], d["attempt"])] = d
rows = []
for (stage, att), e in sorted(ends.items(), key=lambda kv: kv[1]["start"]):
    s = starts.get((stage, att), {})
    xml = os.path.join(run, stage, "attempt-%d" % att, "suite.xml")
    n, sha = 0, ""
    if os.path.exists(xml):
        sha = hashlib.sha256(open(xml, "rb").read()).hexdigest()
        kept = [x for x in lines(xml) if x.startswith(KEEP)]
        n = len(kept)
        with gzip.open(os.path.join(out, "%s.attempt-%d.lines.gz" % (stage, att)), "wt") as f:
            f.write("\n".join(kept) + "\n")
    rows.append(dict(stage=stage, attempt=att, status=e["status"], note=e.get("note", ""), start=e["start"], end=e["end"],
                     revision=s.get("revision", ""), kind=s.get("kind", ""), backend=s.get("backend") or "", lines=n, suite_sha256=sha))
with open(os.path.join(out, "index.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# overlap check: no two stage intervals may intersect
iv = sorted((r["start"], r["end"], r["stage"]) for r in rows)
bad = [(a[2], b[2]) for a, b in zip(iv, iv[1:]) if b[0] < a[1]]
print(len(rows), "attempts;", "overlaps:", bad or "none")
