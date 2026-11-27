"""Recompute all Step 9 quantized selector results and verify the seeded output checks."""
import argparse
import csv
import hashlib
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
previous = runpy.run_path(str(HERE.parent/"benchmarks-1.15-step8/analysis/q6k.py"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path)
    ap.add_argument("backend",choices=("METAL","VULKAN"))
    ap.add_argument("out",type=Path)
    args = ap.parse_args()
    grid = HERE/"grids/q6k.csv"
    if hashlib.sha256(grid.read_bytes()).hexdigest() != (grid.parent/"SHA256SUMS").read_text().split()[0]:
        raise ValueError("Q6K grid digest changed")
    with grid.open() as f:
        cases = list(csv.DictReader(f))
    # The compact perf summary omits epilogue. Its preceding selection row names the
    # invocation; the independent raw round records each carry their own epilogue.
    for case in cases:
        case["section"] += "/" + case["epilogue"]
    lines = []
    active = None
    columns = {}
    for line in previous["read_log"](args.input):
        fields = line.split("|")
        if fields[:2] == ["raw-header","product"]:
            columns = {name:i for i,name in enumerate(fields[2:],start=1)}
        elif fields[0] == "s7-selection":
            active = (fields[1], fields[9])
            fields[1] += "/" + fields[9]
        elif fields[0] == "perf" and fields[1] in ("batch4", "intermediate"):
            if active is None or active[0] != fields[1]:
                raise ValueError("Summary without its selection record")
            fields[1] += "/" + active[1]
        elif fields[0] == "raw-product":
            fields[columns["section"]] += "/" + fields[columns["epilogue"]]
        lines.append("|".join(fields))
    result = previous["score"](lines,cases,args.backend)
    for row in result:
        row["section"] = row["section"].split("/")[0]
    for r in result:
        calibrated = (r["input"],r["output"]) in (("FP16","FP16"),("BF16","FP32"))
        cap = {1:3200,2:1600}.get(int(r["batch"]),1024) if calibrated else 1024
        expected = "SKINNY" if int(r["n"]) <= cap else "TILED"
        if r["picked"] != expected:
            raise ValueError(f"Unexpected public route for {r}")
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("w",newline="") as f:
        w = csv.DictWriter(f,result[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    print(len(result),"validated cases on",args.backend)


if __name__=="__main__":
    main()
