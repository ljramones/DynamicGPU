"""Score completed Step 8 Q6K hardware runs against the frozen shape inventory."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
KEY = "section m n k batch layout input output epilogue".split()
ARMS = {"AUTO", "SKINNY", "TILED"}
ROUNDS = 12


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_log(path):
    if path.suffix == ".xml":
        root = ET.parse(path).getroot()
        require(root.tag == "testsuite" and int(root.get("tests", 0)) > 0 and
                all(int(root.get(field, 0)) == 0 for field in ("skipped", "errors", "failures")),
                "missing, failed or skipped hardware suite")
        return [line.strip() for node in root.iter("system-out") for line in (node.text or "").splitlines()]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [s.strip() for s in f]


def classify(ratios):
    r, wins = median(ratios), sum(x < 1 for x in ratios)
    if r <= .95 and wins >= 10:
        return "WIN"
    if r >= 1.05 and wins <= 2:
        return "LOSS"
    return "INCONCLUSIVE"


def score(lines, inventory, backend):
    keys = [tuple(row[k] for k in KEY) for row in inventory]
    require(len(keys) == len(set(keys)), "duplicate shape")
    require(lines.count(f"s7-grid-done|qboundary|{len(keys)}") == 1, "missing completion record")
    require(lines.count(f"perf-device|Apple M4 Max|{backend}|rounds=12") == 1, "unexpected device/backend")
    selections = {}
    raw = defaultdict(lambda: defaultdict(dict))
    head = [line.split("|")[2:] for line in lines if line.startswith("raw-header|product|")]
    require(len(head) == 1, "missing or duplicate raw header")
    for line in lines:
        fields = line.split("|")
        if fields[0] == "s7-selection":
            key = tuple(fields[1:10])
            pick = fields[-1].removeprefix("candidate=")
            require(key not in selections and pick in ARMS - {"AUTO"}, "invalid selection record")
            selections[key] = pick
        elif fields[0] == "raw-product":
            r = dict(zip(head[0], fields[1:], strict=True))
            key, arm, rd = tuple(r[k] for k in KEY), r["arm"], int(r["round"])
            require(arm in ARMS and rd not in raw[key][arm] and r["format"] == "Q6K" and
                    r["block"] == "256" and r["backend"] == backend and r["device"] == "Apple M4 Max", "invalid record")
            require(int(r["reps"]) > 0 and all(math.isfinite(float(r[f])) and float(r[f]) > 0
                    for f in ("wall_us", "gpu_us")), "invalid timing")
            raw[key][arm][rd] = r
    require(set(raw) == set(selections) == set(keys), "case inventory mismatch")
    require(len({r["run"] for arms in raw.values() for rs in arms.values() for r in rs.values()}) == 1, "mixed runs")
    results = []
    for key in keys:
        row = dict(zip(KEY, key))
        pick, arms = selections[key], raw[key]
        require(set(arms) == ARMS and all(set(rs) == set(range(ROUNDS)) for rs in arms.values()), "incomplete case")
        require(len({(r["reps"], r["seed"]) for rs in arms.values() for r in rs.values()}) == 1, "inconsistent controls")
        for i in range(ROUNDS):
            require(sorted(int(rs[i]["order"]) for rs in arms.values()) == [0,1,2], "bad order")
            for arm in ARMS:
                require(arms[arm][i]["algorithm"] == (pick if arm == "AUTO" else arm), "pick mismatch")
        expected_checks = {f'perf|{row["section"]}|{arm}|{row["m"]}|{row["n"]}|{row["k"]}|{row["batch"]}|'
                           f'{row["layout"]}|{row["input"]}>{row["output"]}|{pick if arm == "AUTO" else arm}|12|'
                           for arm in ARMS}
        for check in expected_checks:
            matches = [s for s in lines if s.startswith(check)]
            require(len(matches) == 1 and float(matches[0].split("|")[-1]) == 0, "missing bit-exact check")
        def times(arm, field):
            return [float(arms[arm][i][field]) for i in range(ROUNDS)]
        def paired(left, right):
            return [a/b for a,b in zip(times(left,"wall_us"), times(right,"wall_us"))]
        old = "SKINNY" if int(row["n"]) <= 1024 or int(row["m"]) <= 13 else "TILED"
        wall = {arm: median(times(arm, "wall_us")) for arm in ARMS}
        gpu = {arm: median(times(arm, "gpu_us")) for arm in ARMS}
        pair = paired("SKINNY","TILED")
        best_wall = min(wall["SKINNY"],wall["TILED"])
        best_gpu = min(gpu["SKINNY"],gpu["TILED"])
        results.append(dict(backend=backend, **row, picked=pick, step7_picked=old,
                            skinny_us=wall["SKINNY"], tiled_us=wall["TILED"], auto_us=wall["AUTO"],
                            skinny_over_tiled=median(pair), skinny_wins=sum(x < 1 for x in pair),
                            skinny_result=classify(pair), auto_over_best=wall["AUTO"]/best_wall,
                            auto_over_best_gpu=gpu["AUTO"]/best_gpu, auto_over_selected=wall["AUTO"]/wall[pick],
                            step7_over_best=wall[old]/best_wall, auto_over_step7=median(paired("AUTO",old)),
                            auto_savings_us=median(a-b for a,b in zip(times(old,"wall_us"),times("AUTO","wall_us"))),
                            change_result=classify(paired("AUTO",old)) if old!=pick else "UNCHANGED"))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="JUnit XML or complete archived text (optionally gzipped)")
    parser.add_argument("dataset", choices=["calibration","validation","confirmation"])
    parser.add_argument("backend", choices=["METAL","VULKAN"])
    parser.add_argument("out", type=Path, help="output CSV")
    args = parser.parse_args()
    grid = ROOT / "grids" / f"q6k-{args.dataset}.csv"
    manifest = "Q6K-confirmation.sha256" if args.dataset == "confirmation" else "Q6K.sha256"
    hashes = dict(line.split()[::-1] for line in grid.with_name(manifest).read_text().splitlines())
    require(hashlib.sha256(grid.read_bytes()).hexdigest() == hashes[grid.name], "frozen grid hash mismatch")
    with grid.open(newline="") as f:
        rows = score(read_log(args.log), list(csv.DictReader(f)), args.backend)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(cases=len(rows), changes=Counter(r["change_result"] for r in rows),
                          max_wall_regret=max(r["auto_over_best"] for r in rows),
                          max_gpu_regret=max(r["auto_over_best_gpu"] for r in rows))))


if __name__ == "__main__":
    main()
