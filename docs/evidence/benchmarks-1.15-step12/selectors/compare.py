"""Compare the actual new AUTO against the forced production choice within each paired round."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SHAPE = ("section", "m", "n", "k", "layout", "batch", "input", "output", "epilogue")

def key(row):
    return tuple(row[k] for k in SHAPE)

def compare(runs, phase):
    dataset = "discovery" if phase == "recheck" else phase
    with (HERE / "reference-picks.csv").open() as f:
        prior = {(r["backend"], r["kind"], key(r)): r["pick"] for r in csv.DictReader(f) if r["dataset"] == dataset}
    for backend in ["metal", "vulkan"]:
        for kind in ["dense", "q6k"]:
            path = runs / phase / f"{backend}-{kind}"
            with gzip.open(path / "raw.csv.gz", "rt") as f:
                rounds = defaultdict(lambda: defaultdict(dict))
                for r in csv.DictReader(f):
                    rounds[key(r)][r["arm"]][int(r["round"])] = float(r["wall_us"])
            with (path / "cases.csv").open() as f:
                for case in csv.DictReader(f):
                    old = prior[(backend.upper(), kind, key(case))]
                    new = case["picked"]
                    if phase == "discovery" and new != old:
                        raise ValueError(f"production pick disagrees with frozen reconstruction at {key(case)}")
                    arms = rounds[key(case)]
                    ratios = [arms["AUTO"][i] / arms[old][i] for i in range(12)]
                    wins = sum(v < 1 for v in ratios)
                    ratio = median(ratios)
                    changed = old != new
                    decision = "unchanged" if not changed else "confirmed" if ratio <= .95 and wins >= 10 else "unconfirmed"
                    yield dict(phase=phase, backend=backend, kind=kind, **dict(zip(SHAPE, key(case))),
                               previous=old, selected=new, fastest_gpu=case["fastest_gpu"], regret=case["regret"],
                               gpu_gate=case["gate"], paired_wall_ratio=ratio, wins=wins, change=decision)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("phase", choices=["discovery", "recheck", "holdout"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(compare(args.runs, args.phase))
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
