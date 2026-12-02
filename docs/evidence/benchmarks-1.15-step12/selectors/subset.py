"""Apply the frozen family rollback rules, then independently score the resulting public selections."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def family(r):
    if r["kind"] == "dense":
        return "dense-ordinary-five" if r["layout"] == "B" else "dense-transposed-batch-" + r["batch"]
    if r["batch"] == "4":
        return "q6k-batch-four-" + r["input"] + ("-" + r["backend"] if r["input"] == "BF16" else "")
    if r["batch"] == "2" and r["input"] == "BF16" and r["backend"] == "metal" and int(r["n"]) > 1856:
        return "q6k-batch-two-extra-native-BF16"
    return "q6k-batch-" + r["batch"]

def key(r):
    return tuple(r[k] for k in ["section", "m", "n", "k", "layout", "batch", "input", "output", "epilogue"])

def score(target):
    candidates = []
    cases = {}
    for phase in ["holdout", "recheck"]:
        candidates.extend(read(target / (phase + "-comparison.csv")))
        for backend in ["metal", "vulkan"]:
            for kind in ["dense", "q6k"]:
                for r in read(target / phase / (backend + "-" + kind) / "cases.csv"):
                    cases[(phase, backend, kind, key(r))] = r
    groups = defaultdict(list)
    for r in candidates:
        if r["change"] != "unchanged":
            groups[family(r)].append(r)
    decisions = {}
    for name, rows in sorted(groups.items()):
        confirmed = sum(r["change"] == "confirmed" for r in rows)
        decisions[name] = dict(family=name, changed=len(rows), confirmed=confirmed,
                               decision="retain" if confirmed == len(rows) else "rollback",
                               median_paired_wall_ratio=median(float(r["paired_wall_ratio"]) for r in rows))
    write(target / "family-decisions.csv", list(decisions.values()))
    output = []
    for r in candidates:
        old, exp = r["previous"], r["selected"]
        if exp == old:
            origin = "unchanged-public-auto"
            final = exp
        elif decisions[family(r)]["decision"] == "retain":
            origin = "retained-public-auto"
            final = exp
        else:
            origin = "revert-to-original-forced"
            final = old
        c = cases[(r["phase"], r["backend"], r["kind"], key(r))]
        gpu = json.loads(c["gpu_us_by_arm"])
        forced_best = float(c["best_gpu_us"])
        forced_regret = gpu[final] / forced_best
        estimate = forced_regret if origin == "revert-to-original-forced" else gpu["AUTO"] / forced_best
        output.append(dict(**r, route_family=family(r), final_choice=final, timing_source=origin,
                           final_forced_regret=forced_regret, final_composite_regret=estimate,
                           final_composite_gate="PASS" if estimate <= 1.15 else "MISS"))
    write(target / "final-projection.csv", output)
    measured = target / "product" / "holdout-comparison.csv"
    if measured.exists():
        predicted = {(r["backend"], r["kind"], key(r)): r for r in output if r["phase"] == "holdout"}
        joined = []
        for row in read(measured):
            k = (row["backend"], row["kind"], key(row))
            model = predicted.pop(k)
            if model["final_choice"] != row["selected"]:
                raise ValueError(f"product and predicted final selection differ on {k}")
            joined.append(dict(**row, first_confirmation_source=model["timing_source"],
                               modeled_regret=model["final_composite_regret"],
                               forced_regret=model["final_forced_regret"]))
        if predicted:
            raise ValueError("missing final product cases")
        write(target / "product-vs-projection.csv", joined)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    score(parser.parse_args().target)
