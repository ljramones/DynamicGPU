"""Score one Step 7 Metal or MoltenVK grid using its immutable inventory and paired XML records.

Usage: python3 grid.py SUITE.xml sealed|qboundary OUT_DIR [--backend METAL|VULKAN]
Outputs: raw.csv.gz, cases.csv, sentinels.csv and summary.json. Each invocation needs its own output directory.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import xml.etree.ElementTree as ET

KEY = "section m n k batch layout input output epilogue".split()
ROUNDS = 12


def require(value, detail):
    if not value:
        raise ValueError(detail)


def table(path, rows, compressed=False):
    opener = gzip.open if compressed else open
    with opener(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, p):
    xs = sorted(values)
    idx = (len(xs) - 1) * p
    left = math.floor(idx)
    return xs[left] + (idx - left) * (xs[math.ceil(idx)] - xs[left])


def records(lines, kind):
    headers = [s.split("|")[2:] for s in lines if s.startswith("raw-header|" + kind + "|")]
    require(len(headers) == 1, "expected one raw header for " + kind)
    return [dict(zip(headers[0], s.split("|")[1:], strict=True)) for s in lines if s.startswith("raw-" + kind + "|")]


def inventory(mode):
    path = Path(__file__).resolve().parent.parent / "grids"
    name = "dense.csv" if mode == "sealed" else "q6k.csv"
    hashes = {n: h for h, n in (line.split() for line in (path / "SHA256SUMS").read_text().splitlines())}
    require(hashlib.sha256((path / name).read_bytes()).hexdigest() == hashes[name], "grid freeze hash mismatch")
    with (path / name).open(newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [tuple(row[k] for k in KEY) for row in rows]
    require(len(keys) == len(set(keys)), "duplicate frozen case")
    return keys


def score(xml, mode, out, backend=None, frozen_keys=None):
    root = ET.parse(xml).getroot()
    require(root.tag == "testsuite" and int(root.get("tests", "0")) > 0, "missing target JUnit suite")
    require(all(int(root.get(k, "0")) == 0 for k in ("skipped", "errors", "failures")), "failed or skipped target test")
    lines = [s.strip() for node in root.iter("system-out") for s in (node.text or "").splitlines()]
    keys = inventory(mode) if frozen_keys is None else frozen_keys
    sections = {key[0] for key in keys}
    expected = set(keys)
    by_case = {key: {} for key in keys}
    picks = {}
    perf_checks = []
    for line in lines:
        f = line.split("|")
        if f[0] == "s7-selection":
            key = tuple(f[1:10])
            require(len(f) == 12 and key in expected and key not in picks and f[-2].startswith("old=")
                    and f[-1].startswith("candidate="), "unexpected selection row " + line)
            picks[key] = f[-2][4:], f[-1][10:]
        elif f[0] == "perf" and f[1] in sections:
            check = float(f[-1])
            require(math.isfinite(check) and 0 <= check <= 1, "failed output bound: " + line)
            perf_checks.append(check)
    require(set(picks) == expected, "selection inventory mismatch")
    require(lines.count(f"s7-grid-done|{mode}|{len(keys)}") == 1, "missing completion marker")
    raw = records(lines, "product")
    sensors = records(lines, "sentinel")
    devices = {(r["backend"], r["device"]) for r in raw}
    require(len(devices) == 1, "mixed GPU devices")
    observed_backend, device = devices.pop()
    if backend:
        require(backend == observed_backend, f"requested {backend}, measured {observed_backend}")
    require("M4 Max" in device and observed_backend in {"METAL", "VULKAN"}, "unexpected device")
    require(root.get("name", "").endswith("MetalPerfProbeTest" if observed_backend == "METAL" else "VulkanPerfProbeTest"),
            "wrong hardware JUnit class")
    require({r["label"] for r in sensors}.issuperset({"s7-start", "s7-end"}), "missing reference readings")
    require(len({r["run"] for r in raw}) == 1, "mixed run identifiers")
    for r in raw:
        key = tuple(r[k] for k in KEY)
        require(key in expected, "unknown observation: " + str(key))
        arms = by_case[key]
        rounds = arms.setdefault(r["arm"], {})
        idx = int(r["round"])
        require(0 <= idx < ROUNDS and idx not in rounds, "duplicate or out-of-range round")
        require(int(r["reps"]) > 0, "zero repetitions")
        for field in ["gpu_us", "wall_us"]:
            v = float(r[field])
            require(math.isfinite(v) and v > 0, f"invalid {field}")
        require(r["format"] == ("Q6K" if mode == "qboundary" else r["input"]), "wrong format")
        require(int(r["block"]) == (256 if mode == "qboundary" else 0), "wrong block size")
        require(r["algorithm"] == (picks[key][1] if r["arm"] == "AUTO" else r["arm"]), "reported vs measured pick mismatch")
        rounds[idx] = r
    cases = []
    for key in keys:
        meta = dict(zip(KEY, key))
        old, pick = picks[key]
        arms = by_case[key]
        legal = {"AUTO", "TILED", "SKINNY"}
        if mode == "sealed":
            legal.add("SMALL")
            if observed_backend == "METAL" and meta["input"] != "BF16":
                legal.add("SIMDGROUP_MATRIX")
        require(set(arms) == legal and old in arms and pick in arms, "arm inventory mismatch: " + str(key))
        require(all(set(rounds) == set(range(ROUNDS)) for rounds in arms.values()), "incomplete rounds")
        seeds = {r["seed"] for rounds in arms.values() for r in rounds.values()}
        reps = {r["reps"] for rounds in arms.values() for r in rounds.values()}
        require(len(seeds) == len(reps) == 1, "inconsistent seed or reps in case")
        for i in range(ROUNDS):
            require(sorted(int(rounds[i]["order"]) for rounds in arms.values()) == list(range(len(arms))), "bad within-round order")
        def times(arm, span):
            return [float(arms[arm][i][span + "_us"]) for i in range(ROUNDS)]
        def ratios(left, right, span):
            return [a / b for a, b in zip(times(left, span), times(right, span))]
        forced = sorted(legal - {"AUTO"})
        eligible = [arm for arm in forced if not (meta["input"] == "FP32" and arm == "SIMDGROUP_MATRIX")]
        gpu = {arm: median(times(arm, "gpu")) for arm in arms}
        wall = {arm: median(times(arm, "wall")) for arm in arms}
        best = min(eligible, key=gpu.get)
        best_wall = min(eligible, key=wall.get)
        decision = gpu["AUTO"] / gpu[best]
        old_regret = gpu[old] / gpu[best]
        row = dict(backend=observed_backend, device=device, **meta, seed=next(iter(seeds)), reps=next(iter(reps)),
                   picked=pick, old_pick=old, fastest_gpu=best, fastest_wall=best_wall, auto_gpu_us=gpu["AUTO"], best_gpu_us=gpu[best],
                   regret=decision, old_regret=old_regret, auto_over_same_forced=gpu["AUTO"] / gpu[pick],
                   wall_regret=wall["AUTO"] / wall[best_wall], auto_vs_old_wall=median(ratios("AUTO", old, "wall")),
                   old_gate="MISS" if old_regret > 1.15 else "PASS", gate="MISS" if decision > 1.15 else "PASS",
                   all_forced_best=min(forced, key=gpu.get), all_forced_regret=gpu["AUTO"] / min(gpu[a] for a in forced),
                   gpu_us_by_arm=json.dumps(gpu, sort_keys=True), wall_us_by_arm=json.dumps(wall, sort_keys=True))
        if mode == "qboundary":
            pair = ratios("SKINNY", "TILED", "wall")
            ratio = median(pair)
            wins = sum(x < 1 for x in pair)
            verdict = "SKINNY" if ratio <= .95 and wins >= 10 else "TILED" if ratio >= 1.05 and wins <= 2 else "INCONCLUSIVE"
            row.update(skinny_over_tiled_wall=ratio, skinny_wins=wins, skinny_over_tiled_p10=percentile(pair,.1),
                       skinny_over_tiled_p90=percentile(pair,.9), faster_by_paired_rule=verdict,
                       policy_outcome="INCONCLUSIVE" if verdict == "INCONCLUSIVE" else "AGREES" if verdict == pick else "MISSED")
        cases.append(row)
    require(len(perf_checks) == sum(len(arms) for arms in by_case.values()), "accuracy records missing")
    for r in raw:
        require(r["device"] == device, "mixed device")
    summary = dict(mode=mode, backend=observed_backend, device=device, run=raw[0]["run"], cases=len(cases), rounds=ROUNDS,
                   arm_observations=len(raw), largest_reported_bound_ratio=max(perf_checks), gate=1.15)
    for field in ["regret", "old_regret"]:
        values = [c[field] for c in cases]
        summary[field] = dict(over=sum(v > 1.15 for v in values), max=max(values), p95=percentile(values,.95))
    if mode == "qboundary":
        summary["public_policy"] = {key:sum(c["policy_outcome"] == key for c in cases) for key in ["AGREES","MISSED","INCONCLUSIVE"]}
    out.mkdir(parents=True, exist_ok=True)
    table(out / "cases.csv", cases)
    table(out / "raw.csv.gz", raw, True)
    table(out / "sentinels.csv", sensors)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("mode", choices=["sealed", "qboundary"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", choices=["METAL", "VULKAN"])
    args = parser.parse_args()
    score(args.xml, args.mode, args.out, args.backend)
