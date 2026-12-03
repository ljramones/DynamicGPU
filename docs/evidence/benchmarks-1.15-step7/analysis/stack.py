"""Validate and score Step 7 paired whole-stack prefill suites.

python3 stack.py --out stack.csv metal-exact33=/path/suite.xml vulkan-short=/path/suite.xml
Each argument names a fresh suite. Supply all five stages for the final CSV.
"""
import argparse
import csv
import itertools
import math
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

PUBLIC = "TILED"  # Mode 0's label; its actual public kernel depends on shape.
DIRECT = "routed"
SPLIT = "routed-skinny"
EVEN = "routed-skinny-even"
ROLES = {"q", "k", "v", "o", "up", "gate", "down"}
ROUNDS = 12
STAGES = {
    "metal-exact33": ("METAL", [33], [PUBLIC, SPLIT, EVEN]),
    "metal-direct33": ("METAL", [33], [DIRECT, SPLIT, EVEN]),
    "vulkan-exact33": ("VULKAN", [33], [PUBLIC, SPLIT, EVEN]),
    "vulkan-direct33": ("VULKAN", [33], [DIRECT, SPLIT, EVEN]),
    "vulkan-short": ("VULKAN", [15, 16], [PUBLIC, DIRECT]),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def one(lines, prefix):
    result = [line for line in lines if line.startswith(prefix)]
    require(len(result) == 1, f"expected one {prefix!r}, found {len(result)}")
    return result[0]


def valid_routes(lines, tokens, arm, baseline):
    prefix = f"block-selected|Q4K/{arm}|prefill|{tokens}|"
    fields = [item.split("=", 1) for item in one(lines, prefix)[len(prefix):].split()]
    actual = dict(fields)
    require(len(fields) == len(ROLES) and set(actual) == ROLES, f"incomplete route: {actual}")
    for role, selected in actual.items():
        if tokens < 17:
            expected = "SKINNY" if arm == PUBLIC or role in {"k", "v"} else "UNPACK16+"
        elif role in {"k", "v"} and arm in {SPLIT, EVEN}:
            expected = "SKINNY[2x16+1]" if arm == SPLIT else "SKINNY[3x11]"
        else:
            expected = "TILED" if baseline == PUBLIC else "UNPACK16+"
        matches = selected.startswith(expected) and len(selected) > len(expected) if expected == "UNPACK16+" else selected == expected
        require(matches, f"{arm}, M={tokens}, {role}: measured {selected}, expected {expected}")
    return actual


def score_stage(stage, filename, seed):
    backend, lengths, arms = STAGES[stage]
    root = ET.parse(filename).getroot()
    require(int(root.attrib["tests"]) >= 1 and all(int(root.get(k, "0")) == 0 for k in ("failures", "errors", "skipped")), "failed or skipped class")
    lines = [line.strip() for node in root.iter("system-out") for line in (node.text or "").splitlines()]
    require(one(lines, "block-device|") == f"block-device|Apple M4 Max|{backend}|layers=32|rounds={ROUNDS}", "wrong device or run setup")
    require(one(lines, "block-seed|") == f"block-seed|{seed}", "wrong input/weight seed")
    cols = one(lines, "raw-header|pass|").split("|")[2:]
    paired = defaultdict(dict)
    ids = set()
    for line in lines:
        if not line.startswith("raw-pass|"):
            continue
        parts = line.split("|")[1:]
        require(len(cols) == len(parts), "malformed raw-pass row")
        row = dict(zip(cols, parts))
        if row["phase"] != "prefill":
            continue
        t, rd = int(row["tokens"]), int(row["round"])
        arm = row["arm"]
        require(row["backend"] == backend and row["weights"] == "Q4K" and row["device"] == "Apple M4 Max", "wrong raw-pass dataset")
        require(t in lengths and int(row["context"]) == t and arm in arms and 0 <= rd < ROUNDS and int(row["layers"]) == 32, "unexpected timing")
        require(row["submissions"] == row["reps"] == "1" and int(row["upload_bytes"]) == 2 * 4096 * t, "unexpected per-pass workload")
        require(arm not in paired[t, rd], f"duplicate round for {t}/{rd}/{arm}")
        vals = [float(row[key]) for key in ("wall_us", "gpu_us")]
        require(all(math.isfinite(v) and v > 0 for v in vals), "invalid elapsed time")
        ids.add(row["run"])
        paired[t, rd][arm] = (int(row["order"]), *vals)
    require(len(ids) == 1, "missing or inconsistent run ID")
    result = []
    for t in lengths:
        order_counts = Counter()
        for rd in range(ROUNDS):
            obs = paired[t, rd]
            require(set(obs) == set(arms), f"incomplete M={t} round {rd}")
            require(sorted(row[0] for row in obs.values()) == list(range(len(arms))), "arm order collision")
            order_counts[tuple(sorted(arms, key=lambda arm: obs[arm][0]))] += 1
        orders = list(itertools.permutations(arms))
        require(all(order_counts[o] == ROUNDS // len(orders) for o in orders), "unbalanced arm order")
        errors = {}
        routes = {}
        for arm in arms:
            routes[arm] = valid_routes(lines, t, arm, arms[0])
            require(f"block-finite|{arm}|prefill|{t}|checked={t * 4096}" in lines, f"missing finite full-stack output for {arm}")
            summary = one(lines, f"block|{backend}|Q4K/{arm}|prefill|{t}|{t}|32|{ROUNDS}|")
            errors[arm] = float(summary.split("|")[-1])
            require(0 <= errors[arm] <= 1, f"layer zero exceeded bound for {arm}")
        if t == 33:
            require(f"block-parity|Q4K|prefill|{t}|split-vs-even|full_stack_bitwise=true" in lines, "missing final stack parity")
            for arm in (SPLIT, EVEN):
                require(all(routes[arm][role] == routes[arms[0]][role] for role in ROLES - {"k", "v"}), "other five projection paths differ")
        for den, num in itertools.combinations(arms, 2):
            pairs = [(paired[t, rd][num], paired[t, rd][den]) for rd in range(ROUNDS)]
            wall = [a[1] / b[1] for a, b in pairs]
            gpu = [a[2] / b[2] for a, b in pairs]
            ratio = statistics.median(wall)
            wins = sum(a[1] < b[1] for a, b in pairs)
            verdict = "faster" if ratio <= 0.95 and wins >= 10 else "slower" if ratio >= 1.05 and wins <= 2 else "inconclusive"
            deciles = statistics.quantiles(wall, n=10, method="inclusive")
            result.append(dict(stage=stage, run=next(iter(ids)), backend=backend, seed=seed, m=t, arm=num, comparator=den,
                               rounds=ROUNDS, wins=wins, wall_ratio=ratio, p10=deciles[0], p90=deciles[-1], gpu_ratio=statistics.median(gpu),
                               arm_wall_ms=statistics.median(a[1] for a, b in pairs) / 1000,
                               comparator_wall_ms=statistics.median(b[1] for a, b in pairs) / 1000,
                               max_layer0_error_over_bound=max(errors[num], errors[den]), verdict=verdict,
                               arm_routes=" ".join(f"{role}={path}" for role, path in routes[num].items()),
                               comparator_routes=" ".join(f"{role}={path}" for role, path in routes[den].items())))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=7331)
    parser.add_argument("suite", nargs="+", help="stage=/path/to/suite.xml")
    args = parser.parse_args()
    rows = []
    seen = set()
    for spec in args.suite:
        stage, filename = spec.split("=", 1)
        require(stage in STAGES and stage not in seen, f"unknown or duplicate stage {stage}")
        seen.add(stage)
        rows.extend(score_stage(stage, filename, args.seed))
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['stage']} M={row['m']} {row['arm']} / {row['comparator']} {row['wall_ratio']:.4f} ({row['wins']}/12) {row['verdict']}")


if __name__ == "__main__":
    main()
