"""Score fixed-4K Metal decode. Run directly with --help for the input and output paths."""
import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
ARMS = ("fresh-control", "fresh-trace", "mapped-fresh", "mapped-replay")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
PERCENTILES = (10, 50, 90, 99)


def require(test, message):
    if not test:
        raise ValueError(message)


def lines(path):
    if path.suffix == ".xml":
        root = ET.parse(path).getroot()
        for suite in root.iter("testsuite"):
            require(all(int(suite.get(k, "0")) == 0 for k in ("failures", "errors")), f"failed suite {path}")
        for node in root.iter("system-out"):
            yield from (node.text or "").splitlines()
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            yield from handle


def raw(path, wanted):
    headers = {}
    for line in lines(path):
        parts = line.strip().split("|")
        if parts[0] == "raw-header" and parts[1] in wanted:
            kind = parts[1]
            names = parts[2:]
            require(len(names) == len(set(names)) and (kind not in headers or headers[kind] == names),
                    f"conflicting {kind} header in {path}")
            headers[kind] = names
        elif parts[0].startswith("raw-") and parts[0][4:] in wanted:
            kind = parts[0][4:]
            require(kind in headers and len(headers[kind]) == len(parts) - 1,
                    f"missing header or truncated {kind} row in {path}")
            yield kind, dict(zip(headers[kind], parts[1:]))


def save(out, name, rows):
    require(rows, f"no rows for {name}")
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()})


def distribution(values):
    values = sorted(values)
    require(values and all(map(math.isfinite, values)), "missing or non-finite durations")
    result = {"mean": fmean(values)}
    for q in PERCENTILES:
        index = (len(values) - 1) * q / 100
        lo, hi = math.floor(index), math.ceil(index)
        result[f"p{q}"] = values[lo] + (index - lo) * (values[hi] - values[lo])
    return result


def archived_rows():
    observations = []
    for step, minutes, file in [
        (6, 60, "step6-metal-soak.attempt-1.lines.gz"),
        (7, 10, "metal-token.1.txt.gz"),
    ]:
        path = HERE.parent / f"benchmarks-1.15-step{step}" / "raw" / file
        cycles = defaultdict(dict)
        for _, r in raw(path, {"soak"}):
            require(r["backend"] == "METAL", f"unexpected backend in {path}")
            cycle = cycles[int(r["cycle"])]
            key = (r["kind"], int(r["index"]))
            require(key not in cycle, f"duplicate cycle/index in {path}")
            cycle[key] = r
        require(cycles and set(cycles) == set(range(len(cycles))), f"incomplete cycles in {path}")
        expected = {("prefill512", 0)} | {("decode4096", i) for i in range(32)}
        measurements = defaultdict(list)
        for cycle in cycles.values():
            require(set(cycle) == expected, f"incomplete cycle in {path}")
            minute = int(cycle["prefill512", 0]["minute"])
            require(all(int(r["minute"]) == minute for r in cycle.values()), "inconsistent minute")
            for i in range(32):
                row = cycle["decode4096", i]
                gpu, encode, wall = (float(row[k + "_us"]) / 1000 for k in ("gpu", "encode", "wall"))
                require(min(gpu, encode, wall) > 0, "invalid historical duration")
                measurements[minute].append((gpu, encode, wall))
        require(set(measurements) == set(range(1, minutes + 1)), f"incomplete minute bins in {path}")
        for end in sorted({10, minutes}):
            values = [sample for m in range(1, end + 1) for sample in measurements[m]]
            out = {"step": step, "minutes": end, "tokens": len(values),
                   "decode_tok_s": len(values) * 1000 / sum(w for g, e, w in values)}
            for name, items in [
                ("wall", (w for g, e, w in values)), ("gpu", (g for g, e, w in values)),
                ("wall_minus_gpu", (w-g for g, e, w in values)), ("encode", (e for g, e, w in values)),
                ("wall_minus_gpu_minus_encode", (w-g-e for g, e, w in values)),
            ]:
                for stat, v in distribution(items).items():
                    out[f"{name}_{stat}_ms"] = v
            observations.append(out)
    return observations


def write_history(out):
    rows = archived_rows()
    save(out, "host-historical-soak", rows)
    first, last = (next(r for r in rows if r["step"] == step and r["minutes"] == 10) for step in (6, 7))
    gpu = last["gpu_mean_ms"] - first["gpu_mean_ms"]
    wall = last["wall_mean_ms"] - first["wall_mean_ms"]
    print(f"Step 7 minus Step 6, first ten minutes: GPU {gpu:+.6f} ms, wall {wall:+.6f} ms, GPU/wall {gpu/wall:.2%}")


def get_metrics(row):
    """Both clocks measure durations. GPU activity can overlap submit() and wait."""
    start, done, end, gpu = (int(row[k]) for k in ("start_ns", "wait_done_ns", "checked_ns", "gpu_ns"))
    require(start < done <= end and gpu > 0, f"bad wall or GPU interval {row}")
    metrics = {"wall": end - start, "gpu": gpu, "wall_minus_gpu": end - start - gpu}
    arm = row["arm"]
    if arm.startswith("fresh-"):
        require(done == end, f"unexpected separate ordinary error-check span {row}")
    if arm != "fresh-control":
        entry, returned = (int(row[k]) for k in ("submit_enter_ns", "submit_return_ns"))
        require(start <= entry <= returned <= done, f"nonmonotonic submit/wait {row}")
        if arm != "mapped-replay":
            created = int(row["created_ns"])
            require(start <= created <= entry, f"nonmonotonic encoder timing {row}")
            metrics["create"] = created - start
            metrics["record"] = entry - created
        else:
            require(row["created_ns"] == "" and entry == start, f"bad replay timestamps {row}")
        metrics["submit"] = returned - entry
        metrics["wait"] = done - returned
        if arm.startswith("mapped-"):
            metrics["check"] = end - done
        metrics["wall_minus_gpu_minus_encode"] = metrics["wall_minus_gpu"] - (entry - start)
        # Signed: some GPU activity may occur before submit() has returned.
        metrics["wait_minus_full_gpu"] = metrics["wait"] - gpu
        require(sum(metrics.get(k, 0) for k in ("create", "record", "submit", "wait", "check")) == end - start,
                f"wall intervals do not partition elapsed wall {row}")
    else:
        require(all(row[k] == "" for k in ("created_ns", "submit_enter_ns", "submit_return_ns")),
                f"control collected internal clocks {row}")
    return {k: v / 1e6 for k, v in metrics.items()}


def unique_by(rows, key, label):
    result = {}
    for r in rows:
        idx = key(r)
        require(idx not in result, f"duplicate {label} {idx}")
        result[idx] = r
    return result


def score_run(records, min_seconds):
    setup, = records["s8-host-setup"]
    total, = records["s8-host-total"]
    run, backend = setup["run"], setup["backend"]
    tag = {"run": run, "backend": backend}
    require(backend == "METAL" and run, "host benchmark is fixed-4K Metal decode")
    require(all((r["run"], r["backend"]) == (run, backend) for rows in records.values() for r in rows),
            "mixed run/backend")
    record_ns = int(setup["record_ns"])
    require(record_ns > 0, "empty replay setup")
    scope = {"context": "4096", "layers": "32", "upload_bytes": "8192", "dispatches": "448"}
    checks = unique_by(records["s8-host-check"], lambda r: (r["phase"], r["arm"]), "correctness")
    require(set(checks) == {(phase, arm) for phase in ("before", "after") for arm in ARMS},
            "incomplete correctness checks")
    hashes = {r["hash"] for r in checks.values()}
    require(len(hashes) == 1 and all(len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in hashes)
            and all(int(r["outputs"]) == 4096 for r in checks.values()),
            "output equivalence failed")
    faults = unique_by(records["s8-host-fault"], lambda r: r["arm"], "deliberate-error detection")
    require(set(faults) == {"mapped-fresh", "mapped-replay"}, "missing deliberate-error probes")
    require(all(int(r["reports"]) == int(r["faults"]) == 64 for r in faults.values()),
            "failed to verify all 64 mapped status reports or detect the invalid position")
    cycles, tokens, elapsed_ns = (int(total[k]) for k in ("cycles", "tokens", "elapsed_ns"))
    require(cycles > 0 and tokens == 32 * cycles and elapsed_ns >= max(1, min_seconds * 1e9),
            "incomplete cycle count or sustained run duration")
    prefills = unique_by(records["s8-host-prefill"], lambda r: int(r["cycle"]), "prefill")
    samples = unique_by(records["s8-host"], lambda r: (int(r["cycle"]), int(r["index"])), "decode")
    require(set(prefills) == set(range(cycles)) and len(samples) == tokens, "incomplete prefill/decode")
    require(all(all(r[k] == v for k, v in scope.items()) for r in [setup, *samples.values()]),
            f"work scope changed, expected {scope}")
    per_arm, per_minute, pairs = defaultdict(list), defaultdict(list), []
    quartets_by_minute = defaultdict(list)
    first_start = int(prefills[0]["start_ns"])
    previous_end = first_start
    for c in range(cycles):
        pre = prefills[c]
        begin, end, gpu = (int(pre[k]) for k in ("start_ns", "end_ns", "gpu_ns"))
        require(previous_end <= begin < end and gpu > 0, f"prefill overlap or invalid duration in {c}")
        previous_end = end
        for quartet in range(8):
            paired = {}
            quartet_minutes = set()
            for order, arm_id in enumerate(ORDERS[quartet % 4]):
                index = quartet * 4 + order
                row = samples.get((c, index))
                arm = ARMS[arm_id]
                require(row and (int(row["quartet"]), int(row["order"]), row["arm"]) == (quartet, order, arm),
                        f"missing or incorrect counterbalanced arm at {c=} {index=}")
                require(int(row["start_ns"]) >= previous_end, f"overlapping token at {c=} {index=}")
                previous_end = int(row["checked_ns"])
                metrics = get_metrics(row)
                paired[arm] = metrics
                per_arm[arm].append(metrics)
                minute = int(row["minute"])
                quartet_minutes.add(minute)
                per_minute[minute, arm].append(metrics)
            pairs.append(paired)
            if len(quartet_minutes) == 1:
                quartets_by_minute[quartet_minutes.pop()].append(paired)
    require(previous_end - first_start <= elapsed_ns, "measured wall intervals exceed run wall span")
    summary = []
    for arm, samples_for_arm in per_arm.items():
        for metric in samples_for_arm[0]:
            stats = distribution(r[metric] for r in samples_for_arm)
            summary.append({**tag, "arm": arm, "tokens": len(samples_for_arm), "metric": metric,
                            **{k + "_ms": v for k, v in stats.items()},
                            "decode_tok_s": 1000 / stats["mean"] if metric == "wall" else ""})
    minutes = []
    for (minute, arm), rows in sorted(per_minute.items()):
        obs = {**tag, "minute": minute, "arm": arm, "tokens": len(rows)}
        for field in ("wall", "gpu", "wall_minus_gpu", "submit"):
            stats = distribution(r[field] for r in rows) if field in rows[0] else {}
            for q in ("p50", "p99"):
                obs[f"{field}_{q}_ms"] = stats.get(q, "")
        minutes.append(obs)
    contrasts = [
        ("ordinary-probe-cost", "fresh-trace", "fresh-control"),
        ("mapped-replay-saving", "mapped-fresh", "mapped-replay"),
        ("mapped-check-change", "mapped-fresh", "fresh-trace"),
        ("ordinary-to-mapped-replay-saving", "fresh-trace", "mapped-replay"),
    ]
    paired, sensitivity, minute_pairs = [], [], []
    for name, left, right in contrasts:
        for field in ("wall", "gpu", "wall_minus_gpu", "submit", "wait", "check"):
            if field not in per_arm[left][0] or field not in per_arm[right][0]:
                continue
            diffs = [p[left][field] - p[right][field] for p in pairs]
            stats = distribution(diffs)
            left_dist = distribution(p[left][field] for p in pairs)
            right_dist = distribution(p[right][field] for p in pairs)
            paired.append({**tag, "comparison": name, "left": left, "right": right, "metric": field,
                           "pairs": len(pairs), "left_slower": sum(d > 0 for d in diffs),
                           **{f"paired_left_minus_right_{k}_ms": v for k, v in stats.items()},
                           "p99_left_minus_p99_right_ms": left_dist["p99"] - right_dist["p99"]})
        # Ignore the occasional quartet crossing the minute boundary for these time slices only.
        for minute, observations in sorted(quartets_by_minute.items()):
            row = {**tag, "comparison": name, "minute": minute,
                   "full_clock_minute": minute * 60_000_000_000 <= elapsed_ns, "pairs": len(observations)}
            for metric in ("wall", "gpu"):
                stats = distribution(p[left][metric] - p[right][metric] for p in observations)
                row.update({f"paired_{metric}_{q}_ms": stats[q] for q in ("mean", "p50", "p99")})
            minute_pairs.append(row)
        # Each half of the cycle contains one complete four-arm order design. The first
        # token always follows prefill; this tests whether its cost changes the paired result.
        for half in (0, 1):
            block = [p for i, p in enumerate(pairs) if (i % 8) // 4 == half]
            wall = distribution(p[left]["wall"] - p[right]["wall"] for p in block)
            sensitivity.append({**tag, "comparison": name, "quartets_in_cycle": "0-3" if half == 0 else "4-7",
                                "pairs": len(block), "paired_wall_p50_ms": wall["p50"],
                                "paired_wall_p99_ms": wall["p99"], "paired_wall_mean_ms": wall["mean"]})
    desc = {**tag, **scope, "cycles": cycles, "tokens": tokens, "quartets": len(pairs),
            "elapsed_s": elapsed_ns / 1e9, "replay_record_once_ms": record_ns / 1e6,
            "equivalence_checks": len(checks), "outputs_per_check": 4096, "output_hash": next(iter(hashes)),
            "deliberate_faults_mapped_fresh": int(faults["mapped-fresh"]["faults"]),
            "deliberate_faults_mapped_replay": int(faults["mapped-replay"]["faults"])}
    return summary, minutes, paired, minute_pairs, sensitivity, desc


def score_host(paths, out, min_seconds):
    kinds = {"s8-host", "s8-host-setup", "s8-host-total", "s8-host-prefill", "s8-host-check", "s8-host-fault"}
    runs = defaultdict(lambda: defaultdict(list))
    for path in paths:
        seen = False
        for kind, row in raw(path, kinds):
            runs[row["run"], row["backend"]][kind].append(row)
            seen = True
        require(seen, f"no Step 8 host measurements in {path}")
    summary, minutes, paired, minute_pairs, sensitivity, setup = [], [], [], [], [], []
    for key, records in sorted(runs.items()):
        require(set(records) == kinds, f"missing host records in {key}")
        arm_rows, minute_rows, paired_rows, minute_pair_rows, order_rows, desc = score_run(records, min_seconds)
        summary.extend(arm_rows)
        minutes.extend(minute_rows)
        paired.extend(paired_rows)
        minute_pairs.extend(minute_pair_rows)
        sensitivity.extend(order_rows)
        setup.append(desc)
    for name, rows in [("host-arms", summary), ("host-minutes", minutes),
                       ("host-paired", paired), ("host-minute-paired", minute_pairs),
                       ("host-order-sensitivity", sensitivity), ("host-setup", setup)]:
        save(out, name, rows)
    for row in setup:
        print(f"{row['run']}: validated {row['tokens']} tokens, {row['quartets']} matched quartets, "
              f"{row['elapsed_s']:.2f}s, {row['equivalence_checks']} equivalence checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results", help="CSV destination (default: Step 8 results/)")
    parser.add_argument("--min-seconds", type=float, default=0, help="minimum expected sustained duration per Step 8 run")
    parser.add_argument("--history", action="store_true", help="independently score the Step 6/7 archives")
    parser.add_argument("inputs", nargs="*", type=Path, help="Step 8 filtered raw log (.txt/.gz) or passing Surefire XML")
    args = parser.parse_args()
    if not (args.history or args.inputs):
        parser.error("provide --history or Step 8 input")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.history:
        write_history(args.out)
    if args.inputs:
        score_host(args.inputs, args.out, args.min_seconds)


if __name__ == "__main__":
    main()
