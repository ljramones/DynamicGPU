"""Summarize Step 7 token traces and down-projection rounds from archived XML or filtered raw text."""
import argparse
import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET


def lines(path):
    if path.suffix == ".xml":
        for node in ET.parse(path).getroot().iter("system-out"):
            yield from (node.text or "").splitlines()
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as f:
            yield from f


def observations(paths):
    records = defaultdict(list)
    for path in paths:
        headers = {}
        for line in lines(path):
            fields = line.strip().split("|")
            if fields[0] == "raw-header":
                headers[fields[1]] = fields[2:]
            elif fields[0] in {"raw-token-trace", "raw-token-dispatch", "raw-product"}:
                kind = fields[0][4:]
                if kind not in headers or len(headers[kind]) != len(fields) - 1:
                    raise ValueError(f"{path}: missing or inconsistent {kind} header")
                row = dict(zip(headers[kind], fields[1:]))
                if kind != "product" or row["section"] == "down7:rotate":
                    records[kind].append(row)
    return records


def save(dest, rows):
    if rows:
        with dest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def middle(values):
    return round(statistics.median(values), 6)


def interval_union(ranges):
    ordered = sorted(ranges)
    end = ordered[0][0]
    union = 0
    for begin, finish in ordered:
        require(0 <= begin <= finish, "bad interval")
        union += max(0, finish - max(end, begin))
        end = max(end, finish)
    return union, end - ordered[0][0]


def traces(records, out, rounds):
    summaries, stage_rows, gap_rows = [], [], []
    intervals = defaultdict(list)
    for obs in records["token-dispatch"]:
        intervals[obs["run"], obs["backend"], obs["window"], int(obs["round"])].append(obs)
    windows = defaultdict(dict)
    for obs in records["token-trace"]:
        group = obs["run"], obs["backend"], obs["window"]
        key = int(obs["round"]), obs["arm"]
        require(key not in windows[group], f"duplicate trace {group} {key}")
        windows[group][key] = obs
    for (run, backend, window), cases in sorted(windows.items()):
        require(set(cases) == {(i, arm) for i in range(rounds) for arm in ("plain", "profile")}, f"incomplete {window}")
        stages = defaultdict(list)
        for i in range(rounds):
            plain, profile = cases[i, "plain"], cases[i, "profile"]
            require(int(plain["order"]) != int(profile["order"]), f"bad pair {i}")
            for arm in (plain, profile):
                require(arm["context"] == "4096" and arm["upload_bytes"] == "8192", "wrong token scope")
                require(float(arm["gpu_ns"]) > 0 and float(arm["wall_ns"]) > 0, "bad duration")
            dispatches = intervals.pop((run, backend, window, i))
            count = int(profile["dispatches"])
            require(count > 0 and sorted(int(d["dispatch"]) for d in dispatches) == list(range(count)), "missing dispatches")
            require(sum(int(d["ns"]) for d in dispatches) == int(profile["sum_ns"]), "dispatch duration mismatch")
            if backend == "METAL":
                ranges = [(int(d["begin_ns"]), int(d["end_ns"])) for d in dispatches]
                u, h = interval_union(ranges)
                require((u, h) == (int(profile["union_ns"]), int(profile["hull_ns"])), "interval coverage mismatch")
                # Describe where the profiled token's uncovered intervals occur. The
                # right index is native dispatch order, zero based. Merged intervals
                # ensure a sample overlapping several earlier samples creates no gap.
                order = sorted((int(d["begin_ns"]), int(d["end_ns"]), int(d["dispatch"])) for d in dispatches)
                latest = order[0][1]
                gaps = []
                for begin, end, index in order[1:]:
                    gaps.append((index, max(0, begin - latest)))
                    latest = max(end, latest)
                large = [(idx, ns) for idx, ns in gaps if ns > 100_000]
                require(sum(ns for _, ns in gaps) == h - u, "inconsistent internal gaps")
                gap_rows.append({"run": run, "backend": backend, "window": window, "round": i,
                                 "dispatches": count, "gap_us_p50": middle(ns / 1e3 for _, ns in gaps),
                                 "gaps_over_100us": len(large),
                                 "fraction_internal_gap_time_over_100us": round(sum(ns for _, ns in large) / (h - u), 6) if h > u else "",
                                 "right_indices_over_100us": " ".join(str(idx) for idx, _ in large)})
            else:
                require(not profile["union_ns"] and not profile["hull_ns"], "inferred non-Metal interval")
            sums = defaultdict(int)
            for d in dispatches:
                sums[d["label"]] += int(d["ns"])
            for label, ns in sums.items():
                stages[label].append(ns / 1e6)
        plain_rows = [cases[i, "plain"] for i in range(rounds)]
        prof_rows = [cases[i, "profile"] for i in range(rounds)]
        outrow = {"run": run, "backend": backend, "window": window, "pairs": rounds}
        for arm, arows in (("plain", plain_rows), ("profile", prof_rows)):
            for field in ("gpu", "wall"):
                outrow[f"{arm}_{field}_ms_p50"] = middle(int(a[f"{field}_ns"]) / 1e6 for a in arows)
        outrow["plain_wall_minus_gpu_ms_p50"] = middle(
            (int(a["wall_ns"]) - int(a["gpu_ns"])) / 1e6 for a in plain_rows)
        for field in ("gpu", "wall"):
            outrow[f"profile_over_plain_{field}_paired_p50"] = middle(
                int(p[f"{field}_ns"]) / int(c[f"{field}_ns"]) for p, c in zip(prof_rows, plain_rows))
        outrow["profile_sum_ms_p50"] = middle(int(p["sum_ns"]) / 1e6 for p in prof_rows)
        outrow["profile_union_ms_p50"] = middle(int(p["union_ns"]) / 1e6 for p in prof_rows) if backend == "METAL" else ""
        outrow["profile_gpu_minus_union_ms_p50"] = middle(
            (int(p["gpu_ns"]) - int(p["union_ns"])) / 1e6 for p in prof_rows) if backend == "METAL" else ""
        if backend == "METAL":
            outrow["profile_inside_gaps_ms_p50"] = middle(
                (int(p["hull_ns"]) - int(p["union_ns"])) / 1e6 for p in prof_rows)
            outrow["profile_outside_hull_ms_p50"] = middle(
                (int(p["gpu_ns"]) - int(p["hull_ns"])) / 1e6 for p in prof_rows)
        summaries.append(outrow)
        for label, durations in sorted(stages.items()):
            require(len(durations) == rounds, f"missing stage {label}")
            stage_rows.append({"run": run, "backend": backend, "window": window, "label": label,
                               "sum_label_ms_p50": middle(durations)})
    require(not intervals, "unjoined dispatch rows")
    save(out / "token-windows.csv", summaries)
    save(out / "token-stages.csv", stage_rows)
    save(out / "token-gap-pattern.csv", gap_rows)
    return summaries


def projections(records, out, rounds):
    cases = defaultdict(dict)
    for r in records["product"]:
        group = r["run"], r["backend"], int(r["n"]), int(r["k"])
        key = int(r["round"]), r["arm"]
        require(key not in cases[group], f"duplicate {group} {key}")
        require(r["epilogue"] == "RESIDUAL" and r["output"] == "FP16" and int(r["m"]) == 1, "wrong down-probe scope")
        cases[group][key] = r
    results = []
    for (run, backend, n, k), data in sorted(cases.items()):
        arms = {a for _, a in data}
        require({"FP16 dense", "Q4K group"}.issubset(arms) and set(data) == {
            (i, a) for i in range(rounds) for a in arms}, "incomplete down rounds")
        for arm in sorted(arms):
            r = {"run": run, "backend": backend, "n": n, "k": k, "arm": arm, "pairs": rounds}
            for field in ("gpu_us", "wall_us"):
                a = [float(data[i, arm][field]) for i in range(rounds)]
                b = [float(data[i, "Q4K group"][field]) for i in range(rounds)]
                require(min(a + b) > 0, "bad product times")
                r[field + "_p50"] = middle(a)
                r[field + "_over_q4k_group_paired_p50"] = middle(x / y for x, y in zip(a, b))
                r[field + "_wins_vs_q4k_group"] = sum(x < y for x, y in zip(a, b))
            results.append(r)
    save(out / "down-projections.csv", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = observations(args.inputs)
    counts = {"windows": len(traces(records, args.out, args.rounds)),
              "projection_rows": len(projections(records, args.out, args.rounds))}
    require(sum(counts.values()) > 0, "no Step 7 data in inputs")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
