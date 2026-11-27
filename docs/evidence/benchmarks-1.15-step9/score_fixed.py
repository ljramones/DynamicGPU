"""Validate the fixed-position host comparison and rescore raw Step 9 rows (archive or passing Surefire XML)."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
from statistics import fmean, median
from xml.etree import ElementTree as ET

ARMS = ("checked-fresh", "checked-reuse", "mapped-fresh", "mapped-replay")
BASE = (0, 1, 7, 2, 6, 3, 5, 4)
TIMERS = """batch_create_ns command_walk_ns upload_encode_ns upload_staging_ns dispatch_encode_ns
other_transfer_encode_ns commit_ns poll_ns backend_poll_ns readback_copy_ns error_parse_ns job_close_ns
stage_release_ns resource_cleanup_ns rope_alloc_ns rope_final_release_ns native_wait_ns""".split()
COUNTERS = """commands uploads dispatches copies fills downloads staging_allocations staging_bytes
completed_readbacks parsed_reports rope_allocations rope_final_releases retired_resources polls
native_wait_calls bridge_calls submit_bridge_calls binding_calls""".split()
OUTER = ("start_ns", "created_ns", "recorded_ns", "submitted_ns", "waited_ns", "checked_ns", "closed_ns", "gpu_ns")
KIND = "s9-fixed"
HERE = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def lines(path):
    if path.suffix == ".xml":
        suite = ET.parse(path).getroot()
        require(int(suite.get("tests", 0)) > 0 and all(int(suite.get(k, 0)) == 0 for k in ("errors", "failures", "skipped")),
                "missing or failing hardware suite")
        for node in suite.iter("system-out"):
            yield from (node.text or "").splitlines()
    else:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
            yield from stream


def records(path):
    headers = {}
    rows = defaultdict(list)
    for line in lines(path):
        cells = line.strip().split("|")
        if cells[0] == "raw-header" and cells[1].startswith(KIND):
            name = cells[1]
            require(name not in headers and len(cells[2:]) == len(set(cells[2:])), f"duplicate header {name}")
            headers[name] = cells[2:]
        elif cells[0].startswith("raw-" + KIND):
            name = cells[0][4:]
            require(name in headers, f"missing header {name}")
            rows[name].append(dict(zip(headers[name], cells[1:], strict=True)))
    expected = {KIND + suffix for suffix in ("", "-setup", "-check", "-fault", "-prefill", "-total")}
    require(set(headers) == set(rows) == expected, "incomplete record types")
    require(set(headers[KIND]) == set(("run", "backend", "cycle", "group", "order", "arm", "inner", *OUTER, *TIMERS, *COUNTERS)),
            "token schema mismatch")
    tag = {(r["backend"],r["run"]) for group in rows.values() for r in group}
    require(len(tag) == 1 and next(iter(tag))[0] == "METAL", "mixed runs or backends")
    return rows


def stats(values):
    a = sorted(values)
    def at(q):
        index = (len(a)-1)*q
        lo = int(index)
        return a[lo] + (a[min(lo+1,len(a)-1)] - a[lo])*(index-lo)
    return {"mean": fmean(a), "p50": median(a), "p99": at(.99)}


def millis(raw):
    return {key: n/1e6 for key,n in raw.items()}


def spans(row):
    arm, active = row["arm"], int(row["inner"])
    cpu = {k: int(row[k]) if row[k] else None for k in OUTER}
    v = {k:int(row[k]) for k in [*TIMERS, *COUNTERS]}
    require(all(n >= 0 for n in v.values()), "negative counters/timings")
    start, created, recorded, submitted, waited, checked, closed, gpu = (cpu[k] for k in OUTER)
    require(closed > start and gpu > 0, "invalid outer or GPU duration")
    wall = closed - start
    main = dict(wall=wall, gpu=gpu, wall_minus_gpu=wall-gpu)
    if not active:
        require(all(cpu[k] is None for k in OUTER[1:-2]) and all(t == 0 for t in v.values()),
                "disabled token contains active clocks/counters")
        return millis(main), {}, {}
    replay = arm == "mapped-replay"
    require((created is None) == replay and (not replay or recorded == start), "unexpected encoder creation")
    created = start if replay else created
    require(start <= created <= recorded <= submitted <= waited <= checked <= closed, "unordered caller clocks")
    public = arm.startswith("checked-")
    temporary = arm in ("checked-fresh","mapped-fresh")
    counts = {name:v[name] for name in COUNTERS}
    expected = dict(commands=577, uploads=1, dispatches=448, copies=0 if public else 64, fills=64,
                    downloads=64 if public else 0, staging_allocations=129 if public else 65,
                    staging_bytes=10240 if public else 9216, completed_readbacks=64 if public else 0,
                    parsed_reports=64 if public else 0, rope_allocations=64 if temporary else 0,
                    rope_final_releases=64 if temporary else 0)
    require(all(counts[k] == val for k,val in expected.items()), f"unexpected {arm} work: {counts}")
    require(counts["bridge_calls"] >= counts["submit_bridge_calls"] >= counts["binding_calls"] > 448 and counts["polls"] > 0
            and counts["retired_resources"] > 0, "missing attributed work")
    main.update(create=created-start, record=recorded-created, submit=submitted-recorded,
                wait=waited-submitted, check=checked-waited, query_and_close=closed-checked)
    # Exclusive wall-time partition. The whole GPU timestamp is separate; native_wait includes GPU execution.
    part = dict(create=main["create"], rope_allocation=v["rope_alloc_ns"],
                record_other=main["record"]-v["rope_alloc_ns"],
                batch_create=v["batch_create_ns"], upload_staging=v["upload_staging_ns"],
                upload_other=v["upload_encode_ns"]-v["upload_staging_ns"],
                dispatch_encoding=v["dispatch_encode_ns"], other_transfers=v["other_transfer_encode_ns"],
                command_walk_other=v["command_walk_ns"]-v["dispatch_encode_ns"]-v["other_transfer_encode_ns"]-v["upload_encode_ns"],
                native_commit=v["commit_ns"],
                submit_other=main["submit"]-v["batch_create_ns"]-v["command_walk_ns"]-v["commit_ns"],
                native_wait=v["native_wait_ns"], readback_copy=v["readback_copy_ns"],
                backend_poll_other=v["backend_poll_ns"]-v["readback_copy_ns"], parse_reports=v["error_parse_ns"],
                stage_release=v["stage_release_ns"], job_close_other=v["job_close_ns"]-v["stage_release_ns"],
                rope_final_release=v["rope_final_release_ns"], resources_other=v["resource_cleanup_ns"]-v["rope_final_release_ns"],
                poll_other=v["poll_ns"]-v["backend_poll_ns"]-v["error_parse_ns"]-v["job_close_ns"]-v["resource_cleanup_ns"],
                wait_other=main["wait"]-v["native_wait_ns"]-v["poll_ns"],
                mapped_check=main["check"], query_and_close=main["query_and_close"])
    require(sum(part.values()) == wall, "exclusive partition differs from outer wall")
    require(min(part.values()) >= 0, f"unexpected nesting/overlap: {part}")
    # Preserve inclusive diagnostics with explicit names in the arm table.
    main.update({k.removesuffix("_ns") + "_inclusive":v[k] for k in TIMERS})
    return millis(main), millis(part), counts


def score(rows, out):
    require(len(rows[KIND+"-setup"]) == len(rows[KIND+"-total"]) == 1, "missing/duplicate setup or total")
    setup, end = rows[KIND+"-setup"][0], rows[KIND+"-total"][0]
    require(tuple(int(setup[k]) for k in ("dispatches","context","layers","upload_bytes","reports")) ==
            (448,4096,32,8192,64) and int(setup["record_ns"]) > 0, "scope mismatch")
    cycles, tokens = int(end["cycles"]), int(end["tokens"])
    require(int(end["elapsed_ns"]) >= 600_000_000_000 and cycles >= 2 and cycles % 2 == 0
            and tokens == 32*cycles == len(rows[KIND]), "incomplete duration or cycle count")
    controls = rows[KIND+"-check"]
    require(len(controls) == 8 and len({r["hash"] for r in controls}) == 1 and
            all(int(r["values"]) == 4096 and len(bytes.fromhex(r["hash"])) == 32 for r in controls)
            and {(r["phase"],r["arm"]) for r in controls} == {(s,a) for s in ("before","after") for a in ARMS},
            "missing or inconsistent output equality")
    faults = rows[KIND+"-fault"]
    require(len(faults) == 4 and {r["arm"] for r in faults} == set(ARMS) and
            all(r["cleared"] == "true" and r["delivery"] == ("submission" if r["arm"].startswith("checked-") else "mapped-64")
                for r in faults), "missing fault-and-recovery check")
    prefills = rows[KIND+"-prefill"]
    require(len(prefills)==cycles and all(int(p["cycle"])==i and int(p["closed_ns"])>int(p["start_ns"])
            and int(p["gpu_ns"])>0 for i,p in enumerate(prefills)), "bad prefill sequence")
    arms, partitions, counts = defaultdict(list), defaultdict(list), defaultdict(list)
    pairs, orders = defaultdict(dict), defaultdict(dict)
    last = 0
    for j,r in enumerate(rows[KIND]):
        cycle, within = divmod(j,32)
        group,order = divmod(within,8)
        token = (cycle*4 + group + BASE[order]) % 8
        arm,inner = ARMS[token//2],token%2
        require((int(r["cycle"]),int(r["group"]),int(r["order"]),r["arm"],int(r["inner"]))==(cycle,group,order,arm,inner),
                "missing or misordered counterbalanced observation")
        if within == 0:
            require(last <= int(prefills[cycle]["start_ns"]), "overlapping prefills")
            last = int(prefills[cycle]["closed_ns"])
        require(last <= int(r["start_ns"]), "overlapping submissions")
        last = int(r["closed_ns"])
        m,p,c = spans(r)
        key = (arm,inner)
        arms[key].append(m)
        if p:
            partitions[key].append(p)
            counts[key].append(c)
        pairs[cycle,group][key]=m | {"exclusive_"+k:v for k,v in p.items()}
        orders[cycle,group][key]=order
    require(last - int(prefills[0]["start_ns"]) <= int(end["elapsed_ns"]), "measured span exceeds elapsed")

    def summaries(groups, metric_unit):
        result=[]
        for (arm,inner),samples in sorted(groups.items()):
            for field in samples[0]:
                result.append(dict(arm=arm, inner=inner, metric=field, n=len(samples),unit=metric_unit,
                                   **stats(s[field] for s in samples)))
        return result
    save(out/"fixed-arms.csv", summaries(arms,"ms"))
    save(out/"fixed-partition.csv", summaries(partitions,"ms"))
    save(out/"fixed-counts.csv", summaries(counts,"events_or_bytes"))

    comparisons=[]
    for inner in (0,1):
        for name,left,right in (("checked_reuse_saving","checked-fresh","checked-reuse"),
                                 ("mapped_replay_saving","mapped-fresh","mapped-replay"),
                                 ("status_handling_saving","checked-fresh","mapped-fresh")):
            comparisons.append((name, (left,inner),(right,inner)))
    for a in ARMS:
        comparisons.append(("instrumentation_cost",(a,1),(a,0)))
    contrasts,stability=[],[]
    for name,left,right in comparisons:
        values = defaultdict(list)
        cycle_values = defaultdict(list)
        by_order = defaultdict(list)
        for cg,samples in pairs.items():
            for field in samples[left].keys() & samples[right].keys():
                values[field].append(samples[left][field]-samples[right][field])
            delta=values["wall"][-1]
            cycle_values[cg[0]].append(delta)
            by_order[orders[cg][left] < orders[cg][right]].append(delta)
        tag=dict(comparison=name,left_arm=left[0],left_inner=left[1],right_arm=right[0],right_inner=right[1])
        for field,v in sorted(values.items()):
            contrasts.append(dict(**tag,metric=field,unit="ms",pairs=len(v),left_slower=sum(x>0 for x in v),**stats(v)))
        per_cycle=[fmean(v) for _,v in sorted(cycle_values.items())]
        stability.append(dict(**tag, cycles=cycles,cycles_left_slower=sum(x>0 for x in per_cycle),
                              first_half_mean_ms=fmean(per_cycle[:cycles//2]),second_half_mean_ms=fmean(per_cycle[cycles//2:]),
                              min_cycle_mean_ms=min(per_cycle),max_cycle_mean_ms=max(per_cycle),
                              left_first_mean_ms=fmean(by_order[True]),right_first_mean_ms=fmean(by_order[False])))
    save(out/"fixed-paired.csv", contrasts)
    save(out/"fixed-order-cycles.csv", stability)
    save(out/"fixed-scope.csv",[dict(**{k:v for k,v in setup.items()},cycles=cycles,tokens=tokens,
                                      elapsed_ns=end["elapsed_ns"],output_hash=controls[0]["hash"])])
    print(f"Verified {cycles} cycles, {tokens} tokens, {len(pairs)} complete eight-condition groups.")


def save(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in row.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out",type=Path,default=HERE/"results")
    args=ap.parse_args()
    score(records(args.raw),args.out)
