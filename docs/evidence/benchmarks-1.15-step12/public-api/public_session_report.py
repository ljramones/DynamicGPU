"""Collect checked packaged-session inference. Input is a completed public4k or public32k evidence directory."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean, median


NS = 1_000_000_000
EOG = {128001, 128008, 128009}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def one(path):
    rows = read_csv(path)
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {path}")
    return rows[0]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def timing_summary(values_ns):
    values = sorted(values_ns)
    def percentile(p):
        i = (len(values) - 1) * p
        low = int(i)
        return (values[low] + (i-low)*(values[min(low+1, len(values)-1)]-values[low]))/1e6
    return dict(mean=fmean(values)/1e6, median=median(values)/1e6, p10=percentile(.1), p90=percentile(.9))


def throughput_window(completions, start, end):
    count = bisect_right(completions, end) - bisect_right(completions, start)
    seconds = (end-start)/NS
    return dict(start_s=start/NS, end_s=end/NS, seconds=seconds, tokens=count, tok_s=count/seconds)


def collect(folder):
    agreement = json.loads((folder/"agreement.json").read_text())
    env = json.loads((folder/"environment.json").read_text())
    score = json.loads((folder/"summary.json").read_text())
    require((folder/"completed").read_text().strip()=="ok", f"Incomplete {folder}")
    argv = env["argv"]
    arg = argv[argv.index("CheckpointRun")+1:]
    depth, precision = int(arg[2]), arg[5]
    required = [depth-1, depth, depth+63, depth+64, depth+127]
    require(all(str(pos) in agreement for pos in required), "A required native check is missing")
    for pos, comparison in agreement.items():
        raw=(folder/f"logits-{pos}.f32").read_bytes()
        require(len(raw)==4*128256 and hashlib.sha256(raw).hexdigest()==comparison["result_sha256"], f"Bad output hash at {pos}")
        require(comparison.get("passed") and comparison.get("runner_bit_identical"), f"Logit failure at {pos}")
    startup = one(folder/"startup.csv")
    load = {name.removesuffix("_ns"):int(value)/1e6 for name, value in startup.items() if name.endswith("_ns")}
    load["other_open"]=load["total_ready"]-sum(load[k] for k in ("gguf_open_validate", "repack", "upload_wait", "range_check"))
    prompt = one(folder/"prefill.csv")
    require(int(prompt["tokens"])==depth, "Mismatched measured prefix")

    teacher = read_csv(folder/"trajectories.csv")
    teacher_steps = read_csv(folder/"steps.csv")
    teacher_ns = sum(int(r["wall_ns"]) for r in teacher)
    teacher_n = 128*len(teacher)
    require(len(teacher_steps)==teacher_n, "Truncated teacher-forced stream")
    for i, trial in enumerate(teacher):
        steps=teacher_steps[128*i:128*(i+1)]
        require(int(trial["cycle"])==i+1 and int(trial["tokens"])==128 and
                all(int(r["position"])==depth+j and int(r["cycle"])==i+1 for j, r in enumerate(steps)), "Invalid teacher trajectory")
        require(sum(int(s["wall_ns"]) for s in steps)<=int(trial["wall_ns"]), "Teacher timings overlap")

    generated = read_csv(folder/"generation-trajectories.csv")
    generated_steps = read_csv(folder/"generation-steps.csv")
    whole = one(folder/"generation-window.csv")
    wall = int(whole["elapsed_ns"])
    require(wall >= float(arg[8])*NS, "Sampled window ended early")
    completions=[]
    selections=[]
    complete_steps=[]
    stops=Counter()
    count=0
    prev_end=0
    for i,r in enumerate(generated):
        n=int(r["tokens"])
        begin,end,total=map(int, (r["start_offset_ns"],r["end_offset_ns"],r["wall_ns"]))
        group=generated_steps[count:count+n]
        require(len(group)==n and 1<=n<=128 and prev_end<=begin<end<=wall and total==end-begin, "Invalid generation window")
        require(int(r["start_depth"])==depth and int(r["cycle"])==i+1 and int(r["seed"])==17000+i and float(r["temperature"])==.7,
                "Mismatched generation fixture")
        previous=begin
        for j,step in enumerate(group):
            completed=int(step["complete_offset_ns"])
            elapsed=int(step["complete_step_ns"])
            select=int(step["select_ns"])
            token=int(step["token_id"])
            require(0<=token<128256 and int(step["position"])==depth+j and int(step["cycle"])==i+1, "Sampled token order")
            require(0<select<=elapsed and previous<=completed-elapsed<=completed<=end, "Sampled step timing order")
            require(j==n-1 or token not in EOG, "Sampling continued after EOG")
            selections.append(select)
            complete_steps.append(elapsed)
            completions.append(completed)
            previous=completed
        last=int(group[-1]["token_id"])
        ended=last in EOG
        require(ended==(r["ended_eog"]=="true") and (ended or n==128), "Incorrect stop")
        require(int(r["first_select_ns"])==int(group[0]["select_ns"]) and int(r["first_complete_step_ns"])==int(group[0]["complete_step_ns"]), "First token mismatch")
        if ended: stops[last]+=1
        count+=n
        prev_end=end
    cycles=len(generated)
    require(count==len(generated_steps)==int(whole["tokens"]) and cycles==int(whole["cycles"]), "Generation count mismatch")
    active=sum(int(r["wall_ns"]) for r in generated)
    require(abs(score["generation"]["tok_s"]-count*NS/active)<1e-7 and abs(score["tok_s"]-teacher_n*NS/teacher_ns)<1e-7, "Raw/archive rate mismatch")
    minute=60*NS
    minutes=[throughput_window(completions, sec, min(sec+minute,wall)) for sec in range(0,wall,minute)]
    tail={str(n):throughput_window(completions, wall-n*minute, wall) for n in (1,3,5) if wall>=n*minute}
    validation=dict(positions=sorted(map(int,agreement)), native_checks=len(agreement),
                    bit_identical_runner=sum(x["runner_bit_identical"] for x in agreement.values()),
                    top_one_matches=sum(x["top1_match"] for x in agreement.values()),
                    min_top_ten_overlap=min(x["top10_overlap"] for x in agreement.values()),
                    worst_kl=max(x["kl_nats"] for x in agreement.values()),
                    worst_rms=max(x["rms"] for x in agreement.values()),
                    worst_max_abs=max(x["max_abs"] for x in agreement.values()))
    smoke=(folder/"generation.txt").read_text()
    require("greedy_tokens=" in smoke and "sampled_tokens=" in smoke and "seed=117" in smoke, "Missing completion smoke")
    return dict(name=folder.name, depth=depth, precision=precision, revision=env["revision"], jar_sha256=env["jar_sha256"],
                model_sha256=env["model_sha256"], token_sha256=env["token_sha256"], startup_ms=load,
                eligible_reconstruction_weights=int(startup["direct_weights"]), validation=validation,
                prefix=dict(tokens=depth,seconds=int(prompt["wall_ns"])/NS,tok_s=depth*NS/int(prompt["wall_ns"])),
                teacher=dict(cycles=len(teacher),tokens=teacher_n,seconds=teacher_ns/NS,tok_s=teacher_n*NS/teacher_ns,
                             step_ms=timing_summary([int(s["wall_ns"]) for s in teacher_steps])),
                sampled=dict(cycles=cycles,tokens=count,eog_stops=sum(stops.values()),eog_by_id=dict(stops),
                             cap_128=cycles-sum(stops.values()),whole_seconds=wall/NS,whole_tok_s=count*NS/wall,
                             trajectory_seconds=active/NS,trajectory_tok_s=count*NS/active,outside_trajectory_ms=(wall-active)/1e6,
                             first_select_ms=timing_summary([int(r["first_select_ns"]) for r in generated]),
                             first_complete_ms=timing_summary([int(r["first_complete_step_ns"]) for r in generated]),
                             cpu_select_ms=timing_summary(selections),step_ms=timing_summary(complete_steps),
                             cpu_select_share_of_wall=sum(selections)/wall,per_minute=minutes,last_minutes=tail),
                smoke=smoke.strip())


def markdown(results):
    lines=["# Packaged NNJava checkpoint inference", "",
           "The optional Java 25 artifact runs Llama 3.1 8B Instruct Q4_K_M on native Metal. It retains all 32 real layers, the Q6_K vocabulary head and a single FP16 KV cache. Every measured decode returns 128,256 FP32 logits to its Java caller. The run permits FP16 reconstruction of eligible matrices in 512-row prefill batches. The public default uses packed weights.", "",
           "| Occupied prefix | Model ready | First BOS to logits | Prefix to logits | Teacher-forced tok/s | Sampled tok/s, full interval | Sampled tokens / seconds | Trajectories / EOG |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        a,g,t,p=r["startup_ms"],r["sampled"],r["teacher"],r["prefix"]
        lines.append(f"| {r['depth']:,} | {a['total_ready']/1000:.2f} s | {a['first_token']:.1f} ms | {p['seconds']:.2f} s ({p['tok_s']:.1f} tok/s) | {t['tok_s']:.2f} | {g['whole_tok_s']:.2f} | {g['tokens']:,} / {g['whole_seconds']:.2f} s | {g['cycles']} / {g['eog_stops']} |")
    lines.extend(["","Model-ready time begins at the public open call. The launcher hashed the checkpoint before opening it, warming the file cache. The first-token call uses the first fixture ID on an empty session and includes first-use GPU work. The separate full-prefix time uses a fresh session on the same resident model and returns its final logits.", "",
                  "The 32K prefix inserts 28,672 frozen technical-document tokens after BOS, then uses the same recent 4K history and supplied 128-token suffix. Each teacher-forced trajectory feeds those same 128 supplied IDs. Each sampled trajectory starts from the retained prefix and its cached last logits, uses temperature 0.7 and a fresh deterministic seed, and feeds its own selected IDs back until native EOG or 128 outputs. Each output, including EOG, gets a full model step. Within a trajectory the context advances on every token. Reusing the prefix bounds context growth across the ten-minute window. The full-interval rate includes truncating each trajectory back to the retained prefix, sampler creation, and measurement file writes. The in-trajectory rate includes host sampling, GPU work, completion and all host readbacks. It excludes between-trajectory work.", ""])
    for r in results:
        a,g,v=r["startup_ms"],r["sampled"],r["validation"]
        lines.extend([f"## {r['depth']:,} occupied tokens", "",
                f"Opening and GGUF validation took **{a['gguf_open_validate']:.1f} ms**, CPU matrix repacking **{a['repack']:.1f} ms**, GPU upload and waits **{a['upload_wait']:.1f} ms**, and range scans **{a['range_check']:.1f} ms**. Other model initialization took **{a['other_open']:.1f} ms**. {r['eligible_reconstruction_weights']} layer matrices were eligible for direct prefill.", "",
                f"The Java CPU sampler averaged **{g['cpu_select_ms']['mean']:.3f} ms/token**, {100*g['cpu_select_share_of_wall']:.1f}% of the full sampled interval. It validates the vocabulary logits, evaluates temperature-scaled probabilities and samples with a per-trajectory SplittableRandom stream. First selection from available prefix logits averaged **{g['first_select_ms']['mean']:.3f} ms**. The first completed decode averaged **{g['first_complete_ms']['mean']:.2f} ms**. In-trajectory throughput was **{g['trajectory_tok_s']:.2f} tok/s**.", "",
                f"All **{v['native_checks']}** vectors retained by this matched native run cleared the frozen check and matched the earlier NNJava runner bit for bit. Worst KL was **{v['worst_kl']:.6g} nats** and worst RMS was **{v['worst_rms']:.6g}**. Top-1 matched at {v['top_one_matches']}/{v['native_checks']}. The consumer verified foreign-thread rejection, valid owner and session reuse, close, prefix truncation, seeded repetition and caller-supplied stops. The sequence and strict model-level precision limits remain as documented in the module.", "",
                "| Minute interval | Tokens | Tok/s |", "|---|---:|---:|"])
        if "nine_position_supplement" in v:
            supplemental=v["nine_position_supplement"]
            lines[-2:-2]=[f"The legacy 4K supplement verified both vector hashes at all nine Step 10 positions. Every public vector was bit-identical to the previously scored NNJava output, with its original matching native reference. Top-1 and the top-ten set agreed at all nine positions. The maximum KL across those nine was **{supplemental['worst_kl']:.6g} nats**.", ""]
        for i,m in enumerate(g["per_minute"],1):
            label=str(i) if m["seconds"]==60 else f"{i} ({m['seconds']:.2f} s)"
            lines.append(f"| {label} | {m['tokens']:,} | {m['tok_s']:.2f} |")
        if g["last_minutes"]:
            rates=", ".join(f"{n} min {t['tok_s']:.2f} tok/s" for n,t in g["last_minutes"].items())
            lines.extend(["", f"Throughput in the windows ending at the final timestamp was {rates}."])
        lines.append("")
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args=parser.parse_args()
    results=[collect(folder) for folder in args.runs]
    supplement_path=args.out/"public4k-legacy-nine.json"
    if supplement_path.is_file():
        supplement=json.loads(supplement_path.read_text())
        for r in results:
            if r["depth"]==4096 and r["precision"]=="direct":
                require(supplement["token_sha256"]==r["token_sha256"] and supplement["model_sha256"]==r["model_sha256"], "Wrong legacy supplement")
                require(len(supplement["positions"])==9 and all(row["top1_agrees"] and row["top10_overlap"]==10 for row in supplement["positions"]), "Unexpected legacy check")
                r["validation"]["nine_position_supplement"]=dict(worst_kl=supplement["worst_kl"],positions=9,native_build=supplement["native_build"])
    if len({r["jar_sha256"] for r in results})!=1: raise ValueError("Artifact changed across runs")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"public-session-analysis.json").write_text(json.dumps(results,indent=2)+"\n")
    (args.out/"public-session-analysis.md").write_text(markdown(results))


if __name__=="__main__":main()
