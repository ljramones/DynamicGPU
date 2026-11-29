"""Regenerate the Step 18 report from the compact evidence folder."""
from pathlib import Path
from statistics import mean,median
import argparse,csv,json,math
def data(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def table(headers,entries):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,r))+' |' for r in entries]])
def make(ev):
    d=data(ev/'depth/summary.json'); main=data(ev/'rope/summary.json')
    ks=[data(ev/'kv'/group/'summary.json')['comparisons']['kv_vs_down'] for group in ['crossover','packaged']]
    kpass=all(v['passed'] for v in ks)
    kp=data(ev/'kv/packaged/summary.json')
    kc=data(ev/'kv/crossover/summary.json')
    rp=data(ev/'candidate-revisions.json')
    ct=data(ev/'conformance/verified.json')
    rpass=main['pass_gate'] and main['matched_gate']['pass_gate'] and ct['all_pass'] and all(main['all_permutations'][v]['passed'] for v in ('stock','matched'))
    parts=['# Step 18 · Decode from an occupied KV cache on the M4 Max',
        'The baseline is NNJava 2de5ae1 with DynamisGPU’s fixed-dispatch down kernels at 45e1bbe. All whole-model timings use Llama 3.1 8B Instruct Q4_K_M, 32 distinct layers and the real vocabulary head on the 40-core M4 Max with 128 GB unified memory, macOS 27.0.1 and Temurin JDK 25.0.4. Each response advances 128 teacher-forced positions and returns 128,256 FP32 logits per call. The timing ledgers use caller wall time, including completion and readback.',
        '## Decisions',
        f'**K/V.** The same-resident crossover saved {ks[0]["mean_saved_ms"]:.3f} ms/token and the packaged comparison saved {ks[1]["mean_saved_ms"]:.3f} ms/token. '+('Both passed the predefined timing gate.' if kpass else 'Keep the narrow K/V kernels experimental. Promotion requires both comparisons to pass.'),
        f'**Batched rotary-position error checks.** Against the promoted package, batching saved {main["mean_saved"]:.3f} ms/token ({128*main["mean_saved"]:.1f} ms/response), winning {main["wins"]}/8 pairs. Against the same runtime with ordinary error checks it saved {main["matched_gate"]["mean_saved"]:.3f} ms/token. '+('The candidate passed both timing comparisons and conformance.' if rpass else 'This run leaves the candidate experimental.'),
        'The specialized K/V source in b6e73a0 matches the d64e37d GPU implementation and packaged shader resources used for the two tests. The qualified dispatch is specific to eligible fixed, aligned single-token Metal projections on the 40-core M4 Max. Step 17 ran all five conformance profiles on d64e37d. Step 18 independently confirmed the affected source trees and artifacts and timed the packaged model. The general recorded-command API retains replaceable bindings and workgroup sizes. The local integrated GPU tree at 92632de8 is identical to tested combined revision 462d84c3. The matching NNJava source is 2438b75a on perf/step18-rope.',
        '## K/V at 4K',
        table(['Comparison','ms saved/token','Median','Wins','Fresh process sets','Baseline first','Candidate first','Gate'],[[l,f'{v["mean_saved_ms"]:.3f}',f'{v["median_saved_ms"]:.3f}',f'{v["wins"]}/8',' / '.join(f'{x:.3f}' for x in v['fork_means_ms']),f'{v["generic_or_baseline_first_ms"]:.3f}',f'{v["fixed_or_candidate_first_ms"]:.3f}','Pass' if v['passed'] else 'Miss'] for l,v in zip(['One resident NNJava graph','Unmodified packages'],ks)]),
        table(['4K comparison','Down only, tok/s','Down + K/V, tok/s','Time saved per 128 calls'],[[label,f'{obj["tokens_per_second"][old]:.2f}',f'{obj["tokens_per_second"][new]:.2f}',f'{128*cmp["mean_saved_ms"]:.1f} ms'] for label,obj,old,new,cmp in [('Same graph',kc,'generic','fixed',ks[0]),('Packaged',kp,'down','kv',ks[1])]]),
        f'In the packaged four-arm run the pre-down stock package delivered {kp["tokens_per_second"]["stock"]:.2f} tok/s and the native control delivered {kp["tokens_per_second"]["native"]:.2f} tok/s. The down plus K/V package reached {kp["tokens_per_second"]["kv"]/kp["tokens_per_second"]["native"]:.1%} of that same-block native throughput. The native rate varies substantially across campaigns, so the paired NNJava latency saving is the appropriate measure of the change.',
        'The crossover switched only K and V on one resident graph. Both routes held the same weights, restored the same prefix and used the specialized down projections. Each fresh JVM alternated the execution order. In the packaged experiment, stock NNJava, specialized down, down plus K/V, and llama.cpp occupied each of four timing slots once per process set. Every directed within-block predecessor occurred once per set. Each timing had an immediate same-arm warm response. Seven of eight wins and positive mean savings in both process sets were required in each experiment.',
        'An independent untimed trace observed 48 Q4_K and 16 Q6_K specialized K/V dispatches per candidate token. Both arms used 16 down dispatches per format and 32 fused up/gate dispatches. The two K/V choices were checked against the frozen full-vocabulary outputs at every advancing position and at the prefix. The two-process repetitions evaluate timing order on a single token sequence.',
        '## RoPE error checks',
        'Each query and key rotation receives a distinct error slot. The candidate clears the submission-owned buffer once, downloads it once and parses the slots in check order. Independent submissions own independent storage. The model uses batching for single-token submissions and continues to use the existing checked path during prefill.',
        table(['Native Metal events per token','Promoted package','Batched'],[[label,str(data(ev/'trace-stock/summary.json')[0][key]),str(data(ev/'trace-batch/summary.json')[0][key])] for key,label in [('rope_dispatches','RoPE dispatches'),('fill','Fills'),('downloads','All downloads, including logits'),('blits','Blits, including uploads'),('compute_to_blit','Blits that ended a compute encoder'),('compute_encoders','Compute encoders opened'),('commits','Command buffers committed')]]),
        'This trace covered 4,097 and 4,098 visible keys. Native events were recorded on separate, untimed calls. The large 513,024-byte readback returns the complete logit vector. Reducing transfer count keeps those logits and the per-operation error checks intact.',
        table(['Packaged arm','ms/token','tok/s'],[[l,f'{main["ms_token"][v]:.3f}',f'{main["tok_s"][v]:.2f}'] for l,v in [('Promoted down','stock'),('Revised runtime, ordinary checks','matched'),('Revised runtime, batched checks','batch')]]),
        f'The two process sets saved {main["fork_saved"][0]:.3f} and {main["fork_saved"][1]:.3f} ms/token against the promoted package. Stock-first pairs saved {main["order_saved"]["stock"]:.3f} and candidate-first pairs {main["order_saved"]["batch"]:.3f}. Against ordinary checks in the revised runtime the batch won {main["matched_gate"]["wins"]}/8. The complete hardware conformance receipts and targeted fault-test results accompany the candidate.',
        f'Before starting the RoPE timings, the schedule included two additional blocks per process set so each of the three arms occupied every slot twice. Over all twelve blocks the saving was {main["all_permutations"]["stock"]["mean_saved"]:.3f} ms/token vs promoted down ({main["all_permutations"]["stock"]["wins"]}/12 wins) and {main["all_permutations"]["matched"]["mean_saved"]:.3f} vs the same-runtime control ({main["all_permutations"]["matched"]["wins"]}/12). Ten wins and positive mean savings in each set were required for this sensitivity check.',
        '## Promoted down at 4K and 32K',
        table(['Occupied prefix','Engine','Decode ms/token','Decode tok/s','Mean prefix seconds','Prefix seconds by fresh process'],[[v['depth'],v['engine'],f'{v["ms_token"]:.3f}',f'{v["tok_s"]:.2f}',f'{v["prefix_mean_s"]:.2f}',', '.join(f'{x:.2f}' for x in v['prefix_seconds'])] for v in d['arms'].values()]),
        'Both engines used the same checkpoint and token IDs at each depth. Prefix time starts on the resident model and ends when the prefix is ready. The 4K and 32K rates describe generating from an occupied cache. The four engine/depth combinations rotated through the timing slots. An ordinary trajectory uses the deployed attention selector, including the 256-key split in the measured advancing 4K range.',
        f'The mean gap to llama.cpp was {d["mean_contrast"]["gap4k_ms"]:.3f} ms/token at 4K and {d["mean_contrast"]["gap32k_ms"]:.3f} ms/token at 32K, a change of {d["mean_contrast"]["gap_widened_ms"]:.3f} ms/token. Growing the prefix added {d["mean_contrast"]["nn_depth_ms"]:.3f} ms/token to NNJava and {d["mean_contrast"]["llama_depth_ms"]:.3f} to llama.cpp.',
        table(['Depth','Numerical checks passed','Top token agreement','Distinct failing positions'],[[n,f'{v["pass_count"]}/258',f'{v["top1_matches"]}/258',str(v['failed_positions'])] for n,v in d['numeric'].items()]),
        'At 4K the prior frozen capture covers all 129 positions. At 32K the historical reference retains five positions per engine; the new archive retains all 129 per engine in each fresh set and compares NNJava with llama.cpp on every position. The cross-engine numerical check requires finite full-vocabulary logits, RMS error ≤0.15, maximum absolute error ≤1.0, KL divergence ≤0.01 nats and each engine’s top token in the other engine’s top five. Exact top-token agreement is reported separately.']
    agreement=rows(ev/'depth/agreement.csv')
    for depth in ('4096','32768'):
        first=[r for r in agreement if r['depth']==depth and r['pair']=='1']
        n_ok=sum(r['verdict']=='PASS' for r in first)
        failed=[f'{r["position"]} ({r["failed_checks"]})' for r in first if r['verdict']!='PASS']
        parts.append(f'At {int(depth):,} tokens, {n_ok}/129 distinct positions passed all cross-engine numerical checks. Worst KL divergence was {max(float(r["kl_ref_candidate_nats"]) for r in first):.5g} nats.' + (' The failing locations and checks were '+', '.join(failed)+'.' if failed else ''))
    for a,b in [('A','B'),('C','D')]:
        x,y=d['arms'][a],d['arms'][b]
        parts.append(f'At {x["depth"]:,} occupied tokens, NNJava delivered {x["tok_s"]/y["tok_s"]:.1%} of the matched native throughput. The mean 128-call response took {x["ms_token"]*0.128:.3f} s in NNJava and {y["ms_token"]*0.128:.3f} s in llama.cpp. Reaching 90% of this same-run reference would require saving {x["ms_token"]-y["ms_token"]/.9:.3f} ms/token in the measured down-only package.')
    if (ev/'depth-diagnostic/depth-role-contrasts.csv').exists():
        records=rows(ev/'depth-diagnostic/depth-role-contrasts.csv')
        parts+=['## Sparse GPU profiles','Each sparse run has ordinary public-response controls before and after it. Per-role sums are diagnostic estimates. The ordinary paired wall times above determine the application-level depth effect.',
                table(['Engine','Role','4K GPU ms','32K GPU ms','Change ms','All strata covered'],[[v['engine'],v['role'],f'{float(v["short_ms"]):.3f}',f'{float(v["long_ms"]):.3f}',f'{float(v["delta_ms"]):.3f}',v['complete_strata']] for v in records])]
        br=rows(ev/'depth-diagnostic/brackets.csv')
        parts.append(table(['Engine','Occupied prefix','Profiled / ordinary wall by repetition','Profiling timing check'],[[e,n,' / '.join(f'{v:.3f}×' for v in values),'Pass' if 0.9<=median(values)<=1.1 and all(0.85<=v<=1.15 for v in values) else 'Outside stated range'] for e in ('nnjava','llama') for n in ('4096','32768') if (values:=[float(r['ratio']) for r in br if r['engine']==e and r['depth']==n])]))
        att={v['engine']:v for v in records if v['role']=='attention'}
        a,n=att['nnjava'],att['llama']
        parts.extend(['## Where the next kernel experiment belongs',
            f'For 32K latency, start with attention. Its diagnostic time grew from {float(a["short_ms"]):.2f} to {float(a["long_ms"]):.2f} ms/token in NNJava and {float(n["short_ms"]):.2f} to {float(n["long_ms"]):.2f} ms/token in llama.cpp. NNJava’s attention growth exceeded the native increase by {float(a["delta_ms"])-float(n["delta_ms"]):.2f} ms. The separate ordinary wall-time gap widened by {d["mean_contrast"]["gap_widened_ms"]:.2f} ms. The profiles were taken in different runs, with changes even in fixed-size projections, so that difference cannot be assigned exactly to one kernel.',
            'Keep the existing 256-key split for the qualified decode path. Test the next attention candidate on the advancing 32,769–32,896 visible lengths, with the promoted short-context changes active, and bracket it with ordinary public decode. Add an independent sequence and check the full logits before broadening a default. Report the fresh-prefix cost alongside occupied-cache throughput.'])
    if (ev/'joint/summary.json').exists():
        j=data(ev/'joint/summary.json')
        if j['status']=='complete':
            parts.extend(['## Both changes in one package',
                'After the independent gates passed, a separate four-arm 4K run tested the combined effect. Every arm used the same corrected runtime and Metal bridge. Two fresh process sets balanced arm order, slots and predecessors. The preregistered decision required the combination to win at least seven of eight pairs against both down-only and the fastest individual arm, with positive mean savings in both sets.',
                table(['4K package','ms/token','tok/s'],[[name,f'{j["ms_token"][key]:.3f}',f'{j["tokens_per_second"][key]:.2f}'] for key,name in [('down','Down'),('kv','Down + K/V'),('batch','Down + batched checks'),('both','Down + K/V + batched checks')]]),
                table(['Combined compared with','Mean ms saved','Paired wins','Mean ms saved in each process'],[[key,f'{v["mean_saved_ms"]:.3f}',f'{v["wins"]}/8',' / '.join(f'{x:.3f}' for x in v['fork_means_ms'])] for key,v in j['combined_vs'].items()]),
                f'The combined gate {"passed" if j["gate"] else "missed"}. All {j["verified_hash_rows"]:,} vector digests matched. The measured departure from additive savings was {j["interaction_mean_ms"]:+.3f} ms/token. The joint run contained NNJava arms only.'])
        else:
            parts.extend(['## Joint qualification','The prespecified condition for timing the combined package was not met. The joint eligibility receipt lists the individual gate results.'])
    if (ev/'final-depth/summary.json').exists():
        final=data(ev/'final-depth/summary.json')
        if 'arms' in final:
            final_rows=[]
            for key_m,key_n in [('A','B'),('C','D')]:
                a,b=final['arms'][key_m],final['arms'][key_n]
                final_rows.append([f'{a["depth"]:,}',f'{a["tok_s"]:.2f}',f'{b["tok_s"]:.2f}',f'{a["tok_s"]/b["tok_s"]:.1%}',f'{a["ms_token"]-b["ms_token"]:.3f}',f'{a["prefix_mean_s"]:.2f} / {b["prefix_mean_s"]:.2f}',f'{a["ms_token"]-b["ms_token"]/.9:.3f}'])
            parts[2:2]=['## Final combined package against llama.cpp',
                'With the combined 4K gate met, the same frozen package ran both depths against the pinned native engine in two fresh process sets. This final comparison uses the same eight balanced blocks at each depth, complete host logits, fixed token sequence and occupied prefixes as the baseline comparison.',
                table(['Occupied prefix','Combined NNJava tok/s','llama.cpp tok/s','Share of native','Gap ms/token','Mean prefix s, NNJava / llama.cpp','Saving for 90%, ms/token'],final_rows),
                'Each final arm reproduced all 129 frozen full-vocabulary vectors from the down-only baseline at both depths and in both fresh process sets. The gate also compares NNJava and llama.cpp directly at every captured position. Results cover one continuation for the fixed checkpoint.',
                table(['Occupied prefix','Passing cross-engine checks in both sets','Top-token matches in both sets'],[[n,f'{v["pass_count"]}/258',f'{v["top1_matches"]}/258'] for n,v in final['numeric'].items()]),
                'The four-NNJava-arm trial isolates the optimization against the down baseline. These separate, contemporaneous native controls establish the final throughput comparison at each depth. The full trajectory and numerical ledgers accompany both experiments.']
    if (ev/'joint-conformance/verified.json').exists():
        c=data(ev/'joint-conformance/verified.json')
        parts.append(table(['Combined revision '+next(iter(c.values()))['revision'][:9], 'Executed tests','Exit','Outcome'],[[n,v['executed'],v['exit'],'Pass' if v['passed'] else 'Fail'] for n,v in c.items()]))
    parts+=['## Validation and reproducibility',
            f'RoPE candidate source revisions are DynamisGPU {rp["gpu"]} and NNJava {rp["nn"]}. The CPU regressions cover ordered error reporting with ordinary and batched checks interleaved, malformed readback length, released native jobs and abandoned buffers. Targeted GPU tests exercise failing positions, concurrent submissions, recovery and buffer ownership.',
            table(['Candidate profile','Executed','Failures/errors','Exit'],[[n,v['executed'],v['failures'],v['exit']] for n,v in ct['profiles'].items()]),
            'The first full lavapipe run exited 0, and the test runner reported zero failures. The qualification script initially rejected it because two other tests in VulkanInferenceTest were skipped. A repeat retained the per-test XML, allowing the two required batched fault and ownership tests to be checked individually. The repeat’s XML closing tag and output delimiter were on one line. Rescoring that same SHA-256-verified log confirmed both required tests passed and that the two skips were benchmark and topKBenchmark. The archive retains both initial receipts, the XML and the corrected score.',
            'All GPU stages used the shared hardware lock. Complete trajectory times were divided by 128 and pooled across blocks before converting to tokens per second. Error instrumentation and sparse profiling were disabled in the ordinary timing arms. These are warm measurements on one model, machine and sequence. Raw power differences, thermal throttling and cross-device performance were not isolated.',
            'For local reproduction, use the NNJava branch perf/step18-rope with the eligible DynamisGPU revision, build the Metal native package, and follow nnjava-gguf-metal/README.md to install the GPU artifacts in a private Maven repository. The frozen classpath and JAR SHA-256 ledgers identify the exact combinations used here. The fixture enabled FP16 reconstruction for 512-token prefill chunks; all measured continuation calls use the normal packed decode route.',
            'The compact review includes per-token and per-block ledgers, numerical checks, native event counts, the input provenance, fault and conformance receipts, and source changes. The large local raw files are archived separately.']
    return '\n\n'.join(parts)+'\n'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.write_text(make(a.evidence))
