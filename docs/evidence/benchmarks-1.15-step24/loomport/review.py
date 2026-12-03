"""Collect the Java port results and small evidence without distributing pretrained weights or FP32 arrays."""
import csv,hashlib,json,re,shutil,statistics,struct,subprocess,zipfile
from collections import defaultdict
from pathlib import Path
R=Path(__file__).resolve().parent;SRC=R/'source/tools/research/loom';st=R/'results'
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
    result=st/'score/latest'
    if not result.exists(): result=sorted((st/'score').glob('attempt-*'))[-1]
    scores=rows(result/'logits.csv');layers=rows(result/'layer.csv');summ=load(result/'summary.json')
    timing=st/'timing/latest';arms=defaultdict(list);stage_data=defaultdict(list)
    for i,key in enumerate(['pythia','loom','java','java','loom','pythia']):
        if key=='java':
            records=rows(timing/f'{i}-java.csv')
            for x in rows(timing/f'{i}-java.csv.stages.csv'):
                stage_data[x['workload'],x['completed']].append(float(x['synchronized_ms']))
        else:records=load(timing/f'{i}-{key}.json')['records']
        for d in (128,2040):
            matched=[x for x in records if int(x['depth'])==d]
            assert len(matched)==(17 if d==128 else 9)
            ms=[float(x['ms']) for x in matched]
            arms[(key,d)].append(dict(prefill_ms=ms[0],advance_ms=statistics.mean(ms[1:]),tokens=len(ms)-1,
                peak_sampled_mps=max(int(x['mps_allocated']) for x in matched),
                peak_sampled_driver=max(int(x['driver_allocated']) for x in matched)))
    stats=[]
    for (key,d),rr in arms.items():
        stats.append({'arm':key,'prompt':d,'runs':rr,'mean_prefill_ms':statistics.mean(x['prefill_ms'] for x in rr),
                      'mean_decode_ms':statistics.mean(x['advance_ms'] for x in rr),'tok_s':1000/statistics.mean(x['advance_ms'] for x in rr)})
    git=subprocess.check_output(['git','-C',R/'source','rev-parse','HEAD'],text=True).strip()
    support=dict(source_commit=git,scores=summ,timings=stats,logical_cache_bytes_at_2048=2*32*(2048*32*180+64*80),
                 stage_means_ms={f'{key[0]}:{key[1]}':statistics.mean(value) for key,value in stage_data.items()})
    save(R/'summary.json',support)
    txt=['# LoomPythia Java reference on M4 Max','',
         'The Java research adapter loaded the released 2,775,190,944-parameter BF16 checkpoint through NNJava’s mapped safetensors reader. Java owns the 32-block model graph, immutable reusable prefix state, fork lifetime and validation of the 2,048-token capacity. The linked ATen library supplies generic tensor operations on CPU and MPS, including GPU SDPA with zero-padded values. The comparison uses the authors’ untouched CPU model. This measures a research backend; it does not qualify a native DynamisGPU kernel or a deployed NNJava architecture.','',
         f'Across CPU and MPS, {summ["passed_full"]}/{summ["full_vectors"]} full-vocabulary comparisons and {summ["passed_layers"]}/{summ["layers"]} captured first-layer arrays passed the frozen numerical gates. Each output contains all 50,304 logits. The tests cover first-token strict exclusion, two chunks ending at the same prefix, changed and unchanged forks, full prefill and positions 2,047 and 2,048 (one-based), and refusing an append past the limit. [Per-vector checks](score/logits.csv) · [Per-layer checks](score/layer.csv) · [Reference calibration](calibrate-mps/gates.json)','',
         '| Device | Vectors passing | Highest max absolute error | Highest relative L2 error | Top token agreed | Identical vectors |','|---|---:|---:|---:|---:|---:|']
    for dev in ('cpu','mps'):
        ss=[x for x in scores if x['device']==dev]
        txt.append(f"| {dev} | {sum(x['passed']=='True' for x in ss)}/{len(ss)} | {max(float(x['max_abs']) for x in ss):.4f} | {max(float(x['rel_l2']) for x in ss):.4f} | {sum(x['top_equal']=='True' for x in ss)}/{len(ss)} | {sum(x['bit_identical']=='True' for x in ss)}/{len(ss)} |")
    direct_cpu_cases={'author-short','author-long','author-position0','matched-author-branch-chunk','matched-author-branch-fork','matched-author-branch-parent_after_fork','author-cpu-matched-chunks'}
    direct_mps_cases={'matched-author-mps-short','matched-author-mps-long','matched-author-mps-chunks'}
    direct={}
    for name,names in [('cpu',direct_cpu_cases),('mps',direct_mps_cases)]:
        rr=[x for x in scores if x['device']==name and x['case'] in names]
        direct[name]={'vectors':len(rr),'pass':sum(x['passed']=='True' for x in rr),'identical':sum(x['bit_identical']=='True' for x in rr),
                      'max_abs':max(float(x['max_abs']) for x in rr),'max_relative_l2':max(float(x['rel_l2']) for x in rr)}
    failed=[x for x in scores if x['passed']!='True']
    cpu_ref=st/'oracle/latest'
    a=(cpu_ref/'long.f32').read_bytes()[-50304*4:];b=(cpu_ref/'long_chunk.f32').read_bytes()[-50304*4:]
    max_ref=max(abs(x[0]-y[0]) for x,y in zip(struct.iter_unpack('<f',a),struct.iter_unpack('<f',b)))
    txt+=['','### Which differences follow the execution schedule','',
          '| Java and author, matching the backend and input chunk boundaries | Complete vectors within gate | Bit-identical | Worst max absolute error |','|---|---:|---:|---:|']
    for dev,z in direct.items():
        txt.append(f"| {dev} | {z['pass']}/{z['vectors']} | {z['identical']}/{z['vectors']} | {z['max_abs']:.6f} |")
    txt+=['',f"The authors’ own CPU full-prefix and chunked projections differed by {max_ref:.5f} in the final logit vector at position 2,048. The predeclared CPU maximum was 0.10. This calibration used short inputs. Keep the bound and distinguish matching schedules from switching schedules."]
    if failed:
        txt+=['','| Original full-vector gate misses | Case and zero-based anchor row | Max absolute | Relative L2 | Top token matched |','|---|---|---:|---:|---|']
        for x in failed:txt.append(f"| {x['device']} | {x['case']}, {x['row']} | {float(x['max_abs']):.5f} | {float(x['rel_l2']):.5f} | {x['top_equal']} |")
    replay=[x for x in scores if x['case']=='explicit-full-replay-vs-java-full']
    mps_ops={x['operation']:float(x['host_ms']) for x in rows(st/'java-mps/latest/timing.csv')}
    txt+=['',f"Explicitly rebuilding a fresh MPS session from all 2,048 token IDs reproduced {sum(x['bit_identical']=='True' for x in replay)}/{len(replay)} original Java full-prefix vectors bit for bit. The diagnostic rebuild took {mps_ops['explicit_full_replay']:.1f} ms against {mps_ops['last_append']:.1f} ms for a single cached append on this trajectory. It requires keeping the tokens and using the same full-prefix and output geometry."]
    support.update(matched=direct,failed_cases=failed,author_cpu_long_last_full_chunk_max_abs=max_ref,replay_ms=mps_ops['explicit_full_replay'],last_append_ms=mps_ops['last_append'])
    save(R/'summary.json',support)
    cache_samples=[]
    for device in ('cpu','mps'):
        rec=rows(st/('java-'+device)/'latest/memory.csv')[0]
        cache_samples.append(f"| {device} | {int(rec['peak_cache'])/2**20:.1f} | {int(rec['peak_noncache'])/2**20:.1f} | {int(rec['peak_nonweights'])/2**20:.1f} |")
    txt+=['','The qualification tracks distinct storage owned by live Java tensor handles. Views and fork aliases count once. Cache includes both complete old and uncommitted new session allocations during a transactional append. Scratch storage inside an ATen kernel and memory reserved by the Metal driver are separate. Both final live counts reached zero. Peaks in different columns can occur at different times.','',
          '| Device | Peak cache allocations (MiB) | Peak non-cache workspace (MiB) | Peak combined, excluding weights (MiB) |','|---|---:|---:|---:|',*cache_samples,'',
          'The largest legal cache contains 720 MiB of BF16 key/value payload plus 320 KiB of previous-position matrix records per sequence. Java stores a compact copy of each previous matrix. Forks retain existing immutable tensors. Append constructs a new concatenated KV allocation, so temporary memory can exceed the logical cache size. Device and driver memory sampled after readbacks and layer groups describe observed residency. Whole-process maximum resident size is saved with each timing log.','',
          '| MPS, two fresh processes per arm | Prompt | First logits, mean ms | Advancing ms/token | Advancing tok/s |','|---|---:|---:|---:|---:|']
    names={'java':'Java Loom + ATen','loom':'Author Loom + MPS width adaptation','pythia':'Ordinary Pythia + matched FP32 head'}
    for row in stats:txt.append(f"| {names[row['arm']]} | {row['prompt']} | {row['mean_prefill_ms']:.1f} | {row['mean_decode_ms']:.2f} | {row['tok_s']:.2f} |")
    backing_records=load(timing/'1-loom.json')['records']
    backing=[]
    for point in backing_records:
        if point['depth']==2040 and point['offset'] in (0,1,8):
            b=point['cache_storage']
            backing.append(f"| {2040+point['offset']} | {b['previous_matrices']['logical']/2**20:.3f} | {b['previous_matrices']['backing_bytes']/2**20:.3f} | {b['kv']['backing_bytes']/2**20:.3f} |")
    txt+=['','The author cache was also inspected after synchronized readback. Backing sizes use distinct storage identities across all 32 layers. Java explicitly copies the 64 × 80 previous-position matrix before discarding the prefix matrix.','',
          '| Occupied author cache length | Previous matrix logical MiB | Previous matrix backing MiB | KV backing MiB |','|---:|---:|---:|---:|',*backing]
    txt+=['','Timings use the same token IDs, M4 accelerator, BF16 weights and complete FP32 vocabulary readbacks. Each resident process receives the same three-token untimed warmup. The 128-token trajectory includes 16 advancing calls and the 2,040-token trajectory includes eight. Order reverses across two sets. These short windows describe the reference implementations rather than production throughput. The separate Java stage diagnostics synchronized between operations in two representative blocks; they identify expensive categories, and cannot predict whole-trajectory speedups.','',
          '| Diagnostic group, mean of layers 0/16 in two JVMs | 128-token prefill, ms/layer | One-token append, ms/layer |','|---|---:|---:|']
    for work,part in stage_data:
        if work=='prefill128':txt.append(f"| {part} | {statistics.mean(stage_data[(work,part)]):.3f} | {statistics.mean(stage_data[('decode129',part)]):.3f} |")
    txt+=['','[Numerical and timing protocol](source/protocol.md) · [Checkpoint and reference code](https://huggingface.co/Caiyun-AI/LoomPythia-2.8B/tree/be28d5dc2f8754bca698e0685fb560b4b07bd53d)']
    txt+=['','The first Python oracle attempt failed during import because a research script shadowed the Python profile module. No checkpoint inference was measured. The dependent attempts had no fixture. The script was renamed, the import was checked from the original working directory, and the stages were rerun. Earlier logs are archived.']
    if (st/'timing/attempt-2').exists():
        txt+=['','The opening timing set overlapped a short CPU Maven verification. Its six process ledgers are preserved under earlier-attempts/timing/attempt-1. The timing and residency tables above use the quiet second set.']
    (R/'findings.md').write_text('\n'.join(txt)+'\n')
    raw_hashes={str(p.relative_to(R)):dict(num_bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(st.glob('*/attempt-*/*.f32'))}
    save(R/'raw-hashes.json',raw_hashes)
    build=R/'build'
    env=dict(source_commit=git,java=subprocess.run([json.loads((build/'java.json').read_text())[0],'-version'],capture_output=True,text=True).stderr.strip(),
             os=subprocess.check_output(['sw_vers'],text=True).strip(),python_torch='2.11.0',transformers='5.19.0',
             model_revision='be28d5dc2f8754bca698e0685fb560b4b07bd53d',mps_fallback=False,
             native_sha256=digest(build/'libloomprimitives.dylib'),
             classes={str(p.relative_to(build/'classes')):digest(p) for p in sorted((build/'classes').rglob('*.class'))})
    save(R/'environment.json',env)
    files={'raw-hashes.json':R/'raw-hashes.json','environment.json':R/'environment.json'}
    for p in SRC.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:files['source/'+str(p.relative_to(SRC))]=p
    for name in ('oracle','calibrate-mps','java-cpu','java-mps','timing','score'):
        folder=(st/name/'latest') if name!='score' else result
        for p in sorted(folder.iterdir()):
            if p.suffix in ('.csv','.json','.txt','.log'):files[name+'/'+p.name]=p
    failures=[]
    for folder in sorted(st.glob('*/attempt-*')):
        success=folder.parent/'latest'
        if success.exists() and success.resolve()==folder:continue
        log=folder/'stage.log'
        if log.is_file():
            key=str(log.relative_to(st))
            files['earlier-attempts/'+key]=log
            failures.append(key)
            if folder.parent.name=='timing':
                for p in folder.iterdir():
                    if p.is_file() and p.suffix in ('.json','.csv','.log'):
                        files['earlier-attempts/'+str(p.relative_to(st))]=p
    save(R/'earlier-attempts.json',{'logs':failures,'initial_failure':'The benchmark script originally used the Python standard module name profile.py. Importing Transformers failed before loading the checkpoint, and dependent jobs exited on missing inputs. All were rerun after the script was renamed.'})
    files['earlier-attempts.json']=R/'earlier-attempts.json'
    for p in [R/'findings.md',R/'summary.json',R/'run.py',R/'review.py']:files[p.name]=p
    man=''.join(digest(p)+'  '+n+'\n' for n,p in sorted(files.items()))
    artifact=R/'loom-port-review.zip'
    with zipfile.ZipFile(artifact,'w',zipfile.ZIP_DEFLATED) as z:
        for n,p in sorted(files.items()):z.write(p,n)
        z.writestr('SHA256SUMS',man)
    with zipfile.ZipFile(artifact) as z:
        assert not z.testzip()
        for n,p in files.items():assert hashlib.sha256(z.read(n)).hexdigest()==digest(p)
    save(R/'packet.json',dict(archive=str(artifact),sha256=digest(artifact),size=artifact.stat().st_size,source=git))
    print((R/'findings.md').read_text(),flush=True)
if __name__=='__main__':main()
