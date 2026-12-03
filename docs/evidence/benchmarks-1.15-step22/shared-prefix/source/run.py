"""Run the locked, isolated shared-prefix attention study; or prepare its Java harness."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
PACKAGE=Path('/private/tmp/step21-kernels/packages/both')
CASES=[(1,'single'),(1,'shared'),(1,'unrelated'),(2,'unrelated'),(2,'shared'),(2,'single')]
def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def save_json(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')
def read_json(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def dep():
    cp=read_json(PACKAGE/'arms.json')['exact']
    hashes=read_json(PACKAGE/'artifacts.json')
    for p in cp:
        assert sha(p)==hashes[p],p
    return cp
def prepare():
    cp=dep()
    (ROOT/'classes').mkdir(exist_ok=True)
    subprocess.run(['javac','--release','25','-g','-cp',os.pathsep.join(cp),'-d',str(ROOT/'classes'),str(ROOT/'SharedPrefixProbe.java')],check=True)
    sources=[ROOT/'SharedPrefixProbe.java',ROOT/'cascade.metal',ROOT/'protocol.md',ROOT/'run.py',*(ROOT/'classes').rglob('*.class')]
    save_json(ROOT/'prepared.json',{'package_sha256':{p:sha(p) for p in cp},'harness_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources}})
def analyze(run):
    summary=[]
    out=['# Shared-prefix attention on the M4 Max','',
         'The prototype runs four document-sharing queries through the packaged Metal matrix attention shader, reading one shared KV allocation per layer. The baseline is the public FP16 batched decode. The candidate transposes the 32 KiB of queries, writes 64 KiB of FP32 normalized prefix outputs and 512 bytes of log-sum-exp, and merges the private suffix on GPU. All these operations count in wall time. There is no KV copy or prefix repacking. Standard split workspaces are allocated by each existing attention implementation.','',
         '| Requests / prefix | Seed | Stock GPU / selected GPU (ms) | Stock wall / selected wall (ms) | Median paired wall saving | Faster pairs | Stock / selected p95 batch delay (ms) | Stock / selected query outputs/s |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    count=0;maxerr=0;qualified=True
    for seed,name in CASES:
        folder=run/f'{seed}-{name}';rt=rows(folder/'rounds.csv');cc=rows(folder/'checks.csv')
        assert len(rt)==56 and len(cc)==4
        batch=1 if name=='single' else 4
        obs={a:[r for r in rt if int(r['round'])>=0 and r['arm']==a] for a in ('stock','candidate')}
        def pairs(arm,key):
            return [st.mean(int(r[key]) for r in obs[arm] if int(r['round'])==i) for i in range(12)]
        def p95(x):return sorted(x)[math.ceil(.95*len(x))-1]
        record={'seed':seed,'case':name,'query_count':batch,'common_tokens':32768 if name=='shared' else 0}
        for a in obs:
            for key in ('wall_ns','gpu_ns'):
                record[a+'_'+key]=st.mean(pairs(a,key))
            record[a+'_p95_wall_ns']=p95([int(r['wall_ns']) for r in obs[a]])
            record[a+'_queries_per_second']=batch*1e9/record[a+'_wall_ns']
        stock_wall=pairs('stock','wall_ns');selected_wall=pairs('candidate','wall_ns')
        wins=sum(a>b for a,b in zip(stock_wall,selected_wall));saving=st.median(1-b/a for a,b in zip(stock_wall,selected_wall))
        record.update(wins=wins,median_paired_wall_saving=saving)
        if name=='shared' and (wins<10 or saving<0.05): qualified=False
        for e in cc:
            count+=int(e['values'])
            maxerr=max(maxerr,float(e['max_abs']))
            assert sha(folder/('layer'+e['layer']+'-'+e['arm']+'.f16'))==e['sha256']
        chosen=[e for e in cc if e['arm']=='candidate']
        record['candidate_changed_halves']=sum(int(e['changed_from_stock']) for e in chosen)
        record['checked_rows']=len(cc)
        routes=(folder/'routes.txt').read_text()
        assert ('shared.merge' in routes)==(name=='shared')
        summary.append(record)
        field=lambda n:record[n]/1e6
        out.append(f"| {name} ({batch}) | {seed} | {field('stock_gpu_ns'):.3f} / {field('candidate_gpu_ns'):.3f} | {field('stock_wall_ns'):.3f} / {field('candidate_wall_ns'):.3f} | {100*saving:+.1f}% | {wins}/12 | {field('stock_p95_wall_ns'):.3f} / {field('candidate_p95_wall_ns'):.3f} | {record['stock_queries_per_second']:.0f} / {record['candidate_queries_per_second']:.0f} |")
    changed=sum(row['candidate_changed_halves'] for row in summary)
    out+=['',f'The predetermined primitive timing gate **{"passed" if qualified else "did not pass"}**. It required a median paired wall saving of at least 5% and wins in at least ten of twelve rounds on each shared fixture. Both switch settings execute stock for one sequence and for unrelated prompts, where the timing differences quantify run variation. Seed one used linear pages, seed two used a shuffled physical page allocator.', '',
          f'Both physical layers and every FP16 output of both arms were checked against independent double-precision softmax. All {count:,} scalar checks passed. Maximum absolute error across all checks was {maxerr:.6g}. On the shared fixtures the candidate changed {changed:,} FP16 output values relative to stock. Matrix flash rounds probabilities to FP16 and the private merge changes reduction order. The matched CPU check covers these seeded inputs, with deliberately high-attention suffix keys and private lengths of 1, 29, 64 and 97 tokens.','',
          'Each timing covers one synchronous layer, including Java encode, queue submit and GPU completion. The aggregate rate counts attention query outputs per second. The p95 is nearest-rank for 24 ordinary batch completions per arm and fixture. Time to first token, multi-user request scheduling, end-to-end model throughput and retrieval accuracy need a multi-session checkpoint runner. Reproducible mode and precision-sensitive production deployments should continue to use the existing route.','']
    (run/'findings.md').write_text('\n'.join(out));save_json(run/'summary.json',{'qualified':qualified,'checked_scalars':count,'worst_abs':maxerr,'results':summary})
    (ROOT/'findings.md').write_text((run/'findings.md').read_text());save_json(ROOT/'complete.json',{'run':str(run),'qualified':qualified,'summary_sha256':sha(run/'summary.json')})
def run():
    fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
    lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
    assert os.path.samestat(os.fstat(fd),lock.stat())
    cp=dep();frozen=read_json(ROOT/'prepared.json')
    for p,h in frozen['harness_sha256'].items(): assert sha(ROOT/p)==h,p
    root=ROOT/'results';root.mkdir(exist_ok=True)
    # Preserve every timed or failed fixture in its own attempt directory.
    run=root/f'attempt-{len(list(root.glob("attempt-*")))+1:02}';run.mkdir()
    java=['java','--enable-native-access=ALL-UNNAMED','-Xmx6g','-cp',os.pathsep.join([str(ROOT/'classes'),*cp]),'org.dynamisengine.gpu.primitives.SharedPrefixProbe']
    for seed,name in CASES:
        folder=run/f'{seed}-{name}';folder.mkdir()
        print('Starting',folder.name,flush=True)
        cmd=[*java,str(folder),str(seed),name,str(ROOT/'cascade.metal')]
        with (folder/'java.log').open('w') as log:
            rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,)).returncode
        if rc: raise RuntimeError(f'{folder}/java.log exited {rc}\n'+(folder/'java.log').read_text()[-3000:])
    analyze(run)
    print((ROOT/'findings.md').read_text(),flush=True)
if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='prepare':prepare()
    elif len(sys.argv)==1:run()
    else:raise SystemExit('use run.py [prepare]')
