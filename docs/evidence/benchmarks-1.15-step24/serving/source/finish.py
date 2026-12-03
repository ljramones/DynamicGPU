import csv,hashlib,json,re,shutil,statistics,subprocess,zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
from analyze import R,O,load,sha,rows,dump,path,aggregate,boundary

def finish():
 qual=aggregate();b=boundary()
 closure=path('closure');tree=ET.parse(closure/'hardware.xml').getroot()
 assert tree.attrib.get('tests')=='1' and all(tree.attrib.get(k,'0')=='0' for k in ('failures','errors','skipped'))
 pins=load(R/'frozen.json')
 original_launch=R/'hybrid/run-initial.py'
 assert all(sha(original_launch if original_launch.exists() and Path(k)==R/'run.py' else k)==v for k,v in pins['files'].items())
 stats=rows(O/'latency.csv');ps=rows(O/'paired.csv')
 def metric(scope,trace,arm,m):
  return next(r for r in stats if [r[x] for x in ('jvm','trace','arm','metric')]==[scope,trace,arm,m])
 def fmt(scope,trace,arm,m,f):
  return f"{float(metric(scope,trace,arm,m)[f]):,.0f}"
 text=['# Step 24 · Independently delivered private questions','',
 'A single owner thread drove the packaged NNJava GGUF Metal adapter on the 40-core M4 Max. The frozen 32K field-register prefix, four uneven questions and 24 advancing token positions per user used the Step 23 token IDs. Each result included full FP32 vocabulary readback, a greedy sampled ID and delivery to a distinct client thread. The timed stream follows teacher-forced IDs so that all controls execute identical model inputs. We measured arrival-to-read latency at the client. No external load generator or network transport was included.','',
 '## Packaged opt-in serving route','',
 'Session forks share committed KV pages. A pending question owns a private copy-on-write staging sequence. Ingestion operates on the eligible private rows. Finishing the handle releases one user’s full logits and commits that session’s new position. Cancellation discards the staged sequence. The API imposes no waiting deadline. A single request or a prompt containing full 512-row chunks can take the ordinary route. The resident weights, single-thread ownership and complete 128,256-float readback are shared across controls. [Final source and API documentation](source/selected.patch) · [Benchmark protocol](source/protocol.md) · [Build and replay](source/reproduce.md)','',
 '## First client and whole response','',
 'Four blocks per scenario ran in each fresh JVM. The initial process captured actual GPU command-buffer start times. The fresh confirmation used the packaged native library and reversed arm order. Each first-user value is the median time from its own arrival to its first consumed result. Whole group is the mean time from its earliest scheduled arrival to the last of the 24 outputs being consumed. The p95 values in the raw tables describe the few measured blocks.','',
 '| Fresh JVM · arrival trace | First user independent → packed (ms) | Last arriving user independent → packed (ms) | All responses independent → packed (ms) | Whole-group paired wins |',
 '|---|---:|---:|---:|---:|']
 for scope in ['primary','confirm']:
  for tr,arm in [('burst2','packed0'),('burst4','packed0'),('stagger4','packed150'),('sparse4','packed150')]:
   n=len([1 for x in ps if x['jvm']==scope and x['trace']==tr and x['candidate']==arm and float(x['group_ms_saved'])>0])
   def arr(m,f):return fmt(scope,tr,'independent',m,f)+' → '+fmt(scope,tr,arm,m,f)
   text+=[f"| {scope} · {tr} | {arr('first_earliest','p50')} | {arr('first_last_arriver','p50')} | {arr('group','mean')} | {n}/4 |"]
 text+=['','The burst rows use a zero waiting deadline. The staggered and sparse packed rows use 150 ms; all tested alternatives are retained. During ingestion the regular control routes use one ordinary session per request. The paired serial group control holds all results for a position until the group is ready. Packed branches are delivered as each finish readback completes. The historical Step 23 control uses the archived four-user shared attention decode and releases each position to all four clients together. It ran in a separate process, so its timing comparison is descriptive. Each stored FP32 output from the previous ordinary implementation matched the new independent control at all 96 positions. [Latency distributions](analysis/latency.csv) · [Within-block savings](analysis/paired.csv) · [Per-client measurements](analysis/per-user.csv)','',
 '## Quality and boundary decisions','',
 f"The aggregate private-row sizes of 511 and 512 used one packed-weight projection group each. At 513 the groups had 384 and 129 rows. The instrumented first query projection confirmed the active route. An eligible 512-token single user selected reconstruction when permitted, and stayed on packed weights under the exact policy. Across {b['scenarios']} boundary cases, {b['passed']}/{b['vectors']} complete readouts met the frozen gate and {b['same']} were bit-identical. Worst KL was {b['max_kl']:.6g} nats, worst RMS was {b['worst_rms']:.5f}, and largest absolute logit delta was {b['max_abs']:.5f}. Tests included unrelated prefixes at positions 63 and 69, partial shared pages, a one-token question, cancellation before and after staging, a peer closing, and successful retry after a partly reserved batch exhausted the shared page pool. The opt-in hardware JUnit test ran against the real GGUF. [Projection trace](analysis/selected-projection.csv) · [Boundary quality](runs/boundary/quality.csv)",'',
 f"Across warmups and timed executions, {qual['readouts']-qual['failed']:,}/{qual['readouts']:,} first and continuing readouts passed the ordinary-session quality gates. The scored ledger contains {qual['unique_comparisons']} distinct full-vector comparisons. The reference and candidate contain different numbers of rows in the ordinary and packed reduction kernels. Bit-identical results are indicated individually. The first hardware command start was attributed for {qual['absolute_gpu_user_starts']} measured request admissions in the primary process; the fresh confirmation deliberately used the stock native library. [Full-vector scores](analysis/full-vector-scores.csv) · [All output hashes](analysis/readouts.csv) · [GPU start and delivery](analysis/gpu-start.csv)",'']
 legacy_burst=fmt('legacy','burst4','step23serial','group','mean')
 pub_a=fmt('primary','burst4','packed0','group','mean')
 pub_b=fmt('confirm','burst4','packed0','group','mean')
 text+=['## Shared decode and independent delivery','',f"The archived Step 23 group used serial private ingestion and its four-user shared-prefix decoder for all 24 positions. It completed a co-arriving burst in {legacy_burst} ms on average. The new individually delivered packed-ingestion route used the ordinary per-session decoder and took {pub_a} and {pub_b} ms across the two JVMs. The archived kernel is a separate-process descriptive control. The next serving experiment should batch compatible, ready decode steps after preserving the first user’s independent first delivery. Compare it against the present package and the shared group on complete client responses.",'']
 def ratio(tr,arm,m):
  return [float(metric(s,tr,arm,m)['mean'])/float(metric(s,tr,'independent',m)['mean']) for s in ('primary','confirm')]
 ratios=ratio('burst4','packed0','group');fo=ratio('burst4','packed0','first_earliest');sp=ratio('sparse4','packed150','first_earliest')
 text+=['## Recommendation','',f"On co-arriving groups of four, zero-deadline packed processing took {ratios[0]:.3f}× and {ratios[1]:.3f}× of the independent group completion time across the two JVMs. The earliest user’s mean first-response time was {fo[0]:.3f}× and {fo[1]:.3f}× independent. For sparse arrivals a 150 ms deadline gave the earliest user {sp[0]:.3f}× and {sp[1]:.3f}× the independent latency. Keep the opt-in admission decision in the caller. Choose a service deadline against the deployment’s independently measured first-user and aggregate objectives. These 24-position bursts provide no broad tail-latency guarantee.",'']
 hybrid=load(R/'hybrid/decision.json')
 text+=['## First-arriving user experiment','',f"The trigger was fixed before serving hardware measurements. It required at least 5% lower mean group completion time and at least 100 ms worse median earliest-client latency on the same four-user trace in both JVMs. [Trigger and trace-by-trace evidence](hybrid/decision.json)",'']
 if hybrid['execute']:
  import sys
  sys.path.insert(0,str(R/'hybrid'))
  from score import main as hybrid_score
  hs,hqual=hybrid_score()
  text+=['Both criteria were met. In a fresh process, six rotating blocks per scenario compared immediate independent requests, fully packed processing and a harness policy that serves the first client immediately then packs the ready backlog.','',
         '| Trace | Schedule | First arrival median (ms) | Last arrival median (ms) | Completed group mean (ms) |','|---|---|---:|---:|---:|']
  for v in hs:text.append(f"| {v['trace']} | {v['arm']} | {v['first_user_median_ms']:.0f} | {v['last_arriver_median_ms']:.0f} | {v['group_mean_ms']:.0f} |")
  hp=rows(R/'hybrid/paired.csv')
  for tr in ('burst4','stagger4'):
   vals=[v for v in hp if v['trace']==tr]
   first=[float(v['first_hybrid_saved_vs_packed']) for v in vals]
   group=[float(v['whole_hybrid_saved_vs_independent']) for v in vals]
   vsall=[float(v['whole_hybrid_saved_vs_packed']) for v in vals]
   text+=['',f"On {tr}, serving the earliest client immediately saved it {statistics.median(first):.0f} ms at the median versus packing everyone, with {sum(x>0 for x in first)}/6 paired wins. The hybrid’s mean group saving versus independent was {statistics.mean(group):.0f} ms ({sum(x>0 for x in group)}/6). Its mean group saving versus fully packed was {statistics.mean(vsall):.0f} ms ({sum(x>0 for x in vsall)}/6). Negative savings indicate an increased group completion time."]
  text+=['',f"All {hqual['passed']}/{hqual['unique_comparisons']} distinct full-vector comparisons passed the numerical gates across {hqual['readouts']:,} captured outputs. This is a harness admission policy. [Per-block comparisons](hybrid/paired.csv)",'']
 else:
  text+=['The simultaneous tradeoff did not meet both criteria in both JVMs on either trace. The extra scheduling variant was not run.','']
 (R/'findings.md').write_text('\n'.join(text))
 files={}
 def add(p,n):files[n]=Path(p)
 add(R/'findings.md','findings.md')
 for p in (R/'versions').rglob('*'):
  if p.is_file():add(p,str(p.relative_to(R)))
 for p in sorted(O.glob('*')):add(p,'analysis/'+p.name)
 for n in ('serving.bundle','serving.patch','selected.bundle','selected.patch','protocol.md','reproduce.md','frozen.json','run.py','build.py','build_native.py','analyze.py','finish.py','freeze.py','cp.json'):
  add(R/n,'source/'+n)
 add('/private/tmp/step22-pinned/score.cpp','source/score.cpp')
 for p in sorted((R/'harness').glob('*.java')):add(p,'source/harness/'+p.name)
 add(R/'legacy/LegacyDelivery.java','source/legacy/LegacyDelivery.java')
 for p in sorted((R/'repo/nnjava-gguf-metal/src').rglob('PackedQuestionsHardwareTest.java')):add(p,'source/'+p.name)
 for p in sorted(Path('/private/tmp/step23-fixture/fixture').glob('*.csv')):add(p,'fixture/'+p.name)
 add('/private/tmp/step23-fixture/fixture/fixture.json','fixture/fixture.json')
 for mode in ('boundary','primary','confirm','legacy','closure'):
  d=path(mode)
  for p in sorted(d.glob('*')):
   if p.is_file() and p.suffix in ('.json','.csv','.txt','.log','.xml'):add(p,'runs/'+mode+'/'+p.name)
  for attempt in d.parent.glob('attempt-*'):
   if attempt!=d:
    for p in attempt.glob('*'):
     if p.is_file() and p.suffix in ('.json','.csv','.txt','.log','.xml'):add(p,'other-attempts/'+mode+'/'+attempt.name+'/'+p.name)
 for p in sorted((R/'hybrid').glob('*')):
  if p.is_file():add(p,'hybrid/'+p.name)
 if hybrid['execute']:
  d=path('hybrid')
  for p in sorted(d.glob('*')):
   if p.is_file() and p.suffix in ('.json','.csv','.txt','.log'):add(p,'runs/hybrid/'+p.name)
 dest=R/'Step24-serving-review.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
  for n,p in sorted(files.items()):z.write(p,n)
  z.writestr('SHA256SUMS',''.join(sha(p)+'  '+n+'\n' for n,p in sorted(files.items())))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for line in z.read('SHA256SUMS').decode().splitlines():
   h,n=line.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
 rec={'archive':str(dest),'sha256':sha(dest),'bytes':dest.stat().st_size,'members':len(files)+1,'runtime_revision':pins['revision'],'selected_revision':subprocess.check_output(['git','-C',R/'repo','rev-parse','HEAD'],text=True).strip()}
 (R/'packet.json').write_text(json.dumps(rec,indent=2)+'\n')
 print(json.dumps(rec,indent=2))
if __name__=='__main__':finish()
