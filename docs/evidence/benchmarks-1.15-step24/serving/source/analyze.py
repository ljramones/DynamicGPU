"""Score each distinct complete output against its ordinary single-session readout and pair user latencies."""
from pathlib import Path
import array, csv, hashlib, json, math, os, statistics, subprocess, tempfile
from collections import defaultdict,Counter
R=Path(__file__).resolve().parent
O=R/'analysis';O.mkdir(exist_ok=True)
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def dump(p,ls):
 if not ls:return
 with p.open('w') as f:
  w=csv.DictWriter(f,list(ls[0]),lineterminator='\n');w.writeheader();w.writerows(ls)
def load(p):return json.loads(Path(p).read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def percentile(a,v):return sorted(a)[max(0,math.ceil(v*len(a))-1)]
def path(mode):return Path(load(R/'results'/mode/'latest.json')['attempt'])
def durations(a):return dict(p50=statistics.median(a),p95=percentile(a,.95),mean=statistics.mean(a),n=len(a))
def aggregate():
 refs={}; allpairs={}; verified_files=set(); gate=[]; latency=[]; paired=[]; userdetail=[]; native=[]; traces={}; intervals=[]
 rec={k:path(k) for k in ('primary','confirm','legacy')}
 old=rec['legacy']/'old-ordinary'
 for k,d in rec.items():
  for row in rows(d/'events.csv'):
   if row['arm']=='independent' and int(row['block'])>=0:
    key=(int(row['user']),int(row['step']));h=row['sha256']
    if key in refs:assert refs[key][0]==h
    refs[key]=h,d/'vectors'/(h+'.f32')
 assert len(refs)==96
 for key,(h,_) in refs.items():assert sha(old/(str(key[0])+'-'+str(key[1])+'.f32'))==h,key
 for scope,d in rec.items():
  ev=rows(d/'events.csv');gr=rows(d/'groups.csv');ings=rows(d/'ingest.csv')
  by=defaultdict(list)
  for e in ev:
   key=int(e['user']),int(e['step']);rh,rf=refs[key];ch=e['sha256'];src=d/'vectors'/(ch+'.f32')
   if src not in verified_files:
    assert sha(src)==ch
    verified_files.add(src)
   allpairs[rh,ch]=rf,src
   gate.append(dict(jvm=scope,trace=e['trace'],block=e['block'],arm=e['arm'],user=key[0],step=key[1],reference=rh,actual=ch))
   if int(e['block'])>=0:by[e['trace'],e['block'],e['arm']].append(e)
  values=defaultdict(list); ub=defaultdict(dict)
  gpu=None
  if scope=='primary':
   c=rows(d/'clock.csv');assert len(c)==24
   picks=[min(y,key=lambda r:int(r['java_after'])-int(r['java_before'])) for y in (c[:12],c[12:])]
   offsets=[(int(x['java_before'])+int(x['java_after']))/2-int(x['native_ns']) for x in picks]
   elapsed=int(picks[1]['native_ns'])-int(picks[0]['native_ns'])
   def clock(t):return round(t+offsets[0]+(offsets[1]-offsets[0])*(t-int(picks[0]['native_ns']))/elapsed)
   gpu=[(clock(round(float(a)*1e9)),clock(round(float(b)*1e9))) for a,b in csv.reader((d/'native.csv').open())]
   gpu.sort()
  for entry in gr:
   trace,block,arm=entry['trace'],entry['block'],entry['arm']
   if int(block)<0:continue
   rr=by[trace,block,arm]
   n=len(rr)//24;assert len(rr)==n*24
   byuser=defaultdict(list)
   for e in rr:byuser[int(e['user'])].append(e)
   firsts={};lasts={};inters=[]
   for u,events in byuser.items():
    events.sort(key=lambda x:int(x['step']));assert len(events)==24
    e=events[0];arr=int(e['arrival']);rcv=[int(v['client_received']) for v in events]
    firsts[u]=(rcv[0]-arr)/1e6;lasts[u]=(rcv[-1]-arr)/1e6
    inters.extend([(v-w)/1e6 for w,v in zip(rcv,rcv[1:])])
    userdetail.append(dict(jvm=scope,trace=trace,block=block,arm=arm,user=u,first_ms=firsts[u],complete_ms=lasts[u],next_p95_ms=percentile([(v-w)/1e6 for w,v in zip(rcv,rcv[1:])],.95)))
    if gpu:
     matched=[g for g in ings if (g['trace'],g['block'],g['arm'])==(trace,block,arm) and int(g['user_mask'])&(1<<u)]
     assert len(matched)==1
     ingest=matched[0];begin,end=int(ingest['start']),int(ingest['end'])
     commands=[(a,b) for a,b in gpu if a>=begin-1_000 and b<=end+1_000 and a<b]
     native.append(dict(trace=trace,block=block,arm=arm,user=u,arrival=arr,admission=e['admission'],ingest_start_host=begin,first_gpu_start=commands[0][0] if commands else '',gpu_end=commands[-1][1] if commands else '',commands=len(commands),logits_ready=e['logits_ready'],first_client=e['client_received']))
   group_ms=(int(entry['end'])-int(entry['start']))/1e6
   for m,vals in [('first',list(firsts.values())),('first_earliest',[firsts[0]]),('first_last_arriver',[firsts[n-1]]),('complete_user',list(lasts.values())),('group',[group_ms]),('per_token',inters)]:
    values[trace,arm,m].extend(vals)
   ub[trace,block][arm]=dict(earliest=firsts[0],last_arriver=firsts[n-1],group=group_ms,avg_first=statistics.mean(firsts.values()))
   intervals.append(dict(jvm=scope,trace=trace,block=block,arm=arm,group_ms=group_ms,rows=n*24))
  for (trace,arm,metric),v in values.items():
   latency.append(dict(jvm=scope,trace=trace,arm=arm,metric=metric,**durations(v)))
  for (trace,block),arms in ub.items():
   if 'independent' not in arms:continue
   for arm,vals in arms.items():
    if arm=='independent':continue
    paired.append(dict(jvm=scope,trace=trace,block=block,candidate=arm,**{k+'_ms_saved':arms['independent'][k]-v for k,v in vals.items()}))
  traces[scope]=len(gr)
 # The C++ gate operates on full retained four-byte vocabulary scores and validates finite values, ranks, RMS and KL.
 dbl=list(allpairs);quality=[]
 with tempfile.TemporaryDirectory() as work:
  p=Path(work);(p/'stock').mkdir();(p/'candidate').mkdir()
  for i,k in enumerate(dbl):
   lhs,rhs=allpairs[k]
   os.link(lhs,p/'stock'/f'logits-{i}.f32');os.link(rhs,p/'candidate'/f'logits-{i}.f32')
  subprocess.run(['/private/tmp/step22-pinned/score',p,'0',str(len(dbl)-1),'stock','candidate',p/'quality.csv'],check=True)
  for i,r in enumerate(rows(p/'quality.csv')):
   assert int(r['position'])==i
   quality.append(dict(reference_sha=dbl[i][0],actual_sha=dbl[i][1],**r))
 # Deduplicated first-logit scores separate answer retrieval from execution agreement.
 targets=load(Path('/private/tmp/step23-fixture/fixture/fixture.json'))['users']
 ranked={}
 for scope,d in rec.items():
  for e in rows(d/'events.csv'):
   if e['step']!='0':continue
   u=int(e['user']);key=u,e['sha256']
   if key in ranked:continue
   meta=targets[u];gold=meta['codeword_id']
   vec=array.array('f',(d/'vectors'/(key[1]+'.f32')).read_bytes());assert len(vec)==128256
   ranked[key]=dict(user=u,sha256=key[1],codeword=meta['codeword'],rank=1+sum(x>vec[gold] for x in vec))
 dump(O/'retrieval.csv',list(ranked.values()))
 dump(O/'full-vector-scores.csv',quality);dump(O/'readouts.csv',gate);dump(O/'latency.csv',latency);dump(O/'paired.csv',paired);dump(O/'per-user.csv',userdetail);dump(O/'gpu-start.csv',native);dump(O/'groups.csv',intervals)
 assert len(native)>0 and all(int(r['commands'])>=1 for r in native),(len(native),[r for r in native if not r['commands']][:4])
 verdict={ (r['reference_sha'],r['actual_sha']):r['verdict']=='PASS' for r in quality}
 failed=[x for x in gate if not verdict[x['reference'],x['actual']]]
 sumry=dict(readouts=len(gate),identical=sum(r['reference']==r['actual'] for r in gate),failed=len(failed),unique_comparisons=len(quality),unique_failures=sum(not v for v in verdict.values()),ordinary_stock_identical=96,absolute_gpu_user_starts=len(native),earliest_command_min=min(int(r['commands']) for r in native),timed_groups=len(intervals),per_mode=traces,quality_by_route={})
 for arm in sorted({x['arm'] for x in gate}):
  sel=[x for x in gate if x['arm']==arm]
  sumry['quality_by_route'][arm]=dict(n=len(sel),bit_identical=sum(r['reference']==r['actual'] for r in sel),passed=sum(verdict[x['reference'],x['actual']] for x in sel))
 write(O/'summary.json',sumry)
 return sumry

def boundary():
 import re
 p=path('boundary');r=rows(p/'quality.csv');assert len(r)==int((p/'quality-rows.txt').read_text())
 text=(p/'java.log').read_text()
 select=[]
 for k,shapes in enumerate([[],[(57,'PACKED')],[(511,'PACKED')],[(512,'PACKED')],[(384,'PACKED'),(129,'PACKED')],[(1,'PACKED')],[],[(1,'PACKED')],[],[(1,'PACKED')]]):
  matched=re.search(rf'BOUNDARY_BEGIN {k} .*?\n(.*?)BOUNDARY_INGEST_END {k}\n(.*?)BOUNDARY_END {k}',text,re.S)
  assert matched,k
  picks=lambda z:[(int(a),b) for a,b in re.findall(r'PROJECTION first-query (\d+) (FP16|PACKED)',z)]
  ingest,finish=map(picks,matched.groups());assert ingest==shapes,(k,ingest,shapes)
  if k in (5,6,7):assert (512,'FP16') in finish
  if k in (8,9):assert (512,'PACKED') in finish and (512,'FP16') not in finish
  select.append(dict(scenario=k,packed_result=json.dumps(ingest),finish_and_follow=json.dumps(finish)))
 dump(O/'selected-projection.csv',select)
 identical=sum(sha(p/'ordinary'/f'logits-{i}.f32')==sha(p/'packed'/f'logits-{i}.f32') for i in range(len(r)))
 result=dict(vectors=len(r),same=identical,passed=sum(x['verdict']=='PASS' for x in r),max_kl=max(float(x['kl_nats']) for x in r),
    worst_rms=max(float(x['rms']) for x in r),max_abs=max(float(x['max_abs']) for x in r),scenarios=len(select))
 write(O/'boundary.json',result);return result

if __name__=='__main__':print(json.dumps({'boundary':boundary(),'performance':aggregate()},indent=2))
