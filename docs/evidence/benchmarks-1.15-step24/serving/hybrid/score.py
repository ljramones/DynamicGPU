from pathlib import Path
from collections import defaultdict
import csv,json,hashlib,statistics,subprocess,tempfile,os
H=Path(__file__).resolve().parent;R=H.parent
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def main():
 d=Path(json.loads((R/'results/hybrid/latest.json').read_text())['attempt'])
 by=defaultdict(dict);first=defaultdict(dict);last=defaultdict(dict);quality=[]
 for r in rows(d/'groups.csv'):
  if int(r['block'])>=0:by[r['trace'],r['block']][r['arm']]=(int(r['end'])-int(r['start']))/1e6
 ev=rows(d/'events.csv');refs={}
 for r in ev:
  k=int(r['user']),int(r['step'])
  if r['arm']=='independent':refs[k]=r['sha256']
  if r['step']=='0' and int(r['block'])>=0:
   if r['user']=='0':first[r['trace'],r['block']][r['arm']]=(int(r['client_received'])-int(r['arrival']))/1e6
   if r['user']=='3':last[r['trace'],r['block']][r['arm']]=(int(r['client_received'])-int(r['arrival']))/1e6
 pairset=sorted({(refs[int(r['user']),int(r['step'])],r['sha256']) for r in ev})
 with tempfile.TemporaryDirectory() as t:
  p=Path(t);(p/'stock').mkdir();(p/'candidate').mkdir()
  for i,(a,b) in enumerate(pairset):
   os.link(d/'vectors'/(a+'.f32'),p/'stock'/f'logits-{i}.f32');os.link(d/'vectors'/(b+'.f32'),p/'candidate'/f'logits-{i}.f32')
  subprocess.run(['/private/tmp/step22-pinned/score',p,'0',str(len(pairset)-1),'stock','candidate',p/'q.csv'],check=True)
  for (a,b),rr in zip(pairset,rows(p/'q.csv'),strict=True):
   quality.append(dict(reference_sha=a,actual_sha=b,**rr))
 def dump(name,l):
  with (H/name).open('w') as f:
   w=csv.DictWriter(f,l[0],lineterminator='\n');w.writeheader();w.writerows(l)
 dump('full-vector-scores.csv',quality)
 stats=[];comp=[]
 for tr,armed in [('burst4',['independent','packed0','early0']),('stagger4',['independent','packed150','early150'])]:
  for arm in armed:
   stats.append(dict(trace=tr,arm=arm,first_user_median_ms=statistics.median(v[arm] for (s,_),v in first.items() if s==tr),last_arriver_median_ms=statistics.median(v[arm] for (s,_),v in last.items() if s==tr),group_mean_ms=statistics.mean(v[arm] for (s,_),v in by.items() if s==tr)))
  for k,v in by.items():
   if k[0]!=tr:continue
   comp.append(dict(trace=tr,block=k[1],whole_hybrid_saved_vs_independent=v[armed[0]]-v[armed[2]],whole_hybrid_saved_vs_packed=v[armed[1]]-v[armed[2]],first_hybrid_saved_vs_packed=first[k][armed[1]]-first[k][armed[2]],first_hybrid_saved_vs_independent=first[k][armed[0]]-first[k][armed[2]]))
 dump('results.csv',stats);dump('paired.csv',comp)
 summary={'unique_comparisons':len(quality),'passed':sum(x['verdict']=='PASS' for x in quality),'readouts':len(ev),'timed_groups':len(by)*3,'paired':len(comp)}
 (H/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 return stats,summary
if __name__=='__main__':print(main())
