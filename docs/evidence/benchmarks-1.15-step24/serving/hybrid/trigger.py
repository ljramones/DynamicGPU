import csv,json
from pathlib import Path
from statistics import mean,median
r=Path(__file__).resolve().parent.parent
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def main():
 res={}
 for t,arm in [('burst4','packed0'),('stagger4','packed150')]:
  conditions=[]
  for mode in ('primary','confirm'):
   p=Path(json.loads((r/'results'/mode/'latest.json').read_text())['attempt'])
   def gr(arm):
    vals=[(int(x['end'])-int(x['start']))/1e6 for x in rows(p/'groups.csv') if x['trace']==t and x['arm']==arm and int(x['block'])>=0]
    assert len(vals)==4;return mean(vals)
   def ft(arm):
    vals=[(int(x['client_received'])-int(x['arrival']))/1e6 for x in rows(p/'events.csv') if x['trace']==t and x['arm']==arm and int(x['block'])>=0 and x['step']=='0' and x['user']=='0']
    assert len(vals)==4;return median(vals)
   speed=1-gr(arm)/gr('independent');cost=ft(arm)-ft('independent')
   conditions.append(dict(jvm=mode,group_fraction_saved=speed,earliest_cost_ms=cost,qualifies=speed>=.05 and cost>=100))
  res[t]=conditions
 decision={'threshold':'On either four-user trace in both independent JVMs: >=5% mean group time saved and >=100 ms earliest-user median first-delivery penalty.','traces':res,'execute':any(all(v['qualifies'] for v in x) for x in res.values())}
 (r/'hybrid/decision.json').write_text(json.dumps(decision,indent=2)+'\n');print(json.dumps(decision));return decision
if __name__=='__main__':main()
