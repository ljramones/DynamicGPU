"""Complete the stock bracketing, prospective 4K confirmation if applicable, and both source conformance suites."""
import json,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
r=Path(__file__).resolve().parents[1]
m=Path('/private/tmp/step19-model/results')
def load(p):return json.loads(p.read_text())
def active():
 return datetime.now(timezone.utc).isoformat()
def run(stage):
 result=subprocess.run([sys.executable,'-B',str(r/'control/run.py'),stage])
 print(active(),stage,result.returncode,flush=True)
 return result.returncode
while not (r/'results/master-exits.json').is_file():
 time.sleep(10)
results={}
results['trace-stock-32768-repeat']=run('trace-stock-32768-repeat')
if all((m/stage/'summary.json').is_file() for stage in ['legacy32','independent32','control4']):
 eligible=[]
 for arm in ['exact','wide']:
  goals=[load(m/stage/'summary.json') for stage in ['legacy32','independent32','control4']]
  if all(s['timing'][arm]['speed_gate'] and s['numerics'][arm]['candidate_numerical_gate'] for s in goals[:2]) and goals[2]['numerics'][arm]['candidate_numerical_gate'] and not goals[2]['timing'][arm]['no_regression_gate']:
   eligible.append(arm)
 if eligible:
  print('4K repeat admissible',eligible,flush=True)
  results['control4-repeat']=run('control4-repeat')
for arm in ['exact','wide']:
 results['qualification-'+arm]=run('qualification-'+arm)
(r/'results/followup-exits.json').write_text(json.dumps(results,indent=2)+'\n')
sys.exit(any(results.values()))
