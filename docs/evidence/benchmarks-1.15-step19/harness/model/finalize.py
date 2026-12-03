"""Check every captured vector and build the compact report when the prospective 4K repetition is settled."""
import json,time
from review import ROOT, SCOPES, bundle
from verify_stage import verify

def read(file):return json.loads(file.read_text())
studies=ROOT/'results'
primary={name:read(studies/name/'summary.json') for name in ('legacy32','independent32','control4')}
def additional_4k_needed(arm):
    both_prompts=all(primary[s]['timing'][arm]['speed_gate'] and primary[s]['numerics'][arm]['candidate_numerical_gate'] for s in ('legacy32','independent32'))
    control=primary['control4'];return both_prompts and control['numerics'][arm]['candidate_numerical_gate'] and not control['timing'][arm]['no_regression_gate']
wait_for_repeat=any(additional_4k_needed(a) for a in ('exact','wide'))
if wait_for_repeat and not (studies/'control4-repeat/summary.json').exists():
    print('Waiting for the prospectively specified 4K repetition.',flush=True)
    while not (studies/'control4-repeat/summary.json').exists():
        owner_outcome=ROOT.parent/'step19/results/followup-exits.json'
        if owner_outcome.exists():raise RuntimeError(f'4K follow-up could not finish: {read(owner_outcome)}')
        time.sleep(15)
for scope in (*SCOPES,'control4-repeat'):
    if scope!='control4-repeat' or (studies/scope/'summary.json').exists():verify(scope)
bundle()
