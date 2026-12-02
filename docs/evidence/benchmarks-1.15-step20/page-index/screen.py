"""Run the conditional page-mapping experiment under the campaign's inherited exclusive lock."""
from datetime import datetime,timezone
from pathlib import Path
import json
import subprocess
import sys
from common import ROOT,read,write,sha,lockfd,attempt
from build import make
from evaluate import evaluate
def now():return datetime.now(timezone.utc).isoformat()
def run(cmd,dest,fd):
    with dest.open('w') as out:
        p=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,pass_fds=(fd,))
    if p.returncode:raise RuntimeError(f'{cmd[0]} exited {p.returncode} in {dest}: '+dest.read_text()[-1700:])
def main():
    fd=lockfd();root=ROOT
    outputs=attempt('screen')
    summaries={x:Path('/private/tmp/step20-model/results')/x/'summary.json' for x in ('legacy32','independent32')}
    admission={k:bool(read(p)['model_admission']) for k,p in summaries.items()}
    inputs=dict(summary_sha256={k:sha(p) for k,p in summaries.items()},model_admission=admission)
    write(outputs/'admission.json',inputs)
    q=read(root/'ready.json')
    assert all(sha(p)==h for p,h in q['frozen_inputs'].items())
    def finish(data):
        result=dict(start=start,completed=now(),attempt=str(outputs),**inputs,**data)
        write(outputs/'result.json',result);write(root/'result.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='measurements'},indent=2),flush=True)
    start=now()
    if not all(admission.values()):
        finish(dict(status='skipped-admission',screen_pass=False));return
    result=make(outputs)
    if result['normalized_msl_identical'] or result.get('runtime_specialized_binary_archive',{}).get('identical',False):
        finish(dict(status='compiler-equivalent',screen_pass=False,comparison=result));return
    cp=read(root/'package/arms.json');extra=read(root/'testcp.json');classes=root/'classes';classes.mkdir(exist_ok=True)
    files=[root/n for n in ['Step20Probe.java','Step19ReplayMain.java','PageAddressReplayTest.java','Step19AbiSmoke.java']]
    run(['javac','-g','--release','25','-cp',':'.join([*cp['exact'],*extra]),'-d',str(classes),*map(str,files)],outputs/'harness-compile.log',fd)
    for arm,pkg in cp.items():
        run(['java','-cp',':'.join([str(classes),*pkg]),'org.dynamisengine.gpu.primitives.Step19AbiSmoke','true'],outputs/f'abi-{arm}.log',fd)
    pins={str(p):sha(p) for p in [*files,*classes.rglob('*.class'),root/'common.py',root/'probe.py',root/'replay.py',root/'testcp.json',root/'package/ready.json']}
    write(root/'probe-ready.json',dict(input_sha256=pins))
    run([sys.executable,'-B',root/'replay.py'],outputs/'replay.log',fd)
    run([sys.executable,'-B',root/'probe.py'],outputs/'probe.log',fd)
    measurements=evaluate(root)
    finish(dict(status='complete',screen_pass=measurements['screen_pass'],comparison=result,measurements=measurements))
if __name__=='__main__':main()
