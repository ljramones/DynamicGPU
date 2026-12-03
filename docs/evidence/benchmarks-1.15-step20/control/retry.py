"""Retry one operationally failed stage. Prior receipts and all attempts remain available."""
import sys
from serial import ROOT,OUT,read,run,store
stage=sys.argv[1];definition=read(ROOT/'stages.json')[stage]
previous=sorted(OUT.glob(stage+'-[0-9]*.json'))
if not previous or read(previous[-1]).get('exit',0)==0:raise SystemExit('No failed stage to retry')
rc=run(stage,definition);store(OUT/(stage+'-recovery.json'),dict(stage=stage,previous_failure=str(previous[-1]),exit=rc))
sys.exit(rc)
