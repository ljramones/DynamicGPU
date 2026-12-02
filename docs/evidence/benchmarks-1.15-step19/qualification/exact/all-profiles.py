"""Run every profile sequentially and preserve failures for independent inspection."""
from pathlib import Path
import os,json,sys,subprocess
root=Path(__file__).resolve().parent
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
profiles=['fault-metal','fault-moltenvk','fault-lavapipe'] if '--faults' in sys.argv else ['portable','metal','moltenvk','lavapipe','cross']
result={}
for p in profiles:
    result[p]=subprocess.run([sys.executable,'-B',root/'qualify.py',p],pass_fds=(fd,)).returncode
    print(p,result[p],flush=True)
(root/('fault-exits.json' if '--faults' in sys.argv else 'profile-exits.json')).write_text(json.dumps(result,indent=2))
sys.exit(any(result.values()))
