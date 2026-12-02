"""Register an in-scope experiment with its source and package readiness receipts."""
import sys
from pathlib import Path
from campaign import QUEUE,SCRIPTS,command,write
index,task,*rest=sys.argv[1:]
separator=rest.index('--')
args,ready=rest[:separator],rest[separator+1:]
job=dict(task=task,args=args,ready=[str(SCRIPTS[task]),*ready])
command(job)
p=QUEUE/(index+'.json')
if p.exists():raise RuntimeError('Duplicate experiment '+index)
write(p,job)
