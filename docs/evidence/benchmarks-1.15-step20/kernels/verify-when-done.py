"""Run the CPU-only ledger verification after the locked GPU stages finish."""
import time
from common import ROOT,write
from verify import audit_isolated,audit_replay
todo={'isolated':audit_isolated,'replay':audit_replay}
all_results={}
while todo:
    for key,fn in list(todo.items()):
        if (ROOT/'results'/key/'summary.json').exists():
            result=fn();write(ROOT/'results'/f'verified-{key}.json',{key:result});all_results[key]=result
            print(key,result,flush=True);todo.pop(key)
    if todo:time.sleep(5)
write(ROOT/'results/verified-both.json',all_results)
